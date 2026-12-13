"""Methods
1. Raw-LTF Dual MLP: 2 x (160 -> 512 -> 256 -> 52)
2. LSDNN1: 104 -> 52 -> 104
3. LSDNN2: 104 -> 104 -> 104 -> 104
4. LC-LSDNN: 2 x (52 -> 26 -> 52)
5. FFT-LS, computed and saved by MATLAB
6. FFT-LMMSE, fitted on the MATLAB training split and saved by MATLAB
"""

from __future__ import annotations

import argparse
import codecs
import csv
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import os
import pickle
import re
import sys
import tempfile
import time
from zipfile import ZipFile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import numpy as np
import jax
import jax.numpy as jnp


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = SCRIPT_DIR / "dataset_for_bench"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "results"

MODEL_ORDER: Tuple[str, ...] = (
    "raw_ltf_dual_mlp",
    "lsdnn1",
    "lsdnn2",
    "lc_lsdnn",
)

MODEL_LABELS: Mapping[str, str] = {
    "raw_ltf_dual_mlp": "Raw-LTF Dual MLP",
    "lsdnn1": "LSDNN1",
    "lsdnn2": "LSDNN2",
    "lc_lsdnn": "LC-LSDNN",
}

MODEL_COLUMN_PREFIX: Mapping[str, str] = {
    "raw_ltf_dual_mlp": "Raw_LTF_Dual_MLP",
    "lsdnn1": "LSDNN1",
    "lsdnn2": "LSDNN2",
    "lc_lsdnn": "LC_LSDNN",
}

MODEL_RESULT_FILES: Mapping[str, str] = {
    "raw_ltf_dual_mlp": "raw_ltf_dual_mlp_nmse_vs_snr.csv",
    "lsdnn1": "lsdnn1_nmse_vs_snr.csv",
    "lsdnn2": "lsdnn2_nmse_vs_snr.csv",
    "lc_lsdnn": "lc_lsdnn_nmse_vs_snr.csv",
}

BENCHMARK_METHOD_ORDER: Tuple[str, ...] = (*MODEL_ORDER, "fft_ls", "fft_lmmse")

BENCHMARK_METHOD_LABELS: Mapping[str, str] = {
    **MODEL_LABELS,
    "fft_ls": "FFT-LS",
    "fft_lmmse": "FFT-LMMSE",
}

@dataclass(frozen=True)
class Standardizer:
    """Feature-wise affine standardizer fitted only on training data."""

    mean: np.ndarray
    scale: np.ndarray

    @staticmethod
    def fit(value: np.ndarray, epsilon: float = 1.0e-8) -> "Standardizer":
        if value.ndim != 2:
            raise ValueError(f"Expected a 2-D matrix, received {value.shape}.")
        mean = np.mean(value, axis=0, dtype=np.float64)
        scale = np.std(value, axis=0, dtype=np.float64)
        scale = np.where(scale < epsilon, 1.0, scale)
        return Standardizer(mean.astype(np.float32), scale.astype(np.float32))

    def transform(self, value: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray((value - self.mean) / self.scale, dtype=np.float32)

    def serializable(self) -> Dict[str, List[float]]:
        return {
            "mean": self.mean.astype(float).tolist(),
            "scale": self.scale.astype(float).tolist(),
        }


@dataclass
class PreparedFamily:
    family_name: str
    train_x: np.ndarray
    train_y_scaled: np.ndarray
    train_rms: np.ndarray
    val_x: np.ndarray
    val_y_scaled: np.ndarray
    val_rms: np.ndarray
    val_y_physical: np.ndarray
    input_scaler: Standardizer
    target_scaler: Standardizer
    raw_rms_normalization: bool
    input_columns: int
    output_columns: int


@dataclass
class TrainResult:
    model_name: str
    plot_label: str
    parameter_count: int
    best_epoch: int
    best_val_nmse: float
    best_val_nmse_db: float
    checkpoint_path: str
    history_path: str
    test_result_path: str = ""


def jax_device(device: str = 'auto') -> jax.Device:
    if device == 'auto':
        return jax.local_devices()[0]
    if device == 'cpu':
        return jax.local_devices(backend='cpu')[0]
    match = re.fullmatch(r'(?:cuda|gpu)(?::(\d+))?', device)
    if match is None:
        raise ValueError(f'Unknown JAX device {device!r}. Use auto, cpu or cuda:N.')
    try:
        devices = jax.local_devices(backend='gpu')
    except RuntimeError as error:
        raise ValueError(f'JAX cannot access {device}. Available devices: {jax.local_devices()}') from error
    index = int(match.group(1) or 0)
    if index >= len(devices):
        raise ValueError(f'{device} requested, but JAX sees {devices}')
    return devices[index]


class Regressor:
    """Dense ReLU layers with optional independent real and imaginary branches."""

    def __init__(self, widths, dual, dropout, seed, device):
        self.widths = widths
        self.dual = dual
        self.dropout = dropout
        self.branches = []
        self.params = {}
        prefixes = ('real_branch.', 'imag_branch.') if dual else ('',)
        with jax.default_device(device):
            key = jax.random.PRNGKey(seed)
            for prefix in prefixes:
                names = []
                index = 0
                for i, (fan_in, fan_out) in enumerate(zip(widths, widths[1:])):
                    name = f'{prefix}network.{index}'
                    key, w_key, b_key = jax.random.split(key, 3)
                    for suffix, shape, draw in [('weight', (fan_out, fan_in), w_key),
                                                ('bias', (fan_out,), b_key)]:
                        self.params[f'{name}.{suffix}'] = .05 * jax.random.truncated_normal(
                            draw, -2., 2., shape, dtype=jnp.float32)
                    names.append(name)
                    index += 3 if i == 0 and dropout else 2
                self.branches.append(names)
        self.predict = jax.jit(self.apply, static_argnames=('use_amp',))

    def apply(self, params, x, key=None, *, use_amp=False):
        if x.ndim != 2 or x.shape[1] != self.widths[0] * len(self.branches):
            raise ValueError(f'Unexpected input shape {x.shape}')
        dtype = jnp.float16 if use_amp else jnp.float32
        outputs = []
        for branch, names in enumerate(self.branches):
            first = branch * self.widths[0]
            h = x[:, first:first+self.widths[0]].astype(dtype)
            for i, name in enumerate(names):
                w = params[name+'.weight'].astype(dtype)
                h = jnp.matmul(h, w.T, precision=jax.lax.Precision.HIGHEST,
                               preferred_element_type=jnp.float32)
                h = (h + params[name+'.bias'].astype(dtype)).astype(dtype)
                if i < len(names)-1:
                    h = jax.nn.relu(h)
                    if i == 0 and self.dropout and key is not None:
                        keep = 1.0-self.dropout
                        mask = jax.random.bernoulli(jax.random.fold_in(key, branch), keep, h.shape)
                        h = jnp.where(mask, h/keep, 0.)
            outputs.append(h)
        output = jnp.concatenate(outputs, axis=1) if self.dual else outputs[0]
        return output.astype(jnp.float32)

    def restore(self, weights, device):
        if weights.keys() != self.params.keys() or any(
                self.params[k].shape != v.shape for k, v in weights.items()):
            raise ValueError('Checkpoint layers do not match the benchmark architecture')
        self.params = jax.device_put(weights, device)


def build_model(model_name: str, raw_complex_samples: int, occupied_tones: int,
                *, seed: int = 17, device=None) -> Regressor:
    tones = occupied_tones
    layouts = {
        'raw_ltf_dual_mlp': ((raw_complex_samples, 512, 256, tones), True, .15),
        'lsdnn1': ((2*tones, tones, 2*tones), False, 0.),
        'lsdnn2': ((2*tones, 2*tones, 2*tones, 2*tones), False, 0.),
        'lc_lsdnn': ((tones, tones//2, tones), True, 0.),
    }
    if model_name not in layouts:
        raise ValueError(f'Unknown model: {model_name}')
    return Regressor(*layouts[model_name], seed, device or jax_device())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train four neural channel estimators and save six-method NMSE results."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Default: dataset_for_bench beside this Python file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Default: results beside this Python file.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_ORDER,
        default=list(MODEL_ORDER),
        help="Default: all four neural models.",
    )
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--min-learning-rate", type=float, default=1.0e-6)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--gradient-clip-norm", type=float, default=5.0)
    parser.add_argument("--num-workers", type=int, default=0, help="Host batch prefetch workers.")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="auto, cpu, cuda, cuda:0, ...",
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use FP16 matrix products with FP32 optimizer state and dynamic loss scaling on GPU.",
    )
    parser.add_argument(
        "--raw-rms-normalization",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Normalize each raw complex L-LTF by its sample RMS and restore the "
            "same scale after inference."
        ),
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=0,
        help="Debug only. 0 loads all training rows.",
    )
    parser.add_argument(
        "--max-val-rows",
        type=int,
        default=0,
        help="Debug only. 0 loads all validation rows.",
    )
    parser.add_argument(
        "--max-test-rows-per-snr",
        type=int,
        default=0,
        help="Debug only. 0 loads all integrated A-F test rows.",
    )
    args = parser.parse_args()

    if args.epochs <= 0:
        parser.error("--epochs must be positive.")
    if args.batch_size <= 0 or args.eval_batch_size <= 0:
        parser.error("Batch sizes must be positive.")
    if args.learning_rate <= 0.0 or args.min_learning_rate < 0.0:
        parser.error("Learning rates must be nonnegative and initial LR must be positive.")
    if args.min_learning_rate > args.learning_rate:
        parser.error("--min-learning-rate cannot exceed --learning-rate.")
    if args.patience <= 0:
        parser.error("--patience must be positive.")
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative.")
    for name in ("max_train_rows", "max_val_rows", "max_test_rows_per_snr"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be nonnegative.")

    args.dataset_dir = args.dataset_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    return args


def load_manifest(dataset_dir: Path) -> Dict[str, Any]:
    path = dataset_dir / "dataset_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run {SCRIPT_DIR.parent / 'gendata.m'} to generate "
            f"the benchmark dataset in {DEFAULT_DATASET_DIR}."
        )
    with path.open("r", encoding="utf-8") as handle:
        manifest: Dict[str, Any] = json.load(handle)
    validate_manifest(manifest, dataset_dir)
    return manifest


def normalize_test_conditions(value: Any) -> List[Dict[str, Any]]:
    if isinstance(value, list):
        return [dict(item) for item in value]
    if isinstance(value, dict):
        return [dict(value)]
    raise TypeError(f"test_conditions must be a list or object, got {type(value)!r}.")


def validate_manifest(manifest: Mapping[str, Any], dataset_dir: Path) -> None:
    required = (
        "raw_complex_samples",
        "raw_columns",
        "occupied_subcarriers",
        "ls_columns",
        "target_columns",
        "files",
        "test_conditions",
        "classical_benchmark_csv",
    )
    missing = [name for name in required if name not in manifest]
    if missing:
        raise ValueError(f"Manifest is missing fields: {missing}")

    raw_complex_samples = int(manifest["raw_complex_samples"])
    occupied_tones = int(manifest["occupied_subcarriers"])
    if int(manifest["raw_columns"]) != 2 * raw_complex_samples:
        raise ValueError("raw_columns must equal 2 * raw_complex_samples.")
    if int(manifest["ls_columns"]) != 2 * occupied_tones:
        raise ValueError("ls_columns must equal 2 * occupied_subcarriers.")
    if int(manifest["target_columns"]) != 2 * occupied_tones:
        raise ValueError("target_columns must equal 2 * occupied_subcarriers.")

    files = manifest["files"]
    for split in ("train", "val"):
        for key in ("raw_x", "ls_x", "y"):
            relative = files.get(split, {}).get(key)
            if not relative:
                raise ValueError(f"Manifest is missing files.{split}.{key}.")
            path = dataset_dir / str(relative)
            if not path.is_file():
                raise FileNotFoundError(path)

    conditions = normalize_test_conditions(manifest["test_conditions"])
    if not conditions:
        raise ValueError("Manifest test_conditions is empty.")
    for condition in conditions:
        for key in ("snr_db", "raw_x", "ls_x", "y", "num_rows"):
            if key not in condition:
                raise ValueError(f"Test condition is missing {key}: {condition}")
        for key in ("raw_x", "ls_x", "y"):
            path = dataset_dir / str(condition[key])
            if not path.is_file():
                raise FileNotFoundError(path)

    classical_path = dataset_dir / str(manifest["classical_benchmark_csv"])
    if not classical_path.is_file():
        raise FileNotFoundError(classical_path)


def load_numeric_csv(path: Path, expected_columns: int, max_rows: int = 0) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    max_rows_argument: Optional[int] = int(max_rows) if max_rows > 0 else None
    value = np.loadtxt(
        path,
        delimiter=",",
        dtype=np.float32,
        ndmin=2,
        max_rows=max_rows_argument,
    )
    if value.ndim != 2 or value.shape[1] != expected_columns:
        raise ValueError(
            f"{path}: expected [N,{expected_columns}], received {value.shape}."
        )
    if value.shape[0] == 0:
        raise ValueError(f"{path}: no rows were loaded.")
    if not np.isfinite(value).all():
        raise ValueError(f"{path}: contains NaN or Inf.")
    return np.ascontiguousarray(value, dtype=np.float32)


def compute_complex_rms(raw_packed: np.ndarray, complex_samples: int) -> np.ndarray:
    if raw_packed.shape[1] != 2 * complex_samples:
        raise ValueError("Packed raw input dimensions are inconsistent.")
    real = raw_packed[:, :complex_samples].astype(np.float64, copy=False)
    imag = raw_packed[:, complex_samples:].astype(np.float64, copy=False)
    rms = np.sqrt(np.mean(real * real + imag * imag, axis=1))
    return np.maximum(rms, 1.0e-8).astype(np.float32)


def prepare_raw_family(
    train_raw: np.ndarray,
    train_y: np.ndarray,
    val_raw: np.ndarray,
    val_y: np.ndarray,
    complex_samples: int,
    rms_normalization: bool,
) -> PreparedFamily:
    if rms_normalization:
        train_rms = compute_complex_rms(train_raw, complex_samples)
        val_rms = compute_complex_rms(val_raw, complex_samples)
    else:
        train_rms = np.ones(train_raw.shape[0], dtype=np.float32)
        val_rms = np.ones(val_raw.shape[0], dtype=np.float32)

    train_input_base = train_raw / train_rms[:, None]
    val_input_base = val_raw / val_rms[:, None]
    train_target_base = train_y / train_rms[:, None]
    val_target_base = val_y / val_rms[:, None]

    input_scaler = Standardizer.fit(train_input_base)
    target_scaler = Standardizer.fit(train_target_base)

    return PreparedFamily(
        family_name="raw",
        train_x=input_scaler.transform(train_input_base),
        train_y_scaled=target_scaler.transform(train_target_base),
        train_rms=train_rms,
        val_x=input_scaler.transform(val_input_base),
        val_y_scaled=target_scaler.transform(val_target_base),
        val_rms=val_rms,
        val_y_physical=np.ascontiguousarray(val_y, dtype=np.float32),
        input_scaler=input_scaler,
        target_scaler=target_scaler,
        raw_rms_normalization=rms_normalization,
        input_columns=train_raw.shape[1],
        output_columns=train_y.shape[1],
    )


def prepare_ls_family(
    train_ls: np.ndarray,
    train_y: np.ndarray,
    val_ls: np.ndarray,
    val_y: np.ndarray,
) -> PreparedFamily:
    input_scaler = Standardizer.fit(train_ls)
    target_scaler = Standardizer.fit(train_y)
    train_rms = np.ones(train_ls.shape[0], dtype=np.float32)
    val_rms = np.ones(val_ls.shape[0], dtype=np.float32)
    return PreparedFamily(
        family_name="ls",
        train_x=input_scaler.transform(train_ls),
        train_y_scaled=target_scaler.transform(train_y),
        train_rms=train_rms,
        val_x=input_scaler.transform(val_ls),
        val_y_scaled=target_scaler.transform(val_y),
        val_rms=val_rms,
        val_y_physical=np.ascontiguousarray(val_y, dtype=np.float32),
        input_scaler=input_scaler,
        target_scaler=target_scaler,
        raw_rms_normalization=False,
        input_columns=train_ls.shape[1],
        output_columns=train_y.shape[1],
    )


def device_batches(arrays, batch_size, device, *, order=None, workers=0):
    """Stage ordered or shuffled in-memory batches; bound outstanding transfers."""
    def fetch(start):
        batch = slice(start, start+batch_size)
        indices = batch if order is None else order[batch]
        return jax.device_put(tuple(array[indices] for array in arrays), device)

    starts = iter(range(0, len(arrays[0]), batch_size))
    if not workers:
        for start in starts:
            yield fetch(start)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(fetch, start) for start in islice(starts, workers))
        for start in starts:
            batch = pending.popleft().result()
            pending.append(pool.submit(fetch, start))
            yield batch
        for future in pending:
            yield future.result()


def make_train_step(model, weight_decay, clip_norm, use_amp):
    def loss_fn(params, x, y, key, scale):
        prediction = model.apply(params, x, key, use_amp=use_amp)
        mse = jnp.mean(jnp.square(prediction - y))
        return mse * scale, mse

    @jax.jit
    def train_step(state, x, y, key, rate):
        params, first, second, step, scale, consecutive = state
        (_, loss), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, x, y, key, scale)
        if use_amp:
            grads = jax.tree.map(lambda g: g/scale, grads)
        if clip_norm > 0:
            norm = jnp.sqrt(sum(jnp.sum(g*g) for g in jax.tree.leaves(grads)))
            factor = jnp.minimum(1., clip_norm/(norm+1e-6))
            grads = jax.tree.map(lambda g: g*factor, grads)
        # Adam uses coupled L2 regularization after gradient clipping.
        if weight_decay:
            grads = jax.tree.map(lambda g, p: g + weight_decay*p, grads, params)

        def update(_):
            m = jax.tree.map(lambda old, g: .9*old + .1*g, first, grads)
            v = jax.tree.map(lambda old, g: .999*old + .001*g*g, second, grads)
            n = step+1
            new_params = jax.tree.map(
                lambda p, a, b: p-rate*(a/(1-.9**n))/(jnp.sqrt(b/(1-.999**n))+1e-8),
                params, m, v)
            return new_params, m, v, n

        if use_amp:
            finite = jnp.all(jnp.stack([jnp.isfinite(g).all() for g in jax.tree.leaves(grads)]))
            updated = jax.lax.cond(finite, update, lambda _: (params, first, second, step), None)
            consecutive = jnp.where(finite, consecutive+1, 0)
            scale = jnp.where(finite, jnp.where(consecutive == 2000, scale*2, scale), scale*.5)
            consecutive = consecutive % 2000
        else:
            updated = update(None)
        return (*updated, scale, consecutive), loss
    return train_step


def validate_model(model, prepared, args, device, use_amp):
    scaler = prepared.target_scaler
    mean, scale = jax.device_put((scaler.mean, scaler.scale), device)
    arrays = (prepared.val_x, prepared.val_y_scaled, prepared.val_rms, prepared.val_y_physical)
    totals = []
    for x, y_scaled, rms, y in device_batches(arrays, args.eval_batch_size, device,
                                              workers=args.num_workers):
        prediction = model.predict(model.params, x, use_amp=use_amp)
        physical = (prediction * scale + mean) * rms[:, None]
        totals.append(jnp.stack((jnp.sum(jnp.square(physical - y)),
                                 jnp.sum(jnp.square(y)),
                                 jnp.sum(jnp.square(prediction - y_scaled)))))
    error_energy, target_energy, standardized_error = np.asarray(jnp.stack(totals)).sum(
        axis=0, dtype=np.float64)
    if target_energy <= 0.:
        raise RuntimeError('Validation target energy is non-positive.')
    return float(error_energy/target_energy), float(standardized_error/prepared.val_y_scaled.size)


def save_checkpoint(path: Path, value: dict) -> None:
    """Store numeric leaves as NPY arrays and the rest of the tree as JSON."""
    arrays = {}

    def encode(item):
        if isinstance(item, np.generic):
            return item.item()
        if hasattr(item, '__array__'):
            name = f'array_{len(arrays)}'
            array = np.asarray(item)
            if array.dtype.hasobject:
                raise TypeError('Object arrays cannot be stored in a checkpoint')
            arrays[name] = array
            return {'$array': name}
        if isinstance(item, Path):
            return {'$path': str(item)}
        if isinstance(item, tuple):
            return {'$tuple': [encode(v) for v in item]}
        if isinstance(item, list):
            return [encode(v) for v in item]
        if isinstance(item, dict):
            return {k: encode(v) for k, v in item.items()}
        return item

    manifest = json.dumps(encode(value), separators=(',', ':'))
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            np.savez(stream, manifest=manifest, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path: Path) -> dict:
    if path.suffix == '.pt':
        return _load_legacy(path)
    with np.load(path, allow_pickle=False) as archive:
        def decode(item):
            if isinstance(item, dict):
                if '$array' in item:
                    return archive[item['$array']]
                if '$path' in item:
                    return Path(item['$path'])
                if '$tuple' in item:
                    return tuple(map(decode, item['$tuple']))
                return {k: decode(v) for k, v in item.items()}
            if isinstance(item, list):
                return [decode(v) for v in item]
            return item
        return decode(json.loads(archive['manifest'].item()))


def _tensor_view(storage, offset, shape, strides, *_):
    return np.ndarray(shape, dtype=storage.dtype, buffer=storage,
                      offset=offset * storage.itemsize,
                      strides=tuple(n * storage.itemsize for n in strides))


class _LegacyReader(pickle.Unpickler):
    """Decode the numeric storage and strided tensor views in existing .pt ZIPs."""

    storage_types = {'FloatStorage': 'f4', 'DoubleStorage': 'f8', 'HalfStorage': 'f2',
                     'LongStorage': 'i8', 'IntStorage': 'i4', 'ShortStorage': 'i2',
                     'CharStorage': 'i1', 'ByteStorage': 'u1', 'BoolStorage': '?'}
    globals = {
        ('collections', 'OrderedDict'): OrderedDict,
        ('pathlib', 'PosixPath'): Path, ('pathlib', 'WindowsPath'): Path,
        ('_codecs', 'encode'): codecs.encode,
        ('numpy', 'ndarray'): np.ndarray, ('numpy', 'dtype'): np.dtype,
        ('numpy._core.multiarray', '_reconstruct'): np._core.multiarray._reconstruct,
        ('numpy.core.multiarray', '_reconstruct'): np._core.multiarray._reconstruct,
        ('torch._utils', '_rebuild_tensor'): _tensor_view,
        ('torch._utils', '_rebuild_tensor_v2'): _tensor_view,
    }

    def __init__(self, stream, archive, prefix):
        super().__init__(stream)
        self.archive, self.prefix = archive, prefix
        self.storages = {}
        order_file = prefix + 'byteorder'
        order = archive.read(order_file) if order_file in archive.namelist() else b'little'
        self.endian = {b'little': '<', b'big': '>'}[order]

    def find_class(self, module, name):
        if module == 'torch' and name in self.storage_types:
            return np.dtype(self.endian + self.storage_types[name])
        if (module, name) not in self.globals:
            raise pickle.UnpicklingError(f'Unsupported legacy checkpoint type {module}.{name}')
        return self.globals[module, name]

    def persistent_load(self, reference):
        kind, dtype, key, _device, size = reference
        if kind != 'storage':
            raise pickle.UnpicklingError(f'Unsupported legacy checkpoint reference {kind}')
        if key not in self.storages:
            raw = self.archive.read(f'{self.prefix}data/{key}')
            self.storages[key] = np.frombuffer(raw, dtype=dtype, count=size)
        return self.storages[key]


def _load_legacy(path: Path) -> dict:
    with ZipFile(path) as archive:
        member = next(name for name in archive.namelist() if name.endswith('/data.pkl'))
        with archive.open(member) as stream:
            return _LegacyReader(stream, archive, member.removesuffix('data.pkl')).load()


def save_history_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train_one_model(
    model_name: str,
    model: Regressor,
    prepared: PreparedFamily,
    args: argparse.Namespace,
    device: jax.Device,
) -> TrainResult:
    model_dir = args.output_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = model_dir / "best_model.npz"
    history_path = model_dir / "training_history.csv"

    use_amp = bool(args.amp and device.platform == "gpu")
    train_step = make_train_step(model, args.weight_decay, args.gradient_clip_norm, use_amp)
    zero = jax.tree.map(jnp.zeros_like, model.params)
    with jax.default_device(device):
        step = jnp.int32(0)
        scale = jnp.float32(65536. if use_amp else 1.)
        key = jax.random.fold_in(jax.random.PRNGKey(args.seed), 1)
    state = (model.params, zero, zero, step, scale, step)
    parameter_count = sum(p.size for p in model.params.values())
    print(
        f"\n[{model_name}] parameters={parameter_count:,}, device={device}, "
        f"amp={use_amp}, scheduler=cosine-only"
    )

    best_nmse = math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    history: List[Dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        start_time = time.perf_counter()
        key, shuffle_key, dropout_key = jax.random.split(key, 3)
        order = np.asarray(jax.random.permutation(shuffle_key, len(prepared.train_x)))
        learning_rate = args.min_learning_rate + .5*(args.learning_rate-args.min_learning_rate)*(
            1.+math.cos(math.pi*(epoch-1)/args.epochs))
        training_squared_error = 0.
        batches = device_batches((prepared.train_x, prepared.train_y_scaled), args.batch_size,
                                 device, order=order, workers=args.num_workers)
        for index, (x, y) in enumerate(batches):
            state, loss = train_step(state, x, y, jax.random.fold_in(dropout_key, index),
                                     np.float32(learning_rate))
            training_squared_error += loss * y.size
        model.params = state[0]
        training_mse = float(training_squared_error / prepared.train_y_scaled.size)
        validation_nmse, validation_standardized_mse = validate_model(
            model, prepared, args, device, use_amp)
        if not math.isfinite(validation_nmse) or not math.isfinite(training_mse):
            raise FloatingPointError(f'{model_name}: nonfinite training or validation loss')
        validation_nmse_db = 10.0 * math.log10(max(validation_nmse, 1.0e-30))
        epoch_seconds = time.perf_counter() - start_time

        history_row = {
            "Epoch": epoch,
            "Train_Standardized_MSE": training_mse,
            "Val_Standardized_MSE": validation_standardized_mse,
            "Val_NMSE": validation_nmse,
            "Val_NMSE_dB": validation_nmse_db,
            "Learning_Rate": learning_rate,
            "Epoch_Seconds": epoch_seconds,
        }
        history.append(history_row)
        save_history_csv(history_path, history)

        improvement_tolerance = max(1.0e-12, abs(best_nmse) * 1.0e-7)
        improved = not math.isfinite(best_nmse) or validation_nmse < best_nmse - improvement_tolerance
        if improved:
            best_nmse = validation_nmse
            best_epoch = epoch
            epochs_without_improvement = 0
            checkpoint = {
                "model_name": model_name,
                "model_state_dict": jax.device_get(model.params),
                "input_scaler": prepared.input_scaler.serializable(),
                "target_scaler": prepared.target_scaler.serializable(),
                "raw_rms_normalization": prepared.raw_rms_normalization,
                "best_epoch": best_epoch,
                "best_val_nmse": best_nmse,
                "parameter_count": parameter_count,
            }
            save_checkpoint(checkpoint_path, checkpoint)
        else:
            epochs_without_improvement += 1

        print(
            f"[{model_name}] epoch={epoch:03d} "
            f"train_mse={training_mse:.6e} "
            f"val_nmse={validation_nmse:.6e} ({validation_nmse_db:.3f} dB) "
            f"lr={learning_rate:.3e} "
            f"wait={epochs_without_improvement}/{args.patience} "
            f"time={epoch_seconds:.1f}s"
        )

        if epochs_without_improvement >= args.patience:
            print(f"[{model_name}] early stopping at epoch {epoch}.")
            break

    if not checkpoint_path.is_file():
        raise RuntimeError(f"No checkpoint was saved for {model_name}.")
    checkpoint = load_checkpoint(checkpoint_path)
    model.restore(checkpoint["model_state_dict"], device)

    best_nmse = float(checkpoint["best_val_nmse"])
    return TrainResult(
        model_name=model_name,
        plot_label=MODEL_LABELS[model_name],
        parameter_count=parameter_count,
        best_epoch=int(checkpoint["best_epoch"]),
        best_val_nmse=best_nmse,
        best_val_nmse_db=10.0 * math.log10(max(best_nmse, 1.0e-30)),
        checkpoint_path=str(checkpoint_path),
        history_path=str(history_path),
    )


def preprocess_test_input(
    model_name: str,
    x_physical: np.ndarray,
    prepared: PreparedFamily,
    raw_complex_samples: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if model_name == "raw_ltf_dual_mlp":
        if prepared.raw_rms_normalization:
            rms = compute_complex_rms(x_physical, raw_complex_samples)
        else:
            rms = np.ones(x_physical.shape[0], dtype=np.float32)
        input_base = x_physical / rms[:, None]
    else:
        rms = np.ones(x_physical.shape[0], dtype=np.float32)
        input_base = x_physical
    return prepared.input_scaler.transform(input_base), rms


def infer_physical(
    model: Regressor,
    x_scaled: np.ndarray,
    rms: np.ndarray,
    target_scaler: Standardizer,
    batch_size: int,
    device: jax.Device,
    use_amp: bool,
) -> np.ndarray:
    mean, scale = jax.device_put((target_scaler.mean, target_scaler.scale), device)
    predictions = []
    for x, batch_rms in device_batches((x_scaled, rms), batch_size, device):
        prediction = model.predict(model.params, x, use_amp=use_amp)
        predictions.append(np.asarray((prediction * scale + mean) * batch_rms[:, None]))
    return np.concatenate(predictions, axis=0)


def safe_nmse(error_energy: float, target_energy: float) -> Tuple[float, float]:
    if target_energy <= 0.0:
        raise RuntimeError("Target energy is non-positive while computing NMSE.")
    nmse = float(error_energy / target_energy)
    return nmse, 10.0 * math.log10(max(nmse, 1.0e-30))


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows were provided for {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if str(key) not in fieldnames:
                fieldnames.append(str(key))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_model_by_snr(
    model_name: str,
    model: Regressor,
    prepared: PreparedFamily,
    manifest: Mapping[str, Any],
    args: argparse.Namespace,
    device: jax.Device,
) -> Tuple[Path, List[Dict[str, Any]]]:
    conditions = normalize_test_conditions(manifest["test_conditions"])
    raw_columns = int(manifest["raw_columns"])
    ls_columns = int(manifest["ls_columns"])
    target_columns = int(manifest["target_columns"])
    raw_complex_samples = int(manifest["raw_complex_samples"])
    use_amp = bool(args.amp and device.platform == "gpu")

    pooled: Dict[float, Dict[str, float]] = {}
    for condition in sorted(conditions, key=lambda item: float(item["snr_db"])):
        snr_db = float(condition["snr_db"])
        input_key = "raw_x" if model_name == "raw_ltf_dual_mlp" else "ls_x"
        expected_columns = raw_columns if input_key == "raw_x" else ls_columns
        x = load_numeric_csv(
            args.dataset_dir / str(condition[input_key]),
            expected_columns,
            args.max_test_rows_per_snr,
        )
        y = load_numeric_csv(
            args.dataset_dir / str(condition["y"]),
            target_columns,
            args.max_test_rows_per_snr,
        )
        if x.shape[0] != y.shape[0]:
            raise ValueError(
                f"Test row mismatch at SNR={snr_db:g}: x={x.shape[0]}, y={y.shape[0]}."
            )

        x_scaled, rms = preprocess_test_input(
            model_name, x, prepared, raw_complex_samples
        )
        prediction = infer_physical(
            model,
            x_scaled,
            rms,
            prepared.target_scaler,
            args.eval_batch_size,
            device,
            use_amp,
        )

        difference = prediction.astype(np.float64) - y.astype(np.float64)
        error_energy = float(np.sum(difference * difference, dtype=np.float64))
        target_energy = float(
            np.sum(y.astype(np.float64) ** 2, dtype=np.float64)
        )
        current = pooled.setdefault(
            snr_db,
            {"error_energy": 0.0, "target_energy": 0.0, "num_samples": 0.0},
        )
        current["error_energy"] += error_energy
        current["target_energy"] += target_energy
        current["num_samples"] += int(y.shape[0])

    rows: List[Dict[str, Any]] = []
    for snr_db in sorted(pooled):
        metrics = pooled[snr_db]
        nmse, nmse_db = safe_nmse(
            metrics["error_energy"], metrics["target_energy"]
        )
        row = {
            "SNR_dB": snr_db,
            "NMSE": nmse,
            "NMSE_dB": nmse_db,
            "Num_Samples": int(metrics["num_samples"]),
            "Channels": "TGn A-F integrated",
        }
        rows.append(row)
        print(
            f"[{model_name}] test SNR={snr_db:>5.1f} dB, "
            f"NMSE={nmse:.6e} ({nmse_db:.3f} dB), "
            f"samples={int(metrics['num_samples']):,}"
        )

    result_path = args.output_dir / MODEL_RESULT_FILES[model_name]
    write_csv(result_path, rows)
    return result_path, rows


def load_classical_results(
    dataset_dir: Path,
    manifest: Mapping[str, Any],
) -> Dict[str, Dict[float, Dict[str, Any]]]:
    path = dataset_dir / str(manifest["classical_benchmark_csv"])
    required = {
        "SNR_dB",
        "FFT_LS_NMSE",
        "FFT_LS_NMSE_dB",
        "FFT_LMMSE_NMSE",
        "FFT_LMMSE_NMSE_dB",
        "Num_Samples",
    }
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: missing CSV header.")
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}.")
        fft_ls: Dict[float, Dict[str, Any]] = {}
        fft_lmmse: Dict[float, Dict[str, Any]] = {}
        for source_row in reader:
            snr_db = float(source_row["SNR_dB"])
            fft_ls[snr_db] = {
                "NMSE": float(source_row["FFT_LS_NMSE"]),
                "NMSE_dB": float(source_row["FFT_LS_NMSE_dB"]),
                "Num_Samples": int(float(source_row["Num_Samples"])),
            }
            fft_lmmse[snr_db] = {
                "NMSE": float(source_row["FFT_LMMSE_NMSE"]),
                "NMSE_dB": float(source_row["FFT_LMMSE_NMSE_dB"]),
                "Num_Samples": int(float(source_row["Num_Samples"])),
            }
    if not fft_ls:
        raise ValueError(f"{path}: no benchmark rows were found.")
    return {"fft_ls": fft_ls, "fft_lmmse": fft_lmmse}


def model_rows_to_map(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[float, Dict[str, Any]]:
    return {
        float(row["SNR_dB"]): {
            "NMSE": float(row["NMSE"]),
            "NMSE_dB": float(row["NMSE_dB"]),
            "Num_Samples": int(row["Num_Samples"]),
        }
        for row in rows
    }


def build_combined_results(
    neural_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    classical: Mapping[str, Mapping[float, Mapping[str, Any]]],
    output_dir: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[float, Dict[str, Any]]]]:
    method_maps: Dict[str, Dict[float, Dict[str, Any]]] = {
        model_name: model_rows_to_map(rows)
        for model_name, rows in neural_rows.items()
    }
    method_maps["fft_ls"] = {
        float(snr): dict(value) for snr, value in classical["fft_ls"].items()
    }
    method_maps["fft_lmmse"] = {
        float(snr): dict(value) for snr, value in classical["fft_lmmse"].items()
    }

    required_methods = set(BENCHMARK_METHOD_ORDER)
    missing_methods = required_methods - set(method_maps)
    if missing_methods:
        raise RuntimeError(
            "The final six-method result requires all four neural models: "
            f"missing {sorted(missing_methods)}."
        )

    reference_snr = set(method_maps["fft_ls"])
    for method_name in BENCHMARK_METHOD_ORDER:
        if set(method_maps[method_name]) != reference_snr:
            raise RuntimeError(
                f"SNR grid mismatch for {method_name}: "
                f"{sorted(method_maps[method_name])} versus {sorted(reference_snr)}."
            )

    wide_rows: List[Dict[str, Any]] = []
    long_rows: List[Dict[str, Any]] = []
    for snr_db in sorted(reference_snr):
        row: Dict[str, Any] = {"SNR_dB": snr_db}
        neural_sample_counts: List[int] = []
        for model_name in MODEL_ORDER:
            prefix = MODEL_COLUMN_PREFIX[model_name]
            metrics = method_maps[model_name][snr_db]
            row[f"{prefix}_NMSE"] = metrics["NMSE"]
            row[f"{prefix}_NMSE_dB"] = metrics["NMSE_dB"]
            neural_sample_counts.append(int(metrics["Num_Samples"]))
            long_rows.append(
                {
                    "SNR_dB": snr_db,
                    "Method": MODEL_LABELS[model_name],
                    "Method_Key": model_name,
                    "NMSE": metrics["NMSE"],
                    "NMSE_dB": metrics["NMSE_dB"],
                    "Num_Samples": metrics["Num_Samples"],
                }
            )

        ls_metrics = method_maps["fft_ls"][snr_db]
        lmmse_metrics = method_maps["fft_lmmse"][snr_db]
        row["FFT_LS_NMSE"] = ls_metrics["NMSE"]
        row["FFT_LS_NMSE_dB"] = ls_metrics["NMSE_dB"]
        row["FFT_LMMSE_NMSE"] = lmmse_metrics["NMSE"]
        row["FFT_LMMSE_NMSE_dB"] = lmmse_metrics["NMSE_dB"]
        row["Neural_Num_Samples"] = neural_sample_counts[0]
        row["Classical_Num_Samples"] = int(ls_metrics["Num_Samples"])
        row["Channels"] = "TGn A-F integrated"
        wide_rows.append(row)

        for method_name, metrics in (
            ("fft_ls", ls_metrics),
            ("fft_lmmse", lmmse_metrics),
        ):
            long_rows.append(
                {
                    "SNR_dB": snr_db,
                    "Method": BENCHMARK_METHOD_LABELS[method_name],
                    "Method_Key": method_name,
                    "NMSE": metrics["NMSE"],
                    "NMSE_dB": metrics["NMSE_dB"],
                    "Num_Samples": metrics["Num_Samples"],
                }
            )

    write_csv(output_dir / "benchmark_nmse_vs_snr.csv", wide_rows)
    write_csv(output_dir / "benchmark_nmse_long.csv", long_rows)
    return wide_rows, method_maps


def save_training_summary(path: Path, results: Sequence[TrainResult]) -> None:
    rows = [
        {
            "Model": result.model_name,
            "Plot_Label": result.plot_label,
            "Parameters": result.parameter_count,
            "Best_Epoch": result.best_epoch,
            "Best_Val_NMSE": result.best_val_nmse,
            "Best_Val_NMSE_dB": result.best_val_nmse_db,
            "Checkpoint": result.checkpoint_path,
            "History": result.history_path,
            "Test_Result": result.test_result_path,
        }
        for result in results
    ]
    write_csv(path, rows)


def json_safe_arguments(args: argparse.Namespace) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            result[key] = str(value)
        else:
            result[key] = value
    return result


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.deterministic:
        flag = "--xla_gpu_exclude_nondeterministic_ops=true"
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "")+" "+flag).strip()
    device = jax_device(args.device)
    manifest = load_manifest(args.dataset_dir)

    raw_complex_samples = int(manifest["raw_complex_samples"])
    raw_columns = int(manifest["raw_columns"])
    occupied_tones = int(manifest["occupied_subcarriers"])
    ls_columns = int(manifest["ls_columns"])
    target_columns = int(manifest["target_columns"])
    files = manifest["files"]

    print("\nFour-model L-LTF benchmark")
    print(f"  script directory : {SCRIPT_DIR}")
    print(f"  dataset directory: {args.dataset_dir}")
    print(f"  output directory : {args.output_dir}")
    print(f"  device           : {device}")
    print(f"  SNR grid         : {manifest.get('snr_list_db')}")
    print(f"  models           : {', '.join(args.models)}")
    print(
        f"  dimensions       : raw={raw_columns}, LS={ls_columns}, target={target_columns}"
    )

    train_y = load_numeric_csv(
        args.dataset_dir / str(files["train"]["y"]),
        target_columns,
        args.max_train_rows,
    )
    val_y = load_numeric_csv(
        args.dataset_dir / str(files["val"]["y"]),
        target_columns,
        args.max_val_rows,
    )

    training_results: List[TrainResult] = []
    neural_test_rows: Dict[str, List[Dict[str, Any]]] = {}

    if "raw_ltf_dual_mlp" in args.models:
        train_raw = load_numeric_csv(
            args.dataset_dir / str(files["train"]["raw_x"]),
            raw_columns,
            args.max_train_rows,
        )
        val_raw = load_numeric_csv(
            args.dataset_dir / str(files["val"]["raw_x"]),
            raw_columns,
            args.max_val_rows,
        )
        if train_raw.shape[0] != train_y.shape[0] or val_raw.shape[0] != val_y.shape[0]:
            raise ValueError("Raw input and target row counts are inconsistent.")

        raw_prepared = prepare_raw_family(
            train_raw,
            train_y,
            val_raw,
            val_y,
            raw_complex_samples,
            args.raw_rms_normalization,
        )
        del train_raw, val_raw

        raw_model = build_model(
            "raw_ltf_dual_mlp", raw_complex_samples, occupied_tones, seed=args.seed, device=device
        )
        raw_result = train_one_model(
            "raw_ltf_dual_mlp", raw_model, raw_prepared, args, device
        )
        result_path, rows = evaluate_model_by_snr(
            "raw_ltf_dual_mlp",
            raw_model,
            raw_prepared,
            manifest,
            args,
            device,
        )
        raw_result.test_result_path = str(result_path)
        training_results.append(raw_result)
        neural_test_rows["raw_ltf_dual_mlp"] = rows
        del raw_model, raw_prepared

    ls_model_names = [name for name in MODEL_ORDER if name in args.models and name != "raw_ltf_dual_mlp"]
    if ls_model_names:
        train_ls = load_numeric_csv(
            args.dataset_dir / str(files["train"]["ls_x"]),
            ls_columns,
            args.max_train_rows,
        )
        val_ls = load_numeric_csv(
            args.dataset_dir / str(files["val"]["ls_x"]),
            ls_columns,
            args.max_val_rows,
        )
        if train_ls.shape[0] != train_y.shape[0] or val_ls.shape[0] != val_y.shape[0]:
            raise ValueError("LS input and target row counts are inconsistent.")

        ls_prepared = prepare_ls_family(train_ls, train_y, val_ls, val_y)
        del train_ls, val_ls

        for model_name in MODEL_ORDER:
            if model_name not in ls_model_names:
                continue
            model = build_model(model_name, raw_complex_samples, occupied_tones, seed=args.seed, device=device)
            result = train_one_model(model_name, model, ls_prepared, args, device)
            result_path, rows = evaluate_model_by_snr(
                model_name,
                model,
                ls_prepared,
                manifest,
                args,
                device,
            )
            result.test_result_path = str(result_path)
            training_results.append(result)
            neural_test_rows[model_name] = rows
            del model
        del ls_prepared

    classical_results = load_classical_results(args.dataset_dir, manifest)
    build_combined_results(neural_test_rows, classical_results, args.output_dir)
    save_training_summary(args.output_dir / "training_summary.csv", training_results)

    run_summary = {
        "created_at_unix": time.time(),
        "script_directory": str(SCRIPT_DIR),
        "dataset_directory": str(args.dataset_dir),
        "output_directory": str(args.output_dir),
        "device": str(device),
        "jax_version": jax.__version__,
        "numpy_version": np.__version__,
        "arguments": json_safe_arguments(args),
        "dataset": {
            "snr_list_db": manifest.get("snr_list_db"),
            "channel_keys": manifest.get("channel_keys"),
            "channels_are_integrated_in_test_files": manifest.get(
                "channels_are_integrated_in_test_files"
            ),
            "raw_columns": raw_columns,
            "ls_columns": ls_columns,
            "target_columns": target_columns,
        },
        "models": [asdict(result) for result in training_results],
        "final_outputs": {
            "wide_csv": str(args.output_dir / "benchmark_nmse_vs_snr.csv"),
            "long_csv": str(args.output_dir / "benchmark_nmse_long.csv"),
        },
    }
    with (args.output_dir / "run_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(run_summary, handle, indent=2)

    required_outputs = (
        args.output_dir / "benchmark_nmse_vs_snr.csv",
        args.output_dir / "benchmark_nmse_long.csv",
        args.output_dir / "training_summary.csv",
    )
    missing = [path for path in required_outputs if not path.is_file()]
    if missing:
        raise RuntimeError(f"Expected output files were not created: {missing}")

    print("\nCompleted. Final six-method outputs:")
    for path in required_outputs:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted by user.", file=sys.stderr)
        raise SystemExit(130)
