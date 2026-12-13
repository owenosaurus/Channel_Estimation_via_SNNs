from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile
import codecs
import copy
import csv
import gc
import hashlib
import html
import json
import math
import os
import sys
import pickle
import re
import shutil
import tempfile
import time

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
import numpy as np
import jax
import jax.numpy as jnp

# Config

ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = ROOT/'results'
SCRIPT_NAME = Path(__file__).name
TRAIN_DATA_DIR = ROOT/'exp1_dataset'
BER_DATA_DIR = ROOT/'exp1_dataset_for_ber'
jax.config.update('jax_compilation_cache_dir', str(ROOT/'.jax_cache'))
INPUT_DIM = 128
NUM_SYMBOLS = 52
TARGET_DIM = 2 * NUM_SYMBOLS
ACTIVE_FREQUENCIES = np.r_[np.arange(-26, 0), np.arange(1, 27)]
OFDM_FFT_SCALE = math.sqrt(NUM_SYMBOLS)/64
PILOT_INDICES = np.flatnonzero(np.isin(ACTIVE_FREQUENCIES, [-21, -7, 7, 21]))
DATA_INDICES = np.flatnonzero(~np.isin(np.arange(NUM_SYMBOLS), PILOT_INDICES))
NEURONS = ('LIF', 'IF', 'RF')
WIDTHS = (104, 128, 192, 256, 384, 512)
CHANNELS = tuple('ABCDEF')
SNRS = tuple(range(-3, 19, 3))
N_TEST_CONDITIONS = len(CHANNELS)*len(SNRS)
TAU = 2.0
RHO = math.exp(-1.0 / TAU)
NORM_DEF = dict(input='x/input_rms', target='physical H',
                output='input_rms*network_output')
DNN_NAME = 'DNN'
NMSE_OBJECTIVE = 'sum(abs(H_hat-H)**2)/sum(abs(H)**2)'
F_MHZ = 100.0
P_MAC = 64
P_AC = 64
P_NEU = 64
D_LIF = 2
D_NEURON = dict(IF=1, LIF=D_LIF, RF=6)
D_OUT = 2
D_RELU = 1
D_MAC = 3
D_AC = 1
D_DISPATCH = 0
LATENCY_CONFIG_KEYS = ('mac_cycles_per_group', 'ac_cycles_per_group', 'dispatch_cycles_per_step')
EVENT_SUM_KEYS = ('event_samples', 'event_step_groups_sum', 'event_serial_groups_sum',
                  'event_active_steps_sum', 'event_ac_ops_sum')
B_FP32 = 4
E_MAC_PJ = 3.1
E_AC_PJ = 0.1


def pooled_nmse(error_sum, target_sum):
    """Empirical E||H_hat-H||² / E||H||², over the same samples and tones.

    Both sums may contain the same 1/52 factor. Pool energies BEFORE division
    and dB conversion. See Yang et al., IEEE Trans. Commun. (2024), Eq. (54),
    doi:10.1109/TCOMM.2023.3317906.
    """
    if not math.isfinite(error_sum) or error_sum < 0:
        raise ValueError('NMSE requires finite nonnegative error energy')
    if not math.isfinite(target_sum) or target_sum <= 0:
        raise ValueError('NMSE requires finite positive channel energy')
    return error_sum / target_sum


@dataclass(frozen=True)
class Spec:
    widths: tuple[int, ...]
    t: int
    neuron: str = 'LIF'
    output_dim: int = TARGET_DIM
    model_type: str = 'SNN'
    reset_mode: str = 'soft'
    tau_m: float | None = None
    omega: float | None = None
    variant: str = ''

    def __post_init__(self) -> None:
        object.__setattr__(self, 'widths', tuple(self.widths))
        object.__setattr__(self, 'neuron', self.neuron.upper())
        object.__setattr__(self, 'reset_mode', self.reset_mode.lower())
        if self.model_type not in ('SNN', 'DNN'):
            raise ValueError('model_type must be SNN or DNN')
        if self.is_dnn and (self.widths != (256, 128) or self.t != 1 or self.output_dim != TARGET_DIM or self.neuron != 'RELU'):
            raise ValueError('The DNN baseline is fixed at 128->256 ReLU->128 ReLU->104 linear, one forward pass')
        if not self.is_dnn and self.neuron not in NEURONS:
            raise ValueError('SNN neuron must be LIF, IF or RF')
        if not self.widths or any(type(w) is not int or w <= 0 for w in self.widths):
            raise ValueError('widths must be a nonempty tuple of positive integers')
        if type(self.t) is not int or self.t <= 0:
            raise ValueError('timesteps must be a positive integer')
        if self.output_dim != TARGET_DIM:
            raise ValueError(f'output_dim is fixed at {TARGET_DIM}')
        if self.reset_mode not in ('soft', 'hard'):
            raise ValueError('reset_mode must be soft or hard')
        if self.tau_m is not None and (not math.isfinite(self.tau_m) or self.tau_m <= 0):
            raise ValueError('tau_m must be finite and positive')
        if self.omega is not None and (not math.isfinite(self.omega) or not 0 <= self.omega < math.pi):
            raise ValueError('omega must be finite and in [0, pi)')
        if self.neuron == 'IF' and self.tau_m is not None:
            raise ValueError('IF has no membrane time constant')
        if self.neuron != 'RF' and self.omega is not None:
            raise ValueError('omega applies only to RF neurons')
        if not re.fullmatch(r'[A-Za-z0-9_]*', self.variant):
            raise ValueError('variant must contain only letters, numbers and underscores')
        if self.is_dnn and (self.reset_mode != 'soft' or self.tau_m is not None
                            or self.omega is not None or self.variant):
            raise ValueError('DNN does not accept spiking-neuron dynamics')

    @property
    def is_dnn(self) -> bool:
        return self.model_type == 'DNN'

    @property
    def w(self) -> int:
        """First hidden-layer width; retained as descriptive metadata only."""
        return self.widths[0]

    @property
    def h(self) -> int:
        return len(self.widths)

    @property
    def last_width(self) -> int:
        return self.widths[-1]

    @property
    def max_width(self) -> int:
        return max(self.widths)

    @property
    def hidden_neurons(self) -> int:
        return sum(self.widths)

    @property
    def profile(self) -> str:
        return 'X'.join(map(str, self.widths))

    @property
    def name(self) -> str:
        if self.is_dnn:
            return DNN_NAME
        if self.variant:
            return self.storage_name
        neuron = dict(LIF='L', IF='I', RF='R')[self.neuron]
        width = str(self.w) if len(set(self.widths)) == 1 else 'x'.join(map(str, self.widths))
        base = f'{neuron}{width}H{self.h}T{self.t}'
        return f'{base}_{self.variant}' if self.variant else base

    @property
    def compatibility_name(self) -> str:
        """Historical ID retained only inside checkpoint/evaluation signatures."""
        if self.is_dnn:
            return DNN_NAME
        if self.variant:
            return self.storage_name
        neuron = dict(LIF='L', IF='I', RF='R')[self.neuron]
        width = str(self.w) if len(set(self.widths)) == 1 else 'x'.join(map(str, self.widths))
        base = f'{neuron}{width}H{self.h}T{self.t}O{self.output_dim}'
        return f'{base}_{self.variant}' if self.variant else base

    @property
    def storage_name(self) -> str:
        """Model directory: NEURON_WIDTH_Hdepth_Tsteps[_FPbits]."""
        if self.is_dnn:
            return DNN_NAME
        width = str(self.w) if len(set(self.widths)) == 1 else self.profile.lower()
        # Dedicated dynamics sweeps use an explicit W marker.  Historical
        # scenarios keep their exact directory names for checkpoint reuse.
        base = (f'{self.neuron}_W{width}_H{self.h}_T{self.t}' if self.variant else
                f'{self.neuron}_{width}_H{self.h}_T{self.t}')
        return f'{base}_{self.variant}' if self.variant else base

    @property
    def previous_storage_name(self) -> str:
        """Pre-migration model directory accepted as a command-line alias."""
        if self.is_dnn:
            return DNN_NAME
        width = str(self.w) if len(set(self.widths)) == 1 else self.profile.lower()
        return f'{self.neuron}_{width}_H{self.h}_O{self.output_dim}_T{self.t}'

    @property
    def old_name(self) -> str:
        """Previous command-line identifier."""
        if self.is_dnn:
            return DNN_NAME
        width = str(self.w) if len(set(self.widths)) == 1 else self.profile.lower()
        base = f'{width}_{self.h}_o{self.output_dim}_t{self.t}'
        return base if self.neuron == 'LIF' else f'{self.neuron}_{base}'

    @property
    def legacy_name(self) -> str:
        """Stable identifier retained in checkpoint compatibility signatures."""
        if self.is_dnn:
            return DNN_NAME
        base = f'S{self.profile}_H{self.h}_T{self.t}_O104'
        return base if self.neuron == 'LIF' else f'{self.neuron}_{base}'

    @property
    def readout(self) -> str:
        if self.is_dnn:
            return 'normalized channel q from 104 trainable linear coordinates; physical H_hat=input_RMS*q'
        return ('normalized channel q=(c-bias)*scale; '
                'c=spike_count+final_post_reset_membrane/threshold; '
                'physical H_hat=input_RMS*q; no division by T')

    @property
    def rho(self) -> float:
        tau = TAU if self.tau_m is None else self.tau_m
        return 1. if self.neuron == 'IF' else math.exp(-1.0/tau)

    def effective_omega(self, c: Cfg | None = None) -> float:
        if self.omega is not None:
            return self.omega
        return math.pi/4 if c is None else c.rf_omega

    @property
    def state_cycles(self) -> int:
        """Analytical hidden-state update cost per parallel neuron group."""
        return D_RELU if self.is_dnn else D_NEURON[self.neuron]

    @property
    def arch(self) -> str:
        return '->'.join([str(INPUT_DIM)] + [f'{w}{self.neuron}' for w in self.widths] + [str(self.output_dim)])

    @property
    def architecture(self) -> str:
        return '->'.join(map(str, (INPUT_DIM, *self.widths, self.output_dim)))

    @property
    def params(self) -> int:
        inputs = (INPUT_DIM, *self.widths[:-1])
        # Hidden affine layers have bias; only the DNN has an output affine bias.
        return sum(a*b+b for a, b in zip(inputs, self.widths)) + self.output_dim*self.last_width + (self.output_dim if self.is_dnn else 0)

    @property
    def macs(self) -> int:
        repeated = sum(a*b for a, b in zip(self.widths[:-1], self.widths[1:]))
        return INPUT_DIM*self.w + self.t*(repeated + self.output_dim*self.last_width)

    @property
    def readout_macs(self) -> int:
        # One effective MAC per real readout coordinate in the paper's cost model.
        return 0 if self.is_dnn else self.output_dim

    @property
    def readout_cycles(self) -> int:
        return readout_latency(self)

    @property
    def cycles(self) -> int:
        return full_connection_cycles(self)

    def resources(self, c: Cfg | None = None) -> Row:
        """Architecture-only full-connection costs; use latency_resources for measured rates."""
        cycles = full_connection_cycles(self, c)
        return dict(mem_kib=round(self.params*B_FP32/1024, 6), macs=self.macs, cycles=cycles,
                    lat_us=cycles/F_MHZ,
                    full_connection_cycles=cycles, full_connection_lat_us=cycles/F_MHZ,
                    dense_energy_nj=round((self.macs+self.readout_macs)*E_MAC_PJ/1000, 6))

    def with_steps(self, steps: int) -> Spec:
        return Spec(self.widths, steps, self.neuron, self.output_dim, self.model_type,
                    self.reset_mode, self.tau_m, self.omega, self.variant)

    def meta(self, c: Cfg | None = None) -> Row:
        return dict(model=self.name, model_type=self.model_type, architecture=self.architecture,
                    neuron=self.neuron, retention=None if self.is_dnn else self.rho,
                    reset_mode=None if self.is_dnn else self.reset_mode,
                    tau_m=None if self.is_dnn or self.neuron == 'IF' else (TAU if self.tau_m is None else self.tau_m),
                    rf_omega=self.effective_omega(c) if self.neuron == 'RF' else None,
                    hidden_state_cycles_per_group=self.state_cycles,
                    profile=self.profile, hidden_widths='x'.join(map(str, self.widths)),
                    w=self.w, h=self.h, t=self.t, output_dim=self.output_dim, params=self.params,
                    params_fp32_kib=self.params*B_FP32/1024, **self.resources(c))

    def signature(self) -> Row:
        result = dict(model=self.compatibility_name, architecture=self.arch, model_type=self.model_type,
                      width=self.w, hidden_widths=list(self.widths), hidden_depth=self.h,
                      timesteps=self.t, parameters=self.params)
        if self.variant:
            result['hidden_dynamics'] = dict(reset_mode=self.reset_mode,
                                             tau_m=self.tau_m, omega=self.omega,
                                             variant=self.variant)
        return result


DNN_SPEC = Spec((256, 128), 1, 'RELU', TARGET_DIM, 'DNN')


@dataclass(frozen=True)
class ResultPaths:
    root: Path
    experiment: str

    @property
    def models(self) -> Path:
        return self.root/'model'/self.experiment

    @property
    def summary(self) -> Path:
        return self.root/'summary'/self.experiment


@dataclass
class Cfg:
    data: Path = TRAIN_DATA_DIR
    ber_data: Path = BER_DATA_DIR
    ber_enabled: bool = True
    out: Path = RESULTS_ROOT
    device: str = 'auto'
    seed: int = 17
    epochs: int = 500
    patience: int = 40
    bs: int = 128
    ebs: int = 256
    tbs: int = 512
    workers: int = 0
    threads: int = min(4, os.cpu_count() or 1)
    lr: float = 5e-4
    min_lr: float = 1e-5
    wd: float = 1e-4
    threshold: float = 1.0
    alpha: float = 2.0
    detach_reset: bool = True
    rf_omega: float = math.pi/4
    eps: float = 1e-8
    dpi: int = 170
    mac_cycles_per_group: int = D_MAC
    ac_cycles_per_group: int = D_AC
    dispatch_cycles_per_step: int = D_DISPATCH
    max_train: int | None = None
    max_val: int | None = None
    max_test: int | None = None
    max_ber: int | None = None
    cache: bool = True
    readout_bias: float = 4.25
    readout_scale: float = .82

    @property
    def paths(self) -> ResultPaths:
        return ResultPaths(self.out, 'exp1')

    def validate(self) -> None:
        if self.device not in ('auto', 'cpu') and not re.fullmatch(r'cuda:\d+', self.device):
            raise ValueError('device must be auto, cpu or cuda:N')
        if not math.isfinite(self.rf_omega) or not 0 < self.rf_omega < math.pi:
            raise ValueError('rf_omega must be finite and in (0, pi) radians per timestep')
        for k in ('data', 'ber_data', 'out'):
            p = Path(getattr(self, k)).expanduser()
            setattr(self, k, (ROOT / p).resolve() if not p.is_absolute() else p.resolve())
        if self.out in (self.data, self.ber_data):
            raise ValueError('Output directory must differ from dataset directories')
        for k in ('epochs', 'patience', 'bs', 'ebs', 'tbs', 'threads', 'dpi'):
            if getattr(self, k) <= 0:
                raise ValueError(f'{k} <= 0')
        for k in LATENCY_CONFIG_KEYS:
            value = getattr(self, k)
            if type(value) is not int or value < (0 if k == 'dispatch_cycles_per_step' else 1):
                raise ValueError(f'{k} must be an integer >= {0 if k == "dispatch_cycles_per_step" else 1}')
        for k in ('lr', 'min_lr', 'threshold', 'alpha', 'eps'):
            if not math.isfinite(getattr(self, k)) or getattr(self, k) <= 0:
                raise ValueError(f'Invalid {k}')
        if self.workers < 0 or not math.isfinite(self.wd) or self.wd < 0:
            raise ValueError('Invalid workers/wd')
        for k in ('max_train', 'max_val', 'max_test', 'max_ber'):
            if getattr(self, k) is not None and getattr(self, k) <= 0:
                raise ValueError(f'{k} <= 0')
        if (not math.isfinite(self.readout_bias)
                or not math.isfinite(self.readout_scale)
                or self.readout_scale <= 0):
            raise ValueError('Invalid fixed readout parameters')


GRAD_KEYS = ('grad_l2', 'grad_rms', 'weight_l2', 'update_l2', 'update_rel', 'descent_cos', 'time_sum_rel_error')
TIME_KEYS = ('grad_l2', 'grad_rms', 'zero_fraction')
TRAIN_CONFIG_FIELDS = dict(seed='seed', epochs='epochs', patience='patience', batch_size='bs', learning_rate='lr',
               min_learning_rate='min_lr', weight_decay='wd',
               threshold='threshold', surrogate_alpha='alpha', detach_reset='detach_reset',
               rms_eps='eps', max_train_rows='max_train', max_val_rows='max_val')


# Storage

def folder(c: Cfg, s: Spec) -> Path:
    return c.paths.models/s.storage_name


def csv_path(c: Cfg, name: str, s: Spec | None = None) -> Path:
    if Path(name).name != name or name in ('.', '..', ''):
        raise ValueError('CSV name must be a single path component')
    root = c.paths.summary if s is None else folder(c, s)
    return root/f'{name}.csv'


def read_csv(p: Path) -> Rows:
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(p: Path, rows: Rows) -> None:
    if not rows:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


def read_json(p: Path) -> Row:
    return json.loads(p.read_text(encoding='utf-8'))


def checkpoint_path(directory: Path, stem: str) -> Path:
    native = directory / f'{stem}.npz'
    legacy = directory / f'{stem}.pt'
    return legacy if not native.exists() and legacy.is_file() else native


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


@lru_cache(maxsize=8)
def _cached_run_state(path: str, modified: int, size: int) -> Row:
    value = load_checkpoint(Path(path))
    if not isinstance(value, dict) or not isinstance(value.get('records'), dict):
        raise ValueError(f'Invalid result state: {path}')
    return value


def run_state(c: Cfg) -> Row:
    path = checkpoint_path(c.paths.models, 'run_state')
    if not path.is_file():
        return dict(records={})
    stat = path.stat()
    return _cached_run_state(str(path.resolve()), stat.st_mtime_ns, stat.st_size)


def status_key(c: Cfg, path: Path) -> str:
    """Keep the saved run-state keys when model directories move."""
    relative = path.resolve().relative_to(c.paths.models.resolve())
    return (Path('models')/relative).with_suffix('').as_posix()


def read_status(c: Cfg, path: Path) -> Row:
    records = run_state(c)['records']
    value = records.get(status_key(c, path))
    return dict(value) if value is not None else {}


def has_status(c: Cfg, path: Path) -> bool:
    return bool(read_status(c, path))


def write_status(c: Cfg, path: Path, value: Row | None) -> None:
    """Store status in the consolidated run state; path is a key, never a JSON output file."""
    records = dict(run_state(c)['records'])
    records[status_key(c, path)] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(c.paths.models/'run_state.npz', dict(records=records))
    _cached_run_state.cache_clear()


def forget_status(c: Cfg, path: Path) -> None:
    write_status(c, path, None)


_EXPERIMENT_RENAMES = (('exp1', 'CEsimul'), ('exp2', 'CEsimul_lif'))
_LEGACY_STAMP_ROOTS = (
    (RESULTS_ROOT/'model'/'exp1'/'_archive'/'initial_neuron_sweep',
     ROOT.parent/'CEsimul'/'results_neuron_sweep'),
    *((RESULTS_ROOT/'model'/label, ROOT.parent/previous/'results'/'models')
      for label, previous in _EXPERIMENT_RENAMES),
    *((ROOT/f'{label}_{dataset}', ROOT.parent/previous/legacy_dataset)
      for label, previous in _EXPERIMENT_RENAMES
      for dataset, legacy_dataset in (('dataset', 'dataset_channel'),
                                       ('dataset_for_ber', 'dataset_ber_channel'))),
)


def stamp(p: Path) -> Row:
    """Preserve saved identities when experiment inputs or results move."""
    st = p.stat()
    identity = p.resolve()
    for current, previous in _LEGACY_STAMP_ROOTS:
        if identity.is_relative_to(current):
            identity = previous/identity.relative_to(current)
            break
    return dict(path=str(identity), size=st.st_size, mtime_ns=st.st_mtime_ns)


@lru_cache(maxsize=8)
def _condition_groups(path: str, modified: int, size: int
                      ) -> dict[tuple[str, int], np.ndarray]:
    del modified, size
    groups: dict[tuple[str, int], list[int]] = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['channel', 'snr_db']:
            raise ValueError(f'{path}: expected metadata columns channel,snr_db')
        for index, row in enumerate(reader):
            match = re.fullmatch(r'(?:tgn_)?([a-f])', row['channel'].strip(), re.I)
            if match is None:
                raise ValueError(f'{path}: invalid channel {row["channel"]!r}')
            key = match.group(1).upper(), int(row['snr_db'])
            if key[0] not in CHANNELS or key[1] not in SNRS:
                raise ValueError(f'{path}: unsupported condition {key}')
            groups.setdefault(key, []).append(index)
    expected = {(ch, snr) for ch in CHANNELS for snr in SNRS}
    if set(groups) != expected:
        raise ValueError(
            f'{path}: missing={sorted(expected-set(groups))}, '
            f'extra={sorted(set(groups)-expected)}')
    return {key: np.asarray(indices, dtype=np.int64)
            for key, indices in groups.items()}


def condition_groups(path: Path) -> dict[tuple[str, int], np.ndarray]:
    info = path.stat()
    return _condition_groups(str(path.resolve()), info.st_mtime_ns, info.st_size)


def tests(c: Cfg, prefix: str = 'test', data: Path | None = None) -> list[tuple[str, int, Path, Path]]:
    root = c.data if data is None else data
    pooled_x, pooled_y = root/f'{prefix}_x.csv', root/f'{prefix}_y.csv'
    pooled_meta = root/f'{prefix}_meta.csv'
    if pooled_x.is_file() or pooled_y.is_file() or pooled_meta.is_file():
        missing = [path for path in (pooled_x, pooled_y, pooled_meta)
                   if not path.is_file()]
        if missing:
            raise FileNotFoundError(f'Incomplete pooled {prefix} dataset: {missing}')
        groups = condition_groups(pooled_meta)
        return [(ch, snr, pooled_x, pooled_y)
                for ch in CHANNELS for snr in SNRS if (ch, snr) in groups]

    rows = []
    for x in root.glob(f'{prefix}_x_tgn_*_*db.csv'):
        m = re.fullmatch(rf'{prefix}_x_tgn_([a-f])_(-?\d+)db\.csv', x.name, flags=re.I)
        if m:
            snr = int(m[2])
            # Datasets may retain higher-SNR files from older runs.  They are
            # deliberately ignored outside the configured inference grid.
            if snr not in SNRS:
                continue
            y = x.with_name(x.name.replace(f'{prefix}_x_', f'{prefix}_y_', 1))
            if not y.is_file():
                raise FileNotFoundError(y)
            rows.append((m[1].upper(), snr, x, y))
    rows.sort(key=lambda r: (r[0], r[1]))
    expected = {(ch, snr) for ch in CHANNELS for snr in SNRS}
    found = {(ch, snr) for ch, snr, _, _ in rows}
    if found != expected or len(rows) != len(expected):
        raise ValueError(f'Test grid: missing={sorted(expected-found)}, extra={sorted(found-expected)}')
    return rows


def validate_dataset(c: Cfg) -> None:
    if not c.data.is_dir():
        raise FileNotFoundError(f'Dataset directory is missing: {c.data}. Check EXPERIMENT_DATA in {SCRIPT_NAME}.')
    path = c.data/'dataset_info.json'
    if not path.is_file():
        raise FileNotFoundError(f'Channel dataset metadata is missing: {path}')
    info = read_json(path)
    expected = dict(label_mode='channel', target_is_channel=True, target_is_spike_count=False,
                    input_columns=INPUT_DIM, target_columns=TARGET_DIM,
                    modulation_order=64, num_data_symbols=1,
                    input_layout='[Re(DATA64),Im(DATA64)]',
                    target_layout='[Re(H_active52),Im(H_active52)]')
    mismatched = {key: (info.get(key), value) for key, value in expected.items()
                  if info.get(key) != value}
    if mismatched:
        raise ValueError(f'Unsupported channel dataset metadata: {mismatched}')
    for key, expected in [('active_frequency_indices', ACTIVE_FREQUENCIES),
                          ('data_active_indices_python', DATA_INDICES),
                          ('pilot_active_indices_python', PILOT_INDICES)]:
        if key in info and not np.array_equal(info[key], expected):
            raise ValueError(f'Dataset tone order mismatch: {key}')
    if info.get('prediction_layout_for_ber') != '[Re(H_active52),Im(H_active52)]':
        raise ValueError('Dataset must use [Re(H_active52),Im(H_active52)] prediction order')


def data_stamp(c: Cfg, train: bool) -> Rows:
    validate_dataset(c)
    if train:
        paths = [c.data/f'{split}_{kind}.csv'
                 for split in ('train', 'val') for kind in ('x', 'y')]
    else:
        paths = [p for _, _, x, y in tests(c) for p in (x, y)]
        meta = c.data/'test_meta.csv'
        if meta.is_file():
            paths.append(meta)
    paths = list(dict.fromkeys(paths))
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing dataset files: {missing}')
    paths += [p for p in (c.data/'dataset_info.json', c.data/'DATASET_COMPLETE.txt') if p.is_file()]
    return [stamp(p) for p in paths]


class Cache:
    def __init__(self, c: Cfg):
        self.c = c

    def load(self, p: Path, cols: int, limit: int | None = None) -> np.ndarray:
        sig = dict(**stamp(p), columns=cols, max_rows=limit)
        key = hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:24]
        dst = self.c.paths.models/'_cache'/f'{key}.npy'
        if self.c.cache and dst.is_file():
            x = np.load(dst, mmap_mode='r', allow_pickle=False)
        else:
            x = np.loadtxt(p, delimiter=',', dtype=np.float32, ndmin=2, max_rows=limit)
            if x.shape[1] != cols or not x.shape[0] or not np.isfinite(x).all():
                raise ValueError(f'Invalid CSV: {p}, shape={x.shape}')
            if self.c.cache:
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix('.tmp')
                with tmp.open('wb') as f:
                    np.save(f, x, allow_pickle=False)
                tmp.replace(dst)
        if x.ndim != 2 or not x.shape[0] or x.shape[1] != cols:
            raise ValueError(f'Invalid cache: {dst}')
        return x


def input_data(cache: Cache, x: Path, limit: int | None = None) -> np.ndarray:
    """Read raw DATA directly, or take the last 128 columns of X384."""
    with x.open(encoding='utf-8-sig') as stream:
        columns = len(stream.readline().strip().split(','))
    if columns not in (INPUT_DIM, 384):
        raise ValueError(f'{x}: expected 128 DATA columns or 384 L-LTF+DATA columns, got {columns}')
    return np.ascontiguousarray(cache.load(x, columns, limit)[:, -INPUT_DIM:])


def condition_data(c: Cfg, cache: Cache, ch: str, snr: int,
                   x_path: Path, y_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load one condition from pooled test+meta files or legacy split files."""
    meta_path = (x_path.with_name(x_path.name[:-len('_x.csv')]+'_meta.csv')
                 if x_path.name.endswith('_x.csv') else None)
    if meta_path is not None and meta_path.is_file():
        groups = condition_groups(meta_path)
        indices = groups[(ch, snr)]
        if c.max_test is not None:
            indices = indices[:c.max_test]
        x_all = input_data(cache, x_path)
        y_all = cache.load(y_path, TARGET_DIM)
        meta_rows = sum(len(value) for value in groups.values())
        if len(x_all) != len(y_all) or len(x_all) != meta_rows:
            raise ValueError(
                f'Pooled test X/Y/meta row mismatch: '
                f'{len(x_all)}/{len(y_all)}/{meta_rows}')
        return (np.ascontiguousarray(x_all[indices]),
                np.ascontiguousarray(y_all[indices]))
    return (input_data(cache, x_path, c.max_test),
            np.ascontiguousarray(cache.load(y_path, TARGET_DIM, c.max_test)))


class Data:
    """Host data shared by all scenarios, with a single device copy per dataset."""

    def __init__(self, x, y):
        if x.ndim != 2 or x.shape[1] != INPUT_DIM or not np.isfinite(x).all():
            raise ValueError(f'x: expected finite [B,{INPUT_DIM}], got {x.shape}')
        if y.shape != (len(x), TARGET_DIM) or not len(x) or not np.isfinite(y).all():
            raise ValueError(f'y: expected finite [{len(x)},{TARGET_DIM}], got {y.shape}')
        self.x = np.ascontiguousarray(x, dtype=np.float32)
        self.y = np.ascontiguousarray(y, dtype=np.float32)
        self._devices = {}

    def __len__(self):
        return len(self.x)

    def on_device(self, device):
        if device not in self._devices:
            self._devices[device] = jax.device_put((self.x, self.y), device)
        return self._devices[device]


def train_data(c: Cfg, cache: Cache, s: Spec) -> tuple[Data, Data]:
    result = [Data(input_data(cache, c.data/f'{p}_x.csv', lim),
                   cache.load(c.data/f'{p}_y.csv', TARGET_DIM, lim))
              for p, lim in [('train', c.max_train), ('val', c.max_val)]]
    return result[0], result[1]


def readout_arrays(c, s) -> tuple[np.ndarray, np.ndarray]:
    bias = np.full(TARGET_DIM, c.readout_bias, np.float32)
    scale = np.full(TARGET_DIM, c.readout_scale, np.float32)
    return bias, scale


def train_sig(c: Cfg, s: Spec, ds: Rows) -> Row:
    sig = dict(scenario=s.signature(), config={k: getattr(c, v) for k, v in TRAIN_CONFIG_FIELDS.items()}, dataset=ds,
               normalization=dict(NORM_DEF, eps=c.eps), objective=NMSE_OBJECTIVE,
               checkpoint_metric='nmse')
    if not s.is_dnn:
        bias, scale = readout_arrays(c, s)
        sig['fixed_readout'] = dict(bias=bias.tolist(), scale=scale.tolist())
        if s.neuron != 'LIF' or s.variant:
            sig['hidden_dynamics'] = net_sig(c, s)['hidden_dynamics']
    sig['backend'] = 'jax'
    return sig


def net_sig(c: Cfg, s: Spec) -> Row:
    if s.is_dnn:
        return dict(scenario=s.signature(), activation='ReLU', output_activation='linear',
                    output_bias=True, input_dim=INPUT_DIM, output_dim=TARGET_DIM, target_dim=TARGET_DIM,
                    rms_eps=c.eps, normalization=dict(NORM_DEF, eps=c.eps),
                    input='128 received DATA time coordinates divided once by per-sample input-only complex RMS',
                    target='104 physical channel coordinates [Re(H52), Im(H52)]',
                    objective=NMSE_OBJECTIVE,
                    checkpoint_metric='nmse')
    bias, scale = readout_arrays(c, s)
    signature = dict(scenario=s.signature(), threshold=c.threshold, surrogate_alpha=c.alpha,
                detach_reset=c.detach_reset, rms_eps=c.eps, retention=s.rho,
                readout=s.readout, output_bias=False,
                readout_bias=bias.tolist(), readout_scale=scale.tolist(),
                normalization=dict(NORM_DEF, eps=c.eps),
                input='128 received DATA time coordinates divided once by per-sample input-only complex RMS',
                target='104 physical channel coordinates [Re(H52), Im(H52)]; never count encoded',
                objective=NMSE_OBJECTIVE,
                checkpoint_metric='nmse',
                input_dim=INPUT_DIM, output_dim=s.output_dim, target_dim=TARGET_DIM)
    if s.neuron != 'LIF' or s.variant:
        reset = ('u=0 where spike=1, otherwise u=u_pre; v is not reset'
                 if s.reset_mode == 'hard' else
                 'u=u_pre-threshold*spike; v is not reset')
        signature['hidden_dynamics'] = dict(neuron=s.neuron, retention=s.rho,
            update=('u_pre=u+current' if s.neuron == 'IF' else
                    'u_pre=rho*u+current' if s.neuron == 'LIF' else
                    'u_pre=rho*(cos(omega)*u-sin(omega)*v)+current; v_next=rho*(sin(omega)*u+cos(omega)*v)'),
            reset=reset,
            output='shared IF count plus final membrane decoder')
        if s.neuron == 'RF':
            signature['hidden_dynamics']['omega'] = s.effective_omega(c)
        if s.variant:
            signature['hidden_dynamics'].update(reset_mode=s.reset_mode,
                                                tau_m=s.tau_m,
                                                variant=s.variant)
    return signature


def sig_diff(saved: Any, current: Any, key: str = '') -> Rows:
    if isinstance(saved, dict) and isinstance(current, dict):
        rows = []
        for k in sorted(set(saved) | set(current)):
            name = f'{key}.{k}' if key else str(k)
            if k not in saved or k not in current:
                rows.append(dict(field=name, saved=saved.get(k, '<missing>'),
                                 current=current.get(k, '<missing>')))
            else:
                rows.extend(sig_diff(saved[k], current[k], name))
        return rows
    if isinstance(saved, (list, tuple)) and isinstance(current, (list, tuple)):
        if len(saved) != len(current):
            return [dict(field=key+'.length', saved=len(saved), current=len(current))]
        return [r for i, (a, b) in enumerate(zip(saved, current))
                for r in sig_diff(a, b, f'{key}[{i}]')]
    return [] if saved == current else [dict(field=key, saved=saved, current=current)]


def checkpoint_contract(saved: Any, current: Any) -> Any:
    """Keep all current contract fields while ignoring retired saved metadata."""
    if isinstance(saved, dict) and isinstance(current, dict):
        return {key: checkpoint_contract(value, current[key])
                for key, value in saved.items() if key in current}
    return saved


def ckpt_issues(c: Cfg, s: Spec, ckpt: Any) -> Rows:
    if not isinstance(ckpt, dict):
        return [dict(field='checkpoint', saved=type(ckpt).__name__, current='dict')]
    saved = copy.deepcopy(ckpt.get('compatibility_signature'))
    current = net_sig(c, s)
    # Display identifiers changed, but architecture, labels, dynamics and
    # readout must still match exactly before old weights can be reused.
    if isinstance(saved, dict) and isinstance(saved.get('scenario'), dict):
        saved['scenario'].pop('experiment', None)
        saved['scenario'].pop('model', None)
    current['scenario'].pop('model', None)
    saved = checkpoint_contract(saved, current)
    # Constellation-reconstruction checkpoints are intentionally incompatible:
    # channel estimation restores input amplitude at the output and uses H
    # labels, so silently migrating the old signature would reuse wrong weights.
    rows = sig_diff(saved, current, 'net')
    weights = ckpt.get('state')
    if not isinstance(weights, dict):
        return rows + [dict(field='state', saved=type(weights).__name__, current='state dict')]
    shapes = {'input_layer.weight': (s.widths[0], INPUT_DIM), 'input_layer.bias': (s.widths[0],),
              'output_layer.weight': (s.output_dim, s.last_width)}
    if s.is_dnn:
        shapes['output_layer.bias'] = (s.output_dim,)
    for i, (a, b) in enumerate(zip(s.widths[:-1], s.widths[1:])):
        shapes[f'hidden_layers.{i}.weight'] = (b, a)
        shapes[f'hidden_layers.{i}.bias'] = (b,)
    for k in sorted(set(shapes) | set(weights)):
        v, expected = weights.get(k), shapes.get(k)
        if k not in shapes or k not in weights:
            rows.append(dict(field='state.'+k, saved='present' if k in weights else 'missing',
                             current='present' if k in shapes else 'absent'))
        elif not isinstance(v, (np.ndarray, jax.Array)) or tuple(v.shape) != expected:
            rows.append(dict(field='state.'+k+'.shape',
                             saved=list(v.shape) if isinstance(v, (np.ndarray, jax.Array)) else type(v).__name__,
                             current=list(expected)))
        elif not np.issubdtype(v.dtype, np.floating) or not np.isfinite(np.asarray(v)).all():
            rows.append(dict(field='state.'+k, saved='nonfinite or nonfloating weights',
                             current='finite floating tensor'))
    return rows


def mismatch(c: Cfg, s: Spec, bp: Path, kind: str, rows: Rows) -> None:
    report = csv_path(c, 'ckpt_diff', s)
    write_csv(report, rows)
    def show(v: Any) -> str:
        text = json.dumps(v, ensure_ascii=False, default=str)
        return text if len(text) <= 180 else text[:177]+'...'
    lines = [f'{s.name}: {kind} mismatch ({bp})']
    lines += [f"  {r['field']}: saved={show(r['saved'])} current={show(r['current'])}" for r in rows[:12]]
    if len(rows) > 12:
        lines.append(f'  ... {len(rows)-12} more differences')
    lines += [f'Details: {report}', 'Existing checkpoint files were not modified.']
    if kind == 'training':
        lines.append('Training settings/data must match the completed run.')
    else:
        lines.append('Model/readout changed: train in a new --out, or use --force to archive the old model and retrain. '
                     '--eval does not bypass model checks.')
    raise RuntimeError('\n'.join(lines))


def checked_ckpt(c: Cfg, s: Spec, bp: Path) -> Row:
    ckpt = load_checkpoint(bp)
    issues = ckpt_issues(c, s, ckpt)
    if issues:
        mismatch(c, s, bp, 'model', issues)
    return ckpt


def completed_checkpoint(c: Cfg, s: Spec) -> Path | None:
    """Return the saved checkpoint after its training run completed."""
    bp = checkpoint_path(folder(c, s), 'best')
    if bp.is_file() and checked_ckpt(c, s, bp).get('completed', False):
        return bp
    return None


def verified_training_checkpoint(c: Cfg, s: Spec, signature: Row
                                 ) -> tuple[Path | None, str]:
    """Accept only a current, internally consistent, normally ended run."""
    p = folder(c, s)
    bp, lp, hp = checkpoint_path(p, 'best'), checkpoint_path(p, 'last'), csv_path(c, 'train', s)
    if not p.exists():
        return None, 'no saved training'
    missing = [path.name for path in (bp, lp, hp) if not path.is_file()]
    if missing:
        return None, 'missing '+', '.join(missing)
    try:
        best, last = load_checkpoint(bp), load_checkpoint(lp)
    except Exception as error:
        return None, f'unreadable checkpoint: {type(error).__name__}: {error}'
    for label, checkpoint in ((bp.name, best), (lp.name, last)):
        issues = ckpt_issues(c, s, checkpoint)
        if issues:
            return None, f'{label} incompatible at {issues[0]["field"]}'
        saved_signature = checkpoint.get('training_signature')
        if saved_signature != signature:
            differences = sig_diff(saved_signature, signature, 'train')
            field = differences[0]['field'] if differences else 'training_signature'
            return None, f'current training settings differ at {field}'
    if not bool(best.get('completed', False)):
        return None, 'best checkpoint is not marked completed'
    history = last.get('history')
    if not isinstance(history, list):
        return None, 'last checkpoint history is missing'
    try:
        csv_history = read_csv(hp)
        final_epoch = int(last['epoch'])
        final_wait = int(last['wait'])
        best_epoch = int(last['best_epoch'])
        executed_epochs = int(best['executed_epochs'])
        saved_best_epoch = int(best['epoch'])
        checkpoint_epochs = [int(row['ep']) for row in history]
        csv_epochs = [int(row['ep']) for row in csv_history]
    except (KeyError, TypeError, ValueError) as error:
        return None, f'invalid completion metadata: {error}'
    expected_epochs = list(range(1, final_epoch+1))
    if checkpoint_epochs != expected_epochs:
        return None, 'last checkpoint history is interrupted or nonconsecutive'
    if csv_epochs != expected_epochs:
        return None, 'train.csv is interrupted or inconsistent with last checkpoint'
    if executed_epochs != final_epoch:
        return None, 'best checkpoint executed epoch count differs from last checkpoint'
    if saved_best_epoch != best_epoch or not 1 <= best_epoch <= final_epoch:
        return None, 'best epoch metadata is inconsistent'
    best_value = best.get('validation_nmse')
    last_value = last.get('best_loss')
    if (not isinstance(best_value, (int, float))
            or not isinstance(last_value, (int, float))
            or not math.isfinite(float(best_value))
            or not math.isclose(float(best_value), float(last_value),
                                rel_tol=1e-12, abs_tol=1e-15)):
        return None, 'best validation metric is inconsistent'
    reached_limit = final_epoch == c.epochs
    early_stopped = final_wait >= c.patience
    if not (reached_limit or early_stopped):
        return None, (f'training stopped mid-run at epoch {final_epoch} '
                      f'(wait={final_wait}/{c.patience})')
    reason = 'early-stop' if early_stopped else 'max-epochs'
    return bp, f'{reason}, final_epoch={final_epoch}, best_epoch={best_epoch}'


def require_completed_checkpoint(c: Cfg, s: Spec) -> Path:
    bp = completed_checkpoint(c, s)
    if bp is None:
        raise FileNotFoundError(f'No completed checkpoint for {s.name}')
    return bp


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def eval_sig(c: Cfg, s: Spec, bp: Path, ds: Rows) -> Row:
    sig = dict(net=digest(net_sig(c, s)), ckpt=stamp(bp), data=digest(ds),
               limit=c.max_test, amp=False, device=jax_device(c.device).platform.replace('gpu', 'cuda'), backend='jax')
    return sig


def archive_stats(c: Cfg, paths: list[Path]) -> None:
    paths = [p for p in paths if p.exists()]
    if not paths:
        return
    root = c.paths.models.resolve()
    if any(not p.resolve().is_relative_to(root) or p.resolve() == root for p in paths):
        raise ValueError('Invalid statistics archive path')
    records = dict(run_state(c)['records'])
    prefixes = [status_key(c, p) for p in paths]
    retired = [key for key in records if any(key == prefix or key.startswith(prefix+'/') for prefix in prefixes)]
    if retired:
        for key in retired:
            records.pop(key, None)
        save_checkpoint(root/'run_state.npz', dict(records=records))
        _cached_run_state.cache_clear()
    dst = root/'_archive'/'retired_stats'/f'{datetime.now():%Y%m%d_%H%M%S_%f}'
    for p in paths:
        target = dst/'models'/p.resolve().relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(target))
    print(f'[stats] archived {len(paths)} obsolete files/directories (recoverable): {dst}', flush=True)


def save_npz(p: Path, **arrays) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(p)


# Metrics

def latency_settings(c: Cfg | None = None) -> Row:
    return dict(zip(LATENCY_CONFIG_KEYS, (D_MAC, D_AC, D_DISPATCH))) if c is None else {
        key: getattr(c, key) for key in LATENCY_CONFIG_KEYS}


def phi_mac(groups, c: Cfg | None = None):
    """Cycles for MAC groups: Phi_MAC(g) = d_MAC*g, with Phi_MAC(0) = 0."""
    return groups*(D_MAC if c is None else c.mac_cycles_per_group)


def phi_ac(groups, c: Cfg | None = None):
    """Cycles for AC groups: Phi_AC(g) = d_AC*g, independent of MAC timing."""
    return groups*(D_AC if c is None else c.ac_cycles_per_group)


def readout_latency(s: Spec, c: Cfg | None = None, batch_size: int = 1) -> int:
    if s.is_dnn:
        return 0
    return phi_mac(math.ceil(batch_size*s.readout_macs/P_MAC), c)


def full_connection_cycles(s: Spec, c: Cfg | None = None) -> int:
    cycles = phi_mac(math.ceil(INPUT_DIM*s.w/P_MAC), c)
    if s.is_dnn:
        return (cycles+sum(phi_mac(math.ceil(a*b/P_MAC), c) for a, b in zip(s.widths[:-1], s.widths[1:]))
                +phi_mac(math.ceil(s.output_dim*s.last_width/P_MAC), c)
                +D_RELU*sum(math.ceil(w/P_NEU) for w in s.widths))
    groups = sum(math.ceil(w*f/P_AC) for w, f in zip(s.widths, (*s.widths[1:], s.output_dim)))
    state = s.state_cycles*sum(math.ceil(w/P_NEU) for w in s.widths)+D_OUT*math.ceil(s.output_dim/P_NEU)
    dispatch = s.h*latency_settings(c)['dispatch_cycles_per_step']
    return cycles+s.t*(phi_ac(groups, c)+dispatch+state)+readout_latency(s, c)


def _event_counts(s: Spec, counts: Any) -> np.ndarray:
    """Validate compact [sample, timestep, hidden-layer] integer spike counts."""
    values = np.asarray(counts)
    hidden = 0 if s.is_dnn else s.h
    if values.ndim != 3 or values.shape[0] <= 0 or values.shape[1:] != (s.t, hidden):
        raise ValueError(f'{s.name}: spike counts must have nonempty shape [N,{s.t},{hidden}]')
    if (not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values)
            or not np.isfinite(values).all() or (values < 0).any()
            or (values != np.floor(values)).any()):
        raise ValueError(f'{s.name}: spike counts must be finite nonnegative integers')
    if not s.is_dnn and (values > np.asarray(s.widths)[None, None, :]).any():
        raise ValueError(f'{s.name}: spike counts exceed hidden-layer widths')
    return values.astype(np.int64, copy=False)


def event_cost_totals(s: Spec, counts: Any) -> Row:
    """Pool integer AC groups and active steps before applying any timing model."""
    values = _event_counts(s, counts)
    fanouts = np.asarray((*s.widths[1:], s.output_dim) if not s.is_dnn else (), dtype=np.int64)
    ops = values*fanouts[None, None, :]
    return dict(event_samples=len(values),
                event_step_groups_sum=int(((ops+P_AC-1)//P_AC).sum(dtype=np.int64)),
                event_serial_groups_sum=int((values*((fanouts+P_AC-1)//P_AC)[None, None, :]).sum(dtype=np.int64)),
                event_active_steps_sum=int(np.count_nonzero(values)),
                event_ac_ops_sum=int(ops.sum(dtype=np.int64)))


def _event_totals(s: Spec, row: Row) -> Row | None:
    present = [row.get(key) not in (None, '') for key in EVENT_SUM_KEYS]
    if not any(present):
        return None
    if not all(present):
        raise ValueError(f'{s.name}: incomplete exact event totals')
    totals = {}
    for key in EVENT_SUM_KEYS:
        value = float(row[key])
        if not math.isfinite(value) or value < 0 or not value.is_integer():
            raise ValueError(f'{s.name}: {key} must be a nonnegative integer')
        totals[key] = int(value)
    n = totals['event_samples']
    if n <= 0 or (row.get('n') not in (None, '') and float(row['n']) != n):
        raise ValueError(f'{s.name}: exact event sample count does not match performance samples')
    fanouts = (*s.widths[1:], s.output_dim) if not s.is_dnn else ()
    maxima = dict(event_step_groups_sum=n*s.t*sum(math.ceil(w*f/P_AC) for w, f in zip(s.widths, fanouts)),
                  event_serial_groups_sum=n*s.t*sum(w*math.ceil(f/P_AC) for w, f in zip(s.widths, fanouts)),
                  event_active_steps_sum=n*s.t*len(fanouts),
                  event_ac_ops_sum=n*s.t*sum(w*f for w, f in zip(s.widths, fanouts)))
    if any(totals[key] > bound for key, bound in maxima.items()):
        raise ValueError(f'{s.name}: exact event totals exceed full firing bounds')
    if totals['event_step_groups_sum'] > totals['event_serial_groups_sum']:
        raise ValueError(f'{s.name}: packed AC groups exceed serial AC groups')
    return totals


def latency_resources(s: Spec, row: Row, c: Cfg | None = None) -> Row:
    """Mean C_code,n = input once + C_syn,n + T*state step + readout once.

    C_syn,n = sum_t,j [Phi_AC(G_n,t,j) + dispatch*1(K_n,j,t > 0)].
    G is ceil(K*fanout/P_AC) for packing or K*ceil(fanout/P_AC) for serial.
    Round each sample/step/layer before averaging; output spikes have no fanout.
    """
    timing = latency_settings(c)
    input_cycles = phi_mac(math.ceil(INPUT_DIM*s.w/P_MAC), c)
    hidden_cycles = (D_RELU*sum(math.ceil(w/P_NEU) for w in s.widths) if s.is_dnn else
                     s.t*s.state_cycles*sum(math.ceil(w/P_NEU) for w in s.widths))
    output_cycles = 0 if s.is_dnn else s.t*D_OUT*math.ceil(s.output_dim/P_NEU)
    readout_cycles = readout_latency(s, c)
    full_cycles = full_connection_cycles(s, c)
    common = dict(timing, input_cycles=input_cycles, hidden_state_cycles=hidden_cycles,
                  output_state_cycles=output_cycles, readout_cycles=readout_cycles,
                  full_connection_cycles=full_cycles, full_connection_lat_us=full_cycles/F_MHZ)
    if s.is_dnn:
        return dict(common, cycles=float(full_cycles), lat_us=full_cycles/F_MHZ, primary_method='dense',
                    hidden_mac_cycles=sum(phi_mac(math.ceil(a*b/P_MAC), c) for a, b in zip(s.widths[:-1], s.widths[1:])),
                    output_mac_cycles=phi_mac(math.ceil(s.last_width*s.output_dim/P_MAC), c),
                    dispatch_cycles=0, serial_cycles=float(full_cycles), serial_lat_us=full_cycles/F_MHZ)
    rates = [float(row[f'h{j+1}_fr']) for j in range(s.h)]
    if any(not math.isfinite(rate) or not 0 <= rate <= 1 for rate in rates):
        raise ValueError(f'{s.name}: measured firing rates must be finite and in [0,1]')
    fanouts = (*s.widths[1:], s.output_dim)
    fixed_cycles = input_cycles+hidden_cycles+output_cycles+readout_cycles
    # Active-step frequency cannot be recovered from a mean firing rate. When
    # counts are unavailable, charge each step of a nonzero-rate layer explicitly.
    rate_dispatch = s.t*sum(rate > 0 for rate in rates)*timing['dispatch_cycles_per_step']
    rate_cycles = fixed_cycles+rate_dispatch+phi_ac(
        s.t*sum(math.ceil(w*rate*f/P_AC) for w, rate, f in zip(s.widths, rates, fanouts)), c)
    rate_serial = fixed_cycles+rate_dispatch+phi_ac(
        s.t*math.fsum(w*rate*math.ceil(f/P_AC) for w, rate, f in zip(s.widths, rates, fanouts)), c)
    common.update(rate_approx_cycles=rate_cycles, rate_approx_lat_us=rate_cycles/F_MHZ,
                  rate_approx_serial_cycles=rate_serial, rate_approx_serial_lat_us=rate_serial/F_MHZ)
    totals = _event_totals(s, row)
    if totals is None:
        return dict(common, cycles=float(rate_cycles), lat_us=rate_cycles/F_MHZ,
                    synaptic_cycles=rate_cycles-fixed_cycles, dispatch_cycles=rate_dispatch,
                    primary_method='mean_rate_approximation')
    n = totals['event_samples']
    dispatch = totals['event_active_steps_sum']/n*timing['dispatch_cycles_per_step']
    synaptic_cycles = phi_ac(totals['event_step_groups_sum']/n, c)+dispatch
    serial_connections = phi_ac(totals['event_serial_groups_sum']/n, c)+dispatch
    cycles, serial = fixed_cycles+synaptic_cycles, fixed_cycles+serial_connections
    return dict(common, **totals, cycles=cycles, lat_us=cycles/F_MHZ,
                primary_method='sample_timestep_spike_counts',
                synaptic_cycles=synaptic_cycles, dispatch_cycles=dispatch, event_connection_cycles=synaptic_cycles,
                serial_event_connection_cycles=serial_connections,
                serial_cycles=serial, serial_lat_us=serial/F_MHZ)


def spike_resources(s: Spec, row: Row) -> Row:
    """Mean E_code,n = 128*w1*e_MAC + sum_t,j K_n,j,t*w_(j+1)*e_AC + M_ro*e_MAC.

    Input projection and fixed readout run once. Exact counts take precedence;
    pooled firing rates are a labelled fallback for the linear AC term only.
    Neuron state updates contribute latency, with no energy term in this model.
    """
    first = INPUT_DIM*s.w
    dense_hidden = sum(a*b for a, b in zip(s.widths[:-1], s.widths[1:])) if s.is_dnn else 0
    output = s.output_dim*s.last_width if s.is_dnn else 0
    p_snn = 0 if s.is_dnn else sum(w*n for w, n in zip(s.widths, (*s.widths[1:], s.output_dim)))
    macs, acs = first+dense_hidden+output+s.readout_macs, s.t*p_snn
    rates = [] if s.is_dnn else [float(row[k]) for k in diag(s)]
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in rates):
        raise ValueError(f'{s.name}: measured firing rates must be finite and in [0,1]')
    event_acs = s.t*math.fsum(w*r*n for w, r, n in zip(s.widths, rates, (*s.widths[1:], s.output_dim)))
    totals = _event_totals(s, row)
    if totals is not None:
        event_acs = totals['event_ac_ops_sum']/totals['event_samples']
    hidden = math.fsum(w*r for w, r in zip(s.widths, rates))
    input_energy = first*E_MAC_PJ/1000
    hidden_dense_energy = dense_hidden*E_MAC_PJ/1000
    output_energy = output*E_MAC_PJ/1000
    readout_energy = s.readout_macs*E_MAC_PJ/1000
    ac_energy = event_acs*E_AC_PJ/1000
    mac_energy = input_energy+hidden_dense_energy+output_energy+readout_energy
    energy = mac_energy+ac_energy
    method = 'dense' if s.is_dnn else ('sample_timestep_spike_counts' if totals is not None else 'mean_rate_approximation')
    return dict(energy_primary=method, input_macs=first, output_macs=output, synops=event_acs,
                hidden_dense_macs=dense_hidden, hidden_dense_energy_nj=hidden_dense_energy,
                input_energy_nj=input_energy, output_energy_nj=output_energy,
                spike_energy_nj=ac_energy, energy_nj=energy,
                p_dnn=macs, p_snn=event_acs/s.t, mac_ops=macs, ac_ops=event_acs,
                mac_energy_nj=mac_energy, ac_energy_nj=ac_energy,
                full_connection_p_snn=p_snn, full_connection_ac_ops=acs,
                full_connection_ac_energy_nj=acs*E_AC_PJ/1000,
                full_connection_energy_nj=mac_energy+acs*E_AC_PJ/1000,
                readout_macs=s.readout_macs,
                readout_membrane_macs=0,
                readout_affine_macs=0 if s.is_dnn else TARGET_DIM,
                readout_energy_nj=readout_energy, readout_cycles=s.readout_cycles,
                event_ac_ops=event_acs, event_ac_energy_nj=ac_energy,
                event_energy_nj=energy,
                hidden_fr='' if s.is_dnn else hidden/s.hidden_neurons,
                out_fr='' if s.is_dnn else rates[-1],
                model_fr='' if s.is_dnn else (hidden+s.output_dim*rates[-1])/(s.hidden_neurons+s.output_dim))


def layer_names(h: int) -> list[str]:
    return [f'h{j+1}' for j in range(h)] + ['output']


def db(x: float) -> float:
    return 10 * math.log10(max(float(x), 1e-30))


def nmse_stats(error_sum: float, target_sum: float, n: int) -> dict:
    """Divide pooled physical energies. Each has the same factor 1 / 52."""
    if n <= 0:
        raise ValueError('NMSE requires a positive sample count')
    value = pooled_nmse(error_sum, target_sum)
    return dict(nmse=value, nmse_db=db(value), target_sum=target_sum,
                target_power=target_sum/n)


def diag(s) -> tuple[str, ...]:
    if s.is_dnn:
        return ()
    return tuple(f'h{j+1}_fr' for j in range(s.h)) + ('out_fr',)


class Meter:
    def __init__(self, s: Spec, c: Cfg):
        self.n, self.sum, self.sq = 0, 0.0, 0.0
        self.normalized_sum, self.normalized_sq = 0.0, 0.0
        self.target_sum = 0.0
        self.c, self.s = c, s
        self.d = {k: 0.0 for k in diag(s)}
        self.event_totals = None

    def update(self, out: Row, energies: tuple[np.ndarray, ...]) -> None:
        e, normalized, power = (values.astype(np.float64, copy=False) for values in energies)
        if not np.isfinite(e).all() or not np.isfinite(normalized).all():
            raise FloatingPointError('Nonfinite MSE; check the input data and learning rate')
        if 'spike_counts' in out:
            totals = event_cost_totals(self.s, out['spike_counts'])
            if totals['event_samples'] != e.size:
                raise ValueError('Event counts / prediction batch row mismatch')
            if self.event_totals is None:
                self.event_totals = {key: 0 for key in EVENT_SUM_KEYS}
            for key in EVENT_SUM_KEYS:
                self.event_totals[key] += totals[key]
        self.n += e.size
        self.sum += float(e.sum())
        self.sq += float(np.square(e).sum())
        self.normalized_sum += float(normalized.sum())
        self.normalized_sq += float(np.square(normalized).sum())
        self.target_sum += float(power.sum())
        for k in self.d:
            self.d[k] += float(out[k].sum(dtype=np.float64))

    def result(self) -> Row:
        if not self.n:
            raise ValueError('Empty evaluation')
        if self.event_totals is not None and self.event_totals['event_samples'] != self.n:
            raise ValueError('Mixed evaluation batches with and without exact event counts')
        mean = self.sum / self.n
        return dict(n=self.n, mse=mean, db=db(mean), err_std=math.sqrt(max(self.sq/self.n-mean**2, 0)),
                    err_sum=self.sum, err_sq=self.sq, normalized_mse=self.normalized_sum/self.n,
                    normalized_db=db(self.normalized_sum/self.n),
                    normalized_err_sum=self.normalized_sum, normalized_err_sq=self.normalized_sq,
                    **{k: v/self.n for k, v in self.d.items()},
                    **nmse_stats(self.sum, self.target_sum, self.n), **(self.event_totals or {}))


class Moments:
    """Per-neuron count + residual moments; spike-only rates are kept separate."""
    def __init__(self, w: int, t: int):
        self.w, self.t, self.n = int(w), int(t), 0
        if self.w <= 0 or self.t <= 0:
            raise ValueError('Neuron activity requires positive width and timesteps')
        self.mean, self.m2 = np.zeros(w), np.zeros(w)
        self.spikes = np.zeros(w)
        self.fired = np.zeros(w)

    def update(self, hybrid: np.ndarray, count: np.ndarray) -> None:
        x, count = np.asarray(hybrid, dtype=float), np.asarray(count, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.w or not len(x) or count.shape != x.shape:
            raise ValueError('Invalid neuron-activity shape')
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite count + residual activity')
        if not np.isfinite(count).all() or np.any((count < 0) | (count > self.t)) or np.any(count != np.rint(count)):
            raise ValueError('Invalid spike counts')
        b = Moments(self.w, self.t)
        b.n = len(x)
        b.mean = x[0] + (x-x[0]).mean(axis=0)
        b.m2 = np.square(x-b.mean).sum(axis=0)
        b.spikes = count.sum(axis=0)
        b.fired = np.count_nonzero(count > 0, axis=0)
        self.merge(b)

    def merge(self, b: Moments) -> None:
        if self.w != b.w or self.t != b.t:
            raise ValueError('Incompatible moments')
        if not b.n:
            return
        n, d = self.n+b.n, b.mean-self.mean
        self.m2 += b.m2 + d**2 * (self.n*b.n/n)
        self.mean += d * (b.n/n)
        self.spikes += b.spikes
        self.fired += b.fired
        self.n = n

    @classmethod
    def cat(cls, ms: list[Moments]) -> Moments:
        if not ms or len({m.n for m in ms}) != 1 or len({m.t for m in ms}) != 1:
            raise ValueError('Layer sample count/timesteps mismatch')
        out = cls(sum(m.w for m in ms), ms[0].t)
        out.n = ms[0].n
        for k in ('mean', 'm2', 'spikes', 'fired'):
            setattr(out, k, np.concatenate([getattr(m, k) for m in ms]))
        return out

    def arrays(self) -> dict[str, np.ndarray]:
        if not self.n:
            raise ValueError('Empty moments')
        var = np.maximum(self.m2/self.n, 0)
        return dict(hybrid_mean=self.mean/self.t, hybrid_var=var/self.t**2, fr=self.spikes/(self.n*self.t),
                    active=self.fired/self.n)

    def result(self) -> Row:
        a = self.arrays()
        return dict(n=self.n, nodes=self.w, hybrid_mean=float(a['hybrid_mean'].mean()),
                    hybrid_var=float(a['hybrid_var'].mean()), fr=float(a['fr'].mean()), active=float(a['active'].mean()),
                    spikes=float(self.spikes.sum()/self.n),
                    spikes_normalized=float(self.spikes.sum()/(self.n*self.w*self.t)),
                    hybrid_steps=self.t)


def moments(s: Spec) -> list[Moments]:
    if s.is_dnn:
        return []
    return [Moments(w, s.t) for w in s.widths]


def act_rows(ms: list[Moments], ch: str = 'all', snr: Any = 'all') -> Rows:
    views = [(f'h{i+1}', m) for i, m in enumerate(ms)] + [('all', Moments.cat(ms))]
    return [dict(ch=ch, snr=snr, layer=k, **m.result()) for k, m in views]


def pool(rows: Rows, s: Spec, ch: str = 'all', snr: Any = 'all', c: Cfg | None = None) -> Row:
    if not rows:
        raise ValueError('Empty performance group')
    n = sum(int(r['n']) for r in rows)
    total, sq = math.fsum(float(r['err_sum']) for r in rows), math.fsum(float(r['err_sq']) for r in rows)
    mean = total/n
    out = dict(ch=ch, snr=snr, n=n, mse=mean, db=db(mean),
               err_std=math.sqrt(max(sq/n-mean**2, 0)), err_sum=total, err_sq=sq)
    if any(r.get('normalized_err_sum') not in (None, '') for r in rows):
        if not all(r.get('normalized_err_sum') not in (None, '') and
                   r.get('normalized_err_sq') not in (None, '') for r in rows):
            raise ValueError('Mixed missing/available normalized error totals')
        normalized_total = math.fsum(float(r['normalized_err_sum']) for r in rows)
        out.update(normalized_mse=normalized_total/n, normalized_db=db(normalized_total/n),
                   normalized_err_sum=normalized_total,
                   normalized_err_sq=math.fsum(float(r['normalized_err_sq']) for r in rows))
    if any(r.get('target_sum') not in (None, '') for r in rows):
        if not all(r.get('target_sum') not in (None, '') for r in rows):
            raise ValueError('Mixed missing NMSE energy totals')
        out.update(nmse_stats(total, math.fsum(float(r['target_sum']) for r in rows), n))
    out.update({k: sum(float(r[k])*int(r['n']) for r in rows)/n for k in diag(s)})
    event_totals = [_event_totals(s, row) for row in rows]
    if any(totals is not None for totals in event_totals):
        if not all(totals is not None for totals in event_totals):
            raise ValueError(f'{s.name}: cannot pool exact event totals with legacy mean-rate estimates')
        out.update({key: sum(totals[key] for totals in event_totals) for key in EVENT_SUM_KEYS})
    out.update(spike_resources(s, out))
    out.update(latency_resources(s, out, c))
    return out


# JAX network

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


def model_seed(c, s) -> int:
    # Matched widths share initialization across neuron types and inference lengths.
    token = ','.join(map(str, s.widths)).encode('ascii')
    offset = int.from_bytes(hashlib.sha256(token).digest()[:4], 'little')
    return (c.seed + offset) % (2**32)


@jax.jit
def sample_energies(physical, normalized, input_scale, target, mask=None):
    """Per-sample physical error, normalized error and complex target energy."""
    errors = (physical-target, normalized-target/input_scale, target)
    if mask is not None:
        errors = tuple(jnp.where(mask[:, None] > 0, value, 0.) for value in errors)
    return tuple(2*jnp.mean(value**2, axis=1) for value in errors)


def grad_summary(before, grads, timed, after, h, xp=np):
    layers, times = [], []
    prefixes = ['input_layer.'] + [f'hidden_layers.{j}.' for j in range(h-1)] + ['output_layer.']
    changes = {k: after[k]-before[k] for k in before}
    for prefix in prefixes:
        keys = sorted(k for k in before if k.startswith(prefix))
        p, g, d = [xp.concatenate([v[k].reshape(-1) for k in keys]) for v in (before, grads, changes)]
        tg = xp.concatenate([timed[k].reshape(timed[k].shape[0], -1) for k in keys], axis=1)
        gn, pn, dn = (xp.linalg.norm(v) for v in (g, p, d))
        layers.append(xp.stack((gn, xp.sqrt(xp.mean(g*g)), pn, dn, dn/xp.maximum(pn, 1e-30),
                      -xp.sum(d*g)/xp.maximum(dn*gn, 1e-30),
                      xp.linalg.norm(tg.sum(0)-g)/xp.maximum(gn, 1e-30))))
        times.append(xp.stack((xp.linalg.norm(tg, axis=1), xp.sqrt(xp.mean(tg*tg, axis=1)),
                               xp.mean((tg == 0).astype(g.dtype), axis=1)), axis=1))
    return xp.stack(layers), xp.stack(times)


@lru_cache(maxsize=16)
def jax_ops(widths, t, th, alpha, detach, rho, wd, eps, readout_bias, readout_scale,
            dense=False, neuron='LIF', omega=math.pi/4, reset_mode='soft'):
    h, max_width = len(widths), max(widths)
    readout_bias = np.asarray(readout_bias, dtype=np.float32)
    readout_scale = np.asarray(readout_scale, dtype=np.float32)

    def decode(counts):
        return (counts-readout_bias)*readout_scale

    def pack_layers(values):
        # All values remain unpadded inside lax.scan's recurrent state.
        return jnp.stack([jnp.pad(v, ((0, 0), (0, max_width-w)))
                          for v, w in zip(values, widths)])

    @jax.custom_jvp
    def spike(x):
        return (x >= 0).astype(x.dtype)

    @spike.defjvp
    def spike_grad(xs, ds):
        x, = xs
        dx, = ds
        z = 0.5 * math.pi * alpha * x
        return spike(x), dx * (0.5 * alpha) / (1 + z * z)

    def linear(x, p, key, bias=True):
        y = jnp.matmul(x, p[key+'.weight'].T, precision=jax.lax.Precision.HIGHEST)
        if bias:
            y = y+p[key+'.bias']
        return y

    def forward(p, x, collect=False, trace=False, steps=None, time_params=False, margins=False, events=False):
        nt = t if steps is None else steps
        track_linear = collect or time_params
        x = x.astype(jnp.float32)
        peak = jnp.max(jnp.abs(x), axis=1, keepdims=True)
        divisor = jnp.where(peak > 0, peak, jnp.ones_like(peak))
        amplitude = jax.lax.stop_gradient(jnp.maximum(
            peak*jnp.sqrt(jnp.sum((x/divisor)**2, axis=1, keepdims=True)/(INPUT_DIM//2)), eps))
        x = x/amplitude
        p0 = jax.tree.map(lambda v: v[0], p) if time_params else p
        cur0 = linear(x, p0, 'input_layer')
        if dense:
            hidden = [jax.nn.relu(cur0)]
            for j in range(h-1):
                hidden.append(jax.nn.relu(linear(hidden[-1], p0, f'hidden_layers.{j}')))
            normalized_channel = linear(hidden[-1], p0, 'output_layer').astype(jnp.float32)
            physical = normalized_channel*amplitude
            out = dict(pred=physical, pred_physical=physical,
                       pred_normalized=normalized_channel,
                       pred_linear=physical, pred_linear_normalized=normalized_channel,
                       input_scale=amplitude)
            if collect:
                for j, activation in enumerate(hidden, 1):
                    out[f'activation_h{j}'] = jax.lax.stop_gradient(activation.astype(jnp.float32))
                    out[f'h{j}_active_fraction'] = jax.lax.stop_gradient(jnp.mean(activation > 0, axis=1))
            return out
        zeros = tuple(jnp.zeros((len(x), w), x.dtype) for w in widths)
        out0 = jnp.zeros((len(x), TARGET_DIM), x.dtype)

        def tick(state, ti):
            u, quadrature, counts, uo, so, linear_code = state
            us, vs, ns, zs, margin_values = [], [], [], [], []
            weights = jax.tree.map(lambda v: v[ti], p) if time_params else p
            cur = linear(x, weights, 'input_layer') if time_params else cur0
            for j in range(h):
                if j:
                    cur = linear(zs[-1], weights, f'hidden_layers.{j-1}')
                if neuron == 'RF':
                    pre = rho*(math.cos(omega)*u[j]-math.sin(omega)*quadrature[j])+cur
                    vs.append(rho*(math.sin(omega)*u[j]+math.cos(omega)*quadrature[j]))
                else:
                    pre = rho*u[j] + cur
                z = spike(pre-th)
                reset = jax.lax.stop_gradient(z) if detach else z
                us.append(pre*(1-reset) if reset_mode == 'hard' else pre-th*reset)
                ns.append(counts[j]+z)
                zs.append(z)
                if trace and margins:
                    margin_values.append((pre-th)/th)
            output_current = linear(zs[-1], weights, 'output_layer', False)
            pre = uo + output_current
            z = spike(pre-th)
            reset = jax.lax.stop_gradient(z) if detach else z
            state = (tuple(us), tuple(vs), tuple(ns), pre-th*reset, so+z,
                     linear_code+output_current/th if track_linear else linear_code)
            traces = dict(s=pack_layers(zs), hybrid=jax.lax.stop_gradient(pack_layers([n+u for n, u in zip(ns, us)]))) if trace else ({} if events else None)
            if trace:
                traces.update(output_s=jax.lax.stop_gradient(z),
                              output_hybrid=jax.lax.stop_gradient(state[4]+state[3]/th))
            if trace and margins:
                traces.update(margin=pack_layers(margin_values), output_margin=(pre-th)/th)
            if events:
                traces.update(spike_counts=jnp.stack([jnp.sum(jax.lax.stop_gradient(value), axis=1, dtype=jnp.int32)
                                                      for value in zs], axis=1),
                              output_spike_counts=jnp.sum(jax.lax.stop_gradient(z), axis=1, dtype=jnp.int32))
            return state, traces

        (u, quadrature, counts, uo, so, linear_code), traces = jax.lax.scan(
            tick, (zeros, zeros if neuron == 'RF' else (), zeros, out0, out0, out0), jnp.arange(nt))
        readout_c = so.astype(jnp.float32)+uo.astype(jnp.float32)/th
        normalized_channel = decode(readout_c).astype(jnp.float32)
        linear_normalized = decode(linear_code if track_linear else readout_c).astype(jnp.float32)
        physical = normalized_channel*amplitude
        linear_physical = linear_normalized*amplitude
        out = dict(pred=physical, pred_physical=physical,
                   pred_normalized=normalized_channel,
                   pred_linear=linear_physical, pred_linear_normalized=linear_normalized,
                   input_scale=amplitude,
                   out_fr=jax.lax.stop_gradient(so.mean(1)/nt))
        for j in range(h):
            k = f'h{j+1}'
            fr = jax.lax.stop_gradient(counts[j]/nt)
            out[k+'_fr'] = fr.mean(1)
            if collect:
                out['count_'+k], out['fr_'+k] = counts[j], fr
                out['hybrid_'+k] = jax.lax.stop_gradient(counts[j]+u[j])
                if neuron == 'RF':
                    out['quadrature_'+k] = jax.lax.stop_gradient(quadrature[j])
        if collect:
            out['counts'] = counts[-1]
            out['out_counts'] = so
            out['out_membrane'] = jax.lax.stop_gradient(uo)
            out['out_hybrid'] = jax.lax.stop_gradient(readout_c)
            out['out_linear'] = jax.lax.stop_gradient(linear_code)
        if events:
            out['spike_counts'] = traces['spike_counts'].transpose(1, 0, 2)
            out['output_spike_counts'] = traces['output_spike_counts'].transpose(1, 0)
        if trace:
            out['trace_output_s'] = traces['output_s'].transpose(1, 0, 2)
            out['trace_output_hybrid'] = traces['output_hybrid'].transpose(1, 0, 2)
            out['trace_s'] = traces['s'].transpose(2, 1, 0, 3)
            out['trace_hybrid'] = traces['hybrid'].transpose(2, 1, 0, 3)
            if margins:
                out['trace_margin'] = traces['margin'].transpose(2, 1, 0, 3)
                out['output_margin'] = traces['output_margin'].transpose(1, 0, 2)
        return out

    keys = () if dense else tuple(f'h{j+1}_fr' for j in range(h)) + ('out_fr',)

    def metrics(out, y, mask):
        if y.shape[1] != TARGET_DIM:
            raise ValueError(f'Channel target must have {TARGET_DIM} coordinates')
        err, normalized, power = sample_energies(
            out['pred_physical'], out['pred_normalized'], out['input_scale'], y, mask)
        return jnp.stack([mask.sum(), (err*mask).sum(), (err**2*mask).sum(),
                          (normalized*mask).sum(), (normalized**2*mask).sum(),
                          (power*mask).sum(),
                          *[(out[k]*mask).sum() for k in keys]])

    def loss(p, x, y, mask):
        vals = metrics(forward(p, x), y, mask)
        return jnp.where(vals[5] > 0, vals[1]/vals[5], jnp.nan), vals

    grad = jax.value_and_grad(loss, has_aux=True)

    def time_loss(p, x, y, mask):
        vals = metrics(forward(p, x, time_params=True), y, mask)
        return jnp.where(vals[5] > 0, vals[1]/vals[5], jnp.nan)

    def time_grad(p, x, y, mask):
        timed = jax.tree.map(lambda v: jnp.broadcast_to(v, (t, *v.shape)), p)
        return jax.grad(time_loss)(timed, x, y, mask)

    def linear_time_loss(p, x, y, mask):
        out = forward(p, x, time_params=True)
        active = mask[:, None] > 0
        residual = jnp.where(active, out['pred_linear']-y, 0.)
        target = jnp.where(active, y, 0.)
        error = jnp.sum(residual*residual)
        power = jnp.sum(target*target)
        return jnp.where(power > 0, error/power, jnp.nan)

    def readout_grads(p, x, y, mask):
        timed = jax.tree.map(lambda v: jnp.broadcast_to(v, (t, *v.shape)), p)
        return time_grad(p, x, y, mask), jax.grad(linear_time_loss)(timed, x, y, mask)

    def snapshot(p, x, y, mask):
        (_, _), grads = grad(p, x, y, mask)
        return grad_summary(p, grads, time_grad(p, x, y, mask), p, h, jnp)

    def batch(state, x, y, mask, lr, measure=False):
        before = state['params']
        (loss, vals), grads = grad(state['params'], x, y, mask)
        ok = jnp.isfinite(loss)
        for g in jax.tree.leaves(grads):
            ok = ok & jnp.isfinite(g).all()

        def update(state):
            step = state['step']+1
            m = jax.tree.map(lambda m, g: .9*m+.1*g, state['m'], grads)
            v = jax.tree.map(lambda v, g: .999*v+.001*g*g, state['v'], grads)
            p = jax.tree.map(lambda p, m, v: p*(1-lr*wd)-lr*(m/(1-.9**step))/
                             (jnp.sqrt(v/(1-.999**step))+1e-8), state['params'], m, v)
            return dict(params=p, m=m, v=v, step=step)

        state = jax.lax.cond(ok, update, lambda state: state, state)
        vals = jnp.concatenate((vals, jnp.asarray([~ok], jnp.float32)))
        if measure:
            report = grad_summary(before, grads, time_grad(before, x, y, mask), state['params'], h, jnp)
            return state, vals, report
        return state, vals

    def train(state, x, y, ids, masks, lr):
        def run(carry, data):
            state, total = carry
            ids, mask = data
            state, vals = batch(state, x[ids], y[ids], mask, lr)
            return (state, total+vals), None
        (state, total), _ = jax.lax.scan(run, (state, jnp.zeros(7+len(keys))), (ids, masks))
        return state, total

    def evaluate(p, x, y, ids, masks):
        def run(total, data):
            ids, mask = data
            return total+metrics(forward(p, x[ids]), y[ids], mask), None
        return jax.lax.scan(run, jnp.zeros(6+len(keys)), (ids, masks))[0]

    return dict(forward=jax.jit(forward, static_argnames=('collect', 'trace', 'steps', 'time_params', 'margins', 'events')),
                grad=jax.jit(grad), batch=jax.jit(batch), train=jax.jit(train, donate_argnums=(0,)),
                measured=jax.jit(lambda *args: batch(*args, measure=True), donate_argnums=(0,)),
                snapshot=jax.jit(snapshot), readout_grads=jax.jit(readout_grads), eval=jax.jit(evaluate))


def initial_parameters(c, spec):
    """Glorot initialization with the original gain for each layer and readout."""
    widths = (INPUT_DIM, *spec.widths, spec.output_dim)
    names = ['input_layer', *(f'hidden_layers.{i}' for i in range(spec.h-1)), 'output_layer']
    keys = jax.random.split(jax.random.PRNGKey(model_seed(c, spec)), len(names))
    params = {}
    for name, fan_in, fan_out, key in zip(names, widths, widths[1:], keys):
        output = name == 'output_layer'
        if spec.is_dnn:
            gain = 1.0 if output else math.sqrt(2)
        else:
            gain = 0.1 if output else 1.5
        bound = gain * math.sqrt(6 / (fan_in + fan_out))
        params[name+'.weight'] = jax.random.uniform(
            key, (fan_out, fan_in), jnp.float32, minval=-bound, maxval=bound)
        if spec.is_dnn or not output:
            params[name+'.bias'] = jnp.zeros(fan_out, jnp.float32)
    return params


class JaxNet:
    def __init__(self, c, s, weights=None):
        self.c, self.s, self.dev = c, s, jax_device(c.device)
        bias, scale = (np.zeros(TARGET_DIM), np.ones(TARGET_DIM)) if s.is_dnn else readout_arrays(c, s)
        self.ops = jax_ops(s.widths, s.t, c.threshold, c.alpha, c.detach_reset, s.rho, c.wd, c.eps,
                           tuple(map(float, bias)), tuple(map(float, scale)), s.is_dnn,
                           s.neuron, s.effective_omega(c), s.reset_mode)
        with jax.default_device(self.dev):
            if weights is None:
                self.p = initial_parameters(c, s)
            else:
                self.p = self.put({k: np.asarray(v, dtype=np.float32) for k, v in weights.items()})
        self.opt = None

    def put(self, x):
        return jax.device_put(x, self.dev)

    def state_dict(self):
        return jax.device_get(self.p)

    def init_opt(self):
        self.opt = dict(params=self.p, step=self.put(np.int32(0)),
                        m=jax.tree.map(jnp.zeros_like, self.p), v=jax.tree.map(jnp.zeros_like, self.p))

    def checkpoint_state(self):
        """Transfer parameters and optimizer slots together with one sync."""
        saved = jax.device_get(dict(
            state=self.p,
            optimizer={k: v for k, v in self.opt.items() if k != 'params'}))
        return saved['state'], saved['optimizer']

    def load_opt(self, saved):
        if not isinstance(saved, dict) or set(saved) != {'step', 'm', 'v'}:
            raise ValueError('Invalid optimizer state; choose a new --out')
        self.opt = dict(params=self.p, **self.put({k: saved[k] for k in ('step', 'm', 'v')}))

    def epoch(self, data, bs, lr=None, *, shuffle_key=None, measure=False):
        x, y = data.on_device(self.dev)
        n = len(data)
        size = math.ceil(n/bs)*bs
        with jax.default_device(self.dev):
            order = jnp.arange(n, dtype=jnp.int32)
            if lr is not None:
                order = jax.random.permutation(shuffle_key, order)
            ids = jnp.pad(order, (0, size-n)).reshape(-1, bs)
            masks = (jnp.arange(size) < n).astype(jnp.float32).reshape(-1, bs)
        if lr is not None:
            rate = self.put(np.float32(lr))
            if measure:
                self.opt, vals, report = self.ops['measured'](self.opt, x[ids[0]], y[ids[0]], masks[0], rate)
                applied = vals[-1] == 0
                if len(ids) > 1:
                    self.opt, tail = self.ops['train'](self.opt, x, y, ids[1:], masks[1:], rate)
                    vals = vals + tail
            else:
                self.opt, vals = self.ops['train'](self.opt, x, y, ids, masks, rate)
            self.p = self.opt['params']
        else:
            vals = self.ops['eval'](self.p, x, y, ids, masks)
        # Synchronize once after the full epoch.  In particular, do not block
        # on the measured first batch before launching the remaining batches.
        if lr is not None and measure:
            vals, report, applied = jax.device_get((vals, report, applied))
            self.measure = (report, min(n, bs), bool(applied))
        else:
            vals = jax.device_get(vals)
        vals = np.asarray(vals, dtype=np.float64)
        if not np.isfinite(vals).all():
            raise FloatingPointError('Nonfinite JAX metrics')
        n, total, sq, normalized_total, normalized_sq, target_sum = map(float, vals[:6])
        mean, normalized_mean = total/n, normalized_total/n
        return dict(n=int(n), mse=mean, db=db(mean), err_sum=total, err_sq=sq,
                    normalized_mse=normalized_mean, normalized_db=db(normalized_mean),
                    normalized_err_sum=normalized_total, normalized_err_sq=normalized_sq,
                    err_std=math.sqrt(max(sq/n-mean**2, 0)), skip=int(vals[-1]) if lr is not None else 0,
                    **nmse_stats(total, target_sum, int(n)),
                    **{k: float(vals[6+i]/n) for i, k in enumerate(diag(self.s))})

    def infer(self, x, collect=True, trace=False, steps=None, margins=False, events=False):
        n, bs = len(x), self.c.tbs
        if not 0 < n <= bs or (steps is not None and steps <= 0):
            raise ValueError('Invalid inference batch/steps')
        x = self.put(x)
        if n < bs:
            x = jnp.pad(x, ((0, bs-n), (0, 0)))
        out = self.ops['forward'](self.p, x, collect=collect, trace=trace, steps=steps, margins=margins, events=events)
        return {k: v[:n] for k, v in out.items()}


def load_net(c: Cfg, s: Spec, bp: Path):
    ckpt = checked_ckpt(c, s, bp)
    return JaxNet(c, s, ckpt['state']), ckpt


def set_device(c: Cfg) -> None:
    dev = jax_device(c.device)
    c.device = 'cpu' if dev.platform == 'cpu' else f'cuda:{dev.id}'
    print(f'JAX | {dev} | FP32 | jit + scan', flush=True)


# Analysis

def fit(c: Cfg, s: Spec, data: tuple[Data, Data] | None, ds: Rows,
        force: bool = False, eval_only: bool = False) -> Path:
    p = folder(c, s)
    bp, lp = p/'best.npz', p/'last.npz'
    compat, sig = net_sig(c, s), train_sig(c, s, ds)
    completed, completion = verified_training_checkpoint(c, s, sig)
    if completed is not None and not force:
        print(f'[{s.storage_name}] completed ({completion}); inference only',
              flush=True)
        return completed
    if eval_only:
        raise FileNotFoundError(
            f'No normally completed checkpoint for {s.storage_name}: {completion}')
    if data is None:
        raise ValueError('Training data missing')
    restart_reason = 'forced restart' if force and completed is not None else completion
    retired = [path for path in (p, c.paths.models/'readout'/s.storage_name)
               if path.exists()]
    if retired:
        print(f'[{s.storage_name}] incomplete ({restart_reason}); '
              'archive and restart=epoch0', flush=True)
        archive_stats(c, retired)
    else:
        print(f'[{s.storage_name}] new training; start=epoch0', flush=True)
    training, validation = data
    p.mkdir(parents=True, exist_ok=True)
    net = JaxNet(c, s)
    shuffle_key = jax.device_put(jax.random.PRNGKey(c.seed+101), net.dev)
    net.init_opt()
    wait, best_ep, best_val, history = 0, 0, float('inf'), []
    epoch_output = np.array(jax.device_get(net.p['output_layer.weight']), copy=True)
    common = dict(compatibility_signature=compat, training_signature=sig,
                  run_settings=asdict(c),
                  run_environment=dict(backend='jax', jax_version=jax.__version__, device=c.device,
                                       initialization='jax_glorot_uniform', shuffle='jax_permutation'))
    for ep in range(1, c.epochs+1):
        started = time.perf_counter()
        progress = 0.0 if c.epochs <= 1 else (ep-1)/(c.epochs-1)
        low = min(c.min_lr, c.lr)
        lr = low + 0.5*(c.lr-low)*(1.0+math.cos(math.pi*progress))
        shuffle_key, epoch_key = jax.random.split(shuffle_key)
        a = net.epoch(training, c.bs, lr, shuffle_key=epoch_key, measure=True)
        train_fixed, b = net.epoch(training, c.ebs), net.epoch(validation, c.ebs)
        save_training_measure(c, s, ep, net.measure)
        if a['skip'] >= math.ceil(len(training)/c.bs):
            raise FloatingPointError(f'{s.name}: all steps skipped; check the input data and learning rate')
        improved = b['nmse'] < best_val
        if improved:
            best_val, best_ep, wait = float(b['nmse']), ep, 0
        else:
            wait += 1
        weights, optimizer_state = net.checkpoint_state()
        save_epoch_output_update(c, s, ep, epoch_output, weights['output_layer.weight'], len(training))
        epoch_output = weights['output_layer.weight'].copy()
        if improved:
            save_checkpoint(bp, dict(**common, epoch=ep, state=weights, validation_mse=float(b['mse']),
                             validation_nmse=best_val, validation_loss=best_val,
                             completed=False))
        r = dict(ep=ep, tr=train_fixed['nmse'], tr_db=train_fixed['nmse_db'], va=b['nmse'], va_db=b['nmse_db'], matched=True,
                 tr_nmse=train_fixed['nmse'], va_nmse=b['nmse'],
                 tr_loss=train_fixed['nmse'], va_loss=b['nmse'], best_metric='nmse',
                 best_ep=best_ep, best=best_val,
                 skip=a['skip'], sec=time.perf_counter()-started)
        r.update({f'{prefix}_{k}': v[k] for prefix, v in [('tr', train_fixed), ('va', b)] for k in diag(s)})
        history.append(r)
        write_csv(csv_path(c, 'train', s), history)
        save_checkpoint(lp, dict(**common, epoch=ep, state=weights,
                        optimizer=optimizer_state,
                        wait=wait, best_epoch=best_ep, best_loss=best_val,
                        history=history, rng=dict(shuffle_key=jax.device_get(shuffle_key))))
        print(f'[{s.storage_name} {ep}/{c.epochs}] train-NMSE={r["tr_nmse"]:.4g} val-NMSE={b["nmse"]:.4g} '
              f'best={best_ep} skip={a["skip"]}', flush=True)
        if wait >= c.patience:
            print(f'[{s.storage_name}] stop={ep}', flush=True)
            break
    if not bp.is_file():
        raise RuntimeError(f'{s.name}: no best checkpoint')
    final_epoch = int(history[-1]['ep']) if history else 0
    early_stopped = wait >= c.patience
    if not (early_stopped or final_epoch == c.epochs):
        raise RuntimeError(
            f'{s.name}: training loop ended abnormally at epoch {final_epoch}; '
            'the next run will restart from epoch0')
    completion_reason = 'early-stop' if early_stopped else 'max-epochs'
    last = load_checkpoint(lp)
    last.update(completed=True, completion_reason=completion_reason,
                final_epoch=final_epoch, final_wait=wait,
                executed_epochs=len(history))
    save_checkpoint(lp, last)
    best = load_checkpoint(bp)
    best.update(completed=True, executed_epochs=len(history), run_settings=asdict(c),
                run_environment=common['run_environment'],
                completion_reason=completion_reason,
                final_epoch=final_epoch, final_wait=wait)
    save_checkpoint(bp, best)
    write_csv(csv_path(c, 'train', s), history)
    return bp


def qam64_bits(pred: np.ndarray, mapping: np.ndarray) -> np.ndarray:
    """Hard-demodulate equalized physical DATA tones with the saved mapping."""
    pred = np.asarray(pred)
    if pred.ndim != 2 or pred.shape[1] != TARGET_DIM or not np.isfinite(pred).all():
        raise ValueError('BER requires finite physical [N,104] predictions')
    symbols = pred[:, DATA_INDICES] + 1j*pred[:, NUM_SYMBOLS+DATA_INDICES]
    points = mapping[:, 0] + 1j*mapping[:, 1]
    nearest = np.abs(symbols[..., None]-points).argmin(axis=-1)
    return mapping[nearest, 2:].astype(np.uint8).reshape(len(pred), -1)


def received_active_symbols(x: np.ndarray) -> np.ndarray:
    """Demodulate useful DATA samples to the dataset's 52-tone FFT order."""
    x = np.asarray(x, np.float64)
    if x.ndim != 2 or x.shape[1] != INPUT_DIM or not np.isfinite(x).all():
        raise ValueError(f'DATA demodulation requires finite [N,{INPUT_DIM}] input')
    time = x[:, :64] + 1j*x[:, 64:]
    spectrum = np.fft.fftshift(np.fft.fft(time, axis=1), axes=1)
    return spectrum[:, ACTIVE_FREQUENCIES+32] * OFDM_FFT_SCALE


def equalize_with_channel(x: np.ndarray, channel: np.ndarray) -> np.ndarray:
    """ZF-equalize DATA with H_hat and return packed [Re(S52), Im(S52)]."""
    channel = np.asarray(channel, np.float64)
    if channel.ndim != 2 or channel.shape[1] != TARGET_DIM or not np.isfinite(channel).all():
        raise ValueError(f'Channel equalization requires finite [N,{TARGET_DIM}] H estimates')
    h = channel[:, :NUM_SYMBOLS] + 1j*channel[:, NUM_SYMBOLS:]
    received = received_active_symbols(x)
    if received.shape != h.shape:
        raise ValueError('DATA/channel row mismatch during equalization')
    # A tiny floor only defines the pathological H_hat=0 case; away from zero
    # this is the ordinary SISO ZF expression conj(H_hat)/|H_hat|^2.
    power = np.maximum(np.real(h*np.conj(h)), np.finfo(np.float64).tiny)
    symbols = received*np.conj(h)/power
    if not np.isfinite(symbols).all():
        raise FloatingPointError('Nonfinite channel-equalized DATA symbols')
    return np.concatenate((symbols.real, symbols.imag), axis=1)


def ber_setup(c: Cfg) -> Row:
    info_path = c.ber_data/'dataset_info.json'
    info = read_json(info_path)
    expected = dict(label_mode='channel', target_is_channel=True,
                    target_is_spike_count=False, ber_tx_qam_saved=True,
                    modulation_order=64, num_data_symbols=1, input_columns=INPUT_DIM,
                    target_columns=TARGET_DIM, bits_per_row=len(DATA_INDICES)*6,
                    bits_per_data_subcarrier=6, prediction_layout_for_ber='[Re(H_active52),Im(H_active52)]')
    if any(info.get(k) != v for k, v in expected.items()):
        raise ValueError('Unsupported channel BER dataset schema or dimensions')
    for key, values in [('active_frequency_indices', ACTIVE_FREQUENCIES),
                        ('data_active_indices_python', DATA_INDICES),
                        ('pilot_active_indices_python', PILOT_INDICES)]:
        if not np.array_equal(info.get(key), values):
            raise ValueError(f'BER tone order mismatch: {key}')
    map_path = c.ber_data/info['constellation_mapping_file']
    with map_path.open(encoding='utf-8-sig', newline='') as f:
        if next(csv.reader(f)) != ['real', 'imag', *[f'b{i}' for i in range(6)]]:
            raise ValueError('Expected mapping columns real,imag,b0,...,b5')
    mapping = np.loadtxt(map_path, delimiter=',', skiprows=1, ndmin=2)
    if (mapping.shape != (64, 8) or not np.isfinite(mapping).all()
            or not np.isin(mapping[:, 2:], (0, 1)).all()
            or len(np.unique(mapping[:, :2], axis=0)) != 64
            or len(np.unique(mapping[:, 2:], axis=0)) != 64):
        raise ValueError('BER mapping must contain 64 unique points and binary six-bit labels')
    conditions = [(ch, snr, xp, yp,
                   xp.with_name(xp.name.replace('ber_x_', 'ber_tx_', 1)),
                   xp.with_name(xp.name.replace('ber_x_', 'ber_bits_', 1)))
                  for ch, snr, xp, yp in tests(c, 'ber', c.ber_data)]
    paths = [info_path, map_path, *(p for row in conditions for p in row[2:])]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing channel BER files: {missing[:3]}')
    files = [stamp(p) for p in paths]
    return dict(info=info, mapping=mapping, conditions=conditions, paths=paths,
                files=files, data=digest(files))


def ber_eval(c: Cfg, s: Spec, bp: Path, cache: Cache, setup: Row,
             retest: bool = False) -> Rows:
    if [stamp(p) for p in setup['paths']] != setup['files']:
        raise RuntimeError('BER dataset changed after its inputs were checked')
    path, status = csv_path(c, 'ber', s), folder(c, s)/'ber'
    sig = eval_sig(c, s, bp, setup['files']) | dict(limit=c.max_ber, batch_size=c.tbs)
    old = read_status(c, status)
    if (not retest and old.get('done') and old.get('sig') == sig and path.is_file()
            and old.get('file') == stamp(path)):
        print(f'[{s.storage_name}] reuse BER', flush=True)
        return read_csv(path)
    forget_status(c, status)
    net, _ = load_net(c, s, bp)
    mapping, rows = setup['mapping'], []
    weights = 2**np.arange(5, -1, -1)
    points = np.empty((64, 2))
    points[mapping[:, 2:].astype(int)@weights] = mapping[:, :2]
    expected_n = int(setup['info']['ber_rows_per_condition'])
    if c.max_ber is not None:
        expected_n = min(expected_n, c.max_ber)
    for i, (ch, snr, xp, yp, tx_path, bits_path) in enumerate(setup['conditions'], 1):
        x, y, tx, bits = [cache.load(p, cols, c.max_ber) for p, cols in
                          ((xp, INPUT_DIM), (yp, TARGET_DIM), (tx_path, TARGET_DIM),
                           (bits_path, len(DATA_INDICES)*6))]
        if not len(x) == len(y) == len(tx) == len(bits) == expected_n or not np.isin(bits, (0, 1)).all():
            raise ValueError(f'{bits_path}: expected {expected_n} aligned rows and binary DATA bits')
        bits = bits.astype(np.uint8)
        target = np.stack((tx[:, DATA_INDICES], tx[:, NUM_SYMBOLS+DATA_INDICES]), axis=-1)
        if not np.allclose(points[bits.reshape(len(bits), -1, 6)@weights], target, rtol=0, atol=1e-6):
            raise ValueError(f'{bits_path}: bit labels do not map to the saved ber_tx QAM symbols')
        errors = 0
        for start in range(0, len(x), c.tbs):
            batch_x = x[start:start+c.tbs]
            out = net.infer(batch_x, collect=False)
            h_hat = np.asarray(out['pred_physical'])
            equalized = equalize_with_channel(batch_x, h_hat)
            decoded = qam64_bits(equalized, mapping)
            errors += int(np.count_nonzero(decoded != bits[start:start+c.tbs]))
        rows.append(dict(model=s.name, ch=ch, snr=snr, n=len(x), bit_errors=errors,
                         bit_count=bits.size, ber=errors/bits.size))
        if i == 1 or i % len(SNRS) == 0:
            print(f'[{s.storage_name} BER {i}/{N_TEST_CONDITIONS}] {ch} {snr:+d} BER={errors/bits.size:.7g} '
                  f'({errors}/{bits.size} DATA bits)', flush=True)
    if stamp(bp) != sig['ckpt'] or [stamp(p) for p in setup['paths']] != setup['files']:
        raise RuntimeError('Checkpoint or BER dataset changed during evaluation')
    write_csv(path, rows)
    write_status(c, status, dict(done=True, sig=sig, file=stamp(path)))
    return rows


def test_condition(c: Cfg, net: JaxNet, x: np.ndarray, y: np.ndarray,
                   event_store: list | None = None) -> tuple[Row, list[Moments]]:
    target_sum = float(np.square(y.astype(np.float64)).sum()/NUM_SYMBOLS)
    data = Data(x, y)
    meter = Meter(net.s, c)
    ms = moments(net.s)
    for start in range(0, len(data), c.tbs):
        batch = slice(start, start+c.tbs)
        predictions = net.infer(data.x[batch], collect=True, events=not net.s.is_dnn)
        energies = sample_energies(predictions['pred_physical'], predictions['pred_normalized'],
                                  predictions['input_scale'], net.put(data.y[batch]))
        out, energies = jax.device_get((predictions, energies))
        meter.update(out, energies)
        if event_store is not None and not net.s.is_dnn:
            event_store.append((out['spike_counts'], out['output_spike_counts']))
        for i, m in enumerate(ms):
            k = f'h{i+1}'
            m.update(out[f'hybrid_{k}'], out[f'count_{k}'])
    return meter.result() | nmse_stats(meter.sum, target_sum, meter.n), ms


def test(c: Cfg, s: Spec, bp: Path, cache: Cache, ds: Rows, retest: bool = False) -> None:
    p = folder(c, s)
    sig = eval_sig(c, s, bp, ds)
    required = ((csv_path(c, 'test', s),) if s.is_dnn else
                (csv_path(c, 'test', s), csv_path(c, 'activity', s), p/'nodes.npz'))
    if not retest and has_status(c, p/'eval.json'):
        old = read_status(c, p/'eval.json')
        if (old.get('done') and old.get('sig') == sig
                and all(k.is_file() for k in required)
                and (s.is_dnn or test_statistics_valid(c, s))):
            print(f'[{s.storage_name}] reuse test', flush=True)
            test_performance(c, s)
            return
    forget_status(c, p/'eval.json')
    net, ckpt = load_net(c, s, bp)
    by_snr = {snr: moments(s) for snr in SNRS}
    by_ch = {ch: moments(s) for ch in CHANNELS}
    all_ms = moments(s)
    perf, acts, arrays = [], [], {}
    event_counts, event_outputs, event_offsets, event_channels, event_snrs = [], [], [0], [], []
    counts = np.zeros((len(CHANNELS), len(SNRS)), dtype=np.int64)
    for i, (ch, snr, xp, yp) in enumerate(tests(c), 1):
        x, y = condition_data(c, cache, ch, snr, xp, yp)
        event_store = [] if not s.is_dnn else None
        r, ms = test_condition(c, net, x, y, event_store=event_store)
        perf.append(dict(ch=ch, snr=snr, **r))
        if not s.is_dnn:
            hidden = np.concatenate([batch[0] for batch in event_store], axis=0)
            output = np.concatenate([batch[1] for batch in event_store], axis=0)
            event_counts.append(hidden)
            event_outputs.append(output)
            event_offsets.append(event_offsets[-1]+len(hidden))
            event_channels.append(ch)
            event_snrs.append(snr)
            acts.extend(act_rows(ms, ch, snr))
        ci, si = CHANNELS.index(ch), SNRS.index(snr)
        counts[ci, si] = r['n']
        for j, m in enumerate(ms):
            for group in (by_snr[snr], by_ch[ch], all_ms):
                group[j].merge(m)
            a = m.arrays()
            for k, v in a.items():
                if k not in arrays:
                    # NaN padding is not a neuron and must never enter reductions.
                    arrays[k] = np.full((s.h, len(CHANNELS), len(SNRS), s.max_width), np.nan)
                arrays[k][j, ci, si, :s.widths[j]] = v
        if i == 1 or i % len(SNRS) == 0:
            print(f'[{s.storage_name} test {i}/{N_TEST_CONDITIONS}] '
                  f'{ch} {snr:+d} nmse={r["nmse"]:.4g}', flush=True)
    write_csv(csv_path(c, 'test', s), perf)
    if not s.is_dnn:
        test_files = ['test.csv', 'activity.csv', 'nodes.npz']
        for snr in SNRS:
            acts.extend(act_rows(by_snr[snr], snr=snr))
        for ch in CHANNELS:
            acts.extend(act_rows(by_ch[ch], ch=ch))
        acts.extend(act_rows(all_ms))
        write_csv(csv_path(c, 'activity', s), acts)
        np.savez_compressed(p/'nodes.npz', **arrays, n=counts, ch=np.asarray(CHANNELS), snr=np.asarray(SNRS),
                            t=np.asarray(s.t), hybrid_steps=np.asarray(s.t), layer_widths=np.asarray(s.widths))
        write_status(c, p/'test_statistics.json',
                     dict(done=True, sig=sig, checkpoint=stamp(bp), files=test_files,
                          source='test inference; plotting reads these files without model replay'))
        print(f'[{s.storage_name}] saved test statistics: {", ".join(test_files)}', flush=True)
    write_status(c, p/'eval.json', dict(
        done=True, sig=sig, ep=ckpt['epoch'], val=ckpt['validation_nmse'],
        plot_statistics=[] if s.is_dnn else test_files))
    if not s.is_dnn:
        persist_event_counts(c, s, event_counts, event_outputs, event_offsets, event_channels, event_snrs)
    del net, arrays
    gc.collect()


def measure_rows(s: Spec, report, n: int, ep: int, split: str) -> tuple[Rows, Rows]:
    layers, times = report
    lr, tr = [], []
    for j, layer in enumerate(layer_names(s.h)):
        meta = dict(epoch=ep, split=split, batch=0, n=n, layer=layer)
        lr.append(dict(**meta, **{k: float(v) for k, v in zip(GRAD_KEYS, layers[j])}))
        for t, values in enumerate(times[j], 1):
            tr.append(dict(**meta, step=t, **{k: float(v) for k, v in zip(TIME_KEYS, values)}))
    return lr, tr


def save_training_measure(c: Cfg, s: Spec, ep: int, measure) -> None:
    report, n, applied = measure
    layers, _ = measure_rows(s, report, n, ep, 'train')
    updates = [{k: r[k] for k in ('epoch', 'split', 'batch', 'n', 'layer', 'weight_l2', 'update_l2',
                                 'update_rel', 'descent_cos')} | dict(applied=applied) for r in layers]
    gradients = [{k: v for k, v in r.items() if k not in ('update_l2', 'update_rel', 'descent_cos')} for r in layers]
    for name, rows in [('gradients_train', gradients), ('updates', updates)]:
        target = csv_path(c, name, s)
        old = [r for r in read_csv(target) if int(r['epoch']) < ep] if target.is_file() else []
        write_csv(target, old+rows)


def save_epoch_output_update(c: Cfg, s: Spec, ep: int, before: np.ndarray, after: np.ndarray, n: int) -> None:
    """Record the real output-weight displacement across the complete epoch."""
    before = np.asarray(before, dtype=np.float64)
    after = np.asarray(after, dtype=np.float64)
    if before.shape != after.shape or before.shape != (s.output_dim, s.last_width):
        raise ValueError(f'{s.storage_name}: invalid epoch output-weight shapes')
    weight_l2 = float(np.linalg.norm(before))
    update_l2 = float(np.linalg.norm(after-before))
    row = dict(epoch=ep, split='train', batch='full_epoch', n=n, layer='output',
               weight_l2=weight_l2, update_l2=update_l2,
               update_rel=update_l2/max(weight_l2, 1e-30), applied=True)
    target = csv_path(c, 'updates_epoch', s)
    old = [r for r in read_csv(target) if int(r['epoch']) < ep] if target.is_file() else []
    write_csv(target, old+[row])


# Reports


def event_signature(c: Cfg, s: Spec) -> Row:
    report = read_status(c, folder(c, s)/'eval.json')
    return dict(evaluation=digest(report.get('sig', {})),
                checkpoint=stamp(require_completed_checkpoint(c, s)), network=digest(net_sig(c, s)), ac_lanes=P_AC)


def event_cache_valid(c: Cfg, s: Spec) -> bool:
    if s.is_dnn:
        return False
    saved = read_status(c, folder(c, s)/'event_costs.json')
    if not saved.get('done') or saved.get('sig') != event_signature(c, s):
        return False
    files = saved.get('files', {})
    expected = ('spike_counts.npz', 'event_costs.csv')
    return set(files) == set(expected) and all(
        (folder(c, s)/name).is_file() and stamp(folder(c, s)/name) == files[name] for name in expected)


def saved_event_rows(c: Cfg, s: Spec) -> dict[tuple[str, int], Row]:
    if not event_cache_valid(c, s):
        return {}
    rows = [row for row in read_csv(csv_path(c, 'event_costs', s))
            if int(row['snr']) in SNRS]
    result = {(str(r['ch']), int(r['snr'])): r for r in rows}
    if len(result) != len(rows) or set(result) != {(ch, snr) for ch in CHANNELS for snr in SNRS}:
        raise ValueError(f'{s.name}: incomplete event count grid')
    if any(any(row.get(key) in (None, '') for key in EVENT_SUM_KEYS) for row in rows):
        # Reuse validated raw spikes when an older CSV lacks group/active-step
        # counters. Timing changes never require replaying a network forward pass.
        with np.load(folder(c, s)/'spike_counts.npz', allow_pickle=False) as saved:
            offsets = saved['offsets']
            for i, (ch, snr) in enumerate(zip(saved['ch'], saved['snr'])):
                key = (str(ch), int(snr))
                if key not in result:
                    continue
                row = result[key]
                counts = saved['counts'][offsets[i]:offsets[i+1]]
                if len(counts) != int(row['n']):
                    raise ValueError(f'{s.name}: compact event/performance sample counts differ')
                row.update(event_cost_totals(s, counts))
    return result


def persist_event_counts(c: Cfg, s: Spec, counts: list[np.ndarray], outputs: list[np.ndarray],
                         offsets: list[int], channels: list[str], snrs: list[int]) -> None:
    """Store compact counts with a signature tied to the completed evaluation."""
    expected = {(ch, snr) for ch in CHANNELS for snr in SNRS}
    if (len(counts) != len(outputs) or len(counts) != len(channels) or len(counts) != len(snrs)
            or len(offsets) != len(counts)+1 or offsets[0] != 0
            or len(counts) != len(expected) or set(zip(channels, snrs)) != expected):
        raise ValueError(f'{s.name}: incomplete compact event count grid')
    rows = []
    for i, (k, ko, ch, snr) in enumerate(zip(counts, outputs, channels, snrs)):
        totals = event_cost_totals(s, k)
        if (offsets[i+1]-offsets[i] != len(k) or ko.shape != (len(k), s.t)
                or not np.isfinite(ko).all() or (ko < 0).any() or (ko > s.output_dim).any()
                or (ko != np.floor(ko)).any()):
            raise ValueError(f'{s.name}: invalid output event counts/offsets')
        rows.append(dict(ch=ch, snr=snr, n=len(k), **totals,
                         **{f'h{j+1}_spike_sum': int(k[:, :, j].sum()) for j in range(s.h)},
                         output_spike_sum=int(ko.sum())))
    p, signature = folder(c, s), event_signature(c, s)
    forget_status(c, p/'event_costs.json')
    save_npz(p/'spike_counts.npz', counts=np.concatenate(counts).astype(np.uint16),
             output_counts=np.concatenate(outputs).astype(np.uint16), offsets=np.asarray(offsets, np.int64),
             ch=np.asarray(channels), snr=np.asarray(snrs), layer_widths=np.asarray(s.widths),
             timesteps=np.asarray(s.t), inference_batch=np.asarray(c.tbs),
             signature=np.asarray(json.dumps(signature, sort_keys=True)))
    write_csv(csv_path(c, 'event_costs', s), rows)
    write_status(c, p/'event_costs.json', dict(done=True, sig=signature, inference_batch=c.tbs,
                 files={name: stamp(p/name) for name in ('spike_counts.npz', 'event_costs.csv')}))


def test_performance(c: Cfg, s: Spec) -> Rows:
    """Read completed physical-error totals and overlay verified event counts."""
    rows = [row for row in read_csv(csv_path(c, 'test', s))
            if int(row['snr']) in SNRS]
    expected = {(ch, snr) for ch in CHANNELS for snr in SNRS}
    found = {(str(row['ch']), int(row['snr'])) for row in rows}
    if found != expected or len(rows) != N_TEST_CONDITIONS:
        raise ValueError(
            f'{s.name}: test statistics require all '
            f'{N_TEST_CONDITIONS} channel/SNR conditions')
    for r in rows:
        # Legacy MSE CSVs may contain BER columns; random-DATA BER lives in ber.csv.
        for key in list(r):
            if key.startswith('ber') or key in ('bit_errors', 'bit_count'):
                r.pop(key)
        if r.get('target_sum') in (None, ''):
            raise ValueError(f'{s.name}: current NMSE totals required; rerun --eval --retest')
        r.update(nmse_stats(float(r['err_sum']), float(r['target_sum']), int(r['n'])))
    events = saved_event_rows(c, s)
    for row in rows:
        # Embedded totals may have been rounded using an older hardware model.
        for key in EVENT_SUM_KEYS:
            row.pop(key, None)
        if events:
            recorded = events[(str(row['ch']), int(row['snr']))]
            if int(recorded['n']) != int(row['n']) or int(recorded['event_samples']) != int(row['n']):
                raise ValueError(f'{s.name}: event/performance sample counts differ')
            row.update({key: int(recorded[key]) for key in EVENT_SUM_KEYS})
            for j, width in enumerate(s.widths):
                row[f'h{j+1}_fr'] = int(recorded[f'h{j+1}_spike_sum'])/(int(row['n'])*s.t*width)
            row['out_fr'] = int(recorded['output_spike_sum'])/(int(row['n'])*s.t*s.output_dim)
    return rows


def test_statistics_valid(c: Cfg, s: Spec) -> bool:
    """Test-time plot statistics must match the active checkpoint/evaluation."""
    if s.is_dnn:
        return False
    p, bp = folder(c, s), completed_checkpoint(c, s)
    statistics = read_status(c, p/'test_statistics.json')
    evaluation = read_status(c, p/'eval.json')
    return bool(bp is not None and statistics.get('done') and evaluation.get('done')
                and statistics.get('sig') == evaluation.get('sig')
                and statistics.get('checkpoint') == stamp(bp)
                and statistics.get('files')
                and all((p/name).is_file() for name in statistics['files']))


# Dedicated hidden-neuron dynamics sweep.  It lives in this file so training,
# restart validation, inference and statistics share one executable source.
SWEEP_ARCHITECTURES = {
    **{f'W{width}_H{depth}': (width,)*depth
       for width in WIDTHS for depth in (1, 2, 3)},
}
SWEEP_TIMESTEPS = (2, 3, 4, 8)
SWEEP_RESETS = ('soft', 'hard')
SWEEP_LIF_TAU = (1., 2., 4., 8., 16.)
SWEEP_RF_TAU = (1., 2., 4., 8., 16.)
SWEEP_RF_OMEGAS = (0., math.pi/16, math.pi/8, math.pi/4, math.pi/2)
SWEEP_OMEGA_LABELS = {
    0.: '0', math.pi/16: 'pi16', math.pi/8: 'pi8',
    math.pi/4: 'pi4', math.pi/2: 'pi2',
}
SWEEP_OMEGA_DISPLAY = {'0': '0', 'pi16': 'π/16', 'pi8': 'π/8',
                       'pi4': 'π/4', 'pi2': 'π/2'}
SWEEP_OMEGA_NAMES = {'0': 'ome0', 'pi16': 'ome16', 'pi8': 'ome8',
                     'pi4': 'ome4', 'pi2': 'ome2'}
SWEEP_N_SCENARIOS = 4464
SWEEP_BER_ENABLED = True

# Default experiment settings. Use --summary to report completed runs.
EXPERIMENT_DATA = TRAIN_DATA_DIR
EXPERIMENT_OUTPUT = RESULTS_ROOT
EXPERIMENT_EPOCHS = 500
EXPERIMENT_PATIENCE = 40
EXPERIMENT_TRAIN_BATCH = 128
EXPERIMENT_EVAL_BATCH = 256
EXPERIMENT_TEST_BATCH = 512
EXPERIMENT_LEARNING_RATE = 5e-4
EXPERIMENT_MIN_LEARNING_RATE = 1e-5
EXPERIMENT_WEIGHT_DECAY = 1e-4
EXPERIMENT_SEED = 17
EXPERIMENT_MAX_TRAIN = None
EXPERIMENT_MAX_VALIDATION = None
EXPERIMENT_MAX_TEST = None
EXPERIMENT_MAX_BER = None
EXPERIMENT_RETEST = False


def sweep_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f'{value:g}'


def sweep_omega_key(value: float) -> str:
    for expected, label in SWEEP_OMEGA_LABELS.items():
        if math.isclose(value, expected, rel_tol=0, abs_tol=1e-12):
            return label
    raise ValueError(f'Unsupported omega: {value}')


def sweep_variant(reset: str, tau: float | None = None,
                  omega: float | None = None) -> str:
    values = [reset]
    if tau is not None:
        values.append('tau'+sweep_number(tau))
    if omega is not None:
        values.append(SWEEP_OMEGA_NAMES[sweep_omega_key(omega)])
    return '_'.join(values)


def sweep_scenarios() -> list[Spec]:
    """Return every scenario in ascending model-directory-name order."""
    specs = []
    for neuron in ('LIF', 'IF', 'RF'):
        for widths in SWEEP_ARCHITECTURES.values():
            for reset in SWEEP_RESETS:
                if neuron == 'LIF':
                    dynamics = [(tau, None) for tau in SWEEP_LIF_TAU]
                elif neuron == 'IF':
                    dynamics = [(None, None)]
                else:
                    dynamics = [(tau, omega) for tau in SWEEP_RF_TAU
                                for omega in SWEEP_RF_OMEGAS]
                for tau, omega in dynamics:
                    for timestep in SWEEP_TIMESTEPS:
                        specs.append(Spec(
                            widths, timestep, neuron=neuron,
                            reset_mode=reset, tau_m=tau, omega=omega,
                            variant=sweep_variant(reset, tau, omega)))
    specs.sort(key=lambda spec: spec.storage_name)
    names = [spec.storage_name for spec in specs]
    if len(specs) != SWEEP_N_SCENARIOS or len(names) != len(set(names)):
        raise RuntimeError(
            f'Neuron sweep must contain {SWEEP_N_SCENARIOS} unique scenarios')
    if names != sorted(names):
        raise RuntimeError('Neuron sweep directory names are not ascending')
    return specs


def sweep_architecture_id(spec: Spec) -> str:
    for name, widths in SWEEP_ARCHITECTURES.items():
        if spec.widths == widths:
            return name
    raise ValueError(spec.widths)


def sweep_scenario_row(spec: Spec, c: Cfg) -> Row:
    return spec.meta(c) | dict(
        storage_name=spec.storage_name,
        architecture_id=sweep_architecture_id(spec),
        reset=spec.reset_mode,
        tau_m='' if spec.tau_m is None else spec.tau_m,
        omega='' if spec.omega is None else spec.omega,
        omega_label='' if spec.omega is None else
        SWEEP_OMEGA_DISPLAY[sweep_omega_key(spec.omega)],
    )


def sweep_config() -> Cfg:
    c = Cfg(
        data=EXPERIMENT_DATA, out=EXPERIMENT_OUTPUT,
        ber_enabled=SWEEP_BER_ENABLED,
        epochs=EXPERIMENT_EPOCHS, patience=EXPERIMENT_PATIENCE,
        bs=EXPERIMENT_TRAIN_BATCH, ebs=EXPERIMENT_EVAL_BATCH,
        tbs=EXPERIMENT_TEST_BATCH, lr=EXPERIMENT_LEARNING_RATE,
        min_lr=EXPERIMENT_MIN_LEARNING_RATE, wd=EXPERIMENT_WEIGHT_DECAY,
        seed=EXPERIMENT_SEED, max_train=EXPERIMENT_MAX_TRAIN,
        max_val=EXPERIMENT_MAX_VALIDATION, max_test=EXPERIMENT_MAX_TEST,
        max_ber=EXPERIMENT_MAX_BER, workers=0)
    c.validate()
    return c


def sweep_results_ready(c: Cfg, specs: list[Spec], train_ds: Rows,
                          test_ds: Rows) -> tuple[bool, str]:
    """Verify that every current checkpoint and test result can be summarized."""
    run_specs = sorted([*specs, DNN_SPEC], key=lambda spec: spec.storage_name)
    ber_context = ber_setup(c) if c.ber_enabled else None
    for spec in run_specs:
        signature = train_sig(c, spec, train_ds)
        checkpoint, training_state = verified_training_checkpoint(
            c, spec, signature)
        if checkpoint is None:
            return False, f'{spec.storage_name}: training {training_state}'

        model_dir = folder(c, spec)
        evaluation = read_status(c, model_dir/'eval.json')
        expected_eval = eval_sig(c, spec, checkpoint, test_ds)
        required = ((csv_path(c, 'test', spec),) if spec.is_dnn else
                    (csv_path(c, 'test', spec), csv_path(c, 'activity', spec),
                     model_dir/'nodes.npz'))
        if not evaluation.get('done'):
            return False, f'{spec.storage_name}: inference is not marked complete'
        if evaluation.get('sig') != expected_eval:
            return False, f'{spec.storage_name}: inference settings/data changed'
        missing = [path.name for path in required if not path.is_file()]
        if missing:
            return False, f'{spec.storage_name}: missing inference files {missing}'

        if not spec.is_dnn:
            statistics = read_status(c, model_dir/'test_statistics.json')
            if (not statistics.get('done')
                    or statistics.get('sig') != evaluation.get('sig')
                    or statistics.get('checkpoint') != stamp(checkpoint)
                    or not statistics.get('files')):
                return False, f'{spec.storage_name}: test statistics are incomplete'
            missing = [name for name in statistics['files']
                       if not (model_dir/name).is_file()]
            if missing:
                return False, f'{spec.storage_name}: missing test statistics {missing}'
        try:
            test_performance(c, spec)
        except Exception as error:
            return False, (f'{spec.storage_name}: invalid inference statistics '
                           f'({type(error).__name__}: {error})')
    if ber_context is not None:
        rows = sweep_completed_rows(c, specs)
        selections = sweep_best_neuron_selections(rows, specs)
        if len(selections) != 6:
            return False, f'best-model BER selection has {len(selections)}/6 scenarios'
        by_name = {spec.storage_name: spec for spec in specs}
        ber_specs = [by_name[str(row['storage_name'])]
                     for _, row in selections]+[DNN_SPEC]
        for spec in dict.fromkeys(ber_specs):
            try:
                sweep_ber_snr_curve(c, spec, ber_context)
            except Exception as error:
                return False, (f'{spec.storage_name}: invalid BER statistics '
                               f'({type(error).__name__}: {error})')
    return True, f'{len(specs)} SNN scenarios + DNN baseline are complete'


def sweep_completed_rows(c: Cfg, specs: list[Spec]) -> Rows:
    rows = []
    for spec in specs:
        path, bp = csv_path(c, 'test', spec), checkpoint_path(folder(c, spec), 'best')
        if not path.is_file() or not bp.is_file():
            continue
        completed = completed_checkpoint(c, spec)
        if completed is None:
            continue
        pooled = pool(test_performance(c, spec), spec, c=c)
        history_path = csv_path(c, 'train', spec)
        history = read_csv(history_path) if history_path.is_file() else []
        checkpoint = load_checkpoint(completed)
        rows.append(sweep_scenario_row(spec, c) | dict(
            n=pooled['n'], nmse=pooled['nmse'], nmse_db=pooled['nmse_db'],
            mse=pooled['mse'], best_epoch=checkpoint['epoch'],
            validation_nmse=checkpoint['validation_nmse'],
            executed_epochs=checkpoint.get('executed_epochs', len(history)),
            err_sum=pooled['err_sum'], target_sum=pooled['target_sum'],
            energy_nj=pooled['energy_nj'], cycles=pooled['cycles'], lat_us=pooled['lat_us'],
            input_cycles=pooled['input_cycles'], readout_cycles=pooled['readout_cycles'],
            hidden_state_cycles=pooled['hidden_state_cycles'], dispatch_cycles=pooled['dispatch_cycles'],
            synaptic_cycles=pooled['synaptic_cycles'],
            resource_method=pooled['primary_method']))
    return rows


def sweep_matches(row: Row, wanted: Row) -> bool:
    return all(row.get(key) == value for key, value in wanted.items())


def sweep_reset_average_comparison(c: Cfg, rows: Rows) -> bool:
    """Summarize reset modes across architectures and validation-selected models."""
    neurons = ('LIF', 'IF', 'RF')
    best_architecture, validation_score = {}, {}
    records = []
    for neuron in neurons:
        candidates = []
        for architecture in SWEEP_ARCHITECTURES:
            group = [row for row in rows
                     if row['neuron'] == neuron
                     and row['architecture_id'] == architecture]
            values = np.asarray(
                [float(row['validation_nmse']) for row in group],
                dtype=np.float64)
            if len(values) and np.isfinite(values).all():
                candidates.append((float(values.mean()), architecture,
                                   len(group)))
        if not candidates:
            return False
        score, architecture, scenarios = min(candidates)
        best_architecture[neuron] = architecture
        validation_score[neuron] = score
        records.append(dict(
            section='selection', panel=f'{neuron}_best', neuron=neuron,
            architecture_id=architecture, reset='', timestep='',
            scenarios=scenarios, mean_nmse='',
            selection_validation_mean_nmse=score,
            aggregation='lowest mean validation NMSE over all dynamics/reset/T'))

    def curve(wanted: Row, section: str, panel: str,
              architecture: str = '',
              selection_score: float | str = '') -> dict[str, list[float]]:
        result = {}
        for reset in SWEEP_RESETS:
            values = []
            for timestep in SWEEP_TIMESTEPS:
                selected = [row for row in rows
                            if sweep_matches(row, wanted | {
                                'reset': reset, 't': timestep})]
                value = (float(np.mean([float(row['nmse'])
                                        for row in selected]))
                         if selected else float('nan'))
                if math.isfinite(value):
                    value = max(value, np.finfo(np.float64).tiny)
                values.append(value)
                records.append(dict(
                    section=section, panel=panel,
                    neuron=wanted.get('neuron', 'LIF+IF+RF'),
                    architecture_id=architecture, reset=reset,
                    timestep=timestep, scenarios=len(selected),
                    mean_nmse=value,
                    selection_validation_mean_nmse=selection_score,
                    aggregation='arithmetic mean of completed scenario NMSE'))
            result[reset] = values
        return result

    for title, wanted in (
            ('LIF mean', dict(neuron='LIF')),
            ('IF mean', dict(neuron='IF')),
            ('RF mean', dict(neuron='RF')),
            ('All models mean', {})):
        curve(wanted, 'all_architectures', title)

    best_curves = {}
    for neuron in neurons:
        architecture = best_architecture[neuron]
        values = curve(dict(neuron=neuron, architecture_id=architecture),
                       'best_architecture', f'{neuron}_best', architecture,
                       validation_score[neuron])
        best_curves[neuron] = values

    for reset in SWEEP_RESETS:
        matrix = np.asarray([best_curves[neuron][reset]
                             for neuron in neurons], dtype=np.float64)
        values = (matrix.mean(axis=0) if np.isfinite(matrix).all()
                  else np.full(len(SWEEP_TIMESTEPS), np.nan))
        for index, timestep in enumerate(SWEEP_TIMESTEPS):
            records.append(dict(
                section='best_three_model_mean', panel='LIF+IF+RF_best_mean',
                neuron='LIF+IF+RF', architecture_id=';'.join(
                    f'{neuron}:{best_architecture[neuron]}' for neuron in neurons),
                reset=reset, timestep=timestep, scenarios=3,
                mean_nmse=float(values[index]),
                selection_validation_mean_nmse='',
                aggregation='equal arithmetic mean of three neuron-model curves'))

    width256_filters = {
        'LIF': dict(neuron='LIF', architecture_id='W256_H2', tau_m=4.),
        'IF': dict(neuron='IF', architecture_id='W256_H2'),
        'RF': dict(neuron='RF', architecture_id='W256_H2',
                   tau_m=4., omega=0.),
    }
    width256_curves = {}
    for neuron in neurons:
        width256_curves[neuron] = curve(
            width256_filters[neuron], 'W256_H2_reference_by_timestep',
            f'{neuron}_W256_H2_reference', 'W256_H2')
    for reset in SWEEP_RESETS:
        matrix = np.asarray([width256_curves[neuron][reset]
                             for neuron in neurons], dtype=np.float64)
        values = (matrix.mean(axis=0) if np.isfinite(matrix).all()
                  else np.full(len(SWEEP_TIMESTEPS), np.nan))
        for index, timestep in enumerate(SWEEP_TIMESTEPS):
            records.append(dict(
                section='W256_H2_reference_three_model_mean',
                panel='LIF+IF+RF_W256_H2_reference_mean', neuron='LIF+IF+RF',
                architecture_id='W256_H2', reset=reset,
                timestep=timestep, scenarios=3,
                mean_nmse=float(values[index]),
                selection_validation_mean_nmse='',
                aggregation=('equal arithmetic mean of LIF tau=4, IF tau=infinity, '
                             'and RF tau=4 omega=0 curves')))

    if not any(row['mean_nmse'] != '' and math.isfinite(row['mean_nmse']) for row in records):
        return False
    write_csv(c.paths.summary/'reset_average_comparison.csv', records)
    return True


def sweep_ber_snr_curve(c: Cfg, spec: Spec,
                        setup: Row) -> tuple[list[float], float]:
    """Read a checkpoint-matched BER curve without replaying inference."""
    checkpoint = completed_checkpoint(c, spec)
    path = csv_path(c, 'ber', spec)
    status = read_status(c, folder(c, spec)/'ber')
    if checkpoint is None:
        raise RuntimeError(f'{spec.storage_name}: completed checkpoint required for BER')
    expected_sig = eval_sig(c, spec, checkpoint, setup['files']) | dict(
        limit=c.max_ber, batch_size=c.tbs)
    # Validate the device recorded by the evaluation.
    saved_sig = status.get('sig') or {}
    if saved_sig.get('device'):
        expected_sig['device'] = saved_sig['device']
    if (not status.get('done') or saved_sig != expected_sig
            or not path.is_file() or status.get('file') != stamp(path)):
        raise RuntimeError(
            f'{spec.storage_name}: current BER statistics are incomplete. Run {SCRIPT_NAME}.')
    rows = read_csv(path)
    expected = {(ch, snr) for ch in CHANNELS for snr in SNRS}
    if ({(str(row['ch']), int(row['snr'])) for row in rows} != expected
            or len(rows) != N_TEST_CONDITIONS):
        raise ValueError(f'{spec.storage_name}: BER condition grid is incomplete')
    values, total_errors, total_bits = [], 0, 0
    for snr in SNRS:
        group = [row for row in rows if int(row['snr']) == snr]
        errors = sum(int(row['bit_errors']) for row in group)
        bits = sum(int(row['bit_count']) for row in group)
        if bits <= 0 or not 0 <= errors <= bits:
            raise ValueError(f'{spec.storage_name}: invalid BER totals at SNR={snr}')
        values.append(errors/bits)
        total_errors += errors
        total_bits += bits
    return values, total_errors/total_bits


def sweep_best_neuron_selections(
        rows: Rows, specs: list[Spec]) -> list[tuple[str, Row]]:
    """Select the three best and three W256_H2_T4 reference scenarios."""
    available = {spec.storage_name for spec in specs}
    selections = []
    for neuron in ('LIF', 'IF', 'RF'):
        candidates = [row for row in rows
                      if row['neuron'] == neuron
                      and row['storage_name'] in available]
        if candidates:
            selections.append(('Best', min(
                candidates, key=lambda row: float(row['validation_nmse']))))
        references = [row for row in candidates
                      if row['architecture_id'] == 'W256_H2'
                      and int(row['t']) == 4]
        if references:
            selections.append(('W256_H2_T4', min(
                references, key=lambda row: float(row['validation_nmse']))))
    return selections


def sweep_best_neuron_summary(c: Cfg, rows: Rows, specs: list[Spec]) -> bool:
    """Save validation-selected SNN and reference model metrics."""
    by_name = {spec.storage_name: spec for spec in [*specs, DNN_SPEC]}
    saved = [dict(selection=role, **row)
             for role, row in sweep_best_neuron_selections(rows, specs)]
    if not saved:
        return False
    dnn_checkpoint = completed_checkpoint(c, DNN_SPEC)
    if dnn_checkpoint is not None and csv_path(c, 'test', DNN_SPEC).is_file():
        checkpoint = load_checkpoint(dnn_checkpoint)
        pooled = pool(test_performance(c, DNN_SPEC), DNN_SPEC, c=c)
        saved.append(dict(
            selection='DNN baseline', model=DNN_NAME, model_type='DNN',
            architecture='128→256→128→104', neuron='RELU',
            storage_name=DNN_NAME, t=1, reset='', tau_m='', omega='',
            nmse=pooled['nmse'], validation_nmse=checkpoint['validation_nmse'],
            best_epoch=checkpoint['epoch'],
            executed_epochs=checkpoint.get('executed_epochs', '')))
    else:
        print(f'[summary] DNN baseline unavailable. Run {SCRIPT_NAME}.', flush=True)

    if c.ber_enabled:
        setup = ber_setup(c)
        rates = {}
        for row in saved:
            name = row['storage_name']
            if name not in rates:
                _, rates[name] = sweep_ber_snr_curve(c, by_name[name], setup)
            row['ber'] = rates[name]
    write_csv(c.paths.summary/'best_neuron_scenarios.csv', saved)
    return True


def sweep_soft_minus_hard_nmse(c: Cfg, rows: Rows) -> bool:
    """Paired Soft NMSE - Hard NMSE by architecture and neuron dynamics."""
    grouped: dict[tuple[Any, ...], dict[str, Row]] = {}
    for row in rows:
        key = (row['neuron'], row['architecture_id'], int(row['t']),
               row['tau_m'], row['omega'])
        reset = str(row['reset'])
        bucket = grouped.setdefault(key, {})
        if reset in bucket:
            raise ValueError(f'Duplicate {reset} reset result for {key}')
        bucket[reset] = row

    pairs = []
    for key, bucket in grouped.items():
        if not all(reset in bucket for reset in SWEEP_RESETS):
            continue
        soft, hard = bucket['soft'], bucket['hard']
        soft_nmse, hard_nmse = float(soft['nmse']), float(hard['nmse'])
        if not (math.isfinite(soft_nmse) and math.isfinite(hard_nmse)):
            continue
        pairs.append(dict(
            neuron=soft['neuron'], architecture_id=soft['architecture_id'],
            w=int(soft['w']), h=int(soft['h']), t=int(soft['t']),
            tau_m=soft['tau_m'], omega=soft['omega'],
            soft_nmse=soft_nmse, hard_nmse=hard_nmse,
            delta_nmse=soft_nmse-hard_nmse))
    if not pairs:
        return False

    records = []

    def point(factor: str, level: float | str, label: str,
              wanted: Row, neuron_label: str) -> None:
        selected = [pair for pair in pairs if sweep_matches(pair, wanted)]
        if not selected:
            value = float('nan')
            soft_mean = hard_mean = float('nan')
        else:
            soft_mean = float(np.mean([pair['soft_nmse'] for pair in selected]))
            hard_mean = float(np.mean([pair['hard_nmse'] for pair in selected]))
            value = float(np.mean([pair['delta_nmse'] for pair in selected]))
        records.append(dict(
            factor=factor, level=level, level_label=label,
            neuron=neuron_label, paired_scenarios=len(selected),
            mean_soft_nmse=soft_mean, mean_hard_nmse=hard_mean,
            mean_soft_minus_hard_nmse=value,
            aggregation='arithmetic mean of matched soft-hard scenario differences'))

    factor_specs = (
        ('depth', 'h', (1, 2, 3), ('L1', 'L2', 'L3')),
        ('width', 'w', WIDTHS, tuple(str(width) for width in WIDTHS)),
        ('timestep', 't', SWEEP_TIMESTEPS,
         tuple(f'T={timestep}' for timestep in SWEEP_TIMESTEPS)),
    )

    for factor, key, levels, labels in factor_specs:
        for neuron in NEURONS:
            for level, label in zip(levels, labels):
                point(factor, level, label, {key: level, 'neuron': neuron}, neuron)

    for factor, key, levels, labels in factor_specs:
        for tau in SWEEP_LIF_TAU:
            for level, label in zip(levels, labels):
                point(f'{factor}_LIF_IF_tau', level, label,
                      {key: level, 'neuron': 'LIF', 'tau_m': tau}, f'LIF_tau{sweep_number(tau)}')
        for level, label in zip(levels, labels):
            point(f'{factor}_LIF_IF_tau', level, label, {key: level, 'neuron': 'IF'}, 'IF')

    for tau in SWEEP_LIF_TAU:
        point('LIF_IF_tau', tau, sweep_number(tau), dict(neuron='LIF', tau_m=tau), 'LIF')
    point('LIF_IF_tau', 'infinity', '∞ (IF)', dict(neuron='IF'), 'IF')

    for tau in SWEEP_RF_TAU:
        point('RF_tau', tau, sweep_number(tau), dict(neuron='RF', tau_m=tau), 'RF')
    for omega in SWEEP_RF_OMEGAS:
        point('RF_omega', omega, SWEEP_OMEGA_DISPLAY[sweep_omega_key(omega)],
              dict(neuron='RF', omega=omega), 'RF')

    if not any(math.isfinite(row['mean_soft_minus_hard_nmse']) for row in records):
        return False
    write_csv(c.paths.summary/'soft_minus_hard_nmse.csv', records)
    return True


def nmse_distribution(values: np.ndarray, context: str) -> Row:
    """Return nonnegative NMSE distribution statistics."""
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return dict(mean=float('nan'), minimum=float('nan'),
                    maximum=float('nan'), std=float('nan'))
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f'{context} NMSE must be finite and nonnegative')
    return dict(
        mean=max(float(values.mean()), np.finfo(np.float64).tiny),
        minimum=float(values.min()), maximum=float(values.max()),
        std=float(values.std()))


def sweep_parameter_accuracy_trends(c: Cfg, rows: Rows) -> bool:
    """Mean raw-NMSE trends for LIF tau, RF tau and RF omega."""
    records = []

    def value(family: str, label: str, parameter: float | str,
              wanted: Row) -> None:
        group = [row for row in rows if sweep_matches(row, wanted)]
        stats = nmse_distribution(
            np.asarray([float(row['nmse']) for row in group]),
            'Parameter-trend')
        records.append(dict(family=family, parameter=parameter,
                            parameter_label=label, scenarios=len(group),
                            mean_nmse=stats['mean'],
                            min_nmse=stats['minimum'],
                            max_nmse=stats['maximum'], std_nmse=stats['std']))

    for tau in SWEEP_LIF_TAU:
        value('LIF_tau', sweep_number(tau), tau, dict(neuron='LIF', tau_m=tau))
    value('LIF_tau', '∞ (IF)', 'infinity', dict(neuron='IF'))
    for tau in SWEEP_RF_TAU:
        value('RF_tau', sweep_number(tau), tau, dict(neuron='RF', tau_m=tau))
    for omega in SWEEP_RF_OMEGAS:
        value('RF_omega', SWEEP_OMEGA_DISPLAY[sweep_omega_key(omega)], omega,
              dict(neuron='RF', omega=omega))

    if not any(math.isfinite(row['mean_nmse']) for row in records):
        return False
    write_csv(c.paths.summary/'parameter_accuracy_trends.csv', records)
    return True


def sweep_model_factor_accuracy(c: Cfg, rows: Rows, *,
                                all_parameters: bool) -> bool:
    """Summarize width, depth and timestep effects across neuron dynamics."""
    uniform = {f'W{width}_H{depth}'
               for width in WIDTHS for depth in (1, 2, 3)}
    factors = [
        ('depth', 'h', (1, 2, 3), ('L1', 'L2', 'L3')),
        ('width', 'w', WIDTHS, tuple(str(width) for width in WIDTHS)),
        ('timestep', 't', SWEEP_TIMESTEPS,
         tuple(f'T={value}' for value in SWEEP_TIMESTEPS)),
    ]
    records = []
    for factor, key, levels, labels in factors:
        for neuron in NEURONS:
            for level, label in zip(levels, labels):
                group = []
                for row in rows:
                    if row['neuron'] != neuron or row['architecture_id'] not in uniform:
                        continue
                    if int(row[key]) != int(level):
                        continue
                    if (not all_parameters and neuron == 'LIF'
                            and not math.isclose(float(row['tau_m']), 4.)):
                        continue
                    if not all_parameters and neuron == 'RF' and not (
                            math.isclose(float(row['tau_m']), 4.) and
                            math.isclose(float(row['omega']), math.pi/8)):
                        continue
                    group.append(row)
                stats = nmse_distribution(
                    np.asarray([float(row['nmse']) for row in group]),
                    'Model-factor')
                records.append(dict(
                    factor=factor, level=level, level_label=label,
                    neuron=neuron, scenarios=len(group),
                    mean_nmse=stats['mean'], min_nmse=stats['minimum'],
                    max_nmse=stats['maximum'], std_nmse=stats['std'],
                    dynamics=(
                        'all tau' if all_parameters and neuron == 'LIF' else
                        'all tau and omega' if all_parameters and neuron == 'RF'
                        else 'tau=4' if neuron == 'LIF' else
                        'tau=infinity' if neuron == 'IF' else
                        'tau=4, omega=pi/8'),
                    architecture_scope=(
                        'uniform W'+'/'.join(map(str, WIDTHS))+' x L1/2/3')))
    if not any(math.isfinite(row['mean_nmse']) for row in records):
        return False
    scope_name = ('all_parameters' if all_parameters else 'tau4_omega_pi8')
    write_csv(c.paths.summary/f'model_factor_accuracy_{scope_name}.csv',
              records)
    return True


def sweep_width_selection_imbalance(c: Cfg, rows: Rows) -> bool:
    """Expose why a low width mean and the validation-selected width differ."""
    uniform = {f'W{width}_H{depth}'
               for width in WIDTHS for depth in (1, 2, 3)}

    def controlled(row: Row, neuron: str) -> bool:
        if row['architecture_id'] not in uniform:
            return False
        if neuron == 'LIF':
            return math.isclose(float(row['tau_m']), 4.)
        if neuron == 'RF':
            return (math.isclose(float(row['tau_m']), 4.)
                    and math.isclose(float(row['omega']), 0.))
        return True

    def distribution(group: Rows, key: str) -> Row:
        values = np.asarray([float(row[key]) for row in group], dtype=np.float64)
        if not len(values):
            return dict(count=0, mean=float('nan'), median=float('nan'),
                        minimum=float('nan'), p10=float('nan'),
                        p90=float('nan'), std=float('nan'))
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f'Invalid {key} values in width-selection analysis')
        return dict(
            count=len(values), mean=float(values.mean()),
            median=float(np.median(values)), minimum=float(values.min()),
            p10=float(np.quantile(values, .1)),
            p90=float(np.quantile(values, .9)), std=float(values.std()))

    def prefixed(prefix: str, values: Row) -> Row:
        return {f'{prefix}_{key}': value for key, value in values.items()}

    records = []
    for neuron in NEURONS:
        candidates = [row for row in rows if row['neuron'] == neuron]
        if not candidates:
            continue
        global_pick = min(candidates,
                          key=lambda row: float(row['validation_nmse']))
        for width in WIDTHS:
            width_group = [row for row in candidates if int(row['w']) == width]
            factor_group = [row for row in width_group
                            if controlled(row, neuron)]
            factor_test = distribution(factor_group, 'nmse')
            full_validation = distribution(width_group, 'validation_nmse')
            full_test = distribution(width_group, 'nmse')
            validation_winner = (min(
                width_group, key=lambda row: float(row['validation_nmse']))
                if width_group else None)
            test_oracle = (min(width_group, key=lambda row: float(row['nmse']))
                           if width_group else None)
            record = dict(
                neuron=neuron, width=width,
                factor_scope=('test NMSE; tau=4' if neuron == 'LIF' else
                              'test NMSE; tau=infinity' if neuron == 'IF' else
                              'test NMSE; tau=4, omega=0'),
                best_scope='validation NMSE; all neuron parameters',
                global_validation_pick=(
                    int(global_pick['w']) == width),
                global_validation_pick_storage_name=global_pick['storage_name'],
                **prefixed('factor_test', factor_test),
                **prefixed('full_validation', full_validation),
                **prefixed('full_test', full_test))
            if validation_winner is not None:
                record.update(
                    validation_winner_storage_name=
                    validation_winner['storage_name'],
                    validation_winner_validation_nmse=
                    float(validation_winner['validation_nmse']),
                    validation_winner_test_nmse=
                    float(validation_winner['nmse']))
            else:
                record.update(
                    validation_winner_storage_name='',
                    validation_winner_validation_nmse=float('nan'),
                    validation_winner_test_nmse=float('nan'))
            if test_oracle is not None:
                record.update(
                    test_oracle_storage_name=test_oracle['storage_name'],
                    test_oracle_nmse=float(test_oracle['nmse']),
                    validation_selection_test_excess=
                    float(validation_winner['nmse'])-float(test_oracle['nmse']))
            else:
                record.update(test_oracle_storage_name='',
                              test_oracle_nmse=float('nan'),
                              validation_selection_test_excess=float('nan'))
            records.append(record)

    if not any(row['full_test_count'] for row in records):
        return False
    write_csv(c.paths.summary/'best_width_selection_imbalance.csv', records)
    return True


def sweep_training_convergence_gap(c: Cfg, rows: Rows, specs: list[Spec]) -> bool:
    """Summarize saved train/validation histories without replaying training."""
    completed = {str(row['storage_name']): row for row in rows}
    progress_grid = np.linspace(0., 100., 21)
    curve_samples: dict[tuple[str, str, str], list[np.ndarray]] = {}
    scenarios = []

    for spec in specs:
        scenario = completed.get(spec.storage_name)
        if scenario is None:
            continue
        history_path = csv_path(c, 'train', spec)
        if not history_path.is_file():
            raise FileNotFoundError(
                f'{spec.storage_name}: completed training history is missing')
        history = read_csv(history_path)
        epochs = np.asarray([int(row['ep']) for row in history], dtype=np.int64)
        train_nmse = np.asarray(
            [float(row['tr_nmse']) for row in history], dtype=np.float64)
        validation_nmse = np.asarray(
            [float(row['va_nmse']) for row in history], dtype=np.float64)
        epoch_seconds = np.asarray(
            [float(row['sec']) for row in history], dtype=np.float64)
        executed = int(scenario['executed_epochs'])
        best_epoch = int(scenario['best_epoch'])
        expected = np.arange(1, executed+1, dtype=np.int64)
        if (not len(history) or len(history) != executed
                or not np.array_equal(epochs, expected)
                or not 1 <= best_epoch <= executed
                or not np.isfinite(train_nmse).all()
                or not np.isfinite(validation_nmse).all()
                or (train_nmse < 0).any() or (validation_nmse < 0).any()
                or not np.isfinite(epoch_seconds).all()
                or (epoch_seconds < 0).any()):
            raise ValueError(
                f'{spec.storage_name}: invalid or interrupted training history')

        progress = (np.linspace(0., 100., executed) if executed > 1
                    else np.asarray([0.]))
        for split, values in (('train', train_nmse),
                              ('validation', validation_nmse)):
            interpolated = (np.interp(progress_grid, progress, values)
                            if executed > 1 else
                            np.full_like(progress_grid, values[0]))
            curve_samples.setdefault(
                (spec.neuron, spec.reset_mode, split), []).append(interpolated)

        best_index = best_epoch-1
        scenarios.append(dict(
            storage_name=spec.storage_name,
            architecture_id=str(scenario['architecture_id']),
            neuron=spec.neuron, reset=spec.reset_mode,
            w=spec.w, h=spec.h, t=spec.t,
            tau_m='' if spec.tau_m is None else spec.tau_m,
            omega='' if spec.omega is None else spec.omega,
            final_train_nmse=float(train_nmse[-1]),
            final_validation_nmse=float(validation_nmse[-1]),
            final_validation_minus_train=
            float(validation_nmse[-1]-train_nmse[-1]),
            best_epoch=best_epoch,
            best_train_nmse=float(train_nmse[best_index]),
            best_validation_nmse=float(validation_nmse[best_index]),
            best_validation_minus_train=
            float(validation_nmse[best_index]-train_nmse[best_index]),
            executed_epochs=executed,
            epochs_after_best=executed-best_epoch,
            early_stopped=executed < c.epochs,
            training_seconds=float(epoch_seconds.sum())))

    if not scenarios:
        return False

    curves = []
    for (neuron, reset, split), samples in sorted(curve_samples.items()):
        matrix = np.asarray(samples, dtype=np.float64)
        mean = matrix.mean(axis=0)
        for progress, value in zip(progress_grid, mean):
            curves.append(dict(
                neuron=neuron, reset=reset, split=split,
                progress_percent=progress, scenarios=len(matrix),
                mean_nmse=float(value)))

    summaries = []

    def setting_summary(family: str, parameter: float | str, label: str,
                        wanted: Row) -> None:
        group = [row for row in scenarios if sweep_matches(row, wanted)]
        if not group:
            result = dict(
                family=family, parameter=parameter, parameter_label=label,
                scenarios=0, mean_final_train_nmse=float('nan'),
                mean_final_validation_nmse=float('nan'),
                mean_final_gap=float('nan'), mean_best_gap=float('nan'),
                mean_best_epoch=float('nan'),
                mean_executed_epochs=float('nan'),
                early_stop_rate=float('nan'))
        else:
            mean = lambda key: float(np.mean([float(row[key]) for row in group]))
            result = dict(
                family=family, parameter=parameter, parameter_label=label,
                scenarios=len(group),
                mean_final_train_nmse=mean('final_train_nmse'),
                mean_final_validation_nmse=mean('final_validation_nmse'),
                mean_final_gap=mean('final_validation_minus_train'),
                mean_best_gap=mean('best_validation_minus_train'),
                mean_best_epoch=mean('best_epoch'),
                mean_executed_epochs=mean('executed_epochs'),
                early_stop_rate=mean('early_stopped'))
        summaries.append(result)

    factor_specs = (
        ('depth', 'h', (1, 2, 3), ('L1', 'L2', 'L3')),
        ('width', 'w', WIDTHS, tuple(str(width) for width in WIDTHS)),
        ('timestep', 't', SWEEP_TIMESTEPS,
         tuple(f'T={timestep}' for timestep in SWEEP_TIMESTEPS)),
    )
    for family, key, levels, labels in factor_specs:
        for neuron in NEURONS:
            for level, label in zip(levels, labels):
                setting_summary(family, level, label, {key: level, 'neuron': neuron})

    for tau in SWEEP_LIF_TAU:
        setting_summary('LIF_tau', tau, sweep_number(tau), {'neuron': 'LIF', 'tau_m': tau})
    setting_summary('LIF_tau', 'infinity', '∞ (IF)', {'neuron': 'IF'})
    for tau in SWEEP_RF_TAU:
        setting_summary('RF_tau', tau, sweep_number(tau), {'neuron': 'RF', 'tau_m': tau})
    for omega in SWEEP_RF_OMEGAS:
        setting_summary('RF_omega', omega, SWEEP_OMEGA_DISPLAY[sweep_omega_key(omega)],
                        {'neuron': 'RF', 'omega': omega})

    write_csv(c.paths.summary/'training_diagnostics_scenarios.csv', scenarios)
    write_csv(c.paths.summary/'training_convergence_curves.csv', curves)
    write_csv(c.paths.summary/'training_setting_summary.csv', summaries)
    return True


def sweep_architecture_resource_summary(rows: Rows) -> Rows:
    """Median and IQR over reset/neuron parameters for each architecture and T."""
    result = []
    for timestep in SWEEP_TIMESTEPS:
        for architecture in SWEEP_ARCHITECTURES:
            for neuron in ('LIF', 'IF', 'RF'):
                group = [row for row in rows
                         if row['t'] == timestep
                         and row['architecture_id'] == architecture
                         and row['neuron'] == neuron]
                if not group:
                    continue
                record = dict(t=timestep, architecture_id=architecture,
                              neuron=neuron, scenarios=len(group),
                              resource_method=';'.join(sorted(
                                  {str(row['resource_method']) for row in group})))
                for metric in ('energy_nj', 'lat_us'):
                    values = np.asarray([float(row[metric]) for row in group],
                                        dtype=np.float64)
                    if (not np.isfinite(values).all() or (values <= 0).any()):
                        raise ValueError(f'Invalid positive {metric} resource values')
                    record.update({
                        metric+'_median': float(np.median(values)),
                        metric+'_q25': float(np.percentile(values, 25)),
                        metric+'_q75': float(np.percentile(values, 75)),
                    })
                result.append(record)
    return result


def save_sweep_index(summary: Path, rows: Rows) -> None:
    ranking = sorted(rows, key=lambda row: float(row['nmse']))
    table_rows = ''.join(
        '<tr>'+''.join(f'<td>{html.escape(str(value))}</td>' for value in
                       (row['storage_name'], f"{float(row['nmse']):.8g}",
                        row['best_epoch'], row['executed_epochs']))+'</tr>'
        for row in ranking)
    body = f'''<!doctype html><meta charset="utf-8"><title>Neuron sweep</title>
<style>body{{font:14px sans-serif;margin:28px}}table{{border-collapse:collapse}}
td,th{{padding:6px 10px;border-bottom:1px solid #ddd;text-align:right}}
td:first-child,th:first-child{{text-align:left}}.scroll{{max-height:720px;overflow:auto}}</style>
<h1>Hidden-neuron dynamics sweep</h1>
<p>{len(rows)} completed/tested scenarios. Lower NMSE is better.</p>
<h2>Ranking</h2><div class="scroll"><table><thead><tr><th>Directory</th>
<th>NMSE</th><th>Best epoch</th><th>Executed epochs</th></tr></thead>
<tbody>{table_rows}</tbody></table></div>'''
    path = summary/'index.html'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding='utf-8')


def save_sweep_summary(c: Cfg, specs: list[Spec]) -> None:
    rows = sweep_completed_rows(c, specs)
    if not rows:
        raise RuntimeError('No completed test statistics are available; run training/evaluation first')
    summary = c.paths.summary
    write_csv(summary/'scenarios.csv', [sweep_scenario_row(spec, c) for spec in specs])
    write_csv(summary/'neuron_sweep_results.csv', rows)
    write_csv(summary/'architecture_resource_summary.csv', sweep_architecture_resource_summary(rows))
    sweep_parameter_accuracy_trends(c, rows)
    sweep_model_factor_accuracy(c, rows, all_parameters=True)
    sweep_model_factor_accuracy(c, rows, all_parameters=False)
    sweep_training_convergence_gap(c, rows, specs)
    sweep_width_selection_imbalance(c, rows)
    sweep_reset_average_comparison(c, rows)
    sweep_soft_minus_hard_nmse(c, rows)
    sweep_best_neuron_summary(c, rows, specs)
    save_sweep_index(summary, rows)


def neuron_sweep_main() -> None:
    c = sweep_config()
    specs = sweep_scenarios()
    c.out.mkdir(parents=True, exist_ok=True)
    write_csv(c.paths.summary/'scenarios.csv',
              [sweep_scenario_row(spec, c) for spec in specs])
    train_stamp = data_stamp(c, True)
    test_stamp = data_stamp(c, False)
    if not EXPERIMENT_RETEST:
        ready, reason = sweep_results_ready(
            c, specs, train_stamp, test_stamp)
        if ready:
            print(f'[summary] {reason}', flush=True)
            save_sweep_summary(c, specs)
            print(f'Saved experiment summary in {c.paths.summary}', flush=True)
            return
        print(f'[resume] incomplete result found: {reason}', flush=True)
    set_device(c)
    cache = Cache(c)
    data = train_data(c, cache, specs[0])
    run_specs = sorted([*specs, DNN_SPEC], key=lambda spec: spec.storage_name)
    checkpoints = []
    print(f'{c.device} | selected={len(specs)}/{SWEEP_N_SCENARIOS} | '
          f'DNN=baseline | BER={"on" if c.ber_enabled else "off"}', flush=True)
    print(f'[training phase] verify/restart {len(run_specs)} scenarios',
          flush=True)
    for index, spec in enumerate(run_specs, 1):
        print(f'[train {index}/{len(run_specs)}] {spec.storage_name}', flush=True)
        bp = fit(c, spec, data, train_stamp)
        checkpoints.append((spec, bp))
        jax_ops.cache_clear()
        jax.clear_caches()
    print(f'[training phase] all {len(checkpoints)} scenarios completed normally',
          flush=True)
    print(f'[inference phase] verify/rerun {len(checkpoints)} scenarios',
          flush=True)
    ber = ber_setup(c) if c.ber_enabled else None
    for index, (spec, bp) in enumerate(checkpoints, 1):
        print(f'[inference {index}/{len(checkpoints)}] {spec.storage_name}',
              flush=True)
        test(c, spec, bp, cache, test_stamp, EXPERIMENT_RETEST)
        jax_ops.cache_clear()
        jax.clear_caches()
    if ber is not None:
        completed_rows = sweep_completed_rows(c, specs)
        selections = sweep_best_neuron_selections(completed_rows, specs)
        if len(selections) != 6:
            raise RuntimeError(
                f'Best-model BER requires six SNN selections, got {len(selections)}')
        checkpoint_by_name = {
            spec.storage_name: (spec, bp) for spec, bp in checkpoints}
        ber_names = [str(row['storage_name']) for _, row in selections]
        ber_names.append(DNN_SPEC.storage_name)
        ber_runs = [checkpoint_by_name[name]
                    for name in dict.fromkeys(ber_names)]
        print(f'[BER] selected best/reference models + DNN: {len(ber_runs)}',
              flush=True)
        for index, (spec, bp) in enumerate(ber_runs, 1):
            print(f'[BER {index}/{len(ber_runs)}] {spec.storage_name}', flush=True)
            ber_eval(c, spec, bp, cache, ber, EXPERIMENT_RETEST)
            jax_ops.cache_clear()
            jax.clear_caches()
    ready, reason = sweep_results_ready(c, specs, train_stamp, test_stamp)
    if not ready:
        raise RuntimeError(
            f'The sweep did not finish normally: {reason}')
    print(f'[summary] {reason}', flush=True)
    save_sweep_summary(c, specs)
    print(f'Saved experiment summary in {c.paths.summary}', flush=True)


if __name__ == '__main__':
    if sys.argv[1:] in (['--summary'], ['--plots-only']):
        save_sweep_summary(sweep_config(), sweep_scenarios())
    elif sys.argv[1:]:
        raise SystemExit(f'Usage: {SCRIPT_NAME} [--summary]')
    else:
        neuron_sweep_main()
