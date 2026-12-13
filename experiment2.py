from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile
import argparse
import dataclasses
import itertools
import unittest
from typing import Any
import codecs
import copy
import csv
import gc
import hashlib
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

# Original model definitions and shared configuration

Row = dict[str, Any]
Rows = list[Row]

ROOT = Path(__file__).resolve().parent
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
from ChannelEstimation.experiment1 import RESULTS_ROOT, ResultPaths, pooled_nmse, save_sweep_index, stamp

jax.config.update('jax_compilation_cache_dir', str(ROOT/'.jax_cache'))


# ============================================================================
# EDIT SETTINGS HERE. Optional command-line arguments override these defaults.
# Relative paths supplied on the command line are relative to the current shell.
# ============================================================================
SETTINGS = {
    'mode': 'all',                 # See --help for the available modes.
    'preset': 'full',              # full: original sweep; decay: controlled subset
    'train_data': ROOT/'exp2_dataset',
    'ber_data': ROOT/'exp2_dataset_for_ber',
    'out': RESULTS_ROOT,
    'device': 'auto',              # JAX training: auto / cuda:N / cpu
    'eval_device': 'auto',         # JAX inference: auto / cpu / cuda:N
    'epochs': 500,
    'patience': 40,
    'batch_size': 128,
    'eval_batch_size': 256,
    'test_batch_size': 512,
    'lr': 1e-3,
    'min_lr': 1e-5,
    'weight_decay': 1e-4,
    'seed': 17,
    'max_train': None,             # Optional smoke-test limits; full data by default
    'max_val': None,
    'max_test': None,              # Maximum rows per channel/SNR
    'max_ber': None,
    'max_rows': None,              # Robustness: common paired row limit
    'prior_rows': None,            # LMMSE prior uses train_y only
    'width': 256,                  # Controlled decay preset / summary
    'depth': 2,
    'steps': 4,
    'reset': 'soft',
    'taus': (1., 2., 4., 8., 16.),
    'retest': False,
    'baseline_only': False,
    'legacy_ber': True,
}

INPUT_DIM = 128
NUM_SYMBOLS = 52
TARGET_DIM = 2 * NUM_SYMBOLS
ACTIVE_FREQUENCIES = np.r_[np.arange(-26, 0), np.arange(1, 27)]
OFDM_FFT_SCALE = math.sqrt(NUM_SYMBOLS)/64
PILOT_INDICES = np.flatnonzero(np.isin(ACTIVE_FREQUENCIES, [-21, -7, 7, 21]))
DATA_INDICES = np.flatnonzero(~np.isin(np.arange(NUM_SYMBOLS), PILOT_INDICES))
SUPPORTED_NEURONS = ('LIF', 'IF', 'RF')
NEURONS = ('LIF', 'IF')
WIDTHS = (104, 128, 192, 256, 384, 512)
CHANNELS = tuple('ABCDEF')
SNRS = tuple(range(-9, 19, 3))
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
D_RELU = 1
D_MAC = 3
D_AC = 1
D_DISPATCH = 1  # per emitted hidden spike
D_NEURON = dict(IF=1, LIF=D_MAC, RF=6)
LATENCY_CONFIG_KEYS = ('mac_cycles_per_group', 'ac_cycles_per_group', 'dispatch_cycles_per_event')
EVENT_SUM_KEYS = ('event_samples', 'event_step_groups_sum', 'event_serial_groups_sum',
                  'event_active_steps_sum', 'event_ac_ops_sum', 'event_spike_sum')
B_FP32 = 4
E_MAC_PJ = 3.1
E_AC_PJ = 0.1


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
        if not self.is_dnn and self.neuron not in SUPPORTED_NEURONS:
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
                    hidden_state_cycles_per_group=update_cost(self, c),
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


@dataclass
class Cfg:
    data: Path = SETTINGS['train_data']
    ber_data: Path = SETTINGS['ber_data']
    ber_enabled: bool = True
    out: Path = SETTINGS['out']
    device: str = SETTINGS['device']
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
    dispatch_cycles_per_event: int = D_DISPATCH
    max_train: int | None = None
    max_val: int | None = None
    max_test: int | None = None
    max_ber: int | None = None
    cache: bool = True
    readout_bias: float = 4.25
    readout_scale: float = .82

    @property
    def paths(self) -> ResultPaths:
        return ResultPaths(self.out, 'exp2')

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
            if type(value) is not int or value < (0 if k == 'dispatch_cycles_per_event' else 1):
                raise ValueError(f'{k} must be an integer >= {0 if k == "dispatch_cycles_per_event" else 1}')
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
        raise FileNotFoundError(f'Dataset directory is missing: {c.data}. Select an existing dataset with --train-data.')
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
               limit=c.max_test, amp=False, device=c.device, backend='jax')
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


def update_cost(s: Spec, c: Cfg | None = None) -> int:
    """One leak MAC for LIF, one addition for IF, one ReLU group for DNN."""
    return phi_mac(1, c) if s.neuron == 'LIF' else s.state_cycles


def full_connection_cycles(s: Spec, c: Cfg | None = None) -> int:
    """Dense DNN cost or upper bound with every hidden neuron firing each step."""
    cycles = phi_mac(math.ceil(INPUT_DIM*s.w/P_MAC), c)
    if s.is_dnn:
        return (cycles+sum(phi_mac(math.ceil(a*b/P_MAC), c) for a, b in zip(s.widths, (*s.widths[1:], s.output_dim)))
                +D_RELU*sum(math.ceil(w/P_NEU) for w in s.widths))
    dispatch = latency_settings(c)['dispatch_cycles_per_event']
    events = sum(w*(dispatch+phi_ac(math.ceil(f/P_AC), c))
                 for w, f in zip(s.widths, (*s.widths[1:], s.output_dim)))
    state = update_cost(s, c)*sum(math.ceil(w/P_NEU) for w in s.widths)
    return cycles+readout_latency(s, c)+s.t*(events+state)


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
    return dict(event_samples=len(values), event_spike_sum=int(values.sum(dtype=np.int64)),
                event_step_groups_sum=int(((ops+P_AC-1)//P_AC).sum(dtype=np.int64)),
                event_serial_groups_sum=int((values*((fanouts+P_AC-1)//P_AC)[None, None, :]).sum(dtype=np.int64)),
                event_active_steps_sum=int(np.count_nonzero(values)),
                event_ac_ops_sum=int(ops.sum(dtype=np.int64)))


def _layer_event_totals(s: Spec, row: Row) -> Row:
    """Read exact per-layer totals in old and new event_costs.csv files."""
    n = int(row['event_samples'])
    counts = [int(row[f'h{j+1}_spike_sum']) for j in range(s.h)]
    if any(k < 0 or k > n*s.t*w for k, w in zip(counts, s.widths)):
        raise ValueError(f'{s.name}: invalid layer spike counts')
    fanouts = (*s.widths[1:], s.output_dim)
    totals = dict(event_spike_sum=sum(counts),
                  event_serial_groups_sum=sum(k*math.ceil(f/P_AC) for k, f in zip(counts, fanouts)),
                  event_ac_ops_sum=sum(k*f for k, f in zip(counts, fanouts)))
    for key, expected in totals.items():
        if row.get(key) not in (None, '') and float(row[key]) != expected:
            raise ValueError(f'{s.name}: {key} disagrees with hidden spike counts')
    return totals


def _event_totals(s: Spec, row: Row) -> Row | None:
    if row.get('h1_spike_sum') not in (None, '') and row.get('event_samples') not in (None, ''):
        row = row | _layer_event_totals(s, row)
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
    maxima = dict(event_spike_sum=n*s.t*sum(s.widths),
                  event_step_groups_sum=n*s.t*sum(math.ceil(w*f/P_AC) for w, f in zip(s.widths, fanouts)),
                  event_serial_groups_sum=n*s.t*sum(w*math.ceil(f/P_AC) for w, f in zip(s.widths, fanouts)),
                  event_active_steps_sum=n*s.t*len(fanouts),
                  event_ac_ops_sum=n*s.t*sum(w*f for w, f in zip(s.widths, fanouts)))
    if any(totals[key] > bound for key, bound in maxima.items()):
        raise ValueError(f'{s.name}: exact event totals exceed full firing bounds')
    if not (totals['event_active_steps_sum'] <= totals['event_spike_sum'] <= totals['event_serial_groups_sum']):
        raise ValueError(f'{s.name}: inconsistent hidden spike and group counts')
    if totals['event_step_groups_sum'] > totals['event_serial_groups_sum']:
        raise ValueError(f'{s.name}: packed AC groups exceed serial AC groups')
    return totals


def latency_resources(s: Spec, row: Row, c: Cfg | None = None) -> Row:
    """Serial-event model. Each spike costs d_ev + d_AC * ceil(fanout / P_AC).

    Hidden updates run at every step, even in the absence of spikes. The output
    contributes one readout per sample. Only the DNN counts ReLU cycles.
    """
    timing = latency_settings(c)
    input_cycles = phi_mac(math.ceil(INPUT_DIM*s.w/P_MAC), c)
    state = s.t*update_cost(s, c)*sum(math.ceil(w/P_NEU) for w in s.widths)
    readout = readout_latency(s, c)
    full = full_connection_cycles(s, c)
    common = dict(timing, input_cycles=input_cycles, hidden_state_cycles=state,
                  output_state_cycles=0, readout_cycles=readout,
                  full_connection_cycles=full, full_connection_lat_us=full/F_MHZ)
    if s.is_dnn:
        return dict(common, cycles=float(full), lat_us=full/F_MHZ, primary_method='dense',
                    hidden_mac_cycles=sum(phi_mac(math.ceil(a*b/P_MAC), c) for a, b in zip(s.widths[:-1], s.widths[1:])),
                    output_mac_cycles=phi_mac(math.ceil(s.last_width*s.output_dim/P_MAC), c),
                    dispatch_cycles=0, synaptic_cycles=0, ac_cycles=0)
    totals = _event_totals(s, row)
    if totals is not None:
        spikes = totals['event_spike_sum']/totals['event_samples']
        groups = totals['event_serial_groups_sum']/totals['event_samples']
        method = 'sample_timestep_spike_counts'
        common.update(totals)
    else:
        # For old exports the paper's linear event cost also admits per-layer rates.
        rates = [float(row[f'h{j+1}_fr']) for j in range(s.h)]
        if any(not math.isfinite(rate) or not 0 <= rate <= 1 for rate in rates):
            raise ValueError(f'{s.name}: measured firing rates must be finite and in [0,1]')
        counts = [s.t*w*r for w, r in zip(s.widths, rates)]
        spikes = math.fsum(counts)
        groups = math.fsum(k*math.ceil(f/P_AC) for k, f in zip(counts, (*s.widths[1:], s.output_dim)))
        method = 'mean_rate_approximation'
    dispatch = spikes*timing['dispatch_cycles_per_event']
    ac = phi_ac(groups, c)
    cycles = input_cycles+readout+state+dispatch+ac
    return dict(common, cycles=cycles, lat_us=cycles/F_MHZ, primary_method=method,
                synaptic_cycles=dispatch+ac, dispatch_cycles=dispatch, ac_cycles=ac,
                mean_hidden_spikes=spikes, serial_cycles=cycles, serial_lat_us=cycles/F_MHZ)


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
    for row in rows:
        if (row.get('event_samples') not in (None, '') and
                all(row.get(f'h{j+1}_spike_sum') not in (None, '') for j in range(s.h))):
            row.update(_layer_event_totals(s, row))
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


def saved_test_performance(c: Cfg, s: Spec) -> Rows:
    """Read the completed test grid and recompute NMSE from its physical-error totals."""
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
            raise ValueError(f'{s.name}: current NMSE totals required; rerun --mode train --retest')
        r.update(nmse_stats(float(r['err_sum']), float(r['target_sum']), int(r['n'])))
    return rows


def test_performance(c: Cfg, s: Spec) -> Rows:
    """Read completed physical-error totals and overlay verified event counts."""
    rows = saved_test_performance(c, s)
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
SWEEP_OMEGA_LABELS = {
    0.: '0', math.pi/16: 'pi16', math.pi/8: 'pi8',
    math.pi/4: 'pi4', math.pi/2: 'pi2',
}
SWEEP_OMEGA_DISPLAY = {'0': '0', 'pi16': 'π/16', 'pi8': 'π/8',
                       'pi4': 'π/4', 'pi2': 'π/2'}
SWEEP_OMEGA_NAMES = {'0': 'ome0', 'pi16': 'ome16', 'pi8': 'ome8',
                     'pi4': 'ome4', 'pi2': 'ome2'}
SWEEP_N_SCENARIOS = 864
SWEEP_BER_ENABLED = True

# Compatibility aliases for the original full-sweep helper functions.
EXPERIMENT_DATA = SETTINGS['train_data']
EXPERIMENT_OUTPUT = SETTINGS['out']
EXPERIMENT_EPOCHS = SETTINGS['epochs']
EXPERIMENT_PATIENCE = SETTINGS['patience']
EXPERIMENT_TRAIN_BATCH = SETTINGS['batch_size']
EXPERIMENT_EVAL_BATCH = SETTINGS['eval_batch_size']
EXPERIMENT_TEST_BATCH = SETTINGS['test_batch_size']
EXPERIMENT_LEARNING_RATE = SETTINGS['lr']
EXPERIMENT_MIN_LEARNING_RATE = SETTINGS['min_lr']
EXPERIMENT_WEIGHT_DECAY = SETTINGS['weight_decay']
EXPERIMENT_SEED = SETTINGS['seed']
EXPERIMENT_MAX_TRAIN = SETTINGS['max_train']
EXPERIMENT_MAX_VALIDATION = SETTINGS['max_val']
EXPERIMENT_MAX_TEST = SETTINGS['max_test']
EXPERIMENT_MAX_BER = SETTINGS['max_ber']
EXPERIMENT_RETEST = SETTINGS['retest']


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
        values.append('tau'+sweep_number(tau).replace('.', 'p').replace('-', 'm').replace('+', ''))
    if omega is not None:
        values.append(SWEEP_OMEGA_NAMES[sweep_omega_key(omega)])
    return '_'.join(values)


def sweep_scenarios() -> list[Spec]:
    """Return every scenario in ascending model-directory-name order."""
    specs = []
    for neuron in NEURONS:
        for widths in SWEEP_ARCHITECTURES.values():
            for reset in SWEEP_RESETS:
                if neuron == 'LIF':
                    dynamics = [(tau, None) for tau in SWEEP_LIF_TAU]
                else:
                    if neuron != 'IF':
                        raise RuntimeError(f'Unsupported active scenario neuron: {neuron}')
                    dynamics = [(None, None)]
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
    return f'W{spec.w}_H{spec.h}' if len(set(spec.widths)) == 1 else 'W'+spec.profile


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
            synaptic_cycles=pooled['synaptic_cycles'], ac_cycles=pooled['ac_cycles'],
            mean_hidden_spikes=pooled['mean_hidden_spikes'],
            resource_method=pooled['primary_method']))
    return rows


def sweep_matches(row: Row, wanted: Row) -> bool:
    return all(row.get(key) == value for key, value in wanted.items())


def sweep_reset_average_comparison(c: Cfg, rows: Rows) -> bool:
    """Summarize reset modes across architectures and validation-selected models."""
    neurons = NEURONS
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
                    neuron=wanted.get('neuron', '+'.join(NEURONS)),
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
                section='best_model_mean', panel='LIF+IF_best_mean',
                neuron='+'.join(NEURONS), architecture_id=';'.join(
                    f'{neuron}:{best_architecture[neuron]}' for neuron in neurons),
                reset=reset, timestep=timestep, scenarios=len(neurons),
                mean_nmse=float(values[index]),
                selection_validation_mean_nmse='',
                aggregation='equal arithmetic mean of active neuron-model curves'))

    width256_filters = {
        'LIF': dict(neuron='LIF', architecture_id='W256_H2', tau_m=4.),
        'IF': dict(neuron='IF', architecture_id='W256_H2'),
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
                section='W256_H2_reference_model_mean',
                panel='LIF+IF_W256_H2_reference_mean', neuron='+'.join(NEURONS),
                architecture_id='W256_H2', reset=reset,
                timestep=timestep, scenarios=len(neurons),
                mean_nmse=float(values[index]),
                selection_validation_mean_nmse='',
                aggregation='equal arithmetic mean of LIF tau=4 and IF tau=infinity curves'))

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
    # Validate the generating run, not the plotting host's device.
    saved_sig = status.get('sig') or {}
    if saved_sig.get('device'):
        expected_sig['device'] = saved_sig['device']
    if (not status.get('done') or saved_sig != expected_sig
            or not path.is_file() or status.get('file') != stamp(path)):
        raise RuntimeError(
            f'{spec.storage_name}: current BER statistics are incomplete; run --mode train')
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
    """Select the best and W256_H2_T4 reference for each active neuron."""
    available = {spec.storage_name for spec in specs}
    selections = []
    for neuron in NEURONS:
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
        print('[summary] DNN baseline unavailable. Run --mode train.', flush=True)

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
    """Mean raw-NMSE trend for LIF tau with IF as its infinite-tau limit."""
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

    if not any(math.isfinite(row['mean_nmse']) for row in records):
        return False
    write_csv(c.paths.summary/'parameter_accuracy_trends.csv', records)
    return True


def sweep_model_factor_accuracy(c: Cfg, rows: Rows, *,
                                all_parameters: bool) -> bool:
    """Average over the remaining architecture factors and resets within each tau."""
    by_tau: dict[float, Rows] = {}
    for row in rows:
        if row['architecture_id'] not in SWEEP_ARCHITECTURES or row['neuron'] not in NEURONS:
            continue
        tau = math.inf if row['neuron'] == 'IF' else float(row['tau_m'])
        by_tau.setdefault(tau, []).append(row)
    if not by_tau:
        return False
    factors = [
        ('depth', 'h', (1, 2, 3), ('L1', 'L2', 'L3')),
        ('width', 'w', WIDTHS, tuple(str(width) for width in WIDTHS)),
        ('timestep', 't', SWEEP_TIMESTEPS,
         tuple(f'T={value}' for value in SWEEP_TIMESTEPS)),
    ]
    records = []
    for factor, key, levels, labels in factors:
        for tau, group in sorted(by_tau.items()):
            if not all_parameters and tau not in (4., math.inf):
                continue
            is_if = math.isinf(tau)
            neuron = 'IF' if is_if else 'LIF'
            for level, label in zip(levels, labels):
                scores = [float(row['nmse']) for row in group if int(row[key]) == level]
                stats = nmse_distribution(np.asarray(scores), 'Model-factor')
                records.append(dict(
                    factor=factor, level=level, level_label=label,
                    neuron=neuron, tau_m=tau, scenarios=len(scores),
                    mean_nmse=stats['mean'], min_nmse=stats['minimum'],
                    max_nmse=stats['maximum'], std_nmse=stats['std'],
                    dynamics=f'tau={tau:g}',
                    architecture_scope='uniform W'+'/'.join(map(str, WIDTHS))+' x L1/2/3'))
    if not any(math.isfinite(row['mean_nmse']) for row in records):
        return False
    scope_name = ('all_parameters' if all_parameters else 'tau4')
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

    write_csv(c.paths.summary/'training_diagnostics_scenarios.csv', scenarios)
    write_csv(c.paths.summary/'training_convergence_curves.csv', curves)
    write_csv(c.paths.summary/'training_setting_summary.csv', summaries)
    return True


def sweep_architecture_resource_summary(rows: Rows) -> Rows:
    """Median and IQR over reset/neuron parameters for each architecture and T."""
    result = []
    for timestep in SWEEP_TIMESTEPS:
        for architecture in SWEEP_ARCHITECTURES:
            for neuron in NEURONS:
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


# ============================================================================
# LS/LMMSE, CFO/timing robustness evaluation (all helpers embedded below).
# ============================================================================

RB_NFFT = 64


RB_K = 52


RB_FREQUENCIES = np.r_[np.arange(-26, 0), np.arange(1, 27)]


RB_ACTIVE = RB_FREQUENCIES + 32


RB_PILOT = np.flatnonzero(np.isin(RB_FREQUENCIES, (-21, -7, 7, 21)))


RB_DATA = np.setdiff1d(np.arange(RB_K), RB_PILOT)


RB_NULL = np.setdiff1d(np.arange(RB_NFFT), RB_ACTIVE)


RB_PILOT_VALUES = np.array([1, 1, 1, -1], dtype=np.float64)


RB_FFT_SCALE = np.sqrt(RB_K) / RB_NFFT


def rb_read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def rb_read_rows(path: Path, limit: int | None = None) -> list[dict[str, str]]:
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(itertools.islice(csv.DictReader(handle), limit))


def rb_load_csv(path: Path, columns: int, limit: int | None = None) -> np.ndarray:
    value = np.loadtxt(path, delimiter=',', dtype=np.float64, ndmin=2, max_rows=limit)
    if value.ndim != 2 or value.shape[1] != columns or not len(value) or not np.isfinite(value).all():
        raise ValueError(f'{path}: expected finite nonempty [N,{columns}], got {value.shape}')
    return value


def rb_write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f'No rows to write: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def rb_unpack(value: np.ndarray) -> np.ndarray:
    if value.shape[1] % 2:
        raise ValueError('Packed complex arrays need an even column count')
    half = value.shape[1] // 2
    return value[:, :half] + 1j * value[:, half:]


def rb_spectrum(time: np.ndarray) -> np.ndarray:
    if time.shape[-1] != RB_NFFT:
        raise ValueError('OFDM block must have 64 complex samples')
    return np.fft.fftshift(np.fft.fft(time, axis=-1), axes=-1) * RB_FFT_SCALE


def rb_validate_info(info: dict[str, Any]) -> None:
    expected = dict(label_mode='channel', target_columns=104, fft_length=64,
                    num_data_symbols=1, modulation_order=64)
    for key, value in expected.items():
        if info.get(key) != value:
            raise ValueError(f'Unsupported dataset: {key}={info.get(key)!r}; expected {value}')
    if info.get('input_columns') not in (128, 384):
        raise ValueError('Expected X128 DATA or X384 L-LTF+DATA')
    if not np.array_equal(info['active_frequency_indices'], RB_FREQUENCIES):
        raise ValueError('Active subcarrier order differs')


def rb_fit_prior(train_dir: Path, max_rows: int | None) -> tuple[np.ndarray, np.ndarray, int, str]:
    info = rb_read_json(train_dir / 'dataset_info.json')
    rb_validate_info(info)
    # A nominal target still needs a window-coordinate prior for the main curves.
    # Augmented window-label training supplies that distribution directly.
    source = train_dir / 'train_y.csv'
    if info.get('channel_target', 'nominal') == 'nominal' and (train_dir/'train_h_nominal.csv').is_file():
        source = train_dir / 'train_h_nominal.csv'
    h = rb_unpack(rb_load_csv(source, 104, max_rows))
    if len(h) < 2:
        raise ValueError('At least two training channel realizations are required')
    mean = h.mean(axis=0)
    centered = h - mean
    # Row vectors store h^T. This orientation gives E[(h-mu)(h-mu)^H].
    covariance = centered.T @ centered.conj() / len(h)
    covariance = (covariance + covariance.conj().T) / 2
    values, vectors = np.linalg.eigh(covariance)
    covariance = (vectors * np.maximum(values, 0)[None, :]) @ vectors.conj().T
    return mean, covariance, len(h), str(source.resolve())


class rb_LinearMMSE:
    """Affine empirical LMMSE, with per-row scalar observation noise variance."""
    def __init__(self, mean: np.ndarray, covariance: np.ndarray, observed: np.ndarray):
        self.mean = mean
        self.observed = observed
        co = covariance[np.ix_(observed, observed)]
        self.values, self.vectors = np.linalg.eigh((co + co.conj().T)/2)
        self.values = np.maximum(self.values, 0)
        self.cross = covariance[:, observed] @ self.vectors
        self.ridge = max(float(np.trace(covariance).real / RB_K) * 1e-10, 1e-14)

    def __call__(self, ls: np.ndarray, variance: np.ndarray) -> np.ndarray:
        variance = np.asarray(variance, dtype=np.float64)
        if variance.shape != (len(ls),) or np.any(variance < 0) or not np.isfinite(variance).all():
            raise ValueError('Invalid observation-noise variance')
        coefficients = (ls - self.mean[self.observed]) @ self.vectors.conj()
        denominator = self.values[None, :] + variance[:, None] + self.ridge
        return self.mean + (coefficients / denominator) @ self.cross.T


def rb_interpolation_matrix() -> np.ndarray:
    """Piecewise linear interpolation with linear edge extrapolation."""
    xp = RB_FREQUENCIES[RB_PILOT]
    right = np.clip(np.searchsorted(xp, RB_FREQUENCIES, side='right'), 1, len(xp)-1)
    left = right - 1
    weight = (RB_FREQUENCIES-xp[left])/(xp[right]-xp[left])
    matrix = np.zeros((RB_K, len(RB_PILOT)))
    matrix[np.arange(RB_K), left] = 1-weight
    matrix[np.arange(RB_K), right] = weight
    return matrix


def rb_load_mapping(root: Path, info: dict[str, Any]) -> np.ndarray:
    path = root / info['constellation_mapping_file']
    with path.open(encoding='utf-8-sig') as handle:
        header = next(csv.reader(handle))
    if header != ['real','imag','b0','b1','b2','b3','b4','b5']:
        raise ValueError(f'{path}: unexpected mapping header')
    table = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    if (table.shape != (64,8) or not np.isfinite(table).all()
            or not np.isin(table[:,2:], (0,1)).all()
            or len(np.unique(table[:,:2], axis=0)) != 64
            or len(np.unique(table[:,2:], axis=0)) != 64):
        raise ValueError('Invalid MATLAB constellation mapping')
    return table


def rb_hard_bits(symbols: np.ndarray, mapping: np.ndarray) -> np.ndarray:
    points = mapping[:,0] + 1j*mapping[:,1]
    # Chunk large arrays to avoid an N*48*64 complex allocation.
    output = []
    for start in range(0, len(symbols), 256):
        z = symbols[start:start+256, RB_DATA]
        nearest = np.abs(z[:,:,None]-points).argmin(axis=2)
        output.append(mapping[nearest,2:].astype(np.uint8).reshape(len(z),-1))
    return np.concatenate(output)


def rb_metric(h: np.ndarray, target: np.ndarray, ydata: np.ndarray,
           truth: np.ndarray, mapping: np.ndarray) -> dict[str, Any]:
    if h.shape != target.shape or not np.isfinite(h).all():
        raise ValueError('Invalid channel prediction')
    error = float(np.sum(np.abs(h-target)**2))
    energy = float(np.sum(np.abs(target)**2))
    if energy <= 0:
        raise ValueError('Zero target energy')
    # Floor only defines pathological H_hat=0 cases, as in the original trainer.
    denominator = np.maximum(np.abs(h)**2, np.finfo(np.float64).tiny)
    z = ydata * h.conj() / denominator
    decoded = rb_hard_bits(z, mapping)
    count = int(np.count_nonzero(decoded != truth))
    # A receiver-side four-pilot common phase correction, applied equally.
    expected_pilots = h[:,RB_PILOT]*RB_PILOT_VALUES
    cpe = np.angle(np.sum(ydata[:,RB_PILOT]*expected_pilots.conj(), axis=1))
    corrected = z*np.exp(-1j*cpe[:,None])
    count_cpe = int(np.count_nonzero(rb_hard_bits(corrected, mapping) != truth))
    value = pooled_nmse(error, energy)
    return dict(n=len(h), error_energy=error, target_energy=energy,
                nmse=value, nmse_db=db(value),
                bit_errors=count, bit_errors_pilot_cpe=count_cpe,
                bit_count=truth.size, ber=count/truth.size,
                ber_pilot_cpe=count_cpe/truth.size)


def rb_load_networks(checkpoints: list[Path], device: str, batch_size: int,
                     validation_scores: dict[str, float] | None = None) -> list[tuple[str, Any]]:
    if not checkpoints:
        return []
    results = []
    for path in checkpoints:
        ckpt = load_checkpoint(path)
        if not ckpt.get('completed', False):
            raise ValueError(f'{path}: checkpoint is not marked completed')
        signature = ckpt['compatibility_signature']
        architecture = signature['scenario']
        dynamics = architecture.get('hidden_dynamics', {})
        top_dynamics = signature.get('hidden_dynamics', {})
        if architecture['model_type'] == 'DNN':
            model_spec = DNN_SPEC
        else:
            neuron = top_dynamics.get('neuron', 'LIF')
            model_spec = Spec(tuple(architecture['hidden_widths']),
                int(architecture['timesteps']), neuron=neuron,
                reset_mode=dynamics.get('reset_mode','soft'),
                tau_m=dynamics.get('tau_m'), omega=dynamics.get('omega'),
                variant=dynamics.get('variant',''))
        allowed = {field.name for field in dataclasses.fields(Cfg)}
        c = Cfg(**{k:v for k,v in ckpt.get('run_settings',{}).items() if k in allowed})
        problems = ckpt_issues(c, model_spec, ckpt)
        if problems:
            raise ValueError(f'{path}: checkpoint contract mismatch: {problems[:3]}')
        c.device, c.tbs = device, batch_size
        net = JaxNet(c, model_spec, ckpt['state'])

        def predictor(x: np.ndarray, model=net) -> np.ndarray:
            chunks = []
            for first in range(0, len(x), batch_size):
                values = x[first:first+batch_size, -INPUT_DIM:]
                prediction = model.infer(values, collect=False)['pred_physical']
                chunks.append(np.asarray(prediction))
            return rb_unpack(np.concatenate(chunks))

        label = f'NN_{model_spec.storage_name}'
        if label in {name for name,_ in results}:
            raise ValueError(f'Duplicate model name: {label}; evaluate training runs separately')
        if validation_scores is not None and ckpt.get('validation_nmse') is not None:
            validation_scores[label] = float(ckpt['validation_nmse'])
        results.append((label,predictor))
    return results


def rb_scenario_index(root: Path) -> list[dict[str, Any]]:
    path = root / 'robustness_index.csv'
    if path.is_file():
        if not (root/'robustness'/'ROBUSTNESS_COMPLETE.txt').is_file():
            raise ValueError('Robustness generation is incomplete')
        return [dict(scenario=row['scenario'], relative_path=row['relative_path'],
                     cfo_norm=float(row['cfo_norm']), cfo_hz=float(row['cfo_hz']),
                     timing_offset_samples=int(row['timing_offset_samples']),
                     rows_per_condition=int(row['rows_per_condition'])) for row in rb_read_rows(path)]
    if (root/'robustness').is_dir():
        raise ValueError('Robustness directory exists without a completed index')
    info = rb_read_json(root/'dataset_info.json')
    scenario = info.get('current_scenario', {'name':'clean','cfoNorm':0,'timingSamples':0})
    return [dict(scenario=scenario['name'], relative_path='.', cfo_norm=scenario['cfoNorm'],
                 cfo_hz=scenario['cfoNorm']*info['sample_rate']/RB_NFFT,
                 timing_offset_samples=scenario['timingSamples'],
                 rows_per_condition=info['ber_rows_per_condition'])]


def rb_evaluate(args: argparse.Namespace) -> tuple[list[dict[str,Any]], list[dict[str,Any]]]:
    train, root, out = args.train_data.resolve(), args.ber_data.resolve(), args.out.resolve()
    if any(out == p or p in out.parents or out in p.parents for p in (train, root)):
        raise ValueError('Choose --out outside dataset folders')
    out.mkdir(parents=True,exist_ok=True)
    index = rb_scenario_index(root)
    common = min(int(s['rows_per_condition']) for s in index)
    limit = common if args.max_rows is None else min(common,args.max_rows)
    if args.max_rows is not None and args.max_rows<=0:
        raise ValueError('--max-rows must be positive')
    mean,covariance,prior_rows,source = rb_fit_prior(train,args.prior_rows)
    np.savez_compressed(out/'lmmse_training_prior.npz', mean=mean,covariance=covariance,
                        training_rows=prior_rows, training_source=source)
    full_lmmse = rb_LinearMMSE(mean,covariance,np.arange(RB_K))
    pilot_lmmse = rb_LinearMMSE(mean,covariance,RB_PILOT)
    interpolate = rb_interpolation_matrix()
    validation_scores = {}
    networks = rb_load_networks(args.checkpoint,args.device,args.batch_size,validation_scores)
    run = dict(prior_source=source,prior_rows=prior_rows,
               training_impairment_mode=rb_read_json(train/'dataset_info.json').get('training_impairment_mode','unknown'),
               common_paired_rows=limit, channel_coordinates='receiver_window',
               equalizer='ordinary ZF for every method',
               cpe='both none and DATA-pilot common-phase tracking',
               known_noise='explicit oracle-noise diagnostic only',
               baseline_information=dict(RB_PILOT='same DATA64 observation as X128 SNN',
                    LLTF='two received L-LTF symbols; additional observations vs X128'),
               checkpoints=[str(p.resolve()) for p in args.checkpoint], validation_nmse=validation_scores,
               notes=['No retraining during the evaluation phase.',
                      'No residual CFO or timing correction before FFT.',
                      'Noisy packet detection / full coded PHY PER are outside scope.',
                      'CLEAN_H_REF is a diagnostic, not a claimed BER lower bound.',
                      'The LMMSE prior stays fixed across test offsets; this exposes prior mismatch.',
                      'Nominal-target networks are evaluated as direct receiver-window estimates, without true-STO correction.'])
    (out/'evaluation_info.json').write_text(json.dumps(run,indent=2),encoding='utf-8')
    rows=[]
    reference_pairs={}
    reference_nominal={}
    for scenario in index:
        folder=(root/scenario['relative_path']).resolve()
        if root not in folder.parents and folder != root:
            raise ValueError('Scenario path escapes BER root')
        if not (folder/'BER_DATASET_COMPLETE.txt').is_file():
            raise ValueError(f'Incomplete dataset: {folder}')
        info=rb_read_json(folder/'dataset_info.json')
        rb_validate_info(info)
        mapping=rb_load_mapping(folder,info)
        ltf_reference=np.asarray(info['lltf_reference_real'])+1j*np.asarray(info['lltf_reference_imag'])
        if not np.allclose(np.abs(ltf_reference),1,atol=1e-10):
            raise ValueError('Expected unit-modulus legacy L-LTF tones')
        for ch in info['channel_keys']:
            for snr in info['snr_ber']:
                suffix=f'_{ch}_{int(snr)}db.csv'
                x=rb_load_csv(folder/f'ber_x{suffix}',int(info['input_columns']),limit)
                y=rb_unpack(rb_load_csv(folder/f'ber_y{suffix}',104,limit))
                bits=rb_load_csv(folder/f'ber_bits{suffix}',288,limit)
                tx=rb_unpack(rb_load_csv(folder/f'ber_tx{suffix}',104,limit))
                meta=rb_read_rows(folder/f'ber_impairments{suffix}',limit)
                if not len(x)==len(y)==len(bits)==len(tx)==len(meta)==limit:
                    raise ValueError(f'{folder}/{suffix}: unequal row counts or truncated files')
                if not np.isin(bits,(0,1)).all():
                    raise ValueError('Bits must be binary')
                bits=bits.astype(np.uint8)
                if not np.array_equal(rb_hard_bits(tx,mapping),bits):
                    raise ValueError('Saved TX constellation and bit labels disagree')
                if any(row['channel']!=ch or int(float(row['snr_db']))!=int(snr) for row in meta):
                    raise ValueError('Metadata condition mismatch')
                delta=np.array([int(float(r['timing_offset_samples'])) for r in meta])
                if not np.all(delta==scenario['timing_offset_samples']):
                    raise ValueError('Timing scenario mismatch')
                cfo=np.array([float(r['cfo_norm']) for r in meta])
                if not np.allclose(cfo,scenario['cfo_norm'],rtol=0,atol=1e-10):
                    raise ValueError('CFO scenario mismatch')
                nominal_path=folder/f'ber_h_nominal{suffix}'
                phase=np.exp(1j*2*np.pi*delta[:,None]*RB_FREQUENCIES/RB_NFFT)
                if nominal_path.is_file():
                    nominal=rb_unpack(rb_load_csv(nominal_path,104,limit))
                else:
                    nominal=y/phase if info.get('channel_target')=='window' else y
                target=nominal*phase
                contract_target=target if info.get('channel_target')=='window' else nominal
                if not np.allclose(y,contract_target,rtol=2e-5,atol=2e-6):
                    raise ValueError('Saved channel labels violate the declared target definition')
                pair=[(int(float(r['condition_seed'])),int(float(r['source_row']))) for r in meta]
                key=(ch,int(snr))
                if key in reference_pairs:
                    stored_pair,stored_bits=reference_pairs[key]
                    if pair!=stored_pair or not np.array_equal(bits,stored_bits):
                        raise ValueError('Robustness rows are not paired to the reference')
                    if not np.allclose(nominal,reference_nominal[key],rtol=2e-6,atol=2e-6):
                        raise ValueError('Paired cases have different nominal channel realizations')
                else:
                    reference_pairs[key]=(pair,bits.copy())
                    reference_nominal[key]=nominal.copy()
                data_spectrum=rb_spectrum(rb_unpack(x[:,-128:]))
                data_active=data_spectrum[:,RB_ACTIVE]
                observed_pilot=data_active[:,RB_PILOT]/RB_PILOT_VALUES
                n0_null=np.mean(np.abs(data_spectrum[:,RB_NULL])**2,axis=1)
                estimates=[('PILOT_LS_LINEAR',observed_pilot@interpolate.T,'DATA64',False),
                    ('PILOT_LMMSE_ESTN0',pilot_lmmse(observed_pilot,n0_null),'DATA64',False)]
                lltf_path=folder/f'ber_lltf{suffix}'
                lltf=None
                if lltf_path.is_file():
                    lltf=rb_unpack(rb_load_csv(lltf_path,256,limit)).reshape(len(x),2,RB_NFFT)
                elif x.shape[1]==384:
                    lltf=rb_unpack(x[:,:256]).reshape(len(x),2,RB_NFFT)
                if lltf is not None:
                    frequency=rb_spectrum(lltf)[:,:,RB_ACTIVE]
                    ls=(frequency/ltf_reference[None,None,:]).mean(axis=1)
                    # For independent AWGN on two repetitions: E|Y1-Y2|^2 = 2*N0.
                    n0=np.mean(np.abs(frequency[:,0]-frequency[:,1])**2,axis=1)/2
                    true_n0=np.array([float(r['noise_var_freq']) for r in meta])
                    estimates.extend([
                        ('LLTF_LS',ls,'LLTF128_complex',False),
                        ('LLTF_LMMSE_ESTN0',full_lmmse(ls,n0/2),'LLTF128_complex',False),
                        ('LLTF_LMMSE_ORACLE_N0',full_lmmse(ls,true_n0/2),'LLTF128_complex+true_N0',True)])
                estimates.append(('CLEAN_H_REF',target,'clean_channel_reference',True))
                estimates.extend((name,predictor(x),'DATA64',False) for name,predictor in networks)
                diagonal=np.mean([float(r['diagonal_model_nmse']) for r in meta])
                for method,prediction,observations,oracle in estimates:
                    stats=rb_metric(prediction,target,data_active,bits,mapping)
                    # A second metric keeps the chosen supervision convention visible.
                    target_error=float(np.sum(np.abs(prediction-y)**2))
                    rows.append(dict(scenario=scenario['scenario'],cfo_norm=scenario['cfo_norm'],
                        cfo_hz=scenario['cfo_hz'],timing_offset_samples=scenario['timing_offset_samples'],
                        channel=ch,snr_db=int(snr),method=method,observations=observations,
                        oracle_information=oracle,reference='receiver_window',
                        dataset_target=info.get('channel_target','nominal'),
                        dataset_target_nmse=target_error/max(float(np.sum(np.abs(y)**2)),1e-30),
                        mean_diagonal_model_nmse=diagonal,**stats))
        print(f'[evaluate] {scenario["scenario"]}: {len(rows)} accumulated method/condition rows',flush=True)
        rb_write_rows(out/'condition_metrics.csv',rows)
    pooled=rb_pool_rows(rows)
    rb_write_rows(out/'snr_metrics.csv',pooled)
    return rows,pooled


def rb_pooled_metrics(rows: Rows) -> Row:
    """Pool error energies and bit counts before converting to dB or rates."""
    error = math.fsum(float(row['error_energy']) for row in rows)
    energy = math.fsum(float(row['target_energy']) for row in rows)
    bits = sum(int(row['bit_count']) for row in rows)
    errors = sum(int(row['bit_errors']) for row in rows)
    corrected_errors = sum(int(row['bit_errors_pilot_cpe']) for row in rows)
    nmse = pooled_nmse(error, energy)
    return dict(n=sum(int(row['n']) for row in rows), nmse=nmse, nmse_db=db(nmse),
                error_energy=error, target_energy=energy, bit_errors=errors,
                bit_errors_pilot_cpe=corrected_errors, bit_count=bits,
                ber=errors/bits, ber_pilot_cpe=corrected_errors/bits)


def rb_pool_rows(rows: Rows) -> Rows:
    groups = {}
    for row in rows:
        key = (row['scenario'], row['snr_db'], row['method'])
        groups.setdefault(key, []).append(row)
    output = []
    for group in groups.values():
        metadata = {key: group[0][key] for key in (
            'scenario', 'snr_db', 'method', 'cfo_norm', 'cfo_hz',
            'timing_offset_samples', 'observations', 'oracle_information')}
        output.append(metadata | rb_pooled_metrics(group))
    return output


RB_IF_METHODS = tuple(f'NN_IF_W256_H2_T3_{reset}' for reset in SWEEP_RESETS)
PAPER_IF_DEPTH = 2
PAPER_IF_TIMESTEPS = 4
PAPER_LLTF_ROWS_PER_CONDITION = 300
PAPER_LLTF_INPUT = 'two_lts_time_average'
# Arithmetic energy proxy for one reciprocal or square root.
PAPER_SPECIAL_OP_ADD_EQUIVALENTS = 32 + 1
PAPER_MULTIPLY_LATENCY = 2
PAPER_ADD_LATENCY = 1
PAPER_RECIPROCAL_LATENCY = 33
PAPER_SQRT_LATENCY = 33
PAPER_COMPARE_SELECT_LATENCY = 1 + 1
PAPER_GAIN_ISSUE_INTERVAL = 8


# ============================================================================
# Controlled SNR-by-decay summary.
# ============================================================================
def summarize_decay_snr(paths: ResultPaths, width: int = 256,
                        depth: int = 2, steps: int = 4, reset: str = 'soft',
                        taus: tuple[float, ...] = (1., 2., 4., 8., 16.)) -> Rows:
    if min(width, depth, steps)<=0 or any(t<=0 for t in taus):
        raise ValueError('Architecture values and taus must be positive')
    names=[(f'LIF_W{width}_H{depth}_T{steps}_'+sweep_variant(reset,tau),tau) for tau in taus]
    names.append((f'IF_W{width}_H{depth}_T{steps}_{reset}',math.inf))
    records=[]
    for name,tau in names:
        path=paths.models/name/'test.csv'
        if not path.is_file():
            print(f'[missing] {path}')
            continue
        with path.open(encoding='utf-8-sig',newline='') as f:
            source=list(csv.DictReader(f))
        groups={}
        for row in source:
            groups.setdefault(int(row['snr']),[]).append(row)
        for snr,group in sorted(groups.items()):
            e=sum(float(r['err_sum']) for r in group)
            energy=sum(float(r['target_sum']) for r in group)
            if energy<=0:
                raise ValueError(f'{path}: nonpositive target energy')
            value=pooled_nmse(e, energy)
            records.append(dict(model=name,neuron='IF' if math.isinf(tau) else 'LIF',
                tau_m='inf' if math.isinf(tau) else tau,
                decay_factor=1 if math.isinf(tau) else math.exp(-1/tau),
                snr_db=snr,width=width,depth=depth,timesteps=steps,
                reset=reset,n=sum(int(r['n']) for r in group),
                channels=';'.join(sorted({r['ch'] for r in group})),
                error_energy=e,target_energy=energy,nmse=value,
                nmse_db=10*math.log10(max(value,1e-30))))
    if not records:
        raise FileNotFoundError('No saved test.csv files match the controlled architecture')
    # Missing or unequal channel/SNR coverage must not masquerade as a decay effect.
    models=sorted({r['model'] for r in records})
    coverage={m:{(r['snr_db'],r['channels'],r['n']) for r in records if r['model']==m} for m in models}
    expected=coverage[models[0]]
    if any(c!=expected for c in coverage.values()):
        raise ValueError('Different channel/SNR/sample coverage across models; complete the evaluations first')
    path=paths.summary/'decay_snr_metrics.csv'
    write_csv(path, records)
    print(f'Done: {path.resolve()}')
    return records


def _test_pack(x):
    return np.c_[x.real,x.imag]


def _test_tx_time(active):
    grid=np.zeros((len(active),64),complex)
    grid[:,RB_ACTIVE]=active
    return np.fft.ifft(np.fft.ifftshift(grid,axes=1),axis=1)/RB_FFT_SCALE


def _test_mapping():
    bits=((np.arange(64)[:,None]>>np.arange(5,-1,-1))&1)
    levels=np.arange(-7,8,2)/np.sqrt(42)
    return np.c_[np.repeat(levels,8),np.tile(levels,8),bits]


class IntegratedNumericalTests(unittest.TestCase):
    def test_pooled_nmse(self):
        rows = [dict(n=1, err_sum=e, err_sq=e**2, target_sum=p)
                for e, p in [(2., 2.), (0., 18.)]]
        result = pool(rows, DNN_SPEC)
        self.assertAlmostEqual(result['nmse'], .1)
        self.assertAlmostEqual(result['nmse_db'], -10.)
        with self.assertRaises(ValueError):
            nmse_stats(1., 0., 1)

    def test_per_spike_latency_and_readout(self):
        # Last-layer fanout 104 requires two AC groups PER event, even when packed
        # events at the same step could share the last partially occupied group.
        s = Spec((256, 256), 3, 'IF')
        counts = np.zeros((2, 3, 2), dtype=int)
        counts[0, 0] = [2, 3]
        row = event_cost_totals(s, counts)
        result = latency_resources(s, row)
        self.assertEqual(result['cycles'], 1536+6+24+(2*5+3*3)/2)
        self.assertEqual(result['dispatch_cycles'], 2.5)
        self.assertEqual(result['ac_cycles'], 7)
        legacy = dict(row, h1_spike_sum='2', h2_spike_sum='3', output_spike_sum='99')
        legacy.pop('event_spike_sum')
        self.assertEqual(latency_resources(s, legacy)['cycles'], result['cycles'])
        with self.assertRaises(ValueError):
            latency_resources(s, legacy | dict(h1_spike_sum=5))
        lif = dataclasses.replace(s, neuron='LIF')
        self.assertEqual(latency_resources(lif, row)['cycles']-result['cycles'], 48)
        self.assertEqual(latency_resources(DNN_SPEC, {})['lat_us'], 37.02)
        self.assertEqual(s.readout_macs, 104)
        self.assertEqual(latency_resources(s, event_cost_totals(s, np.full_like(counts, 256)))['cycles'],
                         full_connection_cycles(s))
        self.assertEqual(latency_resources(s, {'h1_fr': 1/768, 'h2_fr': 1.5/768})['cycles'], result['cycles'])

    def test_fft_and_packing(self):
        rng=np.random.default_rng(5)
        z=rng.normal(size=(7,52))+1j*rng.normal(size=(7,52))
        self.assertTrue(np.allclose(rb_spectrum(_test_tx_time(z))[:,RB_ACTIVE],z))
        self.assertTrue(np.allclose(rb_unpack(_test_pack(z)),z))

    def test_lmmse_covariance_orientation(self):
        rng=np.random.default_rng(12)
        a=rng.normal(size=(52,9))+1j*rng.normal(size=(52,9))
        r=a@a.conj().T
        mu=rng.normal(size=52)+1j*rng.normal(size=52)
        for obs in (np.arange(52),RB_PILOT):
            f=rb_LinearMMSE(mu,r,obs)
            z=rng.normal(size=(4,len(obs)))+1j*rng.normal(size=(4,len(obs)))
            v=np.array([.02,.3,1.,10.])
            actual=f(z,v)
            direct=np.stack([mu+r[:,obs]@np.linalg.solve(r[np.ix_(obs,obs)]+(n+f.ridge)*np.eye(len(obs)),x-mu[obs]) for x,n in zip(z,v)])
            self.assertTrue(np.allclose(actual,direct,rtol=1e-7,atol=1e-7))

    def test_timing_sign_and_cfo(self):
        rng=np.random.default_rng(22)
        z=rng.normal(size=(1,52))+1j*rng.normal(size=(1,52))
        time=_test_tx_time(z)[0]
        burst=np.r_[time[-16:],time]
        for delta in (-8,-4,-1,0):
            shifted=burst[16+delta:16+delta+64]
            expected=z*np.exp(1j*2*np.pi*RB_FREQUENCIES*delta/64)
            self.assertTrue(np.allclose(rb_spectrum(shifted)[RB_ACTIVE],expected[0]))
        n=np.arange(len(burst))
        corrupted=burst*np.exp(1j*2*np.pi*.1*n/64)
        restored=corrupted*np.exp(-1j*2*np.pi*.1*n/64)
        self.assertTrue(np.allclose(restored,burst))

    def test_mapping_and_zf(self):
        tab=_test_mapping(); rng=np.random.default_rng(20)
        ids=rng.integers(64,size=(11,48))
        symbols=np.empty((11,52),complex)
        symbols[:,RB_DATA]=tab[ids,0]+1j*tab[ids,1]
        symbols[:,RB_PILOT]=RB_PILOT_VALUES
        bits=tab[ids,2:].reshape(11,-1).astype(np.uint8)
        h=np.full((11,52),.7+.2j)
        result=rb_metric(h,h,h*symbols,bits,tab)
        self.assertEqual(result['nmse'],0)
        self.assertEqual(result['ber'],0)
        self.assertEqual(result['ber_pilot_cpe'],0)
        phase=np.exp(.2j)
        result=rb_metric(h,h,h*symbols*phase,bits,tab)
        self.assertEqual(result['ber_pilot_cpe'],0)

    def test_interpolation(self):
        matrix=rb_interpolation_matrix()
        constant=np.full((2,4),.4+.6j)
        self.assertTrue(np.allclose(constant@matrix.T,.4+.6j))
        linear=2+.1j*RB_FREQUENCIES[RB_PILOT]
        self.assertTrue(np.allclose(linear@matrix.T,2+.1j*RB_FREQUENCIES))

    def test_full_synthetic_dataset(self):
        rng=np.random.default_rng(9)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); tr=root/'train'; ber=root/'ber'; out=root/'out'
            tr.mkdir(); ber.mkdir()
            n=8
            common=dict(label_mode='channel',target_columns=104,fft_length=64,
                num_data_symbols=1,modulation_order=64,input_columns=128,
                active_frequency_indices=RB_FREQUENCIES.tolist(),channel_target='window',
                channel_keys=['tgn_a'],snr_ber=[18],ber_rows_per_condition=n,
                sample_rate=20e6,constellation_mapping_file='qam64_mapping.csv',
                lltf_reference_real=np.ones(52).tolist(),lltf_reference_imag=np.zeros(52).tolist(),
                current_scenario=dict(name='clean',cfoNorm=0,timingSamples=0))
            for dst in (tr,ber):
                (dst/'dataset_info.json').write_text(json.dumps(common))
            train_h=(rng.normal(size=(500,1))+1j*rng.normal(size=(500,1)))*np.ones((1,52))
            np.savetxt(tr/'train_y.csv',_test_pack(train_h),delimiter=',')
            tab=_test_mapping()
            np.savetxt(ber/'qam64_mapping.csv',tab,delimiter=',',header='real,imag,b0,b1,b2,b3,b4,b5',comments='')
            ids=rng.integers(64,size=(n,48))
            tx=np.ones((n,52),complex)
            tx[:,RB_DATA]=tab[ids,0]+1j*tab[ids,1];tx[:,RB_PILOT]=RB_PILOT_VALUES
            h=np.full((n,52),.8+.3j)
            suffix='_tgn_a_18db.csv'
            for name,value in [('x',_test_pack(_test_tx_time(h*tx))),('y',_test_pack(h)),('tx',_test_pack(tx)),
                               ('h_nominal',_test_pack(h)),('bits',tab[ids,2:].reshape(n,-1)),
                               ('lltf',_test_pack(np.tile(_test_tx_time(h),(1,2))))]:
                np.savetxt(ber/f'ber_{name}{suffix}',value,delimiter=',')
            rows=[dict(channel='tgn_a',snr_db=18,source_row=i+1,condition_seed=123,
                cfo_norm=0,timing_offset_samples=0,noise_var_freq=0,diagonal_model_nmse=0) for i in range(n)]
            rb_write_rows(ber/f'ber_impairments{suffix}',rows)
            (ber/'BER_DATASET_COMPLETE.txt').write_text('complete')
            args=argparse.Namespace(train_data=tr,ber_data=ber,out=out,max_rows=None,
                prior_rows=None,trainer=None,checkpoint=[],device='cpu',batch_size=8)
            result,pooled=rb_evaluate(args)
            self.assertEqual(len(result),6)
            for row in result:
                self.assertEqual(row['ber'],0)
            self.assertTrue((out/'condition_metrics.csv').is_file())
            self.assertTrue((out/'snr_metrics.csv').is_file())
            # Add paired CFO and early-window cases, with fewer rows than control.
            robust=ber/'robustness'; robust.mkdir()
            index=[dict(scenario='clean',relative_path='.',cfo_norm=0,cfo_hz=0,
                        timing_offset_samples=0,rows_per_condition=n)]
            for label,cfo,delta in [('cfo_test',.1,0),('timing_test',0,-4)]:
                dst=robust/label;dst.mkdir()
                local=dict(common,current_scenario=dict(name=label,cfoNorm=cfo,timingSamples=delta),ber_rows_per_condition=4)
                (dst/'dataset_info.json').write_text(json.dumps(local))
                (dst/'BER_DATASET_COMPLETE.txt').write_text('complete')
                (dst/'qam64_mapping.csv').write_bytes((ber/'qam64_mapping.csv').read_bytes())
                phase=np.exp(1j*2*np.pi*RB_FREQUENCIES*delta/64)
                hw=h[:4]*phase
                data_time=_test_tx_time(hw*tx[:4])*np.exp(1j*2*np.pi*cfo*(np.arange(64)+176+delta)/64)
                ltf_time=np.tile(_test_tx_time(hw),(1,2))*np.exp(1j*2*np.pi*cfo*(np.arange(128)+32+delta)/64)
                for name,value in [('x',_test_pack(data_time)),('y',_test_pack(hw)),('h_nominal',_test_pack(h[:4])),
                                   ('tx',_test_pack(tx[:4])),('bits',tab[ids[:4],2:].reshape(4,-1)),('lltf',_test_pack(ltf_time))]:
                    np.savetxt(dst/f'ber_{name}{suffix}',value,delimiter=',')
                metadata=[dict(row,cfo_norm=cfo,timing_offset_samples=delta) for row in rows[:4]]
                rb_write_rows(dst/f'ber_impairments{suffix}',metadata)
                index.append(dict(scenario=label,relative_path='robustness/'+label,cfo_norm=cfo,
                                  cfo_hz=cfo*20e6/64,timing_offset_samples=delta,rows_per_condition=4))
            rb_write_rows(ber/'robustness_index.csv',index)
            (robust/'ROBUSTNESS_COMPLETE.txt').write_text('complete')
            paths = ResultPaths(root/'out_paired', 'exp2')
            args.out=paths.summary
            paired, _ = rb_evaluate(args)
            self.assertTrue((paths.summary/'snr_metrics.csv').is_file())
            self.assertEqual(len(paired),18)
            self.assertTrue(all(row['n']==4 for row in paired))
            self.assertFalse((paths.root/'plot').exists())
            # Within-CP timing must be fully absorbed by the exact window reference.
            oracle=[r for r in paired if r['scenario']=='timing_test' and r['method']=='CLEAN_H_REF'][0]
            self.assertEqual(oracle['ber'],0)



class IntegratedNetworkTests(unittest.TestCase):
    def test_factor_summary_keeps_each_tau(self):
        rows = []
        for spec in sweep_scenarios():
            # Only the reset contribution should be averaged within each tau.
            score = (32 if spec.neuron == 'IF' else spec.tau_m) + int(spec.reset_mode == 'hard')
            rows.append(dict(neuron=spec.neuron, tau_m=spec.tau_m, nmse=score,
                             architecture_id=sweep_architecture_id(spec), h=spec.h, w=spec.w, t=spec.t))
        with tempfile.TemporaryDirectory() as temporary:
            c = Cfg(out=Path(temporary))
            self.assertTrue(sweep_model_factor_accuracy(c, rows, all_parameters=True))
            records = read_csv(c.paths.summary/'model_factor_accuracy_all_parameters.csv')
        for factor in ('depth', 'width', 'timestep'):
            points = [row for row in records if row['factor'] == factor]
            self.assertEqual({float(row['tau_m']) for row in points}, {*SWEEP_LIF_TAU, math.inf})
            for row in points:
                expected = 32 if row['neuron'] == 'IF' else float(row['tau_m'])
                self.assertAlmostEqual(float(row['mean_nmse']), expected + .5)

    def test_original_full_sweep_and_controlled_subset(self):
        sweep = sweep_scenarios()
        self.assertEqual(len(sweep), 864)
        self.assertEqual({spec.neuron for spec in sweep}, {'LIF', 'IF'})
        args = argparse.Namespace(width=256, depth=2, steps=4, reset='soft',
                                  taus=[1., 2., 4., 8., 16.])
        selected = controlled_specs(args)
        self.assertEqual(len(selected), 6)
        self.assertEqual(len({s.storage_name for s in selected}), 6)
        self.assertAlmostEqual(selected[0].rho, math.exp(-1.))
        self.assertEqual(selected[-1].rho, 1.)
        args.taus = [.5, 1.5]
        self.assertEqual(controlled_specs(args)[0].storage_name,
                         'LIF_W256_H2_T4_soft_tau0p5')

    def test_checkpoint_forward_and_backward(self):
        config = Cfg(device='cpu', tbs=5)
        specs = [DNN_SPEC, Spec((8,), 3, 'LIF', tau_m=4., variant='soft_tau4'),
                 Spec((8,), 3, 'IF', variant='soft'),
                 Spec((8,), 3, 'RF', tau_m=2., omega=math.pi/8, variant='soft_tau2_ome8')]
        x = np.random.default_rng(17).standard_normal((5, INPUT_DIM)).astype(np.float32)
        with tempfile.TemporaryDirectory() as temporary:
            paths, expected = [], {}
            for spec in specs:
                net = JaxNet(config, spec)
                pred = net.infer(x, collect=False)['pred_physical']
                self.assertEqual(pred.shape, (5, TARGET_DIM))
                grads = jax.grad(lambda p: (net.ops['forward'](p, x)['pred_physical']**2).mean())(net.p)
                self.assertEqual(set(grads), set(net.p))
                self.assertTrue(all(np.isfinite(v).all() for v in jax.device_get(grads).values()))
                checkpoint = dict(completed=True, state=net.state_dict(),
                    compatibility_signature=net_sig(config, spec),
                    run_settings=asdict(config), validation_nmse=1.)
                self.assertEqual(ckpt_issues(config, spec, checkpoint), [])
                path = Path(temporary)/(spec.storage_name+'.npz')
                save_checkpoint(path, checkpoint)
                paths.append(path)
                expected['NN_'+spec.storage_name] = rb_unpack(np.asarray(pred))
            for name, predictor in rb_load_networks(paths, 'cpu', 2):
                np.testing.assert_allclose(predictor(x), expected[name], rtol=2e-5, atol=2e-5)

    def test_spiking_readout_and_events(self):
        config = Cfg(device='cpu', tbs=4)
        x = np.zeros((2, INPUT_DIM), np.float32)
        x[:, :INPUT_DIM//2] = np.array([[1.0], [2.0]])
        weights = {'input_layer.weight': np.zeros((1, INPUT_DIM), np.float32),
                   'input_layer.bias': np.zeros(1, np.float32),
                   'output_layer.weight': np.full((TARGET_DIM, 1), .75, np.float32)}
        weights['input_layer.weight'][0, 0] = .8
        for neuron, tau, omega in [('LIF', 2., None), ('IF', None, None),
                                   ('RF', 2., math.pi/8)]:
            for reset in ('hard', 'soft'):
                spec = Spec((1,), 5, neuron, tau_m=tau, omega=omega, reset_mode=reset)
                net = JaxNet(config, spec, weights)
                out = jax.device_get(net.infer(x, events=True))
                voltage = quadrature = 0.
                spikes = []
                for _ in range(spec.t):
                    angle = omega or 0.
                    pre = spec.rho*(math.cos(angle)*voltage-math.sin(angle)*quadrature)+.8
                    quadrature = spec.rho*(math.sin(angle)*voltage+math.cos(angle)*quadrature)
                    spike = int(pre >= config.threshold)
                    spikes.append(spike)
                    voltage = pre*(1-spike) if reset == 'hard' else pre-config.threshold*spike
                np.testing.assert_array_equal(out['spike_counts'][:, :, 0], [spikes, spikes])
                expected = (.75*sum(spikes)-config.readout_bias)*config.readout_scale
                np.testing.assert_allclose(out['pred_physical'], np.full((2, TARGET_DIM), expected)
                                           * np.array([[1.], [2.]]), rtol=2e-5, atol=2e-5)


# ============================================================================
# Training, robustness evaluation and reporting entry points.
# ============================================================================
def controlled_specs(args: argparse.Namespace) -> list[Spec]:
    widths = (int(args.width),)*int(args.depth)
    specs = [Spec(widths, int(args.steps), 'LIF', reset_mode=args.reset,
                  tau_m=float(tau), variant=sweep_variant(args.reset, float(tau)))
             for tau in args.taus]
    specs.append(Spec(widths, int(args.steps), 'IF', reset_mode=args.reset,
                      variant=sweep_variant(args.reset)))
    names = [spec.storage_name for spec in specs]
    if len(set(names)) != len(names):
        raise ValueError('Time constants generate duplicate model names')
    return specs


def config_from_args(args: argparse.Namespace) -> Cfg:
    config = Cfg(data=args.train_data, ber_data=args.ber_data, out=args.out,
        device=args.device, seed=args.seed, epochs=args.epochs,
        patience=args.patience, bs=args.batch_size, ebs=args.eval_batch_size,
        tbs=args.test_batch_size, lr=args.lr, min_lr=args.min_lr,
        wd=args.weight_decay, max_train=args.max_train, max_val=args.max_val,
        max_test=args.max_test, max_ber=args.max_ber,
        ber_enabled=args.legacy_ber, workers=0)
    config.validate()
    return config


def selected_specs(args: argparse.Namespace) -> list[Spec]:
    return sweep_scenarios() if args.preset == 'full' else controlled_specs(args)


def release_jax_cache() -> None:
    jax_ops.cache_clear()
    jax.clear_caches()
    gc.collect()


def save_compact_training_reports(c: Cfg, specs: list[Spec]) -> None:
    """Save pooled test statistics for the controlled subset."""
    records = []
    for spec in [*specs, DNN_SPEC]:
        checkpoint = completed_checkpoint(c, spec)
        path = csv_path(c, 'test', spec)
        if checkpoint is None or not path.is_file():
            continue
        rows = test_performance(c, spec)
        for snr in SNRS:
            group = [r for r in rows if int(r['snr']) == snr]
            pooled = pool(group, spec, snr=snr, c=c)
            records.append(dict(storage_name=spec.storage_name,
                snr_db=snr, neuron=spec.neuron, tau_m=spec.tau_m,
                decay_factor='' if spec.is_dnn else spec.rho,
                **pooled))
    if not records:
        raise FileNotFoundError('No completed mixed-SNR test results to report')
    write_csv(c.paths.summary/'network_snr_metrics.csv', records)


def run_training_phase(args: argparse.Namespace, c: Cfg, specs: list[Spec]) -> None:
    c.out.mkdir(parents=True, exist_ok=True)
    write_csv(c.paths.summary/'scenarios.csv',
              [sweep_scenario_row(spec, c) for spec in specs])
    train_files, test_files = data_stamp(c, True), data_stamp(c, False)
    # Catch missing regular BER files before a long training sweep.
    ber_context = ber_setup(c) if c.ber_enabled else None
    set_device(c)
    cache = Cache(c)
    datasets = train_data(c, cache, specs[0])
    runs = sorted([*specs, DNN_SPEC], key=lambda spec: spec.storage_name)
    checkpoints = []
    print(f'[training] preset={args.preset}; {len(specs)} SNN + 1 DNN', flush=True)
    for number, spec in enumerate(runs, 1):
        print(f'[train {number}/{len(runs)}] {spec.storage_name}', flush=True)
        checkpoint = fit(c, spec, datasets, train_files)
        checkpoints.append((spec, checkpoint))
        release_jax_cache()
    # Release the complete train/validation arrays before robustness inference.
    del datasets
    gc.collect()
    for number, (spec, checkpoint) in enumerate(checkpoints, 1):
        print(f'[test {number}/{len(runs)}] {spec.storage_name}', flush=True)
        test(c, spec, checkpoint, cache, test_files, args.retest)
        release_jax_cache()
    if ber_context is not None:
        if args.preset == 'full':
            rows = sweep_completed_rows(c, specs)
            chosen = sweep_best_neuron_selections(rows, specs)
            selected_names = {str(row['storage_name']) for _, row in chosen}
            selected_names.add(DNN_SPEC.storage_name)
            ber_runs = [(spec, checkpoint) for spec, checkpoint in checkpoints
                        if spec.storage_name in selected_names]
        else:
            ber_runs = checkpoints
        for number, (spec, checkpoint) in enumerate(ber_runs, 1):
            print(f'[clean BER {number}/{len(ber_runs)}] {spec.storage_name}', flush=True)
            ber_eval(c, spec, checkpoint, cache, ber_context, args.retest)
            release_jax_cache()
    if args.preset == 'full':
        save_sweep_summary(c, specs)
    else:
        save_compact_training_reports(c, specs)
    release_jax_cache()


def automatic_checkpoints(args: argparse.Namespace, c: Cfg,
                          specs: list[Spec]) -> list[Path]:
    if args.baseline_only:
        return []
    if args.checkpoint:
        return list(dict.fromkeys(path.resolve() for path in args.checkpoint))
    fixed_candidates = []
    for method in RB_IF_METHODS:
        path = checkpoint_path(c.paths.models/method.removeprefix('NN_'), 'best')
        if path.is_file():
            ckpt = load_checkpoint(path)
            score = ckpt.get('validation_nmse')
            if ckpt.get('completed') and score is not None and math.isfinite(score):
                fixed_candidates.append((float(score), method, path))
    fixed = [min(fixed_candidates)[2]] if fixed_candidates else []
    if args.preset == 'decay':
        paths = [checkpoint_path(folder(c, spec), 'best') for spec in [*specs, DNN_SPEC]]
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f'Missing {len(missing)} controlled checkpoints; first: {missing[0]}. '
                'Run --preset decay, supply --checkpoint, or use --baseline-only.')
        return list(dict.fromkeys(paths + fixed))
    # Use validation scores only; no test-NMSE or BER tuning selects a model.
    candidates = []
    for spec in specs:
        path = checkpoint_path(folder(c, spec), 'best')
        if not path.is_file():
            continue
        checkpoint = load_checkpoint(path)
        score = checkpoint.get('validation_nmse')
        if checkpoint.get('completed', False) and isinstance(score, (int, float)) \
                and math.isfinite(score):
            candidates.append((float(score), spec, path))
    chosen = fixed
    for neuron in NEURONS:
        for reference in (False, True):
            group = [item for item in candidates if item[1].neuron == neuron
                     and (not reference or (item[1].widths == (256, 256)
                                            and item[1].t == 4))]
            if group:
                chosen.append(min(group, key=lambda item: item[0])[2])
    paper_if = [(score, path) for score, spec, path in candidates
                if spec.neuron == 'IF' and len(spec.widths) == PAPER_IF_DEPTH
                and spec.t == PAPER_IF_TIMESTEPS]
    if paper_if:
        chosen.append(min(paper_if)[1])
    # Include the complete controlled decay family when those checkpoints exist.
    for spec in [*controlled_specs(args), DNN_SPEC]:
        path = checkpoint_path(folder(c, spec), 'best')
        if path.is_file() and load_checkpoint(path).get('completed', False):
            chosen.append(path)
    chosen = list(dict.fromkeys(chosen))
    if not chosen:
        raise FileNotFoundError('No completed neural checkpoints were found. '
                                'Train first, pass --checkpoint, or use --baseline-only.')
    return chosen


def preflight_robustness(args: argparse.Namespace) -> None:
    for root in (args.train_data, args.ber_data):
        rb_validate_info(rb_read_json(root/'dataset_info.json'))
    index = rb_scenario_index(args.ber_data)
    if not index:
        raise ValueError('Empty robustness scenario index')
    for scenario in index:
        folder = (args.ber_data/scenario['relative_path']).resolve()
        if folder != args.ber_data and args.ber_data not in folder.parents:
            raise ValueError('Scenario path escapes the BER folder')
        if not (folder/'BER_DATASET_COMPLETE.txt').is_file():
            raise FileNotFoundError(f'Unfinished MATLAB dataset: {folder}')
        info = rb_read_json(folder/'dataset_info.json')
        rb_validate_info(info)
        for channel in info['channel_keys']:
            for snr in info['snr_ber']:
                suffix = f'_{channel}_{int(snr)}db.csv'
                for kind in ('x', 'y', 'bits', 'tx', 'impairments'):
                    path = folder/f'ber_{kind}{suffix}'
                    if not path.is_file():
                        raise FileNotFoundError(
                            f'Missing BER input declared by {folder/"dataset_info.json"}: {path}')
    print(f'[data] {len(index)} completed BER/robustness scenarios', flush=True)


def run_robustness_phase(args: argparse.Namespace, c: Cfg, specs: list[Spec]) -> None:
    checkpoints = automatic_checkpoints(args, c, specs)
    device = args.eval_device
    if not checkpoints:
        device = 'cpu'
    elif device == 'auto':
        device = c.device
    print(f'[robustness] LS/LMMSE + {len(checkpoints)} neural checkpoints; device={device}', flush=True)
    for path in checkpoints:
        print(f'  {path}', flush=True)
    destination = c.paths.summary
    options = argparse.Namespace(train_data=c.data, ber_data=c.ber_data,
        out=destination, max_rows=args.max_rows, prior_rows=args.prior_rows,
        checkpoint=checkpoints, device=device, batch_size=args.test_batch_size)
    rb_evaluate(options)
    print(f'[robustness done] {destination}', flush=True)


def run_summary_phase(args: argparse.Namespace, c: Cfg, *, optional: bool = False) -> None:
    metrics = c.paths.summary/'snr_metrics.csv'
    sweep = c.paths.summary/'neuron_sweep_results.csv'
    report_only = args.mode == 'summary'
    has_metrics = report_only and metrics.is_file()
    has_sweep = report_only and args.preset == 'full' and (
        sweep.is_file() or csv_path(c, 'test', sweep_scenarios()[0]).is_file())
    if has_sweep:
        # Recompute cost from verified event totals, never from historical lat_us.
        specs = sweep_scenarios()
        if all(csv_path(c, 'test', spec).is_file() and
               checkpoint_path(folder(c, spec), 'best').is_file() for spec in specs):
            save_sweep_summary(c, specs)
        elif sweep.is_file():
            # A portable CSV-only export still supports accuracy comparisons.
            rows = read_csv(sweep)
            sweep_model_factor_accuracy(c, rows, all_parameters=True)
            sweep_model_factor_accuracy(c, rows, all_parameters=False)
    paths = [folder(c, spec)/'test.csv' for spec in controlled_specs(args)]
    if (optional or has_metrics or has_sweep) and not any(path.is_file() for path in paths):
        print('[summary] No controlled-decay test results; summary skipped.', flush=True)
        return
    summarize_decay_snr(c.paths, width=args.width,
        depth=args.depth, steps=args.steps, reset=args.reset,
        taus=tuple(args.taus))


def paper_lltf_events(results_root: Path, ber_data: Path, device: str, batch_size: int) -> None:
    """Collect hidden and output spike totals from the two clean LTS observations."""
    clean = next(s for s in rb_scenario_index(ber_data)
                 if s['cfo_norm'] == 0 and s['timing_offset_samples'] == 0)
    source = ber_data/clean['relative_path']
    info = rb_read_json(source/'dataset_info.json')
    rb_validate_info(info)
    received = []
    for channel in info['channel_keys']:
        for snr in info['snr_ber']:
            path = source/f'ber_lltf_{channel}_{int(snr)}db.csv'
            packed = rb_load_csv(path, 4*RB_NFFT, PAPER_LLTF_ROWS_PER_CONDITION)
            if len(packed) != PAPER_LLTF_ROWS_PER_CONDITION:
                raise ValueError(f'Incomplete L-LTF resource workload: {path}')
            lts = rb_unpack(packed).reshape(len(packed), 2, RB_NFFT)
            averaged = lts.mean(axis=1)
            received.append(np.concatenate((averaged.real, averaged.imag), axis=1))
    samples = np.concatenate(received).astype(np.float32)
    specs = [spec for spec in sweep_scenarios() if spec.t == PAPER_IF_TIMESTEPS]
    config = Cfg(out=results_root, device=device, tbs=batch_size)
    events = []
    for index, spec in enumerate(specs, 1):
        path = checkpoint_path(folder(config, spec), 'best')
        net, checkpoint = load_net(config, spec, path)
        if not checkpoint.get('completed', False):
            raise ValueError(f'Incomplete L-LTF resource checkpoint: {path}')
        counts = []
        output_spikes = 0
        for i in range(0, len(samples), batch_size):
            batch = net.infer(samples[i:i+batch_size], collect=False, events=True)
            counts.append(np.asarray(batch['spike_counts']))
            output_spikes += int(np.asarray(batch['output_spike_counts']).sum(dtype=np.int64))
        events.append(dict(storage_name=spec.storage_name, observations=PAPER_LLTF_INPUT,
                           output_spike_sum=output_spikes,
                           **event_cost_totals(spec, np.concatenate(counts))))
        if index % 18 == 0 or index == len(specs):
            release_jax_cache()
            print(f'[paper L-LTF] {index}/{len(specs)} checkpoints, {len(samples)} LTS pairs each', flush=True)
    write_csv(csv_path(config, 'paper_lltf_event_totals'), events)


def paper_arithmetic_energy(real_multiplies: float, real_additions: float) -> float:
    # Apply the existing unit prices to scalar operations. The 3.1 pJ price
    # is for one integer multiply in Horowitz, ISSCC 2014, Fig. 1.1.9.
    return (E_MAC_PJ*real_multiplies + E_AC_PJ*real_additions)/1000


def paper_online_lltf_energy() -> float:
    """Arithmetic energy of two FFTs and the online full-rank LMMSE."""
    tones = RB_K
    stages = RB_NFFT.bit_length()-1
    butterflies_per_stage = RB_NFFT//2
    butterflies = stages*butterflies_per_stage
    partial_lengths = [2**stage for stage in range(2, stages+1)]
    fft_products = sum((RB_NFFT//length)*(length//2-2) for length in partial_lengths)
    mv_multiplies = 4*tones**2
    mv_additions = 2*tones**2+2*tones*(tones-1)
    # Two FFTs, averaged LS, noise, spectral gain, scaling, and two dense MVs.
    real_multiplies = (8*fft_products+2*tones+(2*tones+1)
                       +tones+2*tones+2*mv_multiplies)
    real_additions = (2*(4*butterflies+2*fft_products)+2*tones+(4*tones-1)
                      +tones+2*mv_additions)
    reciprocal_add_equivalents = tones*PAPER_SPECIAL_OP_ADD_EQUIVALENTS
    return paper_arithmetic_energy(real_multiplies, real_additions+reciprocal_add_equivalents)


def paper_neural_normalization_energy(output_dim: int) -> float:
    """Count guarded peak/RMS normalization and output unscaling in jax_ops."""
    # Scale by inverse peak, square, normalize by inverse RMS, and restore RMS.
    multiplies = 3*INPUT_DIM+2+output_dim
    # Proxy: two reciprocals and one square root, each using 33 add/subtract steps.
    additions = INPUT_DIM-1+3*PAPER_SPECIAL_OP_ADD_EQUIVALENTS
    return paper_arithmetic_energy(multiplies, additions)


def paper_neural_energy(spec: Spec, events: Row) -> float:
    normalization = paper_neural_normalization_energy(spec.output_dim)
    lts_average = paper_arithmetic_energy(INPUT_DIM, INPUT_DIM)
    if spec.is_dnn:
        return paper_arithmetic_energy(spec.macs, spec.macs)+lts_average+normalization

    totals = _event_totals(spec, events)
    if totals is None:
        raise ValueError(f'{spec.storage_name}: exact L-LTF event totals are required')
    samples = totals['event_samples']
    hidden_spikes = totals['event_spike_sum']/samples
    output_count = int(events['output_spike_sum'])
    if not 0 <= output_count <= samples*spec.t*spec.output_dim:
        raise ValueError(f'{spec.storage_name}: output spike count is out of range')
    output_spikes = output_count/samples
    accumulations = totals['event_ac_ops_sum']/samples
    macs = INPUT_DIM*spec.w+spec.readout_macs

    # Bias seeds the accumulator. Hard reset selects zero; soft reset subtracts
    # only on spikes. The output always uses soft reset and counts its spikes.
    hidden_updates = spec.t*sum(spec.widths)
    state_multiplies = (hidden_updates if spec.neuron == 'LIF' else 0)+spec.output_dim
    soft_hidden = spec.reset_mode == 'soft'
    state_additions = (hidden_updates+spec.t*spec.output_dim+soft_hidden*hidden_spikes
                       +2*output_spikes+spec.output_dim)
    energy = paper_arithmetic_energy(macs+state_multiplies, macs+accumulations+state_additions)
    return energy+lts_average+normalization


def paper_group_cycles(jobs: int, lanes: int, interval: int, completion: int) -> int:
    """Elapsed cycles from the first issue to the last group's result."""
    return (math.ceil(jobs/lanes)-1)*interval+completion if jobs else 0


def paper_online_lltf_latency(*, mv_interval: int = D_MAC,
                              gain_interval: int = PAPER_GAIN_ISSUE_INTERVAL) -> float:
    """Buffer-to-output latency of the full-rank FFT + LMMSE schedule."""
    tones = RB_K
    complex_lanes = min(P_MAC, P_AC)//4
    tone_lanes = min(P_MAC, P_AC)//2
    add, multiply = PAPER_ADD_LATENCY, PAPER_MULTIPLY_LATENCY
    complex_completion = multiply+2*add
    butterflies = RB_NFFT//2
    fft_stages = RB_NFFT.bit_length()-1
    fft = (2*paper_group_cycles(butterflies, complex_lanes, D_MAC, add)
           +(fft_stages-2)*paper_group_cycles(
               butterflies, complex_lanes, D_MAC, complex_completion))
    ls = paper_group_cycles(tones, tone_lanes, D_MAC, add+multiply)
    noise = (paper_group_cycles(tones, tone_lanes, complex_completion, complex_completion)
             +(tones-1).bit_length()*add+multiply)
    first_mv = paper_group_cycles(tones**2, complex_lanes-1, mv_interval, complex_completion)
    second_mv = paper_group_cycles(tones**2, complex_lanes, mv_interval, complex_completion)
    gain = paper_group_cycles(tones, 1, gain_interval, add+PAPER_RECIPROCAL_LATENCY+multiply)
    scale = paper_group_cycles(tones, complex_lanes, D_MAC, multiply)
    cycles = (2*fft+ls+noise+PAPER_COMPARE_SELECT_LATENCY
              +max(first_mv, gain)+scale+second_mv)
    return cycles/F_MHZ


def paper_neural_latency(spec: Spec, events: Row, *, mac_interval: int = D_MAC,
                         state_timing: tuple[int, int] | None = None) -> float:
    """Latency under the shared timing model, with optional state-group pipelining."""
    add, multiply = PAPER_ADD_LATENCY, PAPER_MULTIPLY_LATENCY
    mac_completion = add+multiply
    average = paper_group_cycles(INPUT_DIM, min(P_MAC, P_AC), D_MAC, mac_completion)
    tree_levels = (INPUT_DIM-1).bit_length()
    norm = ((tree_levels+2)*PAPER_COMPARE_SELECT_LATENCY+tree_levels*add
            +(3*math.ceil(INPUT_DIM/P_MAC)+2)*multiply
            +2*PAPER_RECIPROCAL_LATENCY+PAPER_SQRT_LATENCY)
    restore = math.ceil(spec.output_dim/P_MAC)*multiply
    projection = paper_group_cycles(INPUT_DIM*spec.w, min(P_MAC, spec.w),
                                    mac_interval, mac_completion)
    if spec.is_dnn:
        dense = projection+sum(paper_group_cycles(a*b, min(P_MAC, b), mac_interval, mac_completion)
                               for a, b in zip(spec.widths, (*spec.widths[1:], spec.output_dim)))
        relu = D_RELU*sum(math.ceil(w/P_NEU) for w in spec.widths)
        return (average+norm+dense+relu+restore)/F_MHZ

    totals = _event_totals(spec, events)
    if totals is None:
        raise ValueError(f'{spec.storage_name}: exact L-LTF event totals are required')
    # Totals count each sample/layer/step's ceil(ACs/P_AC) and nonempty startup.
    spk = (D_AC*totals['event_step_groups_sum']
           +D_DISPATCH*totals['event_active_steps_sum'])/totals['event_samples']
    if state_timing is None:
        state_timing = (1, 1) if spec.neuron == 'IF' else (3, 3)
    hidden_update = spec.t*sum(paper_group_cycles(w, P_NEU, *state_timing) for w in spec.widths)
    hidden_groups = sum(math.ceil(w/P_NEU) for w in spec.widths)
    output_groups = math.ceil(spec.output_dim/P_NEU)
    soft_hidden = spec.reset_mode == 'soft'
    # Output update, output spike counting, threshold/selection and soft resets.
    state_extra = spec.t*((hidden_groups+output_groups)*PAPER_COMPARE_SELECT_LATENCY
                          +(soft_hidden*hidden_groups+3*output_groups)*add)
    state_extra += output_groups*mac_completion
    affine = paper_group_cycles(spec.readout_macs, P_MAC, mac_interval, mac_completion)
    return (average+norm+projection+spk+hidden_update+state_extra+affine+restore)/F_MHZ


def paper_snr_nmse(c: Cfg, specs: list[Spec], tests: dict[str, Row]) -> dict[Spec, np.ndarray]:
    by_snr = {}
    coverage = None
    for spec in specs:
        rows = saved_test_performance(c, spec)
        counts = {(row['ch'], int(row['snr'])): int(row['n']) for row in rows}
        errors = math.fsum(float(row['err_sum']) for row in rows)
        targets = math.fsum(float(row['target_sum']) for row in rows)
        test = tests[spec.storage_name]
        if coverage is None:
            coverage = counts
        if (counts != coverage or sum(counts.values()) != int(test['n'])
                or not math.isclose(targets, float(test['target_sum']))
                or not math.isclose(pooled_nmse(errors, targets), float(test['nmse']))):
            raise ValueError(f'{spec.name}: SNR test data disagrees with the paired sweep')
        groups = [[row for row in rows if int(row['snr']) == snr] for snr in SNRS]
        by_snr[spec] = np.asarray([pooled_nmse(
            math.fsum(float(row['err_sum']) for row in group),
            math.fsum(float(row['target_sum']) for row in group)) for group in groups])
    return by_snr


def paper_width_training_samples(specs: list[Spec], diagnostics: dict[str, Row],
                                 timestep: int) -> tuple[np.ndarray, np.ndarray]:
    by_width = [[diagnostics[spec.storage_name] for spec in specs
                 if spec.t == timestep and spec.w == width] for width in WIDTHS]
    train = np.asarray([[float(row['best_train_nmse']) for row in group] for group in by_width])
    validation = np.asarray([[float(row['best_validation_nmse']) for row in group] for group in by_width])
    return train.T, validation.T


def depth_factor_means(specs: list[Spec], tests: dict[str, Row]) -> tuple[Rows, dict[int, Rows]]:
    """Return width and timestep means for matched L=2 and L=3 sweeps."""
    samples: dict[tuple[str, int, float], list[tuple[float, float]]] = {}
    for spec in specs:
        if spec.h != 2:
            continue
        deeper = dataclasses.replace(spec, widths=(spec.w,)*3)
        scores = (float(tests[spec.storage_name]['nmse']), float(tests[deeper.storage_name]['nmse']))
        tau = math.inf if spec.tau_m is None else spec.tau_m
        for factor, level in (('width', spec.w), ('timestep', spec.t)):
            samples.setdefault((factor, level, tau), []).append(scores)
    rows = []
    by_depth: dict[int, Rows] = {2: [], 3: []}
    for (factor, level, tau), pairs in samples.items():
        group = dict(factor=factor, level=level, tau_m=tau)
        rows.append(group | dict(mean_nmse=math.fsum((l2+l3)/2 for l2, l3 in pairs)/len(pairs)))
        for depth, values in zip((2, 3), zip(*pairs)):
            by_depth[depth].append(group | dict(mean_nmse=math.fsum(values)/len(values)))
    return rows, by_depth


def saved_depth_factor_means(source: Path, specs: list[Spec]) -> dict[int, Rows]:
    expected = {spec.storage_name for spec in specs if spec.h in (2, 3)}
    rows = [row for row in read_csv(source) if row['storage_name'] in expected]
    tests = {row['storage_name']: row for row in rows}
    if len(rows) != len(tests) or set(tests) != expected:
        raise ValueError(f'{source}: the comparison needs the complete L=2 and L=3 IF/LIF sweep')
    for name, row in tests.items():
        value = pooled_nmse(float(row['err_sum']), float(row['target_sum']))
        if not math.isclose(value, float(row['nmse']), rel_tol=1e-12):
            raise ValueError(f'{source} ({name}): NMSE disagrees with the saved test totals')
    _, by_depth = depth_factor_means(specs, tests)
    return by_depth


def architecture_snr_metrics(c: Cfg) -> Rows:
    """Compare width and depth at fixed SNR, neuron dynamics, T=4 and soft reset."""
    groups: dict[tuple[str, float | None, int], Rows] = {}
    coverage = None
    for spec in sweep_scenarios():
        if spec.t != 4 or spec.reset_mode != 'soft':
            continue
        test = test_performance(c, spec)
        counts = {(row['ch'], int(row['snr'])): int(row['n']) for row in test}
        if coverage is None:
            coverage = counts
        if counts != coverage:
            raise ValueError(f'{spec.storage_name}: channel/SNR sample counts differ across models')
        for snr in SNRS:
            performance = pool([row for row in test if int(row['snr']) == snr],
                               spec, snr=snr, c=c)
            groups.setdefault((spec.neuron, spec.tau_m, snr), []).append(dict(
                storage_name=spec.storage_name, neuron=spec.neuron, tau_m=spec.tau_m,
                width=spec.w, depth=spec.h, timesteps=spec.t, reset=spec.reset_mode,
                snr_db=snr, n=performance['n'], nmse=performance['nmse'],
                energy_nj=performance['energy_nj'], latency_us=performance['lat_us'],
                resource_method=performance['primary_method']))

    records = []
    for candidates in groups.values():
        costs = np.asarray([(r['nmse'], r['energy_nj'], r['latency_us']) for r in candidates])
        minimum_nmse = costs[:, 0].min()
        left, right = costs[:, None, :], costs[None, :, :]
        dominates = np.all(left <= right, axis=2) & np.any(left < right, axis=2)
        for row, dominated in zip(candidates, dominates.any(axis=0)):
            gap = row['nmse'] - minimum_nmse
            records.append(row | dict(nmse_gap=gap, lowest_nmse=gap == 0,
                                      pareto_efficient=not bool(dominated)))
    return records


def export_architecture_snr(c: Cfg) -> None:
    path = csv_path(c, 'architecture_efficiency_t4_soft_vs_snr')
    write_csv(path, architecture_snr_metrics(c))
    print(f'Saved architecture efficiency statistics in {path}', flush=True)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', choices=('all', 'train', 'evaluate', 'summary',
                                      'paper-events', 'architecture-snr', 'self-test'),
                   default=SETTINGS['mode'],
                   help='paper-events collects L-LTF event totals for make_plot.py; '
                        'architecture-snr saves width/depth statistics at T=4 with soft reset')
    p.add_argument('--preset', choices=('full', 'decay'), default=SETTINGS['preset'])
    for option in ('train-data', 'ber-data'):
        p.add_argument('--'+option, type=Path, default=SETTINGS[option.replace('-', '_')])
    p.add_argument('--out', type=Path, default=SETTINGS['out'],
                   help='Results root containing model and summary directories.')
    p.add_argument('--device', default=SETTINGS['device'], help='JAX: auto, cuda:N or cpu')
    p.add_argument('--eval-device', default=SETTINGS['eval_device'], help='JAX: auto, cuda:N, cpu')
    for name in ('epochs', 'patience', 'batch_size', 'eval_batch_size',
                 'test_batch_size', 'seed', 'width', 'depth', 'steps'):
        p.add_argument('--'+name.replace('_', '-'), type=int, default=SETTINGS[name])
    for name in ('lr', 'min_lr', 'weight_decay'):
        p.add_argument('--'+name.replace('_', '-'), type=float, default=SETTINGS[name])
    for name in ('max_train', 'max_val', 'max_test', 'max_ber', 'max_rows', 'prior_rows'):
        p.add_argument('--'+name.replace('_', '-'), type=int, default=SETTINGS[name])
    p.add_argument('--reset', choices=('soft', 'hard'), default=SETTINGS['reset'])
    p.add_argument('--taus', type=float, nargs='+', default=list(SETTINGS['taus']))
    p.add_argument('--checkpoint', type=Path, action='append', default=[],
                   help='Completed .npz or legacy .pt checkpoint for evaluation. Repeat for multiple models.')
    p.add_argument('--baseline-only', action='store_true', default=SETTINGS['baseline_only'])
    p.add_argument('--retest', action='store_true', default=SETTINGS['retest'])
    p.add_argument('--no-plots', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--no-legacy-ber', action='store_false', dest='legacy_ber',
                   default=SETTINGS['legacy_ber'],
                   help='Skip the original clean-only neural BER pass; robustness still computes BER')
    args = p.parse_args(argv)
    if min(args.width, args.depth, args.steps, args.epochs, args.patience,
           args.batch_size, args.eval_batch_size, args.test_batch_size) <= 0:
        p.error('Widths, depths, steps, epochs, patience, and batch sizes must be positive')
    if any(not math.isfinite(tau) or tau <= 0 for tau in args.taus) \
            or len(set(args.taus)) != len(args.taus):
        p.error('--taus must contain unique finite positive time constants')
    for name in ('max_train', 'max_val', 'max_test', 'max_ber', 'max_rows', 'prior_rows'):
        value = getattr(args, name)
        if value is not None and value <= 0:
            p.error('--'+name.replace('_', '-')+' must be positive')
    if args.prior_rows is not None and args.prior_rows < 2:
        p.error('--prior-rows must be at least 2')
    if args.baseline_only and args.mode != 'evaluate':
        p.error('--baseline-only is for --mode evaluate')
    if args.checkpoint and args.mode != 'evaluate':
        p.error('--checkpoint is for --mode evaluate')
    for name in ('train_data', 'ber_data', 'out'):
        setattr(args, name, Path(getattr(args, name)).expanduser().resolve())
    if args.mode != 'self-test':
        for root in (args.train_data, args.ber_data):
            if args.out == root or root in args.out.parents or args.out in root.parents:
                p.error('Use a result directory separate from, and not containing, the datasets')
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_arguments(argv)
    paths = ResultPaths(args.out, 'exp2')
    if args.mode == 'paper-events':
        events = paths.summary/'paper_lltf_event_totals.csv'
        saved = read_csv(events) if events.is_file() else []
        if args.retest or not saved or any(row.get('observations') != PAPER_LLTF_INPUT
                                           or row.get('output_spike_sum') in (None, '')
                                           for row in saved):
            device = args.device if args.eval_device == 'auto' else args.eval_device
            paper_lltf_events(args.out, args.ber_data, device, args.test_batch_size)
        return
    if args.mode == 'self-test':
        suite = unittest.TestSuite()
        for test_class in (IntegratedNumericalTests, IntegratedNetworkTests):
            suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(test_class))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful():
            raise SystemExit(1)
        print('Self-tests passed. Synthetic data only; no MATLAB or user training run executed.')
        return
    c = config_from_args(args)
    if args.mode == 'architecture-snr':
        export_architecture_snr(c)
        return
    specs = selected_specs(args)
    if args.mode in ('all', 'evaluate'):
        preflight_robustness(args)
    if args.mode in ('all', 'train'):
        run_training_phase(args, c, specs)
    if args.mode in ('all', 'evaluate'):
        run_robustness_phase(args, c, specs)
    if args.mode in ('all', 'train', 'summary'):
        run_summary_phase(args, c)
    print(f'Done: mode={args.mode} | preset={args.preset} | {c.out}', flush=True)


if __name__ == '__main__':
    main()
