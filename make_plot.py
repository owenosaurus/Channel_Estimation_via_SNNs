from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import math
import os
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

from ChannelEstimation import experiment2 as exp
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'ce-matplotlib-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, MultipleLocator, NullFormatter, PercentFormatter, StrMethodFormatter


COLORS = {'IF': '#0072B2', 'LIF': '#B23A77', 'RF': '#997000',
          'DNN': '#D55E00', 'LS': '#7651A8', 'LMMSE': '#00866A'}
TAU_COLORS = {1: '#A51E36', 2: '#CC8100', 4: '#398445', 8: '#0099AD', 16: '#40457F'}
TAU_MARKERS = {1: 'v', 2: 'P', 4: '^', 8: 'D', 16: 's'}


def tau_color(tau):
    if math.isinf(tau):
        return COLORS['IF']
    return TAU_COLORS.get(tau, COLORS['LIF'])


PAPER_STYLE = {
    'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.labelsize': 10,
    'axes.linewidth': .7, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.fontsize': 8.8, 'lines.markersize': 5, 'lines.linewidth': 1.6,
    'axes.labelpad': 2.5, 'axes.unicode_minus': True,
}

PAPER_TIMESTEP_STYLE = {
    2: ('#756388', '^', ':'), 3: ('#8C6C0B', 'D', '-.'),
    4: ('#007B79', 'o', '-'), 8: ('#B44E1B', 's', '--'),
}


MANUSCRIPT_NAMES = {
    'figs1a_reset_depth': 'fig8a_reset_depth',
    'figs1b_reset_width': 'fig8b_reset_width',
    'figs1c_reset_timestep': 'fig8c_reset_timestep',
    'fig4a_nmse': 'fig9a_nmse',
    'fig4b_ber': 'fig9b_ber',
    'fig5a_cfo': 'fig10a_cfo',
    'fig5b_to': 'fig10b_to',
    'fig8_energy': 'fig11a_energy',
    'fig8_latency': 'fig11b_latency',
}


def plot_benchmark_nmse(long_rows: exp.Rows, wide_rows: exp.Rows, out: Path) -> None:
    from ChannelEstimation.Benchmark import train_benchmarks as benchmark

    methods = {name: {} for name in benchmark.BENCHMARK_METHOD_ORDER}
    if long_rows:
        for row in long_rows:
            method = row['Method_Key']
            snr = float(row['SNR_dB'])
            if snr in methods[method]:
                raise ValueError(f'Duplicate benchmark NMSE for {method} at {snr:g} dB')
            methods[method][snr] = row
    else:
        prefixes = dict(benchmark.MODEL_COLUMN_PREFIX, fft_ls='FFT_LS', fft_lmmse='FFT_LMMSE')
        for row in wide_rows:
            snr = float(row['SNR_dB'])
            if snr in methods['fft_ls']:
                raise ValueError(f'Duplicate benchmark NMSE at {snr:g} dB')
            for method, prefix in prefixes.items():
                methods[method][snr] = {metric: row[f'{prefix}_{metric}'] for metric in ('NMSE', 'NMSE_dB')}
    snrs = set(methods['fft_ls'])
    if not snrs or any(set(series) != snrs for series in methods.values()):
        raise ValueError('Benchmark NMSE requires the same SNR values for all six methods')

    out.mkdir(parents=True, exist_ok=True)
    snr_values = sorted(snrs)
    panels = (
        ('NMSE_dB', 'Complex NMSE (dB)', 'benchmark_nmse_db_vs_snr.png'),
        ('NMSE', 'Complex NMSE', 'benchmark_nmse_linear_vs_snr.png'),
    )
    for metric, ylabel, filename in panels:
        fig, ax = plt.subplots(figsize=(9.2, 6.0))
        try:
            logarithmic = metric == 'NMSE'
            for (method, series), marker in zip(methods.items(), ('o', 's', '^', 'D', 'x', 'P'), strict=True):
                values = [float(series[snr][metric]) for snr in snr_values]
                if logarithmic:
                    values = [max(value, 1.0e-30) for value in values]
                ax.plot(snr_values, values, marker=marker, linewidth=1.8, markersize=6,
                        label=benchmark.BENCHMARK_METHOD_LABELS[method])
            if logarithmic:
                ax.set_yscale('log')
            ax.set(xlabel='SNR (dB)', ylabel=ylabel,
                   title='TGn A-F Integrated Channel-Estimation Benchmark', xticks=snr_values)
            ax.grid(True, which='both', linestyle='--', linewidth=.6, alpha=.7)
            ax.legend(ncol=2)
            fig.tight_layout()
            fig.savefig(out/filename, dpi=220)
        finally:
            plt.close(fig)


def plot_benchmark_ber(rows: exp.Rows, out: Path) -> None:
    series: dict[str, list[tuple[float, float]]] = {}
    for row in rows:
        series.setdefault(row['Plot_Label'], []).append((float(row['SNR_dB']), float(row['BER'])))
    fig, ax = plt.subplots(figsize=(10.5, 6.5), layout='constrained')
    try:
        for label, points in series.items():
            snrs, rates = zip(*sorted(points))
            ax.plot(snrs, rates, 'o-', label=label)
        ax.set(xlabel='SNR (dB)', ylabel='Uncoded BER (%)', title='Benchmark bit-error rate')
        ax.set_ylim(0, max(.5, max(rate for points in series.values() for _, rate in points)*1.05))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(True, linestyle='--', alpha=.7)
        ax.legend()
        fig.savefig(out/'ber.png', dpi=220)
    finally:
        plt.close(fig)


def plot_benchmark(results_root: Path, bench_root: Path = ROOT/'Benchmark') -> int:
    if not bench_root.is_dir():
        return 0
    long_csv = bench_root/'results'/'benchmark_nmse_long.csv'
    wide_csv = bench_root/'results'/'benchmark_nmse_vs_snr.csv'
    ber_csv = bench_root/'bench_ber.csv'
    long_rows = exp.read_csv(long_csv) if long_csv.is_file() else []
    wide_rows = exp.read_csv(wide_csv) if not long_rows and wide_csv.is_file() else []
    ber_rows = exp.read_csv(ber_csv) if ber_csv.is_file() else []
    if not (long_rows or wide_rows or ber_rows):
        return 0

    destination = results_root/'plot'/'benchmark'
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.benchmark-', dir=destination) as directory:
        staging = Path(directory)
        if long_rows or wide_rows:
            plot_benchmark_nmse(long_rows, wide_rows, staging)
        if ber_rows:
            plot_benchmark_ber(ber_rows, staging)
        plots = list(staging.glob('*.png'))
        for path in plots:
            path.replace(destination/path.name)
    return len(plots)


def paper_axis(ax, xlabel: str, ylabel: str) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#D8DEE4', lw=.55)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.tick_params(length=2.6, width=.7, pad=2.7)
    ax.margins(x=.052, y=.12)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:g}'))


def paper_panel(xlabel: str, ylabel: str, height: float):
    fig, ax = plt.subplots(figsize=(3.8, height), layout='constrained')
    fig.get_layout_engine().set(w_pad=.025, h_pad=.025)
    paper_axis(ax, xlabel, ylabel)
    return fig, ax


def save_paper_figure(fig, path: Path) -> None:
    try:
        fig.savefig(path.with_suffix('.png'), dpi=450)
    finally:
        plt.close(fig)


def paper_legend(ax, columns: int) -> None:
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=columns,
              handlelength=1.7, handletextpad=.36, columnspacing=.95,
              borderaxespad=0, labelspacing=.25, frameon=False)


def save_paper_panel(fig, ax, path: Path, columns: int, *, inside: bool = False) -> None:
    if inside:
        ax.legend(loc='upper left', frameon=False)
    else:
        paper_legend(ax, columns)
    save_paper_figure(fig, path)


def paper_dynamics(stage1: exp.Rows, stage2: exp.Rows, out: Path) -> None:
    rf = [row for row in stage1 if row['family'] == 'RF_omega']
    if len(rf) != 5 or any(int(row['scenarios']) != 720 for row in rf):
        raise ValueError('Paper Fig. 1 requires the full Stage 1 RF sweep')
    fig, ax = paper_panel('Angular frequency ω (rad/step)', 'Mean NMSE', 2.03)
    frequencies = [float(row['parameter']) for row in rf]
    ax.plot(frequencies, [float(row['mean_nmse']) for row in rf], '^-',
            color=COLORS['RF'], label='RF')
    ax.set_xticks(frequencies, [row['parameter_label'] for row in rf])
    ax.yaxis.set_major_locator(MultipleLocator(.005))
    save_paper_panel(fig, ax, out/'fig1_rf', 1, inside=True)

    for stage, panel_label, trends in ((1, 'a', stage1), (2, 'b', stage2)):
        rows = [row for row in trends if row['family'] == 'LIF_tau']
        values = {float(row['parameter']): float(row['mean_nmse']) for row in rows}
        if (len(rows) != len(exp.SWEEP_LIF_TAU) + 1
                or set(values) != {*exp.SWEEP_LIF_TAU, math.inf}
                or any(int(row['scenarios']) != 144 for row in rows)):
            raise ValueError(f'Paper Fig. 2 requires the full Stage {stage} LIF/IF sweep')
        label = f'({panel_label}) Stage {stage}    •    Time constant τₘ (steps)'
        fig, ax = paper_panel(label, 'Mean NMSE', 2.02)
        ax.plot(exp.SWEEP_LIF_TAU, [values[tau] for tau in exp.SWEEP_LIF_TAU], 'o-',
                color=COLORS['LIF'], label='LIF')
        ax.axhline(values[math.inf], color=COLORS['IF'], linestyle='--', lw=1.6,
                   label='IF (τₘ → ∞)')
        ax.set_xticks(exp.SWEEP_LIF_TAU, [f'{tau:g}' for tau in exp.SWEEP_LIF_TAU])
        ax.yaxis.set_major_locator(MultipleLocator(.001))
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.3f}'))
        save_paper_panel(fig, ax, out/f'fig2{panel_label}_lif_tau', 2)


def paper_factor_curves(ax, rows: exp.Rows, factor: str, levels: tuple[int, ...],
                        tick_step: float) -> None:
    for tau in (*exp.SWEEP_LIF_TAU, math.inf):
        values = {int(row['level']): float(row['mean_nmse']) for row in rows
                  if row['factor'] == factor and float(row['tau_m']) == tau}
        if set(values) != set(levels):
            raise ValueError(f'Paper plot is missing {factor} statistics for τ={tau:g}')
        is_if = math.isinf(tau)
        ax.plot(levels, [values[level] for level in levels],
                marker=TAU_MARKERS.get(tau, 'o'), markersize=4.5,
                color=tau_color(tau), linewidth=1.25, ls='--' if is_if else '-',
                label='IF' if is_if else f'LIF τₘ={tau:g}')
    ax.set_xticks(levels)
    if factor == 'width':
        ax.tick_params(axis='x', rotation=45)
    ax.yaxis.set_major_locator(MultipleLocator(tick_step))
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.3f}'))


def paper_factor_panel(rows: exp.Rows, path: Path, factor: str, levels: tuple[int, ...],
                       xlabel: str, tick_step: float) -> None:
    fig, ax = paper_panel(xlabel, 'Mean NMSE', 2.35)
    paper_factor_curves(ax, rows, factor, levels, tick_step)
    save_paper_panel(fig, ax, path, 3)


def paper_factors(rows: exp.Rows, out: Path) -> None:
    panels = (
        ('depth', '(a) Hidden depth L', 'fig3a_depth', (1, 2, 3), .02),
        ('width', '(b) Hidden width W', 'fig3b_width', exp.WIDTHS, .005),
        ('timestep', '(c) Timesteps T', 'fig3c_timestep', exp.SWEEP_TIMESTEPS, .004),
    )
    for factor, xlabel, stem, levels, tick_step in panels:
        paper_factor_panel(rows, out/stem, factor, levels, xlabel, tick_step)


def paper_architecture_panel(sweep: exp.Rows, path: Path, *, xkey: str, levels: tuple[int, ...],
                             group_key: str, groups: tuple[int, ...], symbol: str,
                             xlabel: str) -> None:
    values: dict[tuple[int, int], list[float]] = {}
    for row in sweep:
        if row['neuron'] not in ('IF', 'LIF'):
            continue
        level = int(row[xkey])
        if level in levels:
            values.setdefault((int(row[group_key]), level), []).append(float(row['nmse']))
    expected = {(group, level) for group in groups for level in levels}
    if set(values) != expected or len({len(v) for v in values.values()}) != 1:
        raise ValueError(f'{path.name} requires a balanced IF/LIF sweep')
    fig, ax = paper_panel(xlabel, 'Mean NMSE', 2.35)
    for group, marker in zip(groups, ('o', 's', '^', 'D', 'P', 'v')):
        samples = [values[group, level] for level in levels]
        ax.plot(levels, [math.fsum(v)/len(v) for v in samples], marker=marker,
                markersize=4.3, linewidth=1.25, label=f'{symbol}={group}')
    ax.set_xticks(levels)
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.3f}'))
    save_paper_panel(fig, ax, path, 3)


def paper_reset_differences(rows: exp.Rows, out: Path) -> None:
    neurons = ('IF', 'LIF', 'RF')
    panels = (
        ('depth', (1, 2, 3), '(a) Hidden depth L', 'figs1a_reset_depth'),
        ('width', exp.WIDTHS, '(b) Hidden width W', 'figs1b_reset_width'),
        ('timestep', exp.SWEEP_TIMESTEPS, '(c) Timesteps T', 'figs1c_reset_timestep'),
    )
    factors = {factor for factor, _, _, _ in panels}
    values = {(row['factor'], int(row['level']), row['neuron']):
              float(row['mean_soft_minus_hard_nmse'])
              for row in rows if row['factor'] in factors}
    expected = {(factor, level, neuron) for factor, levels, _, _ in panels
                for level in levels for neuron in neurons}
    if set(values) != expected:
        raise ValueError('Paper Fig. S1 requires the Stage 1 paired reset statistics')
    low, high = min(0, min(values.values())), max(0, max(values.values()))
    pad = .08*(high-low)
    for factor, levels, xlabel, stem in panels:
        fig, ax = paper_panel(xlabel, 'ΔNMSE', 2.02)
        positions = np.arange(len(levels))
        for neuron, offset in zip(neurons, (-.24, 0, .24)):
            ax.bar(positions+offset, [values[factor, level, neuron] for level in levels],
                   width=.23, color=COLORS[neuron], label=neuron)
        ax.axhline(0, color='#374151', lw=.7)
        ax.set_xticks(positions, [str(level) for level in levels])
        ax.set_ylim(low-pad, high+pad)
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.3f}'))
        save_paper_panel(fig, ax, out/stem, 3)


def paper_robustness(rows: exp.Rows, sweep: exp.Rows, out: Path) -> None:
    candidates = [(float(row['validation_nmse']), 'NN_'+row['storage_name'])
                  for row in sweep if row['neuron'] == 'IF'
                  and int(row['h']) == exp.PAPER_IF_DEPTH and int(row['t']) == exp.PAPER_IF_TIMESTEPS
                  and math.isfinite(float(row['validation_nmse']))]
    if not candidates:
        raise ValueError('Paper Figs. 4–5 require the L2 T4 IF validation scores')
    _, selected_method = min(candidates)
    if not any(row['method'] == selected_method for row in rows):
        raise ValueError(f'Paper Figs. 4–5 require robustness results for {selected_method}')
    styles = (
        (selected_method, 'IF', '-o'),
        ('NN_DNN', 'DNN', '-s'),
        ('PILOT_LS_LINEAR', 'LS', '--^'),
        ('PILOT_LMMSE_ESTN0', 'LMMSE', '--D'),
    )
    panels = (
        ('fig4a_nmse', 'snr_db', '(a) SNR (dB)', 'nmse', 10),
        ('fig4b_ber', 'snr_db', '(b) SNR (dB)', 'ber', 10),
        ('fig5a_cfo', 'cfo_norm', '(a) Normalized CFO (×10⁻²)', 'nmse', 9),
        ('fig5b_to', 'timing_offset_samples', '(b) Timing offset (samples)', 'nmse', 7),
    )
    for stem, xkey, xlabel, metric, point_count in panels:
        fig, ax = paper_panel(xlabel, metric.upper(), 2.23)
        for index, (method, label, line_style) in enumerate(styles):
            groups: dict[float, exp.Rows] = {}
            for row in rows:
                if row['method'] != method:
                    continue
                if xkey != 'cfo_norm' and float(row['cfo_norm']) != 0:
                    continue
                if xkey != 'timing_offset_samples' and float(row['timing_offset_samples']) != 0:
                    continue
                groups.setdefault(float(row[xkey]), []).append(row)
            group_size = 1 if xkey == 'snr_db' else 10
            if len(groups) != point_count or any(
                    len(group) != group_size or any(int(row['n']) != 1800 for row in group)
                    for group in groups.values()):
                raise ValueError(f'Incomplete robustness statistics for {stem} and {label}')
            levels = sorted(groups)
            x = [level*100 for level in levels] if xkey == 'cfo_norm' else levels
            y = [exp.rb_pooled_metrics(groups[level])[metric] for level in levels]
            ax.plot(x, y, line_style, label=label, color=COLORS[label], zorder=5-index,
                    lw=1.15, markersize=3.7+index*.45, markerfacecolor='none',
                    markeredgewidth=1.05)
        if xkey == 'snr_db' and metric == 'nmse':
            ax.set_yscale('log')
            ax.set_yticks([.15, .3, .6, 1.2, 2.4, 4.8])
            ax.yaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
            ax.yaxis.set_minor_formatter(NullFormatter())
        elif xkey == 'snr_db':
            ax.yaxis.set_major_locator(MultipleLocator(.08))
        elif xkey == 'cfo_norm':
            ax.set_yscale('log')
            ax.set_yticks([.4, .5, .7, 1., 1.4])
            ax.yaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([-2, -1, -.5, 0, .5, 1, 2] if xkey == 'cfo_norm' else x)
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
        save_paper_panel(fig, ax, out/stem, 4)


def paper_resources(rows: exp.Rows, out: Path) -> None:
    timestep = exp.PAPER_IF_TIMESTEPS
    specs = [spec for spec in exp.sweep_scenarios() if spec.t == timestep]
    events = {row['storage_name']: row for row in rows}
    if (len(rows) != len(specs) or set(events) != {spec.storage_name for spec in specs}
            or any(row.get('observations') != exp.PAPER_LLTF_INPUT
                   or row.get('output_spike_sum') in (None, '') for row in rows)):
        raise ValueError('Paper Fig. 8 requires the complete T4 two-LTS hidden/output event sweep')
    if len({int(row['event_samples']) for row in rows}) != 1:
        raise ValueError('Paper Fig. 8 requires the same L-LTF workload for every model')
    groups: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for spec in specs:
        key = spec.neuron, f'W{spec.w}_H{spec.h}'
        model_events = events[spec.storage_name]
        groups.setdefault(key, []).append((exp.paper_neural_energy(spec, model_events),
                                           exp.paper_neural_latency(spec, model_events)))
    panels = (
        ('(a)', 'Arithmetic energy (nJ)', 'fig8_energy', 60,
         exp.paper_neural_energy(exp.DNN_SPEC, {}), exp.paper_online_lltf_energy()),
        ('(b)', 'Latency (µs)', 'fig8_latency', 20,
         exp.paper_neural_latency(exp.DNN_SPEC, {}), exp.paper_online_lltf_latency()),
    )
    reference_style = dict(linestyle=(0, (.8, 2.25)), linewidth=1.15,
                           dash_capstyle='round', zorder=3)
    depths = (1, 2, 3)
    archs = [f'W{width}_H{depth}' for depth in depths for width in exp.WIDTHS]
    group_stride = len(exp.WIDTHS) + 1
    positions = np.array([i + group_stride*(depth-1)
                          for depth in depths for i in range(len(exp.WIDTHS))])
    for metric, (label, ylabel, stem, tick, dnn, lmmse) in enumerate(panels):
        fig, ax = paper_panel(f'{label} Hidden width W', ylabel, 2.48)
        upper = max(dnn, lmmse)
        for neuron, offset in (('IF', -.202), ('LIF', .202)):
            values = [[cost[metric] for cost in groups[neuron, arch]] for arch in archs]
            q1, median, q3 = np.percentile(values, [25, 50, 75], axis=1)
            upper = max(upper, float(q3.max()))
            ax.bar(positions+offset, median, width=.395, color=COLORS[neuron], label=neuron,
                   yerr=[median-q1, q3-median],
                   error_kw=dict(elinewidth=.65, ecolor='#192630', capsize=.7, capthick=.55))
        ax.axhline(dnn, color=COLORS['DNN'], label='DNN', **reference_style)
        ax.axhline(lmmse, color=COLORS['LMMSE'], label='FFT + LMMSE', **reference_style)
        ax.set_xticks(positions, [str(width) for width in exp.WIDTHS]*len(depths),
                      rotation=90, fontsize=8)
        ax.set_xlim(-.8, positions[-1]+.8)
        ax.set_ylim(0, upper*1.15)
        ax.yaxis.set_major_locator(MultipleLocator(tick))
        for depth in depths:
            center = group_stride*(depth-1) + (len(exp.WIDTHS)-1)/2
            ax.text(center, .96, f'L={depth}', ha='center', va='center', fontsize=8.5,
                    transform=ax.get_xaxis_transform())
        for depth in depths[:-1]:
            ax.axvline(group_stride*depth-1, color='#A2AFBA', lw=.6)
        save_paper_panel(fig, ax, out/stem, 2)


def paper_iqr_curve(ax, x, samples, *, color: str, label: str, **line) -> None:
    lower, upper = np.percentile(samples, (25, 75), axis=0)
    ax.fill_between(x, lower, upper, color=color, alpha=.15, linewidth=0)
    ax.plot(x, np.mean(samples, axis=0), color=color, label=label, **line)


def paper_width_gap_curves(ax, by_snr: dict[exp.Spec, np.ndarray]) -> None:
    ax.axhline(0, color='#505964', linewidth=.85, linestyle='--')
    ax.yaxis.set_major_locator(MultipleLocator(.05))
    for timestep, (color, marker, linestyle) in PAPER_TIMESTEP_STYLE.items():
        differences = [by_snr[replace(spec, widths=(exp.WIDTHS[-1],))]-by_snr[spec]
                       for spec in by_snr if spec.w == exp.WIDTHS[0] and spec.t == timestep]
        ax.plot(exp.SNRS, np.mean(differences, axis=0), color=color, marker=marker,
                markersize=4, linestyle=linestyle, label=f'T = {timestep}')


def paper_width_training_curves(ax, train: np.ndarray, validation: np.ndarray) -> None:
    paper_iqr_curve(ax, exp.WIDTHS, train, color='#24577B', label='Train', marker='o')
    paper_iqr_curve(ax, exp.WIDTHS, validation, color='#A04D68', label='Validation', marker='s')
    sweep_numeric_xaxis(ax, exp.WIDTHS, [str(width) for width in exp.WIDTHS])
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')


def sweep_numeric_xaxis(ax, values, labels) -> np.ndarray:
    """Use increasing numeric factor values as coordinates with readable margins."""
    positions = np.asarray(values, dtype=np.float64)
    if (positions.ndim != 1 or not len(positions)
            or not np.isfinite(positions).all()
            or (len(positions) > 1 and not (np.diff(positions) > 0).all())):
        raise ValueError('Sweep x-axis values must be finite and increasing')
    ax.set_xticks(positions, labels)
    if len(positions) > 1:
        gaps = np.diff(positions)
        span = float(positions[-1]-positions[0])
        padding = max(span*.05, float(gaps.min())*.2)
    else:
        padding = max(abs(float(positions[0]))*.05, .2)
    ax.set_xlim(float(positions[0])-padding, float(positions[-1])+padding)
    return positions


def plot_training_width(specs: list[exp.Spec], tests: dict[str, exp.Row],
                        diagnostics: exp.Rows, out: Path) -> None:
    by_name = {row['storage_name']: row for row in diagnostics}
    if len(by_name) != len(diagnostics):
        raise ValueError('Duplicate entries in the training diagnostics')
    for spec in specs:
        name = spec.storage_name
        test = tests[name]
        training = by_name[name]
        if (test['best_epoch'] != training['best_epoch']
                or not math.isclose(float(test['validation_nmse']), float(training['best_validation_nmse']))):
            raise ValueError(f'{name} has inconsistent validation checkpoint metrics')

    samples = {t: exp.paper_width_training_samples(specs, by_name, t) for t in exp.SWEEP_TIMESTEPS}
    # Retain the common y-axis of the four-panel training comparison in both extracts.
    visible = np.concatenate([np.r_[values.mean(axis=0), np.percentile(values, (25, 75), axis=0).ravel()]
                              for splits in samples.values() for values in splits])
    low, high = float(visible.min()), float(visible.max())
    margin = .12*(high-low)
    for letter, t in (('a', 4), ('b', 8)):
        fig, ax = paper_panel('Hidden width W', 'NMSE', 2.4)
        fig.set_size_inches(3.94, 2.4)
        paper_width_training_curves(ax, *samples[t])
        ax.set_title(f'({letter}) T = {t}', loc='left')
        ax.set_ylim(low-margin, high+margin)
        ax.legend(loc='upper left', ncol=2, frameon=False)
        save_paper_figure(fig, out/f'fig5{letter}_train_val_t{t}')


def plot_width_snr_gap(c: exp.Cfg, specs: list[exp.Spec], tests: dict[str, exp.Row], out: Path) -> None:
    widths = (exp.WIDTHS[0], exp.WIDTHS[-1])
    paired = [spec for spec in specs if spec.w in widths]
    by_snr = exp.paper_snr_nmse(c, paired, tests)
    fig, ax = paper_panel('SNR (dB)', 'Mean paired ΔNMSE', 3.0)
    fig.set_size_inches(4.05, 3.0)
    paper_width_gap_curves(ax, by_snr)
    ax.set_xticks(exp.SNRS)
    ax.set_title(f'L = 1, W = {widths[-1]} minus W = {widths[0]}', loc='left')
    ax.legend(loc='upper right', ncol=2, frameon=False)
    save_paper_figure(fig, out/'fig6_width_snr_gap')


def plot_stage_panels(stage1: Path, stage2: Path, specs: list[exp.Spec], out: Path) -> None:
    stages = (exp.saved_depth_factor_means(stage1, specs), exp.saved_depth_factor_means(stage2, specs))
    for column, by_depth in enumerate(stages):
        means = [float(row['mean_nmse']) for rows in by_depth.values() for row in rows]
        low, high = min(means), max(means)
        margin = .12*(high-low)
        for depth in (2, 3):
            panels = (('width', exp.WIDTHS, 'Hidden width W', 1.98),
                      ('timestep', exp.SWEEP_TIMESTEPS, 'Timesteps T', 1.86))
            for row, (factor, levels, xlabel, height) in enumerate(panels):
                letter = 'abcdefgh'[4*(depth-2)+2*row+column]
                fig, ax = paper_panel(f'({letter}) {xlabel}  ·  L={depth}', 'Mean NMSE', height)
                paper_factor_curves(ax, by_depth[depth], factor, levels, .004)
                ax.set_ylim(low-margin, high+margin)
                if letter == 'a':
                    legend = plt.figure(figsize=(3.8, .32))
                    legend.legend(*ax.get_legend_handles_labels(), loc='center', bbox_to_anchor=(.575, .54),
                                  ncol=3, frameon=False,
                                  handlelength=1.7, handletextpad=.36, columnspacing=.95, labelspacing=.25)
                    save_paper_figure(legend, out/'fig7_legend')
                stem = f'fig7{letter}_{factor}_l{depth}_stage{column+1}'
                save_paper_figure(fig, out/stem)


def make_plots(results_root: Path = ROOT/'results') -> None:
    stage1 = exp.ResultPaths(results_root, 'exp1').summary
    stage2 = exp.ResultPaths(results_root, 'exp2')
    summary = stage2.summary
    sweep_name = 'neuron_sweep_results.csv'
    sweep = exp.read_csv(summary/sweep_name)
    tests = {row['storage_name']: row for row in sweep}
    specs = exp.sweep_scenarios()
    if len(tests) != len(sweep) or set(tests) != {spec.storage_name for spec in specs}:
        raise ValueError('The manuscript plots require the complete Stage 2 IF/LIF sweep')
    shallow = [spec for spec in specs if spec.h == 1]
    config = exp.Cfg(out=results_root)

    plot_dir = results_root/'plot'
    plot_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.make-plot-', dir=plot_dir) as directory:
        out = Path(directory)
        with plt.rc_context(PAPER_STYLE):
            paper_dynamics(exp.read_csv(stage1/'parameter_accuracy_trends.csv'),
                           exp.read_csv(summary/'parameter_accuracy_trends.csv'), out)
            paper_factors(exp.read_csv(summary/'model_factor_accuracy_all_parameters.csv'), out)
            paper_architecture_panel(sweep, out/'fig4_depth_by_width', xkey='h', levels=(1, 2, 3),
                                     group_key='w', groups=exp.WIDTHS, symbol='W',
                                     xlabel='Hidden depth L')
            plot_training_width(shallow, tests, exp.read_csv(summary/'training_diagnostics_scenarios.csv'), out)
            plot_width_snr_gap(config, shallow, tests, out)
            plot_stage_panels(stage1/sweep_name, summary/sweep_name, specs, out)
            paper_reset_differences(exp.read_csv(stage1/'soft_minus_hard_nmse.csv'), out)
            paper_robustness(exp.read_csv(summary/'snr_metrics.csv'), sweep, out)
            paper_resources(exp.read_csv(summary/'paper_lltf_event_totals.csv'), out)

        for original, current in MANUSCRIPT_NAMES.items():
            (out/f'{original}.png').replace(out/f'{current}.png')
        figures = sorted(out.iterdir())
        if any(path.suffix != '.png' for path in figures):
            raise RuntimeError('Unexpected output format for the manuscript plots')
        for path in figures:
            path.replace(plot_dir/path.name)
    print(f'Saved {len(figures)} manuscript PNGs in {plot_dir}', flush=True)
    benchmark_count = plot_benchmark(results_root)
    if benchmark_count:
        print(f'Saved {benchmark_count} benchmark PNGs in {plot_dir/"benchmark"}', flush=True)


if __name__ == '__main__':
    make_plots()
