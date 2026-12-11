"""Focused A/B reliability figures from cached v0.3 predictions and intervals."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from publication_figure_layout import save_publication_figure
from build_task import PROJECT, sha
from run_all import count, save_json


KEYS = ('A_native', 'B_imputed', 'A_calibrated', 'B_calibrated')


def main(figures_only=False):
    out = PROJECT / 'outputs'
    figdir = PROJECT / 'outputs/figures'
    extension_path = out / 'validation_extension.json'
    extension = json.loads(extension_path.read_text(encoding='utf-8'))
    estimates = extension['estimates']
    display_path = out / 'validation_display.json'
    manifest_path = out / 'validation_display_manifest.json'
    if figures_only:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if sha(display_path) != manifest['display_sha256'] or sha(extension_path) != manifest['extension_sha256']:
            raise ValueError('Validation display is no longer bound to the frozen results')
        display = json.loads(display_path.read_text(encoding='utf-8'))
        manifest['outputs'] = draw_figures(out, figdir, display['calibration_plot_data'], estimates)
        manifest['builder_sha256'] = sha(Path(__file__))
        save_json(manifest_path, manifest)
        return
    private = PROJECT / 'data/derived/validation_predictions_restricted.csv'
    if sha(private) != extension['private_output_hashes'][private.name]:
        raise ValueError('Validation prediction fingerprint changed')
    pred = pd.read_csv(private, dtype={'pid': str})
    original = pd.read_csv(PROJECT / 'data/derived/oof_predictions_restricted.csv', dtype={'pid': str})
    if pred.pid.tolist() != original.pid.tolist() or pred.y.tolist() != original.y.tolist():
        raise ValueError('Original/extended predictions are not participant paired')
    y = pred.y.to_numpy(int)
    curves = {}
    for s in KEYS:
        p = pred[s].to_numpy()
        merged, pending = [], np.array([], dtype=int)
        for g in np.array_split(np.argsort(p, kind='stable'), 5):
            pending = np.r_[pending, g]
            if all(np.sum(y[pending] == k) >= 10 for k in (0, 1)):
                merged.append(pending); pending = np.array([], dtype=int)
        if pending.size:
            if merged: merged[-1] = np.r_[merged[-1], pending]
            else: merged = []
        curves[s] = [{'count': count(len(g)), 'predicted': round(float(p[g].mean()), 4),
                      'observed': round(float(y[g].mean()), 4)} for g in merged]
    outputs = draw_figures(out, figdir, curves, estimates)
    save_json(out / 'validation_display.json', {'calibration_plot_data': curves,
              'calibration_scope': 'Outer held-out predictions; calibrators fitted only on inner-OOF outer-training scores.'})
    save_json(out / 'validation_display_manifest.json', {'extension_sha256': sha(extension_path),
              'builder_sha256': sha(Path(__file__)), 'outputs': outputs,
              'display_sha256': sha(out / 'validation_display.json')})
    print('PPMI_VALIDATION_FIGURES_COMPLETE', flush=True)


def draw_figures(out, figdir, curves, estimates):
    plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 10, 'svg.fonttype': 'none',
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    outputs = {}
    def save(fig, name):
        for ext in ('svg', 'pdf', 'png'):
            path = figdir / f'{name}.{ext}'
            save_publication_figure(fig, path, bbox_inches='tight', dpi=180)
            outputs[path.name] = sha(path)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.45), sharex=True, sharey=True,
                             subplot_kw={'box_aspect': 4 / 5})
    for ax, pair, title in zip(axes, (KEYS[:2], KEYS[2:]), ('A. Raw probabilities', 'B. Training-only calibration')):
        ax.plot([0, .35], [0, .35], '--', color='#999999', label='Ideal')
        for s, color, label in zip(pair, ('#236581', '#cf7139'), ('Native', 'Imputed')):
            points = curves[s]
            ax.plot([r['predicted'] for r in points], [r['observed'] for r in points], 'o-', color=color, label=label)
        ax.set(xlim=(0, .35), ylim=(0, .35), xlabel='Mean predicted probability', title=title)
        ax.grid(alpha=.15)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel('Observed abnormal-state proportion')
    fig.tight_layout()
    save(fig, 'figure2_validation_calibration')
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.35), subplot_kw={'box_aspect': 4 / 5})
    original_summary = json.loads((out / 'analysis_summary.json').read_text(encoding='utf-8'))
    axes[0].barh(['Native / imputed', 'Complete-case'], [100, original_summary['complete_case']['coverage_percent']],
                 height=.44, color=['#236581', '#b9c6ce'])
    axes[0].set(xlim=(0, 105), ylim=(-.5, 1.5), xlabel='Prediction coverage (%)',
                title='A. Same observed-outcome cohort')
    labels = ('Raw native', 'Raw imputed', 'Cal. native', 'Cal. imputed')
    for j, s in enumerate(KEYS):
        val = estimates[s + '.brier']
        color = '#236581' if s.startswith('A') else '#cf7139'
        axes[1].vlines(j, val['ci95'][0], val['ci95'][1], color=color, linewidth=1.5)
        axes[1].scatter(j, val['estimate'], color=color, marker='o' if 'calibrated' not in s else 's')
    axes[1].axhline(estimates['prevalence_reference.brier']['estimate'], color='#999999', ls='--', label='Training-prevalence reference')
    lower, upper = axes[1].get_ylim()
    axes[1].set(xlim=(-.5, len(labels) - .5), ylim=(lower, upper + .26 * (upper - lower)),
                xticks=range(len(labels)), xticklabels=labels, ylabel='Brier score',
                title='B. Participant refitting intervals')
    axes[1].tick_params(axis='x', labelrotation=18)
    axes[1].legend(loc='upper right', frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, 'figure3_validation_error')
    return outputs


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--figures-only', action='store_true', help='Use the saved aggregate validation display')
    main(figures_only=parser.parse_args().figures_only)
