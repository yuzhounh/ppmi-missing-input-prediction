"""Release aggregate plot data from cached OOF predictions; no model rerun."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from publication_figure_layout import save_publication_figure

LABELS = {'A_native': 'A Native NaN', 'B_imputed': 'B Imputed',
          'C_indicators': 'C Indicators', 'D_logistic': 'D Logistic', 'E_complete': 'E Complete-case'}
FEATURE_LABELS = {
    'age': 'Age at enrollment',
    'sex': 'Sex',
    'education': 'Education',
    'duration': 'Diagnosis duration',
    'moca': 'MoCA',
    'part2': 'MDS-UPDRS II',
    'part3': 'MDS-UPDRS III (OFF)',
    'scopa': 'SCOPA-AUT',
    'seadl': 'MSEADLG',
}
COLORS = ['#236581', '#cf7139', '#568a66', '#785e98']


def render_missingness_figure(project=None):
    project = Path(project) if project is not None else Path(__file__).resolve().parent
    out = project / 'outputs'
    figdir = project / 'outputs/figures'
    figdir.mkdir(parents=True, exist_ok=True)
    extra = json.loads((out / 'display_summary.json').read_text(encoding='utf-8'))
    plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 10, 'svg.fonttype': 'none',
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, ax = plt.subplots(figsize=(6.5, 4.65), subplot_kw={'box_aspect': 4 / 5})
    values = extra['missing_percent_observed']
    labels = [FEATURE_LABELS.get(k, k) for k in values]
    ax.barh(labels, list(values.values()), color='#236581')
    ax.set(xlabel='Missing at prediction time (%)')
    for ext in ('svg', 'pdf', 'png'):
        save_publication_figure(fig, figdir / ('figureS1_missingness.' + ext), bbox_inches='tight', dpi=180)
    plt.close(fig)
    print('PPMI_MISSINGNESS_FIGURE_COMPLETE', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--only-missingness', action='store_true',
                        help='Re-render figureS1_missingness from frozen display_summary.json only')
    args = parser.parse_args()
    if args.only_missingness:
        render_missingness_figure()
        return
    from build_task import CONFIG, FEATURES, PROJECT, sha
    from evaluate import brier_difference
    from run_all import save_json, count
    out = PROJECT / 'outputs'
    figdir = PROJECT / 'outputs/figures'
    figdir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((out / 'analysis_summary.json').read_text(encoding='utf-8'))
    df = pd.read_csv(PROJECT / 'data/derived/analysis_restricted.csv', dtype={'pid': str})
    pred = pd.read_csv(PROJECT / 'data/derived/oof_predictions_restricted.csv', dtype={'pid': str})
    known = df[df.y.notna()].reset_index(drop=True)
    if pred.pid.tolist() != known.pid.tolist() or pred.y.tolist() != known.y.tolist():
        raise ValueError('OOF participant pairing differs from frozen analysis table')
    y = pred.y.to_numpy(int)
    reference = np.zeros(len(y))
    for f in range(CONFIG['folds']):
        tr, te = pred.fold.to_numpy() != f, pred.fold.to_numpy() == f
        reference[te] = y[tr].mean()
    # Diagnostic added after primary fit: interprets the scale of Brier under imbalance.
    extra = {'observed_percent': round(100 * df.y.notna().mean(), 1),
             'event_percent_observed': round(100 * y.mean(), 1),
             'any_missing_percent_eligible': round(100 * df[list(FEATURES)].isna().any(axis=1).mean(), 1),
             'complete_percent_eligible': round(100 * df[list(FEATURES)].notna().all(axis=1).mean(), 1),
             'missing_percent_observed': {f: round(100 * known[f].isna().mean(), 1) for f in FEATURES},
             'training_prevalence_reference_brier': round(float(np.mean((y - reference) ** 2)), 6),
             'A_minus_prevalence_reference': brier_difference(y, pred.A_native.to_numpy(), reference),
             'reference_scope': 'Post-primary descriptive check: training-fold event prevalence, without tuning; fixed-prediction conditional interval.',
             'calibration_plot_data': {}}
    for s in LABELS:
        if s == 'E_complete': continue
        p = pred[s].to_numpy()
        groups = np.array_split(np.argsort(p, kind='stable'), 5)
        merged, pending = [], np.array([], dtype=int)
        for g in groups:
            pending = np.r_[pending, g]
            if all(np.sum(y[pending] == k) >= 10 for k in (0, 1)):
                merged.append(pending); pending = np.array([], dtype=int)
        if pending.size:
            if merged: merged[-1] = np.r_[merged[-1], pending]
            else: merged = []
        extra['calibration_plot_data'][s] = [
            {'count': count(len(g)), 'predicted': round(float(p[g].mean()), 4),
             'observed': round(float(y[g].mean()), 4)} for g in merged]
    rows = []
    for s, results in summary['performance'].items():
        rows.append({'strategy': s, **{m: v['estimate'] for m, v in results.items()}})
    pd.DataFrame(rows).to_csv(out / 'model_performance.csv', index=False)
    save_json(out / 'display_summary.json', extra)

    plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 10, 'svg.fonttype': 'none',
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    def save(fig, name):
        for ext in ('svg', 'pdf', 'png'):
            save_publication_figure(fig, figdir / (name + '.' + ext), bbox_inches='tight', dpi=180)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.3, 4.3))
    ax.plot([0,.35],[0,.35],color='#999999',ls='--',label='Ideal')
    for (s, data), c in zip(extra['calibration_plot_data'].items(), COLORS):
        ax.plot([r['predicted'] for r in data], [r['observed'] for r in data], 'o-', color=c, label=LABELS[s])
    ax.set(xlabel='Mean predicted probability', ylabel='Observed abnormal-state proportion', xlim=(0,.35), ylim=(0,.35))
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=.15)
    save(fig, 'figure2_calibration')

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={'width_ratios': [1,1.5]})
    axes[0].barh(['Native / imputed / indicators','Complete-case'], [100,summary['complete_case']['coverage_percent']], color=['#236581','#b9c6ce'])
    axes[0].set(xlim=(0,105), xlabel='Prediction coverage (%)',title='A. Same observed-outcome cohort')
    groups = summary['sensitivity']['missing_burden']
    for j, (s, c) in enumerate(zip(list(LABELS)[:4], COLORS)):
        val = summary['performance'][s]['brier']
        axes[1].scatter(j, val['estimate'], color=c)
        axes[1].errorbar(j,val['estimate'],yerr=np.array([[val['estimate']-val['ci95'][0]],[val['ci95'][1]-val['estimate']]]),color=c,capsize=4)
    axes[1].axhline(extra['training_prevalence_reference_brier'],color='#999999',ls='--',label='Training-prevalence reference')
    axes[1].set(xticks=range(4),xticklabels=['Native','Imputed','Indicators','Logistic'],ylabel='Brier score',title='B. Conditional evaluation intervals')
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, 'figure3_coverage_error')
    fig, ax = plt.subplots(figsize=(6.5, 4.65), subplot_kw={'box_aspect': 4 / 5})
    values = extra['missing_percent_observed']
    labels = [FEATURE_LABELS.get(k, k) for k in values]
    ax.barh(labels, list(values.values()), color='#236581')
    ax.set(xlabel='Missing at prediction time (%)')
    save(fig, 'figureS1_missingness')
    manifest = {'analysis_sha256': sha(out / 'analysis_summary.json'),
                'preparation_sha256': sha(out / 'preparation_summary.json'),
                'builder_sha256': sha(Path(__file__)),
                'outputs': {p.name: sha(p) for p in figdir.iterdir() if p.is_file()},
                'display_sha256': sha(out / 'display_summary.json'),
                'table_sha256': sha(out / 'model_performance.csv')}
    save_json(out / 'display_manifest.json', manifest)
    print('PPMI_FIGURES_COMPLETE', json.dumps({k:extra[k] for k in ['observed_percent','event_percent_observed','training_prevalence_reference_brier','A_minus_prevalence_reference']}), flush=True)


if __name__ == '__main__':
    main()
