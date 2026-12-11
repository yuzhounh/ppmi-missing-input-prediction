"""Bounded missingness, masking, observation weighting and temporal tests."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from build_task import CONFIG, FEATURES, CUTOFF_MONTH
from fit_comparisons import FoldImputer, model, support, STRATEGIES
from evaluate import brier_difference, metrics


def n_display(n):
    return '<10' if 0 < n < 10 else int(10 * np.floor(n / 10 + .5))


def selection_description(df):
    rows = []
    groups = {'outcome_observed': df.y.notna(), 'outcome_unknown': df.y.isna(),
              'complete_inputs': df[list(FEATURES)].notna().all(axis=1),
              'incomplete_inputs': df[list(FEATURES)].isna().any(axis=1),
              'baseline_before_2020': df.baseline_month < 2020 * 12,
              'baseline_2020_or_later': df.baseline_month >= 2020 * 12}
    for name, mask in groups.items():
        subset = df[mask]
        row = {'group': name, 'count': n_display(len(subset)), 'variables': {}}
        if len(subset) >= 10:
            row['observed_outcome_percent'] = round(100 * subset.y.notna().mean(), 1)
            row['any_input_missing_percent'] = round(100 * subset[list(FEATURES)].isna().any(axis=1).mean(), 1)
            for f in FEATURES:
                v = subset[f].dropna()
                row['variables'][f] = {'available': n_display(len(v)),
                                       'mean': round(float(v.mean()), 2) if len(v) >= 10 else None,
                                       'sd': round(float(v.std()), 2) if len(v) >= 10 else None}
        rows.append(row)
    return rows


def run_sensitivities(all_df, available, predictions, masked):
    y = available.y.to_numpy(int)
    result = {'selection': selection_description(all_df), 'missing_burden': [], 'masked_moca': {}}
    burden = available[list(FEATURES)].isna().sum(axis=1).to_numpy()
    for name, ix in [('0', burden == 0), ('1', burden == 1), ('2_or_more', burden >= 2)]:
        row = {'group': name, 'count': n_display(int(ix.sum()))}
        if ix.sum() >= 10 and support(y[ix], 10):
            row['brier'] = {s: float(np.mean((y[ix] - predictions[s][ix]) ** 2)) for s in STRATEGIES}
            row['A_minus_B'] = brier_difference(y[ix], predictions['A_native'][ix], predictions['B_imputed'][ix])
        else:
            row['status'] = 'insufficient two-class subgroup support; no subgroup performance claimed'
        result['missing_burden'].append(row)
    for s in STRATEGIES:
        result['masked_moca'][s] = {'brier': metrics(y, masked[s], include_calibration=False)['brier'],
                                   'change_from_unmasked': brier_difference(y, masked[s], predictions[s])}
    result['masked_moca']['A_minus_B'] = brier_difference(y, masked['A_native'], masked['B_imputed'])

    mature = all_df[all_df.mature].reset_index(drop=True)
    R = mature.y.notna().to_numpy(int)
    X = mature[list(FEATURES)].to_numpy(float)
    folds = mature.fold.to_numpy(int)
    propensity = np.full(len(mature), np.nan)
    if support(R, 30) and all(support(R[folds != f], 20) for f in range(CONFIG['folds'])):
        for f in range(CONFIG['folds']):
            tr, te = folds != f, folds == f
            fit = make_pipeline(FoldImputer(True), StandardScaler(),
                                LogisticRegression(C=1, max_iter=2000)).fit(X[tr], R[tr])
            propensity[te] = fit.predict_proba(X[te])[:, 1]
        obs = R == 1
        clipped = np.clip(propensity[obs], *CONFIG['weight_probability_clip'])
        w = 1 / clipped
        lookup = {p: i for i, p in enumerate(available.pid)}
        ix = np.array([lookup[p] for p in mature.loc[obs, 'pid']])
        weighted = {s: metrics(y[ix], predictions[s][ix], w, include_calibration=False) for s in STRATEGIES}
        result['observation_weighting'] = {
            'mature_eligible': n_display(len(mature)), 'observed': n_display(int(obs.sum())),
            'max_weight': float(w.max()), 'effective_sample_size': n_display(float(w.sum() ** 2 / np.sum(w ** 2))),
            'clipped_percent': round(100 * np.mean(clipped != propensity[obs]), 1),
            'performance': weighted,
            'unweighted_mature_brier': {s: metrics(y[ix], predictions[s][ix], include_calibration=False)['brier'] for s in STRATEGIES},
            'A_minus_B': brier_difference(y[ix], predictions['A_native'][ix], predictions['B_imputed'][ix], w),
            'scope': 'Baseline MAR and positivity assumptions; fixed propensity/OOF predictions; not correction for unmeasured MNAR.'}
    else:
        result['observation_weighting'] = {'status': 'not performed: prespecified two-class observation support insufficient'}

    attempts = []
    for year in CONFIG['temporal_cut_years']:
        cut = year * 12
        train = available[(available.baseline_month + 27 < cut) & (available.target_month < cut)]
        test = available[(available.baseline_month >= cut) & (available.baseline_month + 27 <= CUTOFF_MONTH)]
        attempts.append({'year': year, 'train': n_display(len(train)), 'test': n_display(len(test)),
                         'train_events': n_display(int(train.y.sum())), 'test_events': n_display(int(test.y.sum()))})
        if len(train) < 150 or len(test) < 150 or not support(train.y.to_numpy(int), 30) or not support(test.y.to_numpy(int), 30):
            continue
        temporal_pred = {}
        for s in STRATEGIES:
            fit = model(s).fit(train[list(FEATURES)].to_numpy(float), train.y.to_numpy(int))
            temporal_pred[s] = fit.predict_proba(test[list(FEATURES)].to_numpy(float))[:, 1]
        yt = test.y.to_numpy(int)
        result['temporal'] = {'cut_year': year, 'support_attempts': attempts,
                              'performance': {s: metrics(yt, p) for s, p in temporal_pred.items()},
                              'A_minus_B': brier_difference(yt, temporal_pred['A_native'], temporal_pred['B_imputed']),
                              'scope': 'Retrospective temporal evaluation with all development outcomes mature before cut; no test recalibration.'}
        break
    else:
        result['temporal'] = {'status': 'not performed: no prespecified cut with mature development/evaluation support',
                              'support_attempts': attempts}
    return result
