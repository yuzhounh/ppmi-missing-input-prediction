"""Conditional paired uncertainty on fixed participant OOF predictions."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score
from build_task import CONFIG


def calibration(y, p, weights=None):
    z = logit(np.clip(p, 1e-6, 1 - 1e-6))
    w = np.ones(len(y)) if weights is None else np.asarray(weights)
    def fit(design, offset):
        def objective(beta):
            eta = offset + design @ beta
            loss = np.sum(w * (np.logaddexp(0, eta) - y * eta))
            grad = design.T @ (w * (expit(eta) - y))
            return loss, grad
        r = minimize(objective, np.zeros(design.shape[1]), jac=True, method='BFGS',
                     options={'gtol': 1e-5, 'maxiter': 200})
        if not r.success and np.max(np.abs(r.jac)) > 1e-3:
            return np.full(design.shape[1], np.nan)
        return r.x
    intercept = fit(np.ones((len(y), 1)), z)[0]
    slope = fit(np.column_stack([np.ones(len(y)), z]), np.zeros(len(y)))[1]
    return intercept, slope


def metrics(y, p, weights=None, include_calibration=True):
    y, p = np.asarray(y), np.asarray(p)
    result = {'brier': float(np.average((y - p) ** 2, weights=weights)),
              'auroc': float(roc_auc_score(y, p, sample_weight=weights)),
              'auprc': float(average_precision_score(y, p, sample_weight=weights))}
    if include_calibration:
        a, b = calibration(y, p, weights)
        result.update(calibration_intercept=float(a), calibration_slope=float(b))
    return result


def interval(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return [float(x) for x in np.quantile(v, [.025, .975])] if len(v) >= 0.95 * CONFIG['bootstrap_replicates'] else None


def evaluate_predictions(y, predictions):
    rng = np.random.default_rng(CONFIG['seed'])
    primary = {s: p for s, p in predictions.items() if np.isfinite(p).all()}
    estimates = {s: metrics(y, p) for s, p in primary.items()}
    draws = {s: {m: [] for m in estimates[s]} for s in primary}
    paired = {s: [] for s in ('A_minus_B', 'C_minus_B', 'D_minus_B')}
    for _ in range(CONFIG['bootstrap_replicates']):
        ix = rng.integers(0, len(y), len(y))
        if len(np.unique(y[ix])) < 2:
            continue
        for s, p in primary.items():
            m = metrics(y[ix], p[ix])
            for k, v in m.items():
                draws[s][k].append(v)
        for name, s in [('A_minus_B', 'A_native'), ('C_minus_B', 'C_indicators'), ('D_minus_B', 'D_logistic')]:
            paired[name].append(np.mean((y[ix] - primary[s][ix]) ** 2 - (y[ix] - primary['B_imputed'][ix]) ** 2))
    results = {s: {m: {'estimate': float(v), 'ci95': interval(draws[s][m])} for m, v in est.items()}
               for s, est in estimates.items()}
    differences = {}
    for name, s in [('A_minus_B', 'A_native'), ('C_minus_B', 'C_indicators'), ('D_minus_B', 'D_logistic')]:
        differences[name] = {'estimate': estimates[s]['brier'] - estimates['B_imputed']['brier'],
                             'ci95': interval(paired[name])}
    return results, differences


def brier_difference(y, first, second, weights=None):
    difference = (y - first) ** 2 - (y - second) ** 2
    rng = np.random.default_rng(CONFIG['seed'])
    draws = []
    for _ in range(CONFIG['bootstrap_replicates']):
        ix = rng.integers(0, len(y), len(y))
        draws.append(np.average(difference[ix], weights=None if weights is None else weights[ix]))
    return {'estimate': float(np.average(difference, weights=weights)), 'ci95': interval(draws)}
