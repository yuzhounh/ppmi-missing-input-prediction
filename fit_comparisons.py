"""Fixed-complexity fair comparisons with training-fold-only transforms."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from build_task import CONFIG, FEATURES

STRATEGIES = ('A_native', 'B_imputed', 'C_indicators', 'D_logistic')


class FoldImputer(BaseEstimator, TransformerMixin):
    def __init__(self, indicators=False):
        self.indicators = indicators

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.fill_ = np.zeros(X.shape[1])
        for j in range(X.shape[1]):
            v = X[np.isfinite(X[:, j]), j]
            if v.size:
                self.fill_[j] = np.median(v)
                if j == FEATURES.index('sex'):
                    codes, counts = np.unique(v, return_counts=True)
                    self.fill_[j] = codes[np.argmax(counts)]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        missing = ~np.isfinite(X)
        filled = np.where(missing, self.fill_, X)
        return np.column_stack([filled, missing.astype(float)]) if self.indicators else filled


def model(strategy):
    if strategy == 'D_logistic':
        return make_pipeline(FoldImputer(True), StandardScaler(), LogisticRegression(
            C=CONFIG['logistic_C'], max_iter=2000, solver='lbfgs', random_state=CONFIG['seed']))
    hgb = HistGradientBoostingClassifier(**CONFIG['hgb'], random_state=CONFIG['seed'])
    if strategy in {'A_native', 'E_complete'}:
        return hgb
    return make_pipeline(FoldImputer(strategy == 'C_indicators'), hgb)


def support(y, minimum_class):
    return all(np.sum(y == k) >= minimum_class for k in (0, 1))


def cross_validate(df):
    X = df[list(FEATURES)].to_numpy(float)
    y = df.y.to_numpy(int)
    folds = df.fold.to_numpy(int)
    floor = CONFIG['minimum_support']
    if len(y) < floor['total'] or np.sum(y == 1) < floor['events'] or np.sum(y == 0) < floor['nonevents']:
        raise ValueError('Prespecified primary sample support is insufficient')
    predictions = {s: np.full(len(y), np.nan) for s in STRATEGIES}
    masked = {s: np.full(len(y), np.nan) for s in STRATEGIES}
    complete = np.isfinite(X).all(axis=1)
    e = np.full(len(y), np.nan)
    fold_support = []
    for fold in range(CONFIG['folds']):
        train, test = folds != fold, folds == fold
        if not support(y[test], floor['fold_per_class']):
            raise ValueError('A validation fold lacks prespecified two-class support')
        fold_support.append({'fold': fold, 'train': int(train.sum()), 'test': int(test.sum()),
                             'test_events': int(y[test].sum())})
        Xm = X[test].copy()
        for f in CONFIG['mask_group']:
            Xm[:, FEATURES.index(f)] = np.nan
        for s in STRATEGIES:
            fitted = model(s).fit(X[train], y[train])
            predictions[s][test] = fitted.predict_proba(X[test])[:, 1]
            masked[s][test] = fitted.predict_proba(Xm)[:, 1]
        trc, tec = train & complete, test & complete
        if support(y[trc], 20) and tec.any():
            e[tec] = model('E_complete').fit(X[trc], y[trc]).predict_proba(X[tec])[:, 1]
    if any(not np.isfinite(p).all() for p in predictions.values()):
        raise ValueError('Unfilled or nonfinite paired predictions')
    predictions['E_complete'] = e
    return predictions, masked, fold_support
