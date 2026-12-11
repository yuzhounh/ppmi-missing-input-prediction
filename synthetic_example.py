"""Fabricated end-to-end model example, independent of PPMI data."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from build_task import FEATURES, fold_for, PROJECT
from fit_comparisons import cross_validate, STRATEGIES


def main():
    rng = np.random.default_rng(90210)
    X = rng.normal(size=(600, len(FEATURES)))
    X[:, 1] = rng.integers(0, 2, len(X))
    y = rng.binomial(1, 1 / (1 + np.exp(-(.2 + X[:, 0] - .4 * X[:, 4]))))
    X[rng.uniform(size=X.shape) < .2] = np.nan
    df = pd.DataFrame(X, columns=FEATURES)
    df['pid'] = [f'fabricated_{i}' for i in range(len(df))]
    df['fold'] = [fold_for(p) for p in df.pid]
    df['y'] = y
    # Only fictional values enter this shareable example file.
    df.to_csv(PROJECT / 'synthetic_example.csv', index=False)
    with threadpool_limits(limits=1):
        p, masked, folds = cross_validate(df)
    assert all(np.isfinite(p[s]).all() and np.isfinite(masked[s]).all() for s in STRATEGIES)
    assert len(df) == df.pid.nunique()
    assert len(folds) == 5
    print('PPMI_SYNTHETIC_END_TO_END_OK: paired five-fold predictions on fabricated inputs')


if __name__ == '__main__':
    main()
