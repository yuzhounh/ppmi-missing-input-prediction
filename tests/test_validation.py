"""Essential leakage checks for the new calibration/refitting component."""
import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from run_validation import inner_folds, predict


class ValidationContract(unittest.TestCase):
    def test_duplicated_identity_stays_in_inner_fold(self):
        pids = np.array(['synthetic-A', 'synthetic-B', 'synthetic-A'])
        groups = inner_folds(pids)
        self.assertEqual(groups[0], groups[2])

    def test_outer_test_labels_do_not_change_its_predictions(self):
        rng = np.random.default_rng(819)
        X = rng.normal(size=(300, 9))
        X[rng.random(X.shape) < 0.12] = np.nan
        y = (np.arange(300) % 7 == 0).astype(int)
        pids = np.array([f'synthetic-{i}' for i in range(300)])
        folds = np.arange(300) % 5
        changed = y.copy()
        test = folds == 0
        changed[test] = 1 - changed[test]
        with threadpool_limits(limits=1):
            first = predict(X, y, pids, folds)
            second = predict(X, changed, pids, folds)
        for name in first:
            np.testing.assert_allclose(first[name][test], second[name][test], atol=1e-12)

    def test_outer_duplicate_leakage_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'cross outer folds'):
            predict(np.zeros((2, 9)), np.array([0, 1]),
                    np.array(['synthetic-A', 'synthetic-A']), np.array([0, 1]))


if __name__ == '__main__':
    unittest.main()
