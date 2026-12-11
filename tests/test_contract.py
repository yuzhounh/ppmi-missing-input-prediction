"""Focused synthetic tests for scientific decisions and fold transforms."""
import unittest
import numpy as np
from build_task import (FEATURES, baseline_source_rows, choose_target, fold_for,
                        item_sum, P2, resolve_state)
from evaluate import brier_difference
from fit_comparisons import FoldImputer


class ScientificContract(unittest.TestCase):
    def test_unknown_and_conflict(self):
        self.assertIsNone(resolve_state(['1', '2']))
        self.assertIsNone(resolve_state(['1', '']))
        self.assertIsNone(resolve_state(['9']))
        self.assertEqual(resolve_state(['1', '1.0']), 1)
        self.assertTrue(np.isnan(choose_target(24000, {24024: None})[0]))
        self.assertEqual(choose_target(24000, {24023: 1, 24025: 2})[0], 0)
        self.assertTrue(np.isnan(choose_target(24000, {24024: 1}, stop=24024)[0]))

    def test_predictor_cutoff_and_on(self):
        bl = 24000
        base = {'EVENT_ID': 'BL', 'INFODT': '01/2000', 'EXAMDT': '01/2000',
                'PDTRTMNT': '0', 'PDSTATE': '', 'PAG_NAME': 'NUPDRS3'}
        self.assertEqual(len(baseline_source_rows([base], bl, True)), 1)
        self.assertFalse(baseline_source_rows([{**base, 'INFODT': '02/2000'}], bl, True))
        self.assertFalse(baseline_source_rows([{**base, 'PDSTATE': 'ON'}], bl, True))
        self.assertTrue(np.isnan(item_sum({**dict.fromkeys(P2, '1'), 'NP2WALK': '101'}, P2)))

    def test_training_transform_and_pairing(self):
        train = np.ones((4, len(FEATURES)))
        train[:, 0] = [10, 20, 30, np.nan]
        train[:, 1] = [0, 0, 1, np.nan]
        test = np.ones((1, len(FEATURES)))
        test[0, :2] = np.nan
        imputer = FoldImputer(True).fit(train)
        self.assertEqual(imputer.transform(test)[0, 0], 20)
        self.assertEqual(imputer.transform(test)[0, 1], 0)
        self.assertEqual(imputer.transform(test).shape[1], 2 * len(FEATURES))
        self.assertEqual(fold_for('fictional'), fold_for('fictional'))
        y = np.array([0, 1] * 10)
        p = np.repeat(.4, 20)
        result = brier_difference(y, p, p)
        self.assertEqual(result['estimate'], 0)
        self.assertEqual(result['ci95'], [0, 0])


if __name__ == '__main__':
    unittest.main()
