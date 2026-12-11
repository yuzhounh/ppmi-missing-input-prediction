"""Export exact aggregate counts (no rounding) from the existing restricted task files.

Read-only: no model is fitted and no participant-level value is written.
Output: outputs/exact_counts.json.
"""
import hashlib
import json
from pathlib import Path
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_task import CUTOFF_MONTH

PROJECT = Path(__file__).resolve().parent
DERIVED = PROJECT / 'data/derived'
FEATURES = ['age', 'sex', 'education', 'duration', 'moca', 'part2', 'part3', 'scopa', 'seadl']


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    prep = json.loads((DERIVED / 'preparation_restricted.json').read_text(encoding='utf-8'))
    task = DERIVED / 'analysis_restricted.csv'
    df = pd.read_csv(task)
    assert len(df) == prep['eligible']
    observed = df.y.notna()
    nmiss = df[FEATURES].isna().sum(axis=1)
    year = (df.baseline_month // 12) if df.baseline_month.max() > 3000 else pd.to_datetime(df.baseline_month).dt.year
    groups = {
        'outcome_observed': observed,
        'outcome_unknown': ~observed,
        'complete_inputs': nmiss == 0,
        'incomplete_inputs': nmiss > 0,
        'baseline_before_2020': year < 2020,
        'baseline_2020_or_later': year >= 2020,
    }
    out = {
        'note': 'Exact aggregate counts; replaces the earlier ten-rounding presentation rule.',
        'source_sha256': {'analysis_restricted.csv': sha(task), 'preparation_restricted.json': sha(DERIVED / 'preparation_restricted.json')},
        'candidate_pd': prep['candidate_pd'],
        'excluded': prep['excluded'],
        'eligible': prep['eligible'],
        'outcome_reasons': prep['outcome_reasons'],
        'events': prep['events'],
        'nonevents': prep['nonevents'],
        'unknown_outcome': int((~observed).sum()),
        'early_abnormal_then_normal': prep['early_abnormal_then_normal'],
        'administratively_mature': int(df.mature.sum()) if 'mature' in df else None,
        'feature_missing_eligible': {f: int(df[f].isna().sum()) for f in FEATURES},
        'group_n': {k: int(v.sum()) for k, v in groups.items()},
        'denominators': {f: {'observed_outcome': int(df.loc[observed, f].notna().sum()),
                             'unknown_outcome': int(df.loc[~observed, f].notna().sum())} for f in FEATURES},
        'mature_observed': int((df.mature.astype(bool) & observed).sum()),
        'temporal_support': [dict(year=y, **{k: int(v) for k, v in {'train': len(tr), 'train_abnormal': tr.y.sum(), 'test': len(te), 'test_abnormal': te.y.sum()}.items()}) for y in (2016, 2018, 2020, 2022) for av in [df[observed]] for tr in [av[(av.baseline_month + 27 < y * 12) & (av.target_month < y * 12)]] for te in [av[(av.baseline_month >= y * 12) & (av.baseline_month + 27 <= CUTOFF_MONTH)]]],
        'burden_observed': {'0': int(((nmiss == 0) & observed).sum()), '1': int(((nmiss == 1) & observed).sum()),
                            '2_or_more': int(((nmiss >= 2) & observed).sum())},
    }
    (PROJECT / 'outputs/exact_counts.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in out.items() if k != 'source_sha256'}, indent=2))


if __name__ == '__main__':
    main()
