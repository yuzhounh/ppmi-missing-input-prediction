"""Restricted project-specific BL/24-month task; no participant rows in logs."""
from __future__ import annotations
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

PROJECT = Path(__file__).resolve().parent
from ppmi_sources import (
    CURATED, CUTOFF_MONTH, MANIFEST, canonical_key, candidate_baselines, event_name,
    load_terminal_map, month_number, parse_recorded_month, verify_fixed_inputs,
)

CONFIG = json.loads((PROJECT / 'config.json').read_text(encoding='utf-8'))
FEATURES = ('age', 'sex', 'education', 'duration', 'moca', 'part2', 'part3', 'scopa', 'seadl')
RANGES = {'age': (18, 120), 'sex': (0, 1), 'education': (0, 20),
          'duration': (0, 80), 'moca': (0, 30), 'part2': (0, 52),
          'part3': (0, 132), 'scopa': (0, 69), 'seadl': (0, 100)}
CURATED_FIELDS = {'age': 'age', 'sex': 'SEX', 'duration': 'duration_yrs',
                  'moca': 'moca', 'scopa': 'scopa'}
P2 = ('NP2SPCH', 'NP2SALV', 'NP2SWAL', 'NP2EAT', 'NP2DRES', 'NP2HYGN',
      'NP2HWRT', 'NP2HOBB', 'NP2TURN', 'NP2TRMR', 'NP2RISE', 'NP2WALK', 'NP2FREZ')
P3 = ('NP3SPCH', 'NP3FACXP', 'NP3RIGN', 'NP3RIGRU', 'NP3RIGLU', 'NP3RIGRL',
      'NP3RIGLL', 'NP3FTAPR', 'NP3FTAPL', 'NP3HMOVR', 'NP3HMOVL', 'NP3PRSPR',
      'NP3PRSPL', 'NP3TTAPR', 'NP3TTAPL', 'NP3LGAGR', 'NP3LGAGL', 'NP3RISNG',
      'NP3GAIT', 'NP3FRZGT', 'NP3PSTBL', 'NP3POSTR', 'NP3BRADY', 'NP3PTRMR',
      'NP3PTRML', 'NP3KTRMR', 'NP3KTRML', 'NP3RTARU', 'NP3RTALU', 'NP3RTARL',
      'NP3RTALL', 'NP3RTALJ', 'NP3RTCON')
SOURCE_FILES = {'moca': 'Montreal_Cognitive_Assessment__MoCA__29Sep2026.csv',
                'part2': 'MDS_UPDRS_Part_II__Patient_Questionnaire_29Sep2026.csv',
                'part3': 'MDS-UPDRS_Part_III_29Sep2026.csv',
                'scopa': 'SCOPA-AUT_29Sep2026.csv',
                'seadl': 'Modified_Schwab___England_Activities_of_Daily_Living_29Sep2026.csv',
                'education': 'Socio-Economics_29Sep2026.csv'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def number(value, low, high, integer=False):
    try:
        v = float(value)
    except (ValueError, TypeError):
        return math.nan
    return v if math.isfinite(v) and low <= v <= high and (not integer or v.is_integer()) else math.nan


def unique(values):
    vals = list(values)
    valid = {float(x) for x in vals if pd.notna(x)}
    return next(iter(valid)) if vals and len(valid) == 1 and all(pd.notna(x) for x in vals) else math.nan


def fold_for(pid):
    return int(hashlib.sha256(f"{CONFIG['seed']}:{pid}".encode()).hexdigest(), 16) % CONFIG['folds']


def resolve_state(values):
    v = unique(number(x, 1, 3, True) for x in values)
    return int(v) if math.isfinite(v) else None


def choose_target(bl, monthly_states, stop=None, stop_unknown=False):
    candidates = [m for m in monthly_states if bl + CONFIG['target_window'][0] <= m
                  <= min(bl + CONFIG['target_window'][1], CUTOFF_MONTH)]
    if not candidates:
        reason = ('administrative_window_incomplete' if bl + 27 > CUTOFF_MONTH
                  else 'no_target_classification')
        if stop_unknown:
            reason = 'stop_month_unknown'
        elif stop is not None and stop <= bl + 27:
            reason = 'stop_before_window_end'
        return math.nan, None, reason
    m = min(candidates, key=lambda x: (abs(x - bl - 24), x))
    if stop_unknown or (stop is not None and stop <= m):
        return math.nan, m, 'stop_month_unknown' if stop_unknown else 'stop_before_or_same_target_month'
    state = monthly_states[m]
    if state is None:
        return math.nan, m, 'target_state_unknown_or_conflict'
    return int(state in (2, 3)), m, 'ascertainable'


def baseline_source_rows(rows, bl, part3=False, education=False, historical=False):
    accepted = []
    for r in rows:
        event = event_name(r.get('EVENT_ID'))
        if event not in ({'SC', 'BL'} if education or historical else {'BL'}):
            continue
        months = [month_number(r.get('INFODT'))]
        if part3:
            months.append(month_number(r.get('EXAMDT')))
            # An explicit ON exam never substitutes for OFF, even if medication metadata conflicts.
            if str(r.get('PDSTATE', '')).upper() == 'ON' or str(r.get('PAG_NAME', '')).upper() == 'NUPDR3ON':
                continue
            untreated = str(r.get('PDTRTMNT', '')).strip() == '0'
            off = str(r.get('PDSTATE', '')).upper() == 'OFF' or str(r.get('PAG_NAME', '')).upper() == 'NUPDR3OF'
            if not (untreated or off):
                continue
        lead = 2 if education or historical else 1
        if all(m is not None and bl - lead <= m <= bl for m in months):
            accepted.append(r)
    return accepted


def item_sum(row, fields):
    vals = [number(row.get(f), 0, 4, True) for f in fields]
    return sum(vals) if all(math.isfinite(x) for x in vals) else math.nan


def read_raw(path, pids, required):
    result = defaultdict(list)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'PATNO', *required} <= set(reader.fieldnames or []):
            raise ValueError('Required source schema unavailable')
        for row in reader:
            pid = canonical_key(row['PATNO'])
            if pid in pids:
                result[pid].append({f: row[f] for f in required})
    return result


def build_task():
    paths = verify_fixed_inputs()
    baseline = candidate_baselines(paths)
    pids = set(baseline)
    terminal = load_terminal_map(paths, baseline)
    cog = read_raw(paths['Cognitive_Categorization_29Sep2026.csv'], pids,
                   {'EVENT_ID', 'INFODT', 'PAG_NAME', 'COGSTATE'})
    sources = {}
    for feature, filename in SOURCE_FILES.items():
        fields = {'EVENT_ID', 'INFODT'}
        fields |= {'EDUCYRS'} if feature == 'education' else set()
        fields |= set(P2) if feature == 'part2' else set()
        fields |= {*P3, 'EXAMDT', 'PDSTATE', 'PDTRTMNT', 'PAG_NAME'} if feature == 'part3' else set()
        fields |= {'MSEADLG'} if feature == 'seadl' else set()
        sources[feature] = read_raw(paths[filename], pids, fields)
    curated = defaultdict(list)
    book = load_workbook(paths[CURATED], read_only=True, data_only=True)
    try:
        rows = book['20260810'].iter_rows(values_only=True)
        header = list(next(rows))
        names = {'PATNO', 'EVENT_ID', 'visit_date', *CURATED_FIELDS.values()}
        ix = {f: header.index(f) for f in names}
        for row in rows:
            pid = canonical_key(row[ix['PATNO']])
            if pid in pids and event_name(row[ix['EVENT_ID']]) == 'BL':
                curated[pid].append({f: row[ix[f]] for f in names if f != 'PATNO'})
    finally:
        book.close()
    records = []
    exclusions = Counter()
    for pid, bl in sorted(baseline.items()):
        bl_values = []
        monthly = defaultdict(list)
        for r in cog[pid]:
            if r['PAG_NAME'].upper() != 'COGCATG':
                continue
            m = month_number(r['INFODT'])
            if m is None or m > CUTOFF_MONTH:
                continue
            if event_name(r['EVENT_ID']) == 'BL' and bl - 1 <= m <= bl:
                bl_values.append(r['COGSTATE'])
            elif event_name(r['EVENT_ID']) not in {'BL', 'SC'} and m > bl:
                monthly[m].append(r['COGSTATE'])
        state = resolve_state(bl_values)
        if state != 1:
            exclusions['baseline_abnormal' if state in (2, 3) else 'baseline_unknown'] += 1
            continue
        t = terminal[pid].terminal
        stop = parse_recorded_month(t.month) if t and t.month else None
        stop_unknown = bool(t and t.month is None)
        if stop is not None and stop <= bl:
            exclusions['stop_at_or_before_baseline'] += 1
            continue
        states = {m: resolve_state(v) for m, v in monthly.items()}
        y, target, reason = choose_target(bl, states, stop, stop_unknown)
        record = {'pid': pid, 'baseline_month': bl, 'target_month': target,
                  'y': y, 'outcome_reason': reason, 'fold': fold_for(pid),
                  'mature': bl + 27 <= CUTOFF_MONTH,
                  'early_abnormal_then_normal': bool(y == 0 and any(s in (2, 3) for m, s in states.items() if bl < m < bl + 21))}
        for f in FEATURES:
            reason_f = 'available'
            if f in CURATED_FIELDS:
                low, high = RANGES[f]
                val = unique(number(r.get(CURATED_FIELDS[f]), low, high, f not in {'age', 'duration'}) for r in curated[pid])
                if f in sources and not baseline_source_rows(sources[f][pid], bl, historical=f == 'moca'):
                    val, reason_f = math.nan, 'no_usable_baseline_source_date'
            else:
                rows_f = baseline_source_rows(sources[f][pid], bl, f == 'part3', f == 'education')
                if f == 'education':
                    val = unique(min(v, 20) if math.isfinite(v) else math.nan
                                 for v in (number(r['EDUCYRS'], 0, 40, True) for r in rows_f))
                elif f in {'part2', 'part3'}:
                    val = unique(item_sum(r, P2 if f == 'part2' else P3) for r in rows_f)
                else:
                    val = unique(number(r['MSEADLG'], 0, 100, True) for r in rows_f)
                    if math.isfinite(val) and val % 5 != 0:
                        val = math.nan
                if not rows_f:
                    reason_f = 'no_usable_baseline_source_date_or_state'
            if not math.isfinite(val) and reason_f == 'available':
                reason_f = 'missing_invalid_or_conflicting_score'
            record[f] = val
            record[f + '_reason'] = reason_f
        records.append(record)
    df = pd.DataFrame(records)
    if df.empty or df.pid.duplicated().any():
        raise ValueError('No unique eligible risk set')
    summary = {'candidate_pd': len(baseline), 'excluded': dict(exclusions),
               'eligible': len(df), 'outcome_reasons': dict(Counter(df.outcome_reason)),
               'events': int((df.y == 1).sum()), 'nonevents': int((df.y == 0).sum()),
               'early_abnormal_then_normal': int(df.early_abnormal_then_normal.sum()),
               'features': list(FEATURES),
               'feature_missing': {f: int(df[f].isna().sum()) for f in FEATURES},
               'missing_reasons': {f: dict(Counter(df[f + '_reason'])) for f in FEATURES},
               'input_manifest_sha256': sha(MANIFEST),
               'input_hashes': {n: sha(p) for n, p in paths.items()}}
    return df, summary
