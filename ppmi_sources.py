"""PPMI input contract and month-resolution rules used by cohort construction."""

from __future__ import annotations

import csv
import hashlib
import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from pathlib import Path

from openpyxl import load_workbook

PROJECT = Path(__file__).resolve().parent
MANIFEST = PROJECT / "input_manifest.csv"
CURATED = "PPMI_Curated_Data_Cut_Public_20260810.xlsx"
STATUS = "Participant_Status_29Sep2026.csv"
CONCL = "Conclusion_of_Study_Participation_29Sep2026.csv"
FOUND = "FOUND_Enrollment_Status_29Sep2026.csv"
PATHCORE = "Pathology_Core_Study_Data_29Sep2026.csv"
CUTOFF_MONTH = 2026 * 12 + 6
ADMIN_CUTOFF = CUTOFF_MONTH
ANNUAL = {"V04": 12, "V06": 24, "V08": 36, "V10": 48, "V12": 60}
VALID_ENROLL_STATES = {"enrolled", "withdrew", "complete"}
MONTH_PATTERN = re.compile(r"(0[1-9]|1[0-2])/([1-9][0-9]{3})\Z")


def raw_data_dir() -> Path:
    """Find the directory containing the registered PPMI inputs."""
    return Path(os.environ.get("PPMI_DATA_DIR", str(PROJECT / "data" / "raw"))).resolve()


def verify_fixed_inputs() -> dict[str, Path]:
    """Check the registered input bytes before reading participant rows."""
    directory = raw_data_dir()
    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    names = {row["filename"] for row in rows}
    if len(rows) != 37 or len(names) != 37:
        raise ValueError("The registered input manifest is incomplete or duplicated")
    found = {}
    for row in rows:
        name = row["filename"]
        path = (directory / name).resolve()
        if path.parent != directory or not path.is_file():
            raise FileNotFoundError(f"Missing registered input: {name} in {directory}")
        if path.stat().st_size != int(row["bytes"]) or sha256(path) != row["sha256"]:
            raise ValueError(f"Input differs from the registered batch: {name}")
        found[name] = path
    return found



def not_missing(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and math.isnan(value):
        return False
    if isinstance(value, str) and value.strip().upper() in {
        "", ".", "NA", "N/A", "NULL", "NONE", "NAN", "#N/A"
    }:
        return False
    return True


def canonical_key(value: object) -> str | None:
    if not not_missing(value):
        return None
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def parse_date(value: object) -> tuple[str, date | None]:
    """Classify precision; only a full calendar date can support same-day QC."""
    if not not_missing(value):
        return "missing", None
    if isinstance(value, datetime):
        return "day", value.date()
    if isinstance(value, date):
        return "day", value
    text = str(value).strip()
    for pattern in (
        "%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d", "%m/%d/%Y",
        "%m/%d/%y", "%d-%b-%Y", "%Y%m%d",
    ):
        try:
            return "day", datetime.strptime(text, pattern).date()
        except ValueError:
            pass
    for pattern in ("%Y-%m", "%Y/%m", "%m/%Y", "%b %Y", "%B %Y"):
        try:
            return "month", datetime.strptime(text, pattern).date()
        except ValueError:
            pass
    return "unparsed", None


def month_number(value: object) -> int | None:
    _, parsed = parse_date(value)
    return parsed.year * 12 + parsed.month - 1 if parsed else None


def event_name(value: object) -> str | None:
    key = canonical_key(value)
    return key.upper() if key else None


def parse_recorded_month(value: str) -> int:
    """Return a sortable month index for a strict ``MM/YYYY`` source value."""
    match = MONTH_PATTERN.fullmatch(value.strip())
    if match is None:
        raise ValueError("Expected a valid MM/YYYY source month")
    month, year = map(int, match.groups())
    return year * 12 + month - 1


@dataclass
class Person:
    curated_cohorts: set[str] = field(default_factory=set)
    status_cohorts: set[str] = field(default_factory=set)
    status_states: set[str] = field(default_factory=set)
    status_rows: int = 0
    phases: set[str] = field(default_factory=set)
    bl_months: set[int] = field(default_factory=set)
    bl_bad_date: bool = False
    bl_rows: int = 0
    annual_months: dict[str, set[int]] = field(default_factory=lambda: defaultdict(set))
    annual_bad_date: set[str] = field(default_factory=set)
    annual_years: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    sc_moca_months: set[int] = field(default_factory=set)
    sc_moca_bad_date: bool = False
    bl_start_months: set[int] = field(default_factory=set)
    bl_start_bad_date: bool = False

    def eligible_bl(self) -> int | None:
        if (self.curated_cohorts != {"1"} or self.status_cohorts != {"1"}
                or self.status_rows != 1 or len(self.status_states) != 1
                or not self.status_states <= VALID_ENROLL_STATES
                or self.bl_bad_date or len(self.bl_months) != 1):
            return None
        month = next(iter(self.bl_months))
        return month if month <= CUTOFF_MONTH else None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_curated(path: Path, people: dict[str, Person]) -> None:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = workbook["20260810"].iter_rows(values_only=True)
        header = list(next(rows))
        ix = {name: header.index(name) for name in
              ("PATNO", "COHORT", "EVENT_ID", "visit_date", "YEAR", "enroll_phase")}
        for row in rows:
            pid = canonical_key(row[ix["PATNO"]])
            if pid is None:
                continue
            person = people.setdefault(pid, Person())
            cohort = canonical_key(row[ix["COHORT"]])
            phase = canonical_key(row[ix["enroll_phase"]])
            if cohort is not None:
                person.curated_cohorts.add(cohort)
            if phase is not None:
                person.phases.add(phase)
            label = event_name(row[ix["EVENT_ID"]])
            if label not in {"BL", *ANNUAL}:
                continue
            month = month_number(row[ix["visit_date"]])
            if label == "BL":
                person.bl_rows += 1
                if month is None:
                    person.bl_bad_date = True
                else:
                    person.bl_months.add(month)
            else:
                if month is None:
                    person.annual_bad_date.add(label)
                else:
                    person.annual_months[label].add(month)
                year = canonical_key(row[ix["YEAR"]])
                if year is not None:
                    person.annual_years[label].add(year)
    finally:
        workbook.close()


def _read_status(path: Path, people: dict[str, Person]) -> None:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            pid = canonical_key(row["PATNO"])
            if pid not in people:
                continue
            person = people[pid]
            person.status_rows += 1
            cohort = canonical_key(row["COHORT"])
            person.status_cohorts.add(cohort or "")
            person.status_states.add((canonical_key(row["ENROLL_STATUS"]) or "").casefold())


def candidate_baselines(paths: dict[str, Path],
                        people: dict[str, Person] | None = None) -> dict[str, int]:
    """Return strict enrollment-PD BL months in memory, never print identities.

    A baseline visit is rejected if any row for it has an unparseable month.
    """
    if people is None:
        people = {}
    elif people:
        raise ValueError("The cohort accumulator must start empty")
    _read_curated(paths[CURATED], people)
    _read_status(paths[STATUS], people)
    return {pid: bl for pid, person in people.items()
            if (bl := person.eligible_bl()) is not None}


@dataclass(frozen=True)
class PublicDate:
    precision: str
    first_month: int | None = None
    last_month: int | None = None


def _month_index(year: int, month: int) -> int:
    return year * 12 + month - 1


def parse_public_date(value: object) -> PublicDate:
    """Parse exported syntax; syntax never upgrades a date's clinical certainty."""
    if value is None:
        return PublicDate("missing")
    if isinstance(value, datetime):
        month = _month_index(value.year, value.month)
        return PublicDate("day", month, month)
    if isinstance(value, date):
        month = _month_index(value.year, value.month)
        return PublicDate("day", month, month)
    token = str(value).strip()
    if token.upper() in {"", ".", "NA", "N/A", "NULL"}:
        return PublicDate("missing")
    for pattern in (
        "%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d",
        "%m/%d/%Y", "%m/%d/%y", "%d-%b-%Y", "%Y%m%d",
    ):
        try:
            parsed = datetime.strptime(token, pattern)
            month = _month_index(parsed.year, parsed.month)
            return PublicDate("day", month, month)
        except ValueError:
            pass
    for pattern in ("%Y-%m", "%Y/%m", "%m/%Y", "%b %Y", "%B %Y"):
        try:
            parsed = datetime.strptime(token, pattern)
            month = _month_index(parsed.year, parsed.month)
            return PublicDate("month", month, month)
        except ValueError:
            pass
    if len(token) == 4 and token.isascii() and token.isdigit():
        year = int(token)
        if 1900 <= year <= 2100:
            return PublicDate("year", _month_index(year, 1), _month_index(year, 12))
    return PublicDate("unparsed")


@dataclass
class PrivateExitInputs:
    """In-memory source candidates; must never be serialized or printed."""

    curated_death: set[PublicDate] = field(default_factory=set)
    reported_status: set[str] = field(default_factory=set)
    withdrawal: set[PublicDate] = field(default_factory=set)
    death_proxy: set[PublicDate] = field(default_factory=set)
    found_death: set[PublicDate] = field(default_factory=set)
    pathology_death: set[PublicDate] = field(default_factory=set)
    notification: set[PublicDate] = field(default_factory=set)


@dataclass(frozen=True)
class PrivateExitGate:
    """Participant-level stop evidence; never written to disk or stdout."""

    death_month: int | None
    withdrawal_month: int | None
    death_status: str
    month_relation: str
    status_conflict: bool
    source_months_reviewable: bool


def scoped_month(value: PublicDate, baseline_month: int) -> int | None:
    """Return an unambiguous public month inside the frozen observation scope."""
    if value.first_month is None or value.first_month != value.last_month:
        return None
    month = value.first_month
    return month if baseline_month <= month <= CUTOFF_MONTH else None


def unique_scoped_month(values: set[PublicDate], baseline_month: int) -> int | None:
    """A coarse or out-of-scope candidate cannot be silently discarded."""
    if not values:
        return None
    months = {scoped_month(value, baseline_month) for value in values}
    return next(iter(months)) if len(months) == 1 and None not in months else None


def found_date(value: object, certainty: str) -> PublicDate:
    """Certainty code 3 is year-only even if public formatting looks precise."""
    parsed = parse_public_date(value)
    if certainty == "4" or parsed.first_month is None:
        return PublicDate("missing")
    if certainty == "3":
        year = parsed.first_month // 12
        return PublicDate("year", year * 12, year * 12 + 11)
    if certainty in {"1", "2"}:
        return parsed
    return PublicDate("unparsed")


def concl_kind(row: dict[str, str]) -> str:
    """Classify a CONCL WDDT conservatively using official reason fields."""
    if (row.get("PAG_NAME") or "").strip() != "CONCL":
        return "other_page"
    flags = {name: (row.get(name) or "").strip()
             for name in ("WDDEATH", "WDCMPLT", "WDLTFU", "COMPLT")}
    if any(value not in {"", "0", "1"} for value in flags.values()):
        return "unknown_codes"
    reasons = ("WDDEATH", "WDCMPLT", "WDLTFU")
    if (sum(flags[name] == "1" for name in reasons) > 1
            or (flags["COMPLT"] == "1" and
                (flags["WDDEATH"] == "1" or flags["WDLTFU"] == "1"))
            or (flags["COMPLT"] == "0" and flags["WDCMPLT"] == "1")):
        return "unknown_reason"
    if flags["WDDEATH"] == "1":
        return "death_proxy"
    if flags["WDCMPLT"] == "1" or flags["COMPLT"] == "1":
        return "completion_not_withdrawal"
    if flags["WDLTFU"] == "1" or flags["COMPLT"] == "0":
        return "withdrawal_candidate"
    return "unknown_reason"


def _read_curated_exit(paths: dict[str, object], baseline: dict[str, int],
                  by_person: dict[str, PrivateExitInputs]) -> None:
    book = load_workbook(paths[CURATED], read_only=True, data_only=True)
    try:
        rows = book["20260810"].iter_rows(values_only=True)
        header = list(next(rows))
        required = {"PATNO", "Death_Date", "Death_Status"}
        if not required <= set(header):
            raise ValueError("Curated death columns unavailable")
        ix = {name: header.index(name) for name in required}
        for row in rows:
            pid = canonical_key(row[ix["PATNO"]])
            if pid not in baseline:
                continue
            date_value = parse_public_date(row[ix["Death_Date"]])
            if date_value.precision != "missing":
                by_person[pid].curated_death.add(date_value)
            status = str(row[ix["Death_Status"]] or "").strip().casefold()
            if status:
                by_person[pid].reported_status.add(status)
    finally:
        book.close()


def _read_raw_exit(paths: dict[str, object], baseline: dict[str, int],
              by_person: dict[str, PrivateExitInputs]) -> None:
    specs = (
        (CONCL, {"PATNO", "PAG_NAME", "WDDT", "WDDEATH", "WDCMPLT", "WDLTFU", "COMPLT"}),
        (FOUND, {"PATNO", "FODOD", "FODODCERTAINTY"}),
        (PATHCORE, {"PATNO", "PATHDOD", "NOTIFDT"}),
    )
    for name, required in specs:
        with paths[name].open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not required <= set(reader.fieldnames or ()):
                raise ValueError("Exit source schema changed")
            for row in reader:
                pid = canonical_key(row["PATNO"])
                if pid not in baseline:
                    continue
                item = by_person[pid]
                if name == CONCL:
                    kind = concl_kind(row)
                    parsed = parse_public_date(row["WDDT"])
                    if kind == "death_proxy":
                        item.death_proxy.add(parsed)
                    elif kind == "withdrawal_candidate":
                        item.withdrawal.add(parsed)
                elif name == FOUND:
                    item.found_death.add(found_date(row["FODOD"],
                                                    (row["FODODCERTAINTY"] or "").strip()))
                else:
                    item.pathology_death.add(parse_public_date(row["PATHDOD"]))
                    item.notification.add(parse_public_date(row["NOTIFDT"]))


def derive_exit_gates(baseline: dict[str, int],
                      by_person: dict[str, PrivateExitInputs]) -> dict[str, PrivateExitGate]:
    """Classify stop-source precision and overlap privately, without events."""
    gates: dict[str, PrivateExitGate] = {}
    for pid, bl_month in baseline.items():
        sources = by_person.get(pid, PrivateExitInputs())
        # Unique month is usable. Missing, coarse or conflicting candidates
        # stay UNKNOWN. Original sources do not reconstruct the missing
        # Incidents-Archived tier, so they are reviewed but not substituted.
        death = unique_scoped_month(sources.curated_death, bl_month)
        withdrawal = unique_scoped_month(sources.withdrawal, bl_month)
        status = (next(iter(sources.reported_status))
                  if len(sources.reported_status) == 1 else "unknown")
        if status not in {"alive", "deceased", "unknown"}:
            status = "unknown"
        relation = "unknown"
        if death is not None and withdrawal is not None:
            relation = ("same_month" if death == withdrawal else
                        "death_earlier" if death < withdrawal else "withdrawal_earlier")
        gates[pid] = PrivateExitGate(
            death, withdrawal, status, relation,
            len(sources.reported_status) > 1 or (status == "alive" and death is not None),
            any(scoped_month(value, bl_month) is not None
                for group in (sources.pathology_death, sources.death_proxy,
                              sources.found_death)
                for value in group),
        )
    return gates


class TerminalKind(str, Enum):
    DEATH = "death"
    WITHDRAWAL = "withdrawal"


@dataclass(frozen=True, repr=False)
class Terminal:
    kind: TerminalKind
    month: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, TerminalKind):
            raise TypeError("Terminal needs a known kind")
        if self.month is not None and parse_recorded_month(self.month) > ADMIN_CUTOFF:
            raise ValueError("Terminal month beyond administrative complete month")

    def __repr__(self) -> str:
        return "Terminal(<redacted>)"


def _token(month: int) -> str:
    year, offset = divmod(month, 12)
    return f"{offset + 1:02d}/{year:04d}"


@dataclass(frozen=True, repr=False)
class ResolvedTerminal:
    """Resolved stopping evidence and its interpretation."""

    terminal: Terminal | None
    reason: str

    def __repr__(self) -> str:
        return "ResolvedTerminal(<redacted>)"


def _raw_death_candidate(source: PrivateExitInputs) -> bool:
    # WDDEATH=1 is affirmative death evidence even when its WDDT is blank.
    # NOTIFDT is a death notification, never a substitute death month.
    return bool(source.death_proxy) or any(value.precision != "missing" for group in (
        source.found_death, source.pathology_death, source.notification,
    ) for value in group)


def resolve_terminal(gate: PrivateExitGate, source: PrivateExitInputs) -> ResolvedTerminal:
    """Use official curated death month and a verified true-withdrawal month.

    An unresolved competing stop prevents claims that detections preceded it.
    Raw death dates signal uncertainty but never replace curated Death_Date.
    """
    death = gate.death_month
    withdrawal = gate.withdrawal_month
    unknown_death = death is None and (
        gate.death_status == "deceased" or bool(source.curated_death)
        or _raw_death_candidate(source)
    )
    unknown_withdrawal = withdrawal is None and bool(source.withdrawal)
    if gate.status_conflict:
        return ResolvedTerminal(Terminal(TerminalKind.DEATH, None),
                                "death_status_conflict")
    if unknown_death or unknown_withdrawal:
        kind = TerminalKind.DEATH if unknown_death else TerminalKind.WITHDRAWAL
        reason = ("unresolved_competing_stop_month" if death is not None or withdrawal is not None
                  else "unresolved_stop_month")
        return ResolvedTerminal(Terminal(kind, None), reason)
    if death is not None and withdrawal is not None:
        if death <= withdrawal:
            return ResolvedTerminal(Terminal(TerminalKind.DEATH, _token(death)),
                                    "death_withdrawal_same_month" if death == withdrawal
                                    else "death_before_withdrawal")
        return ResolvedTerminal(Terminal(TerminalKind.WITHDRAWAL, _token(withdrawal)),
                                "withdrawal_before_death")
    if death is not None:
        return ResolvedTerminal(Terminal(TerminalKind.DEATH, _token(death)),
                                "curated_death_month")
    if withdrawal is not None:
        return ResolvedTerminal(Terminal(TerminalKind.WITHDRAWAL, _token(withdrawal)),
                                "true_withdrawal_month")
    return ResolvedTerminal(None, "no_recorded_stop_month")


def load_terminal_map(paths: dict[str, Path],
                      baseline: dict[str, int]) -> dict[str, ResolvedTerminal]:
    """Resolve stopping months within the frozen enrollment cohort."""
    by_person: dict[str, PrivateExitInputs] = defaultdict(PrivateExitInputs)
    _read_curated_exit(paths, baseline, by_person)
    _read_raw_exit(paths, baseline, by_person)
    gates = derive_exit_gates(baseline, by_person)
    return {pid: resolve_terminal(gates[pid], by_person.get(pid, PrivateExitInputs()))
            for pid in baseline}
