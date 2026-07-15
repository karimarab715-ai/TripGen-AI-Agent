"""
ITE Manual Parser.

Deterministically extracts peak-hour trip generation data from the ITE Trip
Generation Manual PDF (10th Edition layout, and future editions that follow
the same per-land-use data page structure).

Why this is not "manually authored" rate database
----------------------------------------------------
Every value returned by this module is extracted from the source PDF text
at parse time via pattern matching, not hand-typed. If ITE publishes a new
edition with the same data-page layout, re-pointing this parser at the new
PDF reproduces the same structured records automatically. The manual stays
the single source of truth; this module is a lens onto it, not a copy of it.
It is cached to disk purely for performance (parsing ~3,000 pages takes
several seconds), not as a substitute data source.

Why regex instead of embeddings + LLM extraction for these fields
--------------------------------------------------------------------
Every land-use data page in the manual follows an extremely regular,
machine-generated layout (see docs/manual_structure_notes.md if present,
or the module tests for confirmed examples). Given that regularity,
deterministic extraction of the Average Rate and Directional Distribution
values is both more accurate and fully auditable compared to asking an LLM
to read a retrieved chunk and transcribe the numbers. The only place an
LLM is used in this pipeline is to map a user's free-text land-use
description (e.g. "Apartments") to the correct ITE code (e.g. 220) — a
genuine fuzzy-matching problem that regex cannot solve. That mapping lives
in rag/manual_search.py, not here.

Scope
-----
Only "Vehicle Trip Ends" data pages are parsed (not "Person Trip Ends"),
per project configuration. Only four peak-hour periods are extracted,
since those are the only ones this project currently calculates:
    - am_adjacent_street: Weekday, Peak Hour of Adjacent Street Traffic, AM
    - pm_adjacent_street: Weekday, Peak Hour of Adjacent Street Traffic, PM
    - am_generator:       Weekday, AM Peak Hour of Generator
    - pm_generator:       Weekday, PM Peak Hour of Generator
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal, Optional

import fitz  # PyMuPDF
from pydantic import BaseModel, Field

PeakPeriod = Literal["am_adjacent_street", "pm_adjacent_street", "am_generator", "pm_generator"]

PREFERRED_SETTING = "General Urban/Suburban"


class ManualParserError(Exception):
    """Raised when the manual PDF cannot be opened or parsed."""


class PeakPeriodRecord(BaseModel):
    """
    One data page's worth of extracted information: a single land-use code,
    for a single peak period, a single independent variable, a single
    setting/location. A given code will have many of these.
    """

    code: str
    name: str
    period: PeakPeriod
    independent_variable: str = Field(
        ..., description="As printed in the manual, e.g. '1000 Sq. Ft. GFA', 'Dwelling Units', 'Employees'."
    )
    setting: Optional[str] = Field(None, description="e.g. 'General Urban/Suburban', 'Dense Multi-Use Urban'.")
    number_of_studies: Optional[int] = None
    average_rate: Optional[float] = None
    pct_entering: Optional[float] = Field(None, description="Directional distribution: percent entering (= attraction).")
    pct_exiting: Optional[float] = Field(None, description="Directional distribution: percent exiting (= production).")
    distribution_not_available: bool = Field(
        False, description="True when the manual explicitly states 'Directional Distribution: Not Available'."
    )


# --- Regex patterns, tuned to PyMuPDF's line-per-label text extraction ---

_PERIOD_PATTERNS: dict[PeakPeriod, str] = {
    "am_generator": r"AM Peak Hour of Generator",
    "pm_generator": r"PM Peak Hour of Generator",
    "am_adjacent_street": r"Peak Hour of Adjacent Street Traffic,?\s*\n?\s*One Hour Between 7 and 9 a\.m\.",
    "pm_adjacent_street": r"Peak Hour of Adjacent Street Traffic,?\s*\n?\s*One Hour Between 4 and 6 p\.m\.",
}

_NAME_CODE_RE = re.compile(r"^\s*(.+?)\s*\n\s*\((\d{3})\)\s*\n", re.MULTILINE)
_TRIP_TYPE_VAR_RE = re.compile(r"(Vehicle|Person) Trip Ends vs:\s*\n?\s*([^\n]+)")
_SETTING_RE = re.compile(r"Setting/Location:\s*\n?\s*([^\n]+)")
_STUDIES_RE = re.compile(r"Number of Studies:\s*\n?\s*(\d+)")
_DIST_RE = re.compile(r"(\d+)%\s*entering,\s*(\d+)%\s*exiting")
_DIST_NA_RE = re.compile(r"Directional Distribution:\s*\n?\s*Not Available")
_AVG_RATE_HEADER_RE = re.compile(r"Average Rate\s*\n?\s*Range of Rates\s*\n?\s*Standard Deviation")


def _find_period(page_text: str) -> Optional[PeakPeriod]:
    for key, pattern in _PERIOD_PATTERNS.items():
        if re.search(pattern, page_text):
            return key  # type: ignore[return-value]
    return None


def _extract_average_rate(page_text: str) -> Optional[float]:
    """
    The Average Rate value appears on the line immediately following the
    'Average Rate / Range of Rates / Standard Deviation' header line.
    """
    header_match = _AVG_RATE_HEADER_RE.search(page_text)
    if not header_match:
        return None
    for line in page_text[header_match.end():].split("\n"):
        line = line.strip()
        if line:
            numbers = re.findall(r"[\d.]+", line)
            return float(numbers[0]) if numbers else None
    return None


def _parse_data_page(page_text: str) -> Optional[PeakPeriodRecord]:
    """
    Parse a single PDF page's text. Returns None if this page isn't a
    Vehicle Trip Ends data page for one of the four tracked peak periods.
    """
    trip_type_match = _TRIP_TYPE_VAR_RE.search(page_text)
    if not trip_type_match or trip_type_match.group(1) != "Vehicle":
        return None  # skip Person Trip Ends pages and non-data pages

    period = _find_period(page_text)
    if period is None:
        return None  # not one of our four tracked periods (e.g. Saturday data)

    name_match = _NAME_CODE_RE.search(page_text)
    if not name_match:
        return None

    setting_match = _SETTING_RE.search(page_text)
    studies_match = _STUDIES_RE.search(page_text)
    dist_match = _DIST_RE.search(page_text)

    return PeakPeriodRecord(
        code=name_match.group(2),
        name=name_match.group(1).strip(),
        period=period,
        independent_variable=trip_type_match.group(2).strip(),
        setting=setting_match.group(1).strip() if setting_match else None,
        number_of_studies=int(studies_match.group(1)) if studies_match else None,
        average_rate=_extract_average_rate(page_text),
        pct_entering=float(dist_match.group(1)) if dist_match else None,
        pct_exiting=float(dist_match.group(2)) if dist_match else None,
        distribution_not_available=bool(_DIST_NA_RE.search(page_text)),
    )


def parse_manual(pdf_path: str | Path) -> dict[str, list[PeakPeriodRecord]]:
    """
    Parse the full ITE Manual PDF and return an index of
    { land_use_code: [PeakPeriodRecord, ...] }.

    Deduplicates identical records (the source PDF occasionally repeats an
    identical data page verbatim across two physical pages).
    """
    path = Path(pdf_path)
    if not path.exists():
        raise ManualParserError(f"Manual PDF not found: {path}")

    try:
        doc = fitz.open(path)
    except Exception as exc:
        raise ManualParserError(f"Failed to open manual PDF '{path.name}': {exc}") from exc

    index: dict[str, list[PeakPeriodRecord]] = {}
    seen: set[tuple] = set()

    for page in doc:
        record = _parse_data_page(page.get_text())
        if record is None:
            continue

        dedup_key = (
            record.code, record.period, record.setting, record.independent_variable,
            record.average_rate, record.pct_entering, record.pct_exiting,
        )
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        index.setdefault(record.code, []).append(record)

    if not index:
        raise ManualParserError(
            f"No land-use data pages could be parsed from '{path.name}'. "
            f"The PDF may use a different layout than this parser expects."
        )

    return index


def parse_manual_cached(pdf_path: str | Path, cache_path: str | Path) -> dict[str, list[PeakPeriodRecord]]:
    """
    Same as parse_manual, but reads from a JSON cache if present and fresher
    than the source PDF, writing a fresh cache otherwise. Parsing the full
    manual takes several seconds; this avoids repeating that on every run.
    """
    pdf_path = Path(pdf_path)
    cache_path = Path(cache_path)

    if cache_path.exists() and cache_path.stat().st_mtime >= pdf_path.stat().st_mtime:
        try:
            raw = json.loads(cache_path.read_text())
            return {
                code: [PeakPeriodRecord(**r) for r in records]
                for code, records in raw.items()
            }
        except (json.JSONDecodeError, ValueError):
            pass  # fall through and reparse if cache is corrupt

    index = parse_manual(pdf_path)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {code: [r.model_dump() for r in records] for code, records in index.items()}
    cache_path.write_text(json.dumps(serializable, indent=2))

    return index


def get_land_use_name(index: dict[str, list[PeakPeriodRecord]], code: str) -> Optional[str]:
    """Convenience lookup: the land-use name for a given code."""
    records = index.get(code)
    return records[0].name if records else None


def get_available_independent_variables(index: dict[str, list[PeakPeriodRecord]], code: str) -> list[str]:
    """
    All distinct independent variables the manual reports for this code
    (e.g. a land use might have data keyed to both 'Dwelling Units' and
    'Employees'). Used to match against what the user actually uploaded.
    """
    records = index.get(code, [])
    seen: list[str] = []
    for r in records:
        if r.independent_variable not in seen:
            seen.append(r.independent_variable)
    return seen


def get_period_record(
    index: dict[str, list[PeakPeriodRecord]],
    code: str,
    period: PeakPeriod,
    independent_variable: str,
    preferred_setting: str = PREFERRED_SETTING,
) -> Optional[PeakPeriodRecord]:
    """
    Look up the specific record for a code + period + independent variable,
    preferring `preferred_setting` if multiple settings exist, falling back
    to whichever setting is available otherwise.
    """
    candidates = [
        r for r in index.get(code, [])
        if r.period == period and r.independent_variable == independent_variable
    ]
    if not candidates:
        return None

    for r in candidates:
        if r.setting == preferred_setting:
            return r
    return candidates[0]
