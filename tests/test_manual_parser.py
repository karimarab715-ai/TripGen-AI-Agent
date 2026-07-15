"""
Unit tests for rag/manual_parser.py.

Rather than depending on the licensed ITE Manual PDF (which won't be
present in CI or on a fresh clone), these tests build small synthetic PDFs
with PyMuPDF whose text layout exactly mirrors the real manual's format
(as confirmed against actual manual pages during development). This keeps
the parser's correctness verifiable without redistributing copyrighted
manual content.

Run with: pytest tests/test_manual_parser.py -v
"""

import fitz
import pytest

from rag.manual_parser import (
    ManualParserError,
    get_available_independent_variables,
    get_land_use_name,
    get_period_record,
    parse_manual,
    parse_manual_cached,
)

# A synthetic page matching the real manual's exact layout for a
# Vehicle / GFA / AM Generator / General Urban-Suburban entry.
_SAMPLE_PAGE_TEXT = """General Office Building
(710)
Vehicle Trip Ends vs:
1000 Sq. Ft. GFA
On a:
Weekday,
AM Peak Hour of Generator

Setting/Location:
General Urban/Suburban
Number of Studies:
228
1000 Sq. Ft. GFA:
2200

Directional Distribution:
88% entering, 12% exiting

Vehicle Trip Generation per 1000 Sq. Ft. GFA
Average Rate
Range of Rates
Standard Deviation
1.47
0.33 - 5.51
0.79
"""

_SAMPLE_PM_ADJACENT_STREET = """General Office Building
(710)
Vehicle Trip Ends vs:
1000 Sq. Ft. GFA
On a:
Weekday,
Peak Hour of Adjacent Street Traffic,
One Hour Between 4 and 6 p.m.

Setting/Location:
General Urban/Suburban
Number of Studies:
150
1000 Sq. Ft. GFA:
2100

Directional Distribution:
16% entering, 84% exiting

Vehicle Trip Generation per 1000 Sq. Ft. GFA
Average Rate
Range of Rates
Standard Deviation
1.15
0.29 - 4.90
0.71
"""

_PERSON_TRIP_PAGE = """General Office Building
(710)
Person Trip Ends vs:
1000 Sq. Ft. GFA
On a:
Weekday,
AM Peak Hour of Generator

Setting/Location:
General Urban/Suburban
Number of Studies:
50

Directional Distribution:
85% entering, 15% exiting

Person Trip Generation per 1000 Sq. Ft. GFA
Average Rate
Range of Rates
Standard Deviation
1.80
0.50 - 6.00
0.90
"""

_NOT_AVAILABLE_DIST_PAGE = """General Office Building
(710)
Vehicle Trip Ends vs:
1000 Sq. Ft. GFA
On a:
Weekday,
AM Peak Hour of Generator

Setting/Location:
Center City Core
Number of Studies:
7
1000 Sq. Ft. GFA:
244

Directional Distribution:
Not Available

Vehicle Trip Generation per 1000 Sq. Ft. GFA
Average Rate
Range of Rates
Standard Deviation
0.49
0.10 - 1.20
*
"""

_IRRELEVANT_PAGE = """This is a table of contents page or a chapter divider
with no land use data whatsoever.
"""


def _build_pdf(tmp_path, page_texts: list[str]):
    """Build a minimal PDF where each string becomes one page's text."""
    doc = fitz.open()
    for text in page_texts:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=10)
    path = tmp_path / "synthetic_manual.pdf"
    doc.save(path)
    doc.close()
    return path


def test_parses_am_generator_gfa_page(tmp_path):
    pdf_path = _build_pdf(tmp_path, [_SAMPLE_PAGE_TEXT])
    index = parse_manual(pdf_path)

    assert "710" in index
    records = index["710"]
    assert len(records) == 1
    r = records[0]
    assert r.name == "General Office Building"
    assert r.period == "am_generator"
    assert r.independent_variable == "1000 Sq. Ft. GFA"
    assert r.setting == "General Urban/Suburban"
    assert r.average_rate == 1.47
    assert r.pct_entering == 88.0
    assert r.pct_exiting == 12.0
    assert r.distribution_not_available is False


def test_parses_pm_adjacent_street_page(tmp_path):
    pdf_path = _build_pdf(tmp_path, [_SAMPLE_PM_ADJACENT_STREET])
    index = parse_manual(pdf_path)

    r = index["710"][0]
    assert r.period == "pm_adjacent_street"
    assert r.average_rate == 1.15
    assert r.pct_entering == 16.0
    assert r.pct_exiting == 84.0


def test_person_trip_pages_are_excluded(tmp_path):
    """
    Vehicle-trip-only scope: a Person Trip Ends page must not be parsed,
    even when it sits alongside a valid Vehicle page in the same document.
    """
    pdf_path = _build_pdf(tmp_path, [_PERSON_TRIP_PAGE, _SAMPLE_PAGE_TEXT])
    index = parse_manual(pdf_path)

    assert len(index["710"]) == 1
    assert index["710"][0].average_rate == 1.47  # the Vehicle page's rate, not the Person page's 1.80


def test_directional_distribution_not_available(tmp_path):
    pdf_path = _build_pdf(tmp_path, [_NOT_AVAILABLE_DIST_PAGE])
    index = parse_manual(pdf_path)

    r = index["710"][0]
    assert r.distribution_not_available is True
    assert r.pct_entering is None
    assert r.pct_exiting is None
    assert r.average_rate == 0.49  # rate is still available even without the split


def test_irrelevant_pages_are_skipped(tmp_path):
    pdf_path = _build_pdf(tmp_path, [_IRRELEVANT_PAGE, _SAMPLE_PAGE_TEXT])
    index = parse_manual(pdf_path)
    assert list(index.keys()) == ["710"]


def test_duplicate_pages_are_deduplicated(tmp_path):
    """The real manual occasionally repeats an identical data page verbatim."""
    pdf_path = _build_pdf(tmp_path, [_SAMPLE_PAGE_TEXT, _SAMPLE_PAGE_TEXT])
    index = parse_manual(pdf_path)
    assert len(index["710"]) == 1


def test_missing_pdf_raises(tmp_path):
    with pytest.raises(ManualParserError, match="not found"):
        parse_manual(tmp_path / "does_not_exist.pdf")


def test_pdf_with_no_matching_pages_raises(tmp_path):
    pdf_path = _build_pdf(tmp_path, [_IRRELEVANT_PAGE])
    with pytest.raises(ManualParserError, match="No land-use data pages"):
        parse_manual(pdf_path)


def test_cache_roundtrip(tmp_path):
    pdf_path = _build_pdf(tmp_path, [_SAMPLE_PAGE_TEXT])
    cache_path = tmp_path / "cache" / "index.json"

    index1 = parse_manual_cached(pdf_path, cache_path)
    assert cache_path.exists()

    index2 = parse_manual_cached(pdf_path, cache_path)
    assert index1.keys() == index2.keys()
    assert index1["710"][0].average_rate == index2["710"][0].average_rate


def test_helper_functions(tmp_path):
    pdf_path = _build_pdf(tmp_path, [_SAMPLE_PAGE_TEXT, _SAMPLE_PM_ADJACENT_STREET])
    index = parse_manual(pdf_path)

    assert get_land_use_name(index, "710") == "General Office Building"
    assert get_land_use_name(index, "999") is None

    variables = get_available_independent_variables(index, "710")
    assert variables == ["1000 Sq. Ft. GFA"]

    record = get_period_record(index, "710", "am_generator", "1000 Sq. Ft. GFA")
    assert record is not None
    assert record.average_rate == 1.47

    missing = get_period_record(index, "710", "am_generator", "Employees")
    assert missing is None
