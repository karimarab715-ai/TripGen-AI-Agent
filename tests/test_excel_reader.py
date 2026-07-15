"""
Unit tests for tools/excel_reader.py.

Run with: pytest tests/test_excel_reader.py -v
"""

import pandas as pd
import pytest

from tools.excel_reader import ExcelReaderError, read_project_file


@pytest.fixture
def valid_xlsx(tmp_path):
    """A well-formed project file matching the brief's example input."""
    df = pd.DataFrame(
        {
            "Zone": ["Z1", "Z2", "Z3", "Z4"],
            "Land Use": ["Office", "Retail", "Apartments", "Hotel"],
            "Value": [25000, 18000, 350, 250],
            "Unit": ["m2", "m2", "Units", "Rooms"],
        }
    )
    path = tmp_path / "valid_project.xlsx"
    df.to_excel(path, index=False)
    return path


@pytest.fixture
def messy_headers_xlsx(tmp_path):
    """Same data, but with lowercase / alternate column naming."""
    df = pd.DataFrame(
        {
            "zone_id": ["Z1"],
            "landuse": ["Office"],
            "quantity": [25000],
            "uom": ["m2"],
        }
    )
    path = tmp_path / "messy_project.xlsx"
    df.to_excel(path, index=False)
    return path


def test_reads_valid_file(valid_xlsx):
    records = read_project_file(valid_xlsx)
    assert len(records) == 4
    assert records[0].zone == "Z1"
    assert records[0].land_use_description == "Office"
    assert records[0].value == 25000.0
    assert records[0].unit == "m2"


def test_alias_column_names_are_recognized(messy_headers_xlsx):
    records = read_project_file(messy_headers_xlsx)
    assert len(records) == 1
    assert records[0].zone == "Z1"
    assert records[0].unit == "m2"


def test_missing_required_column_raises(tmp_path):
    df = pd.DataFrame({"Zone": ["Z1"], "Value": [100]})  # no land use, no unit
    path = tmp_path / "bad_project.xlsx"
    df.to_excel(path, index=False)

    with pytest.raises(ExcelReaderError, match="missing required column"):
        read_project_file(path)


def test_missing_file_raises(tmp_path):
    missing_path = tmp_path / "does_not_exist.xlsx"
    with pytest.raises(ExcelReaderError, match="File not found"):
        read_project_file(missing_path)


def test_empty_file_raises(tmp_path):
    df = pd.DataFrame(columns=["Zone", "Land Use", "Value", "Unit"])
    path = tmp_path / "empty_project.xlsx"
    df.to_excel(path, index=False)

    with pytest.raises(ExcelReaderError, match="no data rows"):
        read_project_file(path)


def test_unsupported_file_type_raises(tmp_path):
    path = tmp_path / "project.txt"
    path.write_text("not a spreadsheet")

    with pytest.raises(ExcelReaderError, match="Unsupported file type"):
        read_project_file(path)


def test_negative_value_rejected(tmp_path):
    """LandUseInput.value has gt=0, so a negative or zero value should fail cleanly."""
    df = pd.DataFrame(
        {
            "Zone": ["Z1"],
            "Land Use": ["Office"],
            "Value": [-500],
            "Unit": ["m2"],
        }
    )
    path = tmp_path / "negative_project.xlsx"
    df.to_excel(path, index=False)

    with pytest.raises(ExcelReaderError, match="could not be parsed"):
        read_project_file(path)
