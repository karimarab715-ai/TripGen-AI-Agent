"""
Excel Reader tool.

Reads a user-uploaded project data file (.xlsx or .csv) and converts each
row into a typed LandUseInput, defined in agent/state.py.

This tool is intentionally free of any LLM calls. It is pure I/O and
validation: detect columns, coerce types, raise clear errors on malformed
input. Any *interpretation* of the land-use text (matching it to an ITE
category) happens later, in tools/manual_search.py.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from agent.state import LandUseInput

# Recognized column name variants, mapped to the canonical field name.
# Extend this map as real-world uploaded sheets reveal new naming patterns.
_COLUMN_ALIASES: dict[str, str] = {
    "zone": "zone",
    "zone id": "zone",
    "zone_id": "zone",
    "land use": "land_use_description",
    "land_use": "land_use_description",
    "landuse": "land_use_description",
    "land use description": "land_use_description",
    "value": "value",
    "quantity": "value",
    "amount": "value",
    "unit": "unit",
    "units": "unit",
    "uom": "unit",
}

_REQUIRED_FIELDS = {"zone", "land_use_description", "value", "unit"}


class ExcelReaderError(Exception):
    """Raised when the uploaded file cannot be read or is missing required data."""


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Map whatever column headers the user typed to our canonical field names,
    so downstream code can rely on a fixed schema regardless of how the
    sheet was labeled.
    """
    rename_map: dict[str, str] = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in _COLUMN_ALIASES:
            rename_map[col] = _COLUMN_ALIASES[key]

    df = df.rename(columns=rename_map)

    missing = _REQUIRED_FIELDS - set(df.columns)
    if missing:
        raise ExcelReaderError(
            f"Uploaded file is missing required column(s): {sorted(missing)}. "
            f"Detected columns were: {list(df.columns)}. "
            f"Expected some form of: Zone, Land Use, Value, Unit."
        )

    return df


def _row_to_land_use_input(row: pd.Series, row_number: int) -> LandUseInput:
    """
    Convert a single validated DataFrame row into a LandUseInput.
    row_number is 1-indexed relative to the data rows (excluding header),
    used only for clearer error messages.
    """
    try:
        return LandUseInput(
            zone=str(row["zone"]).strip(),
            land_use_description=str(row["land_use_description"]).strip(),
            value=float(row["value"]),
            unit=str(row["unit"]).strip(),
        )
    except (ValueError, TypeError) as exc:
        raise ExcelReaderError(
            f"Row {row_number} could not be parsed into a valid land-use entry: {exc}. "
            f"Raw row data: {row.to_dict()}"
        ) from exc


def read_project_file(file_path: str | Path) -> list[LandUseInput]:
    """
    Read an uploaded .xlsx or .csv project file and return a list of
    validated LandUseInput records, one per data row.

    Raises:
        ExcelReaderError: if the file can't be opened, is empty, is missing
            required columns, or contains a row that can't be parsed.
    """
    path = Path(file_path)

    if not path.exists():
        raise ExcelReaderError(f"File not found: {path}")

    suffix = path.suffix.lower()
    try:
        if suffix in (".xlsx", ".xlsm", ".xls"):
            df = pd.read_excel(path, engine="openpyxl" if suffix == ".xlsx" else None)
        elif suffix == ".csv":
            df = pd.read_csv(path)
        else:
            raise ExcelReaderError(
                f"Unsupported file type '{suffix}'. Expected .xlsx or .csv."
            )
    except ExcelReaderError:
        raise
    except Exception as exc:
        raise ExcelReaderError(f"Failed to open '{path.name}': {exc}") from exc

    if df.empty:
        raise ExcelReaderError(f"'{path.name}' contains no data rows.")

    df = _normalize_columns(df)

    # Drop fully blank rows (common trailing artifact in exported sheets)
    df = df.dropna(how="all")

    records: list[LandUseInput] = []
    for idx, row in df.reset_index(drop=True).iterrows():
        records.append(_row_to_land_use_input(row, row_number=idx + 1))

    if not records:
        raise ExcelReaderError(f"'{path.name}' had no valid data rows after parsing.")

    return records
