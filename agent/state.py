"""
State schema for the TripGen AI Agent.

This module defines the single source of truth for data flowing through the
LangGraph pipeline. Every node (Excel Reader, Manual Search, Validator,
Calculator, P/A Calculator, Report Generator) reads from and writes to this
state object.

Design principle
-----------------
The LLM is only ever allowed to populate *interpretive* fields:
    - which ITE land-use code applies
    - what the retrieved equation/rate text says
    - which independent variable is required

The LLM is NEVER allowed to populate *numeric result* fields
    - calculated_trips, productions, attractions

Those fields are written exclusively by Python functions in tools/calculator.py
and tools/production_attraction.py. Keeping this split explicit in the schema
(rather than as an informal convention) is what makes the system auditable:
you can point to a field and know whether it came from a deterministic
calculation or from model reasoning.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TripUnit(str, Enum):
    """Units of measure recognized across ITE land-use categories."""

    SQUARE_METERS = "m2"
    SQUARE_FEET = "sf"
    UNITS = "units"          # e.g. dwelling units
    ROOMS = "rooms"
    EMPLOYEES = "employees"
    STUDENTS = "students"
    BEDS = "beds"
    ACRES = "acres"
    OTHER = "other"


class ValidationStatus(str, Enum):
    """Outcome of validating an uploaded row against the retrieved ITE data."""

    PENDING = "pending"
    VALID = "valid"
    UNIT_MISMATCH = "unit_mismatch"
    MISSING_VARIABLE = "missing_variable"
    LAND_USE_NOT_FOUND = "land_use_not_found"
    NEEDS_USER_CLARIFICATION = "needs_user_clarification"


class LandUseInput(BaseModel):
    """
    One row of user-uploaded project data, exactly as read from Excel/CSV,
    before any interpretation has been applied.
    """

    zone: str = Field(..., description="Zone or parcel identifier, e.g. 'Z1'.")
    land_use_description: str = Field(
        ..., description="Raw land-use text as typed by the user, e.g. 'Office'."
    )
    value: float = Field(..., gt=0, description="Magnitude of the independent variable.")
    unit: str = Field(..., description="Raw unit text as typed by the user, e.g. 'm2'.")


class RetrievedITEData(BaseModel):
    """
    Structured output of the ITE Manual Search Tool (RAG retrieval + LLM
    interpretation of the retrieved chunk). This is the ONLY place the LLM's
    interpretation enters the pipeline; all fields here are text/metadata,
    never final trip numbers.
    """

    ite_land_use_code: Optional[str] = Field(
        None, description="ITE code, e.g. '710' for General Office Building."
    )
    ite_land_use_name: Optional[str] = Field(None)
    independent_variable: Optional[str] = Field(
        None, description="Required variable, e.g. '1,000 Sq. Ft. GFA'."
    )
    equation_text: Optional[str] = Field(
        None, description="Verbatim equation as retrieved, e.g. 'T = 1.15(X) + 36.13'."
    )
    average_rate: Optional[float] = Field(
        None, description="Average trip rate per unit of independent variable, if used instead of an equation."
    )
    am_peak_info: Optional[str] = None
    pm_peak_info: Optional[str] = None
    daily_trip_info: Optional[str] = None
    source_chunk_ids: list[str] = Field(
        default_factory=list, description="IDs of the retrieved manual chunks, for traceability."
    )
    retrieval_confidence: Optional[float] = Field(
        None, ge=0, le=1, description="Similarity score of the top retrieved chunk."
    )


class ValidationResult(BaseModel):
    """Result of checking uploaded data against retrieved ITE requirements."""

    status: ValidationStatus = ValidationStatus.PENDING
    message: Optional[str] = None


class CalculationResult(BaseModel):
    """
    Deterministic output of the Engineering Calculation Engine.
    Populated exclusively by tools/calculator.py — never by the LLM.
    """

    daily_trips: Optional[float] = None
    am_peak_trips: Optional[float] = None
    pm_peak_trips: Optional[float] = None
    calculation_method: Optional[str] = Field(
        None, description="'equation' or 'average_rate', for report traceability."
    )


class ProductionAttractionResult(BaseModel):
    """
    Deterministic output of the Production/Attraction Calculator.
    Populated exclusively by tools/production_attraction.py.
    """

    daily_productions: Optional[float] = None
    daily_attractions: Optional[float] = None
    am_productions: Optional[float] = None
    am_attractions: Optional[float] = None
    pm_productions: Optional[float] = None
    pm_attractions: Optional[float] = None


class LandUseRecord(BaseModel):
    """
    A single land use as it moves through the full pipeline: raw input,
    retrieved ITE reference data, validation outcome, and final results.
    This is the row-level unit of work.
    """

    input: LandUseInput
    retrieved: Optional[RetrievedITEData] = None
    validation: ValidationResult = Field(default_factory=ValidationResult)
    calculation: Optional[CalculationResult] = None
    production_attraction: Optional[ProductionAttractionResult] = None

    @model_validator(mode="after")
    def _check_ready_for_calculation(self) -> "LandUseRecord":
        """
        Guardrail: calculation must never be attempted unless validation
        has explicitly passed. This is enforced here, not left to the
        orchestration logic's discipline.
        """
        if self.calculation is not None and self.validation.status != ValidationStatus.VALID:
            raise ValueError(
                f"Cannot attach a CalculationResult to zone '{self.input.zone}' "
                f"before validation status is VALID (current: {self.validation.status})."
            )
        return self


class AgentState(BaseModel):
    """
    Top-level state object passed between all LangGraph nodes.

    LangGraph nodes receive this object, return a partial update (as a dict
    or a new AgentState), and the graph merges it into the running state.
    """

    # Session / file metadata
    session_id: str
    input_file_path: Optional[str] = None
    manual_file_path: Optional[str] = None

    # Row-level pipeline data
    records: list[LandUseRecord] = Field(default_factory=list)

    # Orchestration control
    pending_clarification: Optional[str] = Field(
        None,
        description=(
            "If set, the graph pauses and surfaces this question to the user "
            "instead of proceeding to calculation. Cleared once the user responds."
        ),
    )
    clarification_target_zone: Optional[str] = Field(
        None, description="Which zone's record the pending clarification refers to."
    )

    # Output
    report_file_path: Optional[str] = None

    # Allows the graph to freely pass partial dict updates that get
    # validated back into this model at each node boundary.
    model_config = ConfigDict(validate_assignment=True)
