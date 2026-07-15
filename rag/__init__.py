"""
rag package

Contains the ITE Manual parsing and retrieval logic.

manual_parser.py: deterministic, regex-based extraction of peak-hour trip
generation data (average rate + directional distribution) from the ITE
Trip Generation Manual PDF. This is NOT a hand-authored database — every
value is extracted fresh from the source PDF each time it's parsed (with
caching for performance). See its module docstring for the rationale.
"""
