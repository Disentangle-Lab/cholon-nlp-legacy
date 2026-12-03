"""Pydantic v2 schema for the Cholón v0.3 linguistic unit database.

12-column specification (11 core columns + gloss_status):
    id, source, page, line, cholon_raw, cholon_norm, spanish, gloss,
    gloss_status, morph_seg, type, confidence
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

UnitType = Literal["word", "phrase", "paradigm", "sentence"]
ConfidenceLevel = Literal["high", "medium", "low"]
GlossStatus = Literal["attested", "analysis"]
SourceId = Literal["mata_1748", "martinez_companon_1790", "tessmann_1930"]


class CholonUnit(BaseModel):
    """A single traceable Cholón linguistic unit from a primary source."""

    id: str = Field(..., description="Unique stable unit identifier, e.g., CHT-MATA1748-0001")
    source: SourceId = Field(..., description="Primary source identifier from config/sources_catalog.json")
    page: str = Field(..., description="Exact manuscript/book page reference (e.g. 'p.10', 'Estampa IV', 'p.301')")
    line: int = Field(..., ge=1, description="Line or item index on the referenced page for exact traceability")
    cholon_raw: str = Field(..., min_length=1, description="Diplomatic transcription preserving original spelling")
    cholon_norm: str = Field(..., min_length=1, description="Normalized Cholón text (orthography_rules v1.0.0)")
    spanish: str = Field(..., min_length=1, description="Original Spanish gloss or translation from the source")
    gloss: str = Field(default="", description="English / Leipzig-style interlinear gloss")
    gloss_status: GlossStatus = Field(
        default="attested",
        description="Distinguishes source-attested grammatical/lexical labels ('attested') from inferred linguistic analysis ('analysis')",
    )
    morph_seg: str = Field(default="", description="Morpheme-segmented form using '-' boundaries (gold or verified)")
    type: UnitType = Field(..., description="Linguistic unit granularity: word | phrase | paradigm | sentence")
    confidence: ConfidenceLevel = Field(..., description="Visual/paleographic transcription confidence: high | medium | low")

    @field_validator("cholon_raw", "cholon_norm", "spanish")
    @classmethod
    def _strip_non_empty(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Field must be non-empty")
        return s


CSV_COLUMNS = [
    "id",
    "source",
    "page",
    "line",
    "cholon_raw",
    "cholon_norm",
    "spanish",
    "gloss",
    "gloss_status",
    "morph_seg",
    "type",
    "confidence",
]
