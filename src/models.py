"""Pydantic v2 data models for the RoBac-Eval benchmark."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _StrValueEnum(str, Enum):
    """String enum whose str() always returns its value across Python 3.10–3.12+."""

    def __str__(self) -> str:
        return self.value


class Discipline(_StrValueEnum):
    """Written examination disciplines in the Romanian Baccalaureate."""

    MATEMATICA = "Matematica"
    INFORMATICA = "Informatica"
    ROMANA = "Limba si literatura romana"
    ISTORIE = "Istorie"
    FIZICA = "Fizica"
    CHIMIE = "Chimie"
    BIOLOGIE = "Biologie"
    GEOGRAFIE = "Geografie"
    LOGICA = "Logica"
    PSIHOLOGIE = "Psihologie"
    ECONOMIE = "Economie"
    SOCIOLOGIE = "Sociologie"
    FILOSOFIE = "Filosofie"
    ENGLEZA = "Limba engleza"
    FRANCEZA = "Limba franceza"
    GERMANA = "Limba germana"
    MAGHIARA_MATERNA = "Limba si literatura maghiara"
    GERMANA_MATERNA = "Limba si literatura germana materna"
    SARBA_MATERNA = "Limba si literatura sarba"
    SLOVACA_MATERNA = "Limba si literatura slovaca"
    CROATA_MATERNA = "Limba si literatura croata"
    TURCA_MATERNA = "Limba si literatura turca"
    UCRAINEANA_MATERNA = "Limba si literatura ucraineana"
    ITALIANA_MATERNA = "Limba si literatura italiana materna"
    CULTURA_SPANIOLA = "Cultura spaniola"
    BAC_FRANCOFON_DNL = "Bacalaureat francofon DNL"


class ExamSection(_StrValueEnum):
    """Standard mandatory exam sections (30 points each)."""

    SUBIECTUL_I = "Subiectul I"
    SUBIECTUL_II = "Subiectul II"
    SUBIECTUL_III = "Subiectul III"


class ExamSession(_StrValueEnum):
    """Official annual examination sessions organized by CNPEE."""

    IUNIE_IULIE = "iunie-iulie"
    AUGUST_SEPTEMBRIE = "august-septembrie"
    SIMULARE = "simulare"
    MODELE = "modele"
    SPECIALA = "sesiunea-speciala"


class Profile(_StrValueEnum):
    """Academic tracks and high-school specializations."""

    MATE_INFO = "mate-info"
    STIINTE_ALE_NATURII = "stiinte-ale-naturii"
    TEHNOLOGIC = "tehnologic"
    REAL = "real"
    UMANIST = "umanist"
    VOCATIONAL = "vocational"
    PEDAGOGIC = "pedagogic"


class BacItem(BaseModel):
    """Structured representation of a single atomic Baccalaureate exercise and rubric."""

    model_config = ConfigDict(
        populate_by_name=True,
        str_strip_whitespace=True,
        extra="forbid",
    )

    id: str = Field(
        ...,
        description="Unique composite slug: bac_{year}_{session}_{discipline}_{profile}_{section}_{item}",
        min_length=5,
    )
    an: int = Field(
        ...,
        description="Calendar year of examination (1880-2030)",
        ge=1880,
        le=2030,
    )
    sesiune: ExamSession | str = Field(
        ...,
        description="Official examination session (e.g. 'iunie-iulie', 'modele')",
    )
    materie: Discipline | str = Field(
        ...,
        description="Subject discipline (e.g. 'Matematica', 'Informatica')",
    )
    profil: Profile | str = Field(
        ...,
        description="Academic track or specialization (e.g. 'mate-info', 'real')",
    )
    sectiune: ExamSection | str = Field(
        ...,
        description="Exam section (e.g. 'Subiectul I', 'Subiectul II', 'Subiectul III')",
    )
    numar_cerinta: str = Field(
        ...,
        description="Exercise label within the section (e.g. '1', '2.a', 'Subiectul I.A.1')",
        min_length=1,
    )
    context_suport: str | None = Field(
        default=None,
        description="Optional reading passage, code block, or shared mathematical setup",
    )
    cerinta_text: str = Field(
        ...,
        description="Full cleaned problem statement",
        min_length=3,
    )
    barem_text: str | None = Field(
        default=None,
        description="Official grading rubric, solution steps, and point breakdown (None if unavailable)",
        min_length=3,
    )
    puncte: float = Field(
        ...,
        description="Allocated points according to the official rubric (0 < puncte <= 100)",
        gt=0.0,
        le=100.0,
    )
    topic_curricular: str = Field(
        ...,
        description="Curricular classification label",
        min_length=2,
    )

    @field_validator("id")
    @classmethod
    def validate_id_format(cls, value: str) -> str:
        """Ensure composite ID begins with 'bac_' and contains no spaces."""
        if not value.startswith("bac_"):
            raise ValueError(f"Item ID must start with 'bac_', got: {value!r}")
        if " " in value:
            raise ValueError(f"Item ID must not contain whitespace: {value!r}")
        return value


def load_jsonl(filepath: Path) -> list[BacItem]:
    """Load and validate all BacItem records from a UTF-8 JSONL file."""
    items: list[BacItem] = []
    with filepath.open("r", encoding="utf-8-sig") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                items.append(BacItem.model_validate_json(line))
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(
                    f"Schema validation error in {filepath} at line {line_no}: {exc}"
                ) from exc
    return items


def save_jsonl(items: list[BacItem], filepath: Path) -> None:
    """Serialize validated BacItem records to a UTF-8 JSONL file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(
                json.dumps(item.model_dump(mode="json"), ensure_ascii=False) + "\n"
            )
