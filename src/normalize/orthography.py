"""Versioned deterministic orthography normalizer for Cholón / Seeptsá (ISO 639-3: cht).

Loads ordered regex rules from ``config/orthography_rules.v1.json`` and applies
source-specific transformations while keeping ``cholon_raw`` untouched.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RULES_PATH = REPO_ROOT / "config" / "orthography_rules.v1.json"


@dataclass(frozen=True)
class NormalizationResult:
    raw: str
    normalized: str
    source: str
    rules_version: str
    applied_rule_ids: tuple[str, ...]


class CholonOrthographyNormalizer:
    """Multi-source historical orthography normalizer for Cholón."""

    def __init__(self, rules_path: Path = DEFAULT_RULES_PATH) -> None:
        self.rules_path = rules_path
        data: dict[str, Any] = json.loads(rules_path.read_text(encoding="utf-8"))
        self.version: str = data["version"]
        self._pre = [(r["id"], re.compile(r["pattern"]), r["replacement"]) for r in data["global_pre_rules"]]
        self._sources: dict[str, list[tuple[str, re.Pattern[str], str]]] = {
            src: [(r["id"], re.compile(r["pattern"]), r["replacement"]) for r in rules]
            for src, rules in data["source_rules"].items()
        }
        self._post = [(r["id"], re.compile(r["pattern"]), r["replacement"]) for r in data["global_post_rules"]]

    def normalize(self, raw_text: str, source: str) -> NormalizationResult:
        """Normalize a raw Cholón string using the versioned rules for ``source``."""
        if source not in self._sources:
            raise ValueError(f"Unknown orthography source '{source}'. Expected one of {sorted(self._sources)}")

        text = unicodedata.normalize("NFC", raw_text).strip().lower()
        applied: list[str] = []

        for rule_id, pattern, repl in self._pre:
            new_text = pattern.sub(repl, text)
            if new_text != text:
                applied.append(rule_id)
                text = new_text

        for rule_id, pattern, repl in self._sources[source]:
            new_text = pattern.sub(repl, text)
            if new_text != text:
                applied.append(rule_id)
                text = new_text

        for rule_id, pattern, repl in self._post:
            new_text = pattern.sub(repl, text)
            if new_text != text:
                applied.append(rule_id)
                text = new_text

        text = text.strip()
        return NormalizationResult(
            raw=raw_text,
            normalized=text,
            source=source,
            rules_version=self.version,
            applied_rule_ids=tuple(applied),
        )
