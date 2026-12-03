"""Unit tests for the Cholón / Seeptsá NLP Legacy v0.3.0 pipeline."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from src.database.build_db import build_all_units, write_outputs
from src.evaluation.splits_and_stats import _stem_group, compute_stats_and_splits
from src.evaluation.tokenization_baselines import CholonRuleSegmenter, run_baselines
from src.normalize.orthography import CholonOrthographyNormalizer

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_orthography_normalizer_sources() -> None:
    norm = CholonOrthographyNormalizer()
    assert norm.version == "1.0.0"
    assert norm.normalize("Chzaluch", "mata_1748").normalized == "tsaluch"
    assert norm.normalize("Nguech", "mata_1748").normalized == "ngech"
    assert norm.normalize("Cochue", "mata_1748").normalized == "kochue"
    assert norm.normalize("Quexùm", "mata_1748").normalized == "keshum"
    assert norm.normalize("quôt", "martinez_companon_1790").normalized == "kot"
    assert norm.normalize("appa", "martinez_companon_1790").normalized == "apa"
    assert norm.normalize("zuccill", "martinez_companon_1790").normalized == "sukill"
    assert norm.normalize("acho=ques", "martinez_companon_1790").normalized == "achokes"
    assert norm.normalize("mušāpo", "tessmann_1930").normalized == "mushapo"
    assert norm.normalize("kinjelšé", "tessmann_1930").normalized == "kiñelshe"
    assert norm.normalize("ljagaulj", "tessmann_1930").normalized == "llagaull"


def test_database_build_gloss_status_and_sqlite() -> None:
    units = build_all_units()
    assert len(units) >= 700
    statuses = {u.gloss_status for u in units}
    assert statuses == {"attested", "analysis"}

    summary = write_outputs(units)
    assert summary["gold_words"] >= 600

    conn = sqlite3.connect(summary["sqlite_path"])
    count = conn.execute("SELECT COUNT(*) FROM cholon_units").fetchone()[0]
    conn.close()
    assert count == len(units)


def test_cv_splits_zero_stem_leakage_and_stem_stats() -> None:
    stats = compute_stats_and_splits()
    assert stats["corpus_version"] == "0.3.0"
    assert stats["unique_stems"] >= 200
    assert stats["paradigm_expansion_ratio"] > 1.0

    cv_path = REPO_ROOT / "data" / "processed" / "splits" / "cv_5fold.json"
    cv = json.loads(cv_path.read_text(encoding="utf-8"))
    fold_stems = [
        {_stem_group(r["morph_seg"]) for r in items}
        for items in cv["folds"].values()
    ]
    for i in range(len(fold_stems)):
        for j in range(i + 1, len(fold_stems)):
            assert fold_stems[i].isdisjoint(fold_stems[j]), f"Stem leakage between fold {i} and {j}"


def test_rule_segmenter_cv_std_and_ood_benchmark() -> None:
    seg = CholonRuleSegmenter()
    assert seg.segment("mikotha") == ["mi", "kot", "ha"]
    assert seg.segment("anatallpa") == ["a", "n", "atallpa"]
    assert seg.segment("nunlolmanap") == ["nun", "lol", "manap"]

    res = run_baselines()
    assert "cv_mean" in res["models"]["bpe_256"]
    assert "cv_std" in res["models"]["bpe_256"]
    assert res["ood_gold_words"] >= 60
    assert (
        res["ood_martinez_tessmann"]["rule_based_mata1748"]["mba_f1"]
        > res["ood_martinez_tessmann"]["unigram_512"]["mba_f1"]
    )
