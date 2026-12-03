"""Compute Cholón v0.3 corpus statistics (including unique stems & paradigm ratios) and leakage-free splits.

Outputs:
  - data/processed/corpus_stats.json
  - data/processed/splits/cv_5fold.json
  - data/processed/splits/fixed_test.json
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_CSV = REPO_ROOT / "data" / "database" / "cholon_units.csv"
GOLD_TSV = REPO_ROOT / "data" / "gold" / "morph_seg_gold.tsv"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
SPLITS_DIR = PROCESSED_DIR / "splits"

KNOWN_PREFIXES = {
    "a", "mi", "mu", "me", "pi", "pe", "ki", "ku", "ke", "chi", "chu", "che",
    "i", "u", "e", "ng", "n", "m", "ma", "ta", "ka", "sa",
}
KNOWN_SUFFIXES = {
    "ha", "lol", "loula", "lou", "manap", "tep", "pat", "mek", "nik", "nek",
    "tup", "te", "tu", "to", "ge", "he", "ei", "pei", "an", "en", "am", "i",
    "ti", "iye", "iate", "iha", "ihan", "ihake", "tan", "toke", "teke", "oke",
    "iko", "haktan", "hakte", "hangoke", "hakteke", "hakki", "haki", "hak",
    "hakhe", "hach", "pan", "panko", "hu", "ech", "ki", "lamhe", "tehe",
    "enap", "swul", "kan", "kai", "kaiha", "kaihan", "kaiye", "kaihake",
    "kastan", "kashaktan", "kas", "kasi", "kashe", "kassoke", "kasteke",
    "kailan", "kaila", "kailake", "kalastan", "lan", "la", "lake", "aktan",
    "akhe", "angoke", "akteke", "estan", "es", "esi", "esoke", "esteke",
    "eshu", "estech", "este", "eslamhe", "eihan", "eiye", "tech", "lam",
    "ko", "ap",
}


def _stem_group(morph_seg: str) -> str:
    """Extract canonical root/stem key for leakage-free paradigm grouping."""
    parts = morph_seg.split("-")
    if len(parts) == 1:
        stem = parts[0]
    else:
        core = [p for p in parts if p not in KNOWN_PREFIXES and p not in KNOWN_SUFFIXES]
        stem = core[0] if core else parts[-1]
    # Canonicalize known allomorphic verbal/nominal stems from Mata 1748
    if stem in ("kt", "kot"):
        return "kot"
    if stem in ("ng", "ngan", "ton", "tong"):
        return "ton"
    if stem in ("goll", "golli", "golek", "gole", "golel", "goleng", "kolek"):
        return "goll"
    if stem in ("meño", "meñok", "meñon", "meñan"):
        return "meño"
    if stem in ("tonli", "tonlek", "tonle", "tonl", "tonleng"):
        return "tonli"
    return stem


def compute_stats_and_splits() -> dict[str, Any]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    with DB_CSV.open("r", encoding="utf-8", newline="") as f:
        units = list(csv.DictReader(f))

    with GOLD_TSV.open("r", encoding="utf-8", newline="") as f:
        gold_rows = list(csv.DictReader(f, delimiter="\t"))

    all_tokens: list[str] = []
    tokens_by_source: dict[str, list[str]] = defaultdict(list)
    stems_by_source: dict[str, set[str]] = defaultdict(set)
    all_stems: set[str] = set()
    units_by_source: Counter[str] = Counter()
    units_by_type: Counter[str] = Counter()
    units_by_conf: Counter[str] = Counter()
    units_by_gloss_status: Counter[str] = Counter()

    for u in units:
        src = u["source"]
        units_by_source[src] += 1
        units_by_type[u["type"]] += 1
        units_by_conf[u["confidence"]] += 1
        units_by_gloss_status[u.get("gloss_status", "attested")] += 1
        toks = [t.strip(".,?!;") for t in u["cholon_norm"].split() if t.strip(".,?!;")]
        all_tokens.extend(toks)
        tokens_by_source[src].extend(toks)
        if u["morph_seg"]:
            for mtok in u["morph_seg"].split():
                sg = _stem_group(mtok)
                all_stems.add(sg)
                stems_by_source[src].add(sg)

    freq = Counter(all_tokens)
    n_tokens = len(all_tokens)
    n_types = len(freq)
    hapax = [w for w, c in freq.items() if c == 1]

    source_coverage = {}
    for src, toks in sorted(tokens_by_source.items()):
        sfreq = Counter(toks)
        shapax = sum(1 for c in sfreq.values() if c == 1)
        n_stems = len(stems_by_source[src])
        source_coverage[src] = {
            "units": units_by_source[src],
            "tokens": len(toks),
            "types": len(sfreq),
            "unique_stems": n_stems,
            "paradigm_expansion_ratio": round(len(sfreq) / max(1, n_stems), 2),
            "ttr": round(len(sfreq) / max(1, len(toks)), 4),
            "hapax": shapax,
            "hapax_ratio_of_types": round(shapax / max(1, len(sfreq)), 4),
        }

    # Gold stats & stem-grouped 5-fold CV
    gold_morphemes = [int(r["n_morphemes"]) for r in gold_rows]
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in gold_rows:
        groups[_stem_group(r["morph_seg"])].append(r)

    stats: dict[str, Any] = {
        "corpus_version": "0.3.0",
        "total_units": len(units),
        "total_tokens": n_tokens,
        "unique_types": n_types,
        "unique_stems": len(all_stems),
        "paradigm_expansion_ratio": round(n_types / max(1, len(all_stems)), 2),
        "type_token_ratio": round(n_types / max(1, n_tokens), 4),
        "hapax_legomena": len(hapax),
        "hapax_ratio_of_types": round(len(hapax) / max(1, n_types), 4),
        "hapax_ratio_of_tokens": round(len(hapax) / max(1, n_tokens), 4),
        "mean_token_length_chars": round(sum(len(t) for t in all_tokens) / max(1, n_tokens), 2),
        "units_by_source": dict(units_by_source),
        "units_by_type": dict(units_by_type),
        "units_by_confidence": dict(units_by_conf),
        "units_by_gloss_status": dict(units_by_gloss_status),
        "source_coverage": source_coverage,
        "gold_segmentation": {
            "total_gold_words": len(gold_rows),
            "unique_gold_stems": len(groups),
            "polymorphemic_words": sum(1 for m in gold_morphemes if m > 1),
            "monomorphemic_words": sum(1 for m in gold_morphemes if m == 1),
            "gold_mean_fertility": round(sum(gold_morphemes) / max(1, len(gold_morphemes)), 4),
            "max_morphemes_per_word": max(gold_morphemes) if gold_morphemes else 0,
            "ood_words_mc_tessmann": sum(
                1 for r in gold_rows if r["source"] in ("martinez_companon_1790", "tessmann_1930")
            ),
        },
    }

    (PROCESSED_DIR / "corpus_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Deterministic sort by group size desc + sha256 tie-breaker, greedy bin-pack into 5 balanced folds
    sorted_groups = sorted(
        groups.items(),
        key=lambda kv: (-len(kv[1]), hashlib.sha256(kv[0].encode("utf-8")).hexdigest()),
    )
    folds: list[list[dict[str, str]]] = [[] for _ in range(5)]
    for _gname, members in sorted_groups:
        smallest_idx = min(range(5), key=lambda i: len(folds[i]))
        folds[smallest_idx].extend(members)

    cv_payload = {
        "strategy": "stem_grouped_5fold_cv",
        "num_folds": 5,
        "total_gold_words": len(gold_rows),
        "total_stem_groups": len(groups),
        "fold_sizes": [len(f) for f in folds],
        "folds": {f"fold_{i}": f for i, f in enumerate(folds)},
    }
    (SPLITS_DIR / "cv_5fold.json").write_text(
        json.dumps(cv_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fixed_test = {
        "strategy": "fixed_stem_grouped_test_fold4",
        "train_words": [r for i in range(4) for r in folds[i]],
        "test_words": folds[4],
        "train_size": sum(len(folds[i]) for i in range(4)),
        "test_size": len(folds[4]),
    }
    (SPLITS_DIR / "fixed_test.json").write_text(
        json.dumps(fixed_test, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return stats


def main() -> None:
    stats = compute_stats_and_splits()
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
