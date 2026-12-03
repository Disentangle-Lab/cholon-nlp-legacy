"""Build the publishable Hugging Face v0.3.0 dataset repository for Cholón / Seeptsá (`cht`).

Outputs under ``data/processed/hf_repo/``:
  - ``units/train.parquet`` & ``units/train.jsonl`` (733 traceable units, 12-column schema incl. gloss_status)
  - ``morph_seg_gold/train.parquet`` & ``morph_seg_gold/test.parquet`` (stem-grouped split, 638 gold words)
  - ``README.md`` (Hugging Face YAML Dataset Card in English with 5-fold mean±SD, OOD benchmark, and limitations)
  - ``DATASHEET.md`` (Gebru et al. 2021 Datasheet for Datasets)
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_CSV = REPO_ROOT / "data" / "database" / "cholon_units.csv"
FIXED_SPLIT = REPO_ROOT / "data" / "processed" / "splits" / "fixed_test.json"
STATS_JSON = REPO_ROOT / "data" / "processed" / "corpus_stats.json"
TOK_JSON = REPO_ROOT / "data" / "processed" / "tokenization_results.json"
DATASHEET_SRC = REPO_ROOT / "docs" / "DATASHEET.md"
HF_DIR = REPO_ROOT / "data" / "processed" / "hf_repo"


def _write_jsonl_and_parquet(records: list[dict[str, Any]], stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    with stem.with_suffix(".jsonl").open("w", encoding="utf-8") as fout:
        for r in records:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
    if records:
        pq.write_table(pa.Table.from_pylist(records), stem.with_suffix(".parquet"))


def _render_hf_readme(stats: dict[str, Any], tok: dict[str, Any]) -> str:
    model_order = [
        "char", "bpe_64", "bpe_128", "bpe_256", "bpe_512",
        "unigram_64", "unigram_128", "unigram_256", "unigram_512",
        "rule_based_mata1748",
    ]

    cv_rows = []
    for name in model_order:
        mu = tok["models"][name]["cv_mean"]
        sd = tok["models"][name]["cv_std"]
        cv_rows.append(
            f"| `{name}` | **{mu['mba_f1']:.4f} ± {sd['mba_f1']:.4f}** | "
            f"{mu['exact_match']:.4f} ± {sd['exact_match']:.4f} | "
            f"{mu['fertility']:.3f} ± {sd['fertility']:.3f} | "
            f"{mu['over_segmentation_ratio']:.2f}x |"
        )
    cv_table_md = "\n".join(cv_rows)

    ood_rows = []
    for name in model_order:
        o = tok["ood_martinez_tessmann"][name]
        ood_rows.append(
            f"| `{name}` | {o['mba_precision']:.4f} | {o['mba_recall']:.4f} | "
            f"**{o['mba_f1']:.4f}** | {o['exact_match']:.4f} | "
            f"{o['fertility']:.4f} | {o['over_segmentation_ratio']:.2f}x |"
        )
    ood_table_md = "\n".join(ood_rows)

    sc = stats["source_coverage"]
    gs = stats["gold_segmentation"]
    gstat = stats["units_by_gloss_status"]

    return f"""---
language:
  - cht
  - es
  - en
license: cc-by-4.0
pretty_name: Cholón / Seeptsá NLP Legacy Corpus (v0.3.0)
size_categories:
  - n<1K
task_categories:
  - token-classification
  - text-generation
  - translation
tags:
  - cholon
  - seeptsa
  - hibito-cholon
  - endangered-languages
  - extinct-languages
  - morphological-segmentation
  - tokenization
  - historical-linguistics
  - peru
configs:
  - config_name: units
    default: true
    data_files:
      - split: train
        path: units/train.parquet
  - config_name: morph_seg_gold
    data_files:
      - split: train
        path: morph_seg_gold/train.parquet
      - split: test
        path: morph_seg_gold/test.parquet
---

# Cholón / Seeptsá NLP Legacy Corpus (`cht` / `chol1284`) — v0.3.0

A traceable, 100% visually verified historical corpus, versioned orthography normalization specification (`v1.0.0`), gold morphological segmentation benchmark, and tokenization evaluation suite for **Cholón / Seeptsá** (ISO 639-3: `cht`, Glottocode: `chol1284`), an extinct Hibito-Cholon language of northern Peru.

## Dataset Structure

### 1. `units` (Main v0.3.0 Database — {stats['total_units']} units)
Every record preserves both the diplomatic transcription (`cholon_raw`) and the deterministic normalized form (`cholon_norm`), along with exact source, page, line, Spanish translation, English/Leipzig gloss, explicit **`gloss_status` (`attested` vs. `analysis`)**, morphological segmentation, unit type, and visual confidence:

| Column | Type | Description |
|---|---|---|
| `id` | string | Stable unique identifier (`CHT-MATA1748-0001`, `CHT-MC1790-0001`, `CHT-TESS1930-0001`) |
| `source` | string | Primary source ID (`mata_1748`, `martinez_companon_1790`, `tessmann_1930`) |
| `page` | string | Manuscript/book page reference (`p.1`–`p.15`, `p.22`–`p.35`, `p.44`–`p.49`, `p.54`–`p.59`, `p.70`–`p.71`, `p.247`–`p.249`, `Estampa IV`, `p.300`–`p.301`) |
| `line` | int | Line or item index on the referenced page |
| `cholon_raw` | string | Diplomatic spelling from the primary source |
| `cholon_norm` | string | Normalized Cholón (`orthography_rules.v1.json`, v1.0.0) |
| `spanish` | string | Original Spanish gloss or translation |
| `gloss` | string | English / Leipzig-style interlinear gloss |
| `gloss_status` | string | `attested` ({gstat['attested']} rows: label explicitly given by the source) \\| `analysis` ({gstat['analysis']} rows: inferred morphological breakdown beyond the source gloss, e.g., `1SG.father` for `appa`, `1PL.tongue` for `kimonžéi`) |
| `morph_seg` | string | Morpheme-segmented form (`-` boundaries) |
| `type` | string | `word` \\| `phrase` \\| `paradigm` \\| `sentence` |
| `confidence` | string | Visual/paleographic transcription confidence (`high` \\| `medium` \\| `low`) |

### 2. `morph_seg_gold` (Gold Morphological Segmentation Benchmark — {gs['total_gold_words']} unique words from {gs['unique_gold_stems']} unique stems)
- **Polymorphemic words:** {gs['polymorphemic_words']} | **Monomorphemic words:** {gs['monomorphemic_words']}
- **Gold mean fertility:** {gs['gold_mean_fertility']} morphemes/word
- **Split strategy:** Stem-grouped split (`train` / `test`) preventing paradigm/stem leakage across splits.

## Corpus Statistics & Paradigm-Inflation Disclosure (v0.3.0)

| Source | Units | Tokens | Unique Types | Unique Stems | Paradigm Expansion (`types/stems`) | Hapax (`% of types`) |
|---|---:|---:|---:|---:|---:|---:|
| `mata_1748` (Books I–III & V) | {sc['mata_1748']['units']} | {sc['mata_1748']['tokens']} | {sc['mata_1748']['types']} | **{sc['mata_1748']['unique_stems']}** | **{sc['mata_1748']['paradigm_expansion_ratio']:.2f}x** | {sc['mata_1748']['hapax']} ({sc['mata_1748']['hapax_ratio_of_types']*100:.1f}%) |
| `martinez_companon_1790` | {sc['martinez_companon_1790']['units']} | {sc['martinez_companon_1790']['tokens']} | {sc['martinez_companon_1790']['types']} | **{sc['martinez_companon_1790']['unique_stems']}** | {sc['martinez_companon_1790']['paradigm_expansion_ratio']:.2f}x | {sc['martinez_companon_1790']['hapax']} ({sc['martinez_companon_1790']['hapax_ratio_of_types']*100:.1f}%) |
| `tessmann_1930` | {sc['tessmann_1930']['units']} | {sc['tessmann_1930']['tokens']} | {sc['tessmann_1930']['types']} | **{sc['tessmann_1930']['unique_stems']}** | {sc['tessmann_1930']['paradigm_expansion_ratio']:.2f}x | {sc['tessmann_1930']['hapax']} ({sc['tessmann_1930']['hapax_ratio_of_types']*100:.1f}%) |
| **Total** | **{stats['total_units']}** | **{stats['total_tokens']}** | **{stats['unique_types']}** | **{stats['unique_stems']}** | **{stats['paradigm_expansion_ratio']:.2f}x** | **{stats['hapax_legomena']} ({stats['hapax_ratio_of_types']*100:.1f}%)** |

> **Methodological note on paradigm inflation:** High Type-Token Ratio (`{stats['type_token_ratio']}`) and hapax rate (`{stats['hapax_ratio_of_types']*100:.1f}%`) in `mata_1748` primarily reflect systematic inflectional paradigms (possessive and verbal conjugations across `{sc['mata_1748']['unique_stems']}` unique stems, `{sc['mata_1748']['paradigm_expansion_ratio']:.2f}x` expansion) rather than broad running-text lexical diversity.

## Tokenization Baselines (QuechuaTok Evaluation Design)

### A. Non-Circular Out-of-Domain (OOD) Benchmark: Martínez Compañón (1790) + Tessmann (1930) (`n = {tok['ood_gold_words']}`)
Because `rule_based_mata1748` derives its affix rules from Pedro de la Mata (1748), evaluating it on Mata (1748) is partially circular. **This OOD split trains BPE/Unigram strictly on `mata_1748` and evaluates all models strictly on the held-out `martinez_companon_1790` + `tessmann_1930` wordlists (`n = {tok['ood_gold_words']}`):**

| Model | MBA-P | MBA-R | MBA-F1 | Exact Match | Fertility | Over-Seg |
|---|---:|---:|---:|---:|---:|---:|
{ood_table_md}

### B. Stem-Grouped 5-Fold Cross-Validation (`n = {tok['total_gold_words']}`, Mean ± SD across folds)
All folds are strictly grouped by canonical stem (zero paradigm leakage). High fold-to-fold SD in BPE/Unigram reflects corpus-size variance; `rule_based_mata1748` in-domain scores should be interpreted alongside the non-circular OOD table above:

| Model | MBA-F1 (mean ± SD) | Exact Match (mean ± SD) | Fertility (mean ± SD) | Over-Seg |
|---|---:|---:|---:|---:|
{cv_table_md}

## Primary Sources & Licensing

- **Pedro de la Mata (1748 [1772 copy])**, *Arte de la lengua cholona* (British Library Add. MS 25,322; BNP photocopy 2000022230): **Public Domain** (pre-1900 manuscript).
- **Baltasar Jaime Martínez Compañón (c. 1782–1790)**, *Trujillo del Perú*, Vol. II, Estampa IV (*Plan de 43 vozes*): **Public Domain** (pre-1900 manuscript).
- **Günter Tessmann (1930)**, *Die Indianer Nordost-Perus* (Spanish ed. Abya-Yala 1999, pp. 300–301): Factual lexical wordlist (31 attested entries + autonym) extracted for non-commercial academic documentation and visually verified against the facsimile scan.
- **Annotations, normalization rules, gold segmentations, and code:** Released under **CC BY 4.0**.

## Limitations & Ethical Considerations

1. **Corpus size & coverage (v0.3.0):** Covers 100% of Martínez Compañón (1790), 100% of Tessmann (1930), and Pedro de la Mata (1748) Books I–III & V (phonology, nominal case declensions, 40 possessive paradigms, pronouns, substantive/existential verbs `Actan`/`Kot` & `Angan`/`Ton`, derived verbs `Atonchen`/`Atonlian`, active transitive verb `Agollan`/`Agolec`, causative `Ameñocan`, and Book V toponyms). Further verbal classes and Book IV syntax/particles are scheduled for v0.4.0.
2. **Rule circularity & OOD generalization:** As shown in Table A vs. Table B, `rule_based_mata1748` drops from `0.8472 ± 0.0565` MBA-F1 (in-domain CV) to `0.4638` MBA-F1 on OOD wordlists (`martinez_companon_1790` + `tessmann_1930`), yet still nearly doubles the best statistical subword baseline (`unigram_512`: `0.2367` MBA-F1).
3. **Attested vs. analytical glosses:** The `gloss_status` column explicitly flags all `{gstat['analysis']}` entries where morphological person/number glosses were inferred analytically beyond the source's literal Spanish translation.
4. **No living L1 speakers:** Cholón is an extinct language; grammaticality judgments rely strictly on historical attestations and comparative linguistic reconstruction (Alexander-Bakkerus 2005).
5. **Full Datasheet:** See [`DATASHEET.md`](./DATASHEET.md) for the complete Gebru et al. (2021) Datasheet for Datasets.
"""


def build_hf_repo() -> dict[str, Any]:
    HF_DIR.mkdir(parents=True, exist_ok=True)
    with DB_CSV.open("r", encoding="utf-8", newline="") as f:
        units = list(csv.DictReader(f))
    for u in units:
        u["line"] = int(u["line"])

    fixed = json.loads(FIXED_SPLIT.read_text(encoding="utf-8"))
    stats = json.loads(STATS_JSON.read_text(encoding="utf-8"))
    tok = json.loads(TOK_JSON.read_text(encoding="utf-8"))

    _write_jsonl_and_parquet(units, HF_DIR / "units" / "train")
    _write_jsonl_and_parquet(fixed["train_words"], HF_DIR / "morph_seg_gold" / "train")
    _write_jsonl_and_parquet(fixed["test_words"], HF_DIR / "morph_seg_gold" / "test")

    readme_text = _render_hf_readme(stats, tok)
    (HF_DIR / "README.md").write_text(readme_text, encoding="utf-8")

    if DATASHEET_SRC.exists():
        shutil.copy2(DATASHEET_SRC, HF_DIR / "DATASHEET.md")

    return {
        "hf_dir": str(HF_DIR),
        "units_rows": len(units),
        "gold_train_rows": len(fixed["train_words"]),
        "gold_test_rows": len(fixed["test_words"]),
    }


def main() -> None:
    print(json.dumps(build_hf_repo(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
