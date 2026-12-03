---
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

### 1. `units` (Main v0.3.0 Database — 733 units)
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
| `gloss_status` | string | `attested` (722 rows: label explicitly given by the source) \| `analysis` (11 rows: inferred morphological breakdown beyond the source gloss, e.g., `1SG.father` for `appa`, `1PL.tongue` for `kimonžéi`) |
| `morph_seg` | string | Morpheme-segmented form (`-` boundaries) |
| `type` | string | `word` \| `phrase` \| `paradigm` \| `sentence` |
| `confidence` | string | Visual/paleographic transcription confidence (`high` \| `medium` \| `low`) |

### 2. `morph_seg_gold` (Gold Morphological Segmentation Benchmark — 638 unique words from 175 unique stems)
- **Polymorphemic words:** 532 | **Monomorphemic words:** 106
- **Gold mean fertility:** 2.2696 morphemes/word
- **Split strategy:** Stem-grouped split (`train` / `test`) preventing paradigm/stem leakage across splits.

## Corpus Statistics & Paradigm-Inflation Disclosure (v0.3.0)

| Source | Units | Tokens | Unique Types | Unique Stems | Paradigm Expansion (`types/stems`) | Hapax (`% of types`) |
|---|---:|---:|---:|---:|---:|---:|
| `mata_1748` (Books I–III & V) | 658 | 779 | 698 | **198** | **3.53x** | 646 (92.5%) |
| `martinez_companon_1790` | 43 | 43 | 43 | **42** | 1.02x | 43 (100.0%) |
| `tessmann_1930` | 32 | 32 | 32 | **31** | 1.03x | 32 (100.0%) |
| **Total** | **733** | **854** | **766** | **259** | **2.96x** | **709 (92.6%)** |

> **Methodological note on paradigm inflation:** High Type-Token Ratio (`0.897`) and hapax rate (`92.6%`) in `mata_1748` primarily reflect systematic inflectional paradigms (possessive and verbal conjugations across `198` unique stems, `3.53x` expansion) rather than broad running-text lexical diversity.

## Tokenization Baselines (QuechuaTok Evaluation Design)

### A. Non-Circular Out-of-Domain (OOD) Benchmark: Martínez Compañón (1790) + Tessmann (1930) (`n = 68`)
Because `rule_based_mata1748` derives its affix rules from Pedro de la Mata (1748), evaluating it on Mata (1748) is partially circular. **This OOD split trains BPE/Unigram strictly on `mata_1748` and evaluates all models strictly on the held-out `martinez_companon_1790` + `tessmann_1930` wordlists (`n = 68`):**

| Model | MBA-P | MBA-R | MBA-F1 | Exact Match | Fertility | Over-Seg |
|---|---:|---:|---:|---:|---:|---:|
| `char` | 0.0866 | 1.0000 | **0.1595** | 0.0000 | 5.0735 | 3.75x |
| `bpe_64` | 0.1133 | 0.9583 | **0.2026** | 0.0441 | 3.9853 | 2.95x |
| `bpe_128` | 0.1272 | 0.9167 | **0.2234** | 0.0588 | 3.5441 | 2.62x |
| `bpe_256` | 0.1299 | 0.8333 | **0.2247** | 0.0882 | 3.2647 | 2.41x |
| `bpe_512` | 0.1342 | 0.8333 | **0.2312** | 0.1029 | 3.1912 | 2.36x |
| `unigram_64` | 0.1047 | 0.8333 | **0.1860** | 0.0294 | 3.8088 | 2.82x |
| `unigram_128` | 0.1310 | 0.9167 | **0.2292** | 0.0588 | 3.4706 | 2.57x |
| `unigram_256` | 0.1267 | 0.7917 | **0.2184** | 0.0882 | 3.2059 | 2.37x |
| `unigram_512` | 0.1379 | 0.8333 | **0.2367** | 0.1029 | 3.1324 | 2.32x |
| `rule_based_mata1748` | 0.3556 | 0.6667 | **0.4638** | 0.5588 | 1.6618 | 1.23x |

### B. Stem-Grouped 5-Fold Cross-Validation (`n = 638`, Mean ± SD across folds)
All folds are strictly grouped by canonical stem (zero paradigm leakage). High fold-to-fold SD in BPE/Unigram reflects corpus-size variance; `rule_based_mata1748` in-domain scores should be interpreted alongside the non-circular OOD table above:

| Model | MBA-F1 (mean ± SD) | Exact Match (mean ± SD) | Fertility (mean ± SD) | Over-Seg |
|---|---:|---:|---:|---:|
| `char` | **0.3467 ± 0.0237** | 0.0000 ± 0.0000 | 7.053 ± 0.226 | 3.11x |
| `bpe_64` | **0.4120 ± 0.0470** | 0.0141 ± 0.0237 | 4.751 ± 0.460 | 2.09x |
| `bpe_128` | **0.4116 ± 0.0684** | 0.0423 ± 0.0369 | 3.967 ± 0.340 | 1.75x |
| `bpe_256` | **0.4049 ± 0.0799** | 0.0767 ± 0.0439 | 3.530 ± 0.369 | 1.56x |
| `bpe_512` | **0.3981 ± 0.0837** | 0.0892 ± 0.0388 | 3.453 ± 0.372 | 1.52x |
| `unigram_64` | **0.4256 ± 0.0588** | 0.0126 ± 0.0205 | 4.707 ± 0.282 | 2.08x |
| `unigram_128` | **0.4737 ± 0.1228** | 0.1079 ± 0.1054 | 3.845 ± 0.333 | 1.70x |
| `unigram_256` | **0.4882 ± 0.1289** | 0.1486 ± 0.1462 | 3.459 ± 0.224 | 1.53x |
| `unigram_512` | **0.4311 ± 0.1190** | 0.1517 ± 0.1563 | 3.386 ± 0.211 | 1.49x |
| `rule_based_mata1748` | **0.8472 ± 0.0565** | 0.7223 ± 0.0937 | 2.367 ± 0.083 | 1.04x |

## Primary Sources & Licensing

- **Pedro de la Mata (1748 [1772 copy])**, *Arte de la lengua cholona* (British Library Add. MS 25,322; BNP photocopy 2000022230): **Public Domain** (pre-1900 manuscript).
- **Baltasar Jaime Martínez Compañón (c. 1782–1790)**, *Trujillo del Perú*, Vol. II, Estampa IV (*Plan de 43 vozes*): **Public Domain** (pre-1900 manuscript).
- **Günter Tessmann (1930)**, *Die Indianer Nordost-Perus* (Spanish ed. Abya-Yala 1999, pp. 300–301): Factual lexical wordlist (31 attested entries + autonym) extracted for non-commercial academic documentation and visually verified against the facsimile scan.
- **Annotations, normalization rules, gold segmentations, and code:** Released under **CC BY 4.0**.

## Limitations & Ethical Considerations

1. **Corpus size & coverage (v0.3.0):** Covers 100% of Martínez Compañón (1790), 100% of Tessmann (1930), and Pedro de la Mata (1748) Books I–III & V (phonology, nominal case declensions, 40 possessive paradigms, pronouns, substantive/existential verbs `Actan`/`Kot` & `Angan`/`Ton`, derived verbs `Atonchen`/`Atonlian`, active transitive verb `Agollan`/`Agolec`, causative `Ameñocan`, and Book V toponyms). Further verbal classes and Book IV syntax/particles are scheduled for v0.4.0.
2. **Rule circularity & OOD generalization:** As shown in Table A vs. Table B, `rule_based_mata1748` drops from `0.8472 ± 0.0565` MBA-F1 (in-domain CV) to `0.4638` MBA-F1 on OOD wordlists (`martinez_companon_1790` + `tessmann_1930`), yet still nearly doubles the best statistical subword baseline (`unigram_512`: `0.2367` MBA-F1).
3. **Attested vs. analytical glosses:** The `gloss_status` column explicitly flags all `11` entries where morphological person/number glosses were inferred analytically beyond the source's literal Spanish translation.
4. **No living L1 speakers:** Cholón is an extinct language; grammaticality judgments rely strictly on historical attestations and comparative linguistic reconstruction (Alexander-Bakkerus 2005).
5. **Full Datasheet:** See [`DATASHEET.md`](./DATASHEET.md) for the complete Gebru et al. (2021) Datasheet for Datasets.
