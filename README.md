# Cholón / Seeptsá NLP Legacy (`cht` / `chol1284`) — v0.3.0

[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-makitty%2Fcholon--nlp--legacy-yellow)](https://huggingface.co/datasets/makitty/cholon-nlp-legacy)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Version: v0.3.0](https://img.shields.io/badge/version-v0.3.0-green.svg)]()

Reproducible computational linguistics database, versioned historical orthography normalizer (`v1.0.0`), gold morphological segmentation benchmark, and tokenization evaluation suite (**Morphological Boundary Accuracy [MBA]** & **Fertility**, following the QuechuaTok design) for **Cholón / Seeptsá** (ISO 639-3: `cht`, Glottocode: `chol1284`), an extinct Hibito-Cholon language of northern Peru.

**Published Dataset Hub:** https://huggingface.co/datasets/makitty/cholon-nlp-legacy

## Highlights (v0.3.0)

- **100% Visually Verified Database (`733` units, `259` unique stems)** across all three primary historical sources:
  - **Pedro de la Mata (1748 [1772 copy])**, *Arte de la lengua cholona* (BL Add. MS 25,322; Public Domain) — `658` units (`198` unique stems, `3.53x` paradigm expansion) spanning Books I–III & V: phonology, nominal declensions, 40 possessive paradigms, pronouns, substantive/existential verbs (`Actan`/`Kot`, `Angan`/`Ton`), derived verbs (`Atonchen`, `Atonlian`), active transitive verb (`Agollan`/`Agolec`), causative (`Ameñocan`), sentences, and Book V toponyms.
  - **Baltasar Jaime Martínez Compañón (c. 1782–1790)**, *Plan de 43 vozes* (Estampa IV, Vol. II; Public Domain) — `43` units (`42` unique stems, 100% coverage).
  - **Günter Tessmann (1930, pp. 300–301)**, *Die Indianer Nordost-Perus* — `32` units (`31` unique stems, 100% coverage of attested items, visually verified against facsimile scan to fix 12 ABBYY OCR errors).
- **Traceable 12-column schema** (`id, source, page, line, cholon_raw, cholon_norm, spanish, gloss, gloss_status, morph_seg, type, confidence`) explicitly separating `attested` source labels (`722`) from inferred `analysis` glosses (`11`).
- **Gold Morphological Segmentation Benchmark:** `638` unique words (`175` unique stems; `532` polymorphemic, `106` monomorphemic; gold mean fertility = `2.2696`) with **stem-grouped 5-fold CV** (mean ± SD, zero stem leakage) **and** a **non-circular Out-of-Domain (OOD) benchmark** on Martínez Compañón + Tessmann (`n = 68`).

### Non-Circular Out-of-Domain (OOD) Results (`martinez_companon_1790` + `tessmann_1930`, `n = 68`)

| Model | MBA-P | MBA-R | MBA-F1 | Exact Match | Fertility | Over-Seg |
|---|---:|---:|---:|---:|---:|---:|
| `char` | 0.0866 | 1.0000 | **0.1595** | 0.0000 | 5.0735 | 3.75x |
| `bpe_512` (best BPE) | 0.1342 | 0.8333 | **0.2312** | 0.1029 | 3.1912 | 2.36x |
| `unigram_512` (best Unigram) | 0.1379 | 0.8333 | **0.2367** | 0.1029 | 3.1324 | 2.32x |
| `rule_based_mata1748` | 0.3556 | 0.6667 | **0.4638** | **0.5588** | **1.6618** | **1.23x** |

### Stem-Grouped 5-Fold CV (`n = 638`, Mean ± SD)

| Model | MBA-F1 (mean ± SD) | Exact Match (mean ± SD) | Fertility (mean ± SD) |
|---|---:|---:|---:|
| `char` | `0.3467 ± 0.0237` | `0.0000 ± 0.0000` | `7.053 ± 0.226` |
| `bpe_64` (best BPE F1) | `0.4120 ± 0.0470` | `0.0141 ± 0.0237` | `4.751 ± 0.460` |
| `unigram_256` (best Unigram F1) | `0.4882 ± 0.1289` | `0.1486 ± 0.1462` | `3.459 ± 0.224` |
| `rule_based_mata1748` *(in-domain)* | `0.8472 ± 0.0565` | `0.7223 ± 0.0937` | `2.367 ± 0.083` |

## Quickstart

```bash
python -m src.database.build_db
python -m src.evaluation.splits_and_stats
python -m src.evaluation.tokenization_baselines
python -m src.dataset.build_hf_dataset
pytest
```

## Citation

```bibtex
@dataset{contreras_2026_cholon_nlp_legacy,
  author    = {Contreras, Maria},
  title     = {Cholón / Seeptsá NLP Legacy (cht / chol1284)},
  year      = {2026},
  version   = {v0.3.0},
  publisher = {Hugging Face},
  doi       = {10.57967/hf/12214},
  url       = {https://doi.org/10.57967/hf/12214}
}
```

DOI: [10.57967/hf/12214](https://doi.org/10.57967/hf/12214) · Dataset: [Hugging Face](https://huggingface.co/datasets/makitty/cholon-nlp-legacy) · Paper: [arXiv:2606.23943](https://arxiv.org/abs/2606.23943). See also [`CITATION.cff`](CITATION.cff).
