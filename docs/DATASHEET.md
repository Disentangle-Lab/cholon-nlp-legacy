# Datasheet for the Cholón / Seeptsá NLP Legacy Corpus (v0.3.0)

*Following Gebru et al. (2021), "Datasheets for Datasets".*

## 1. Motivation
- **Why was the dataset created?** To preserve, structure, and make computationally accessible primary historical records of **Cholón / Seeptsá** (ISO 639-3: `cht`, Glottocode: `chol1284`), an extinct Hibito-Cholon language of northern Peru, and to provide a reproducible, non-circular benchmark for morphological segmentation and low-resource tokenization (Morphological Boundary Accuracy and Fertility).
- **Who created the dataset?** Disentangle Lab / Maria Contreras (2026).

## 2. Composition
- **What do the instances represent?** Each row in `units` represents one traceable Cholón linguistic unit (`word`, `paradigm`, `phrase`, or `sentence`) anchored to its exact primary source, page, and line number, with both diplomatic (`cholon_raw`) and normalized (`cholon_norm`) text, plus an explicit `gloss_status` field (`attested` vs. `analysis`).
- **How many instances are there?** `733` verified units in v0.3.0 (`658` from Mata 1748 Books I–III & V; `43` from Martínez Compañón c. 1790; `32` from Tessmann 1930), spanning `259` unique canonical stems (`2.96x` paradigm expansion ratio) and `638` unique gold-segmented words (`175` unique stems) in `morph_seg_gold`.
- **Are there recommended data splits?** Yes:
  1. `data/processed/splits/cv_5fold.json` provides a deterministic **stem-grouped 5-fold cross-validation split** (zero paradigm/stem leakage; all metrics reported as mean ± SD).
  2. **Out-of-Domain (OOD) benchmark:** Training on `mata_1748` only and evaluating strictly on `martinez_companon_1790` + `tessmann_1930` (`n = 68` gold words) to eliminate rule circularity.
- **Are there any errors, sources of noise, or redundancies?** All 733 records were visually inspected against primary facsimiles (correcting 12 ABBYY OCR errors in Tessmann 1930 and directly transcribing de la Mata's 1748 handwriting). Paleographically uncertain readings are explicitly marked with `confidence = "medium"` or `"low"`. Analytical glosses inferred beyond a source's literal Spanish translation (`11` rows) are explicitly flagged as `gloss_status = "analysis"`.

## 3. Collection Process
- **How were the data acquired?**
  1. Direct visual transcription from digitized archival scans of Pedro de la Mata (1748 [1772 copy]), British Library Add. MS 25,322 (BNP photocopy `2000022230`, Books I–III & V).
  2. Extraction and verification of the 43-word Cholón column from Baltasar Jaime Martínez Compañón (c. 1790), *Trujillo del Perú*, Vol. II, Estampa IV (via Torero 2002).
  3. Direct visual transcription from Günter Tessmann (1930, pp. 300–301; Abya-Yala 1999 facsimile scan, PDF p. 312).
- **Normalization:** Applied deterministically via `config/orthography_rules.v1.json` (`v1.0.0`), documented in `docs/ORTHOGRAPHY.md`.

## 4. Uses & Limitations
- **Intended uses:** Computational historical linguistics, morphological segmentation benchmarks, subword tokenizer evaluation (MBA & fertility), comparative Hibito-Cholon and Andean-Amazonian research, and digital heritage preservation.
- **Known limitations:**
  - High TTR (`0.897`) and hapax rate (`92.6%`) reflect inflectional paradigm expansion across `259` unique stems (`3.53x` in Mata 1748), not broad running-text lexical diversity.
  - Small corpus size induces substantial fold-to-fold variance for statistical subword models (reported explicitly as mean ± SD).
  - Additional verbal classes and Book IV particles/syntax from Mata (1748) are planned for v0.4.0.

## 5. Distribution & Maintenance
- **License:** Pre-1900 colonial primary sources are Public Domain; curated annotations, normalization rules, gold segmentations, and software are released under **CC BY 4.0**.
- **Distribution:** Hugging Face Datasets (`makitty/cholon-nlp-legacy`).
