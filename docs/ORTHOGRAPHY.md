# Cholón / Seeptsá Orthography Normalization Specification (v1.0.0)

**Version:** `1.0.0` (2026-12-03)  
**Machine-readable rules:** [`config/orthography_rules.v1.json`](../config/orthography_rules.v1.json)  
**Implementation:** [`src/normalize/orthography.py`](../src/normalize/orthography.py)

## 1. Design Principle: Strict Separation of Diplomatic vs. Normalized Forms

Every record in the Cholón database stores **both**:
1. `cholon_raw` — exact diplomatic transcription from the primary source (preserving capitalization, colonial `qu`/`c`/`x`/`ch^z`/`=`, German phonetic diacritics `č`/`š`/`ā`/`ō`, and loanword parentheses).
2. `cholon_norm` — deterministic output of `CholonOrthographyNormalizer(version="1.0.0")` applied to `cholon_raw` with the record's `source` identifier.

Because orthography normalization is the single modeling decision with the highest downstream impact on tokenizers, morphological segmentation, and cross-source lexeme matching, **all rules are deterministic, explicitly ordered, and versioned**.

## 2. Phonological Basis

Following **Pedro de la Mata (1748)** (*Arte de la lengua cholona*, Book I §1, p. 1; Book V §2–§4, pp. 247–248) and **Alexander-Bakkerus (2005)**:
- **Absent Spanish consonants:** Native Cholón lacks `/b, d, g, f, r/` (Mata 1748, p. 1: *"No se pronuncia en esta Lengua las letras B. D. R. F. y la R. ni fuerte, ni suave"*). Voiced stops occur only in Spanish/Quechua loans or post-nasal allophony.
- **Vowels:** Five-vowel practical system `/a, e, i, o, u/` (Mata notes mid-high fluctuation between `e~i` and `o~u`, which also manifests in vowel-harmonic prefixes `mi-~mu-~me-`, `qui-~cu-~que-`).
- **Predictable stress:** Word-final stress is the default in nouns and verbs (Mata 1748, Book V §2, p. 247), so colonial grave/acute/circumflex accents and Tessmann's macrons/acutes are stripped in `cholon_norm` while retained in `cholon_raw`.
- **Velar nasal `/ŋ/`:** Mata's *"guturaciones"* (`nga, ngue, ngui, ngo, ngu`, p. 1 & pp. 247–248) and Martínez Compañón's `ñg` are unified as `ng` (with Spanish orthographic `u` in `ngue`/`ngui` dropped -> `nge`/`ngi`).

## 3. Source-Specific Rules (v1.0.0)

| Source | Raw Grapheme | Normalized | Phonetic / Historical Rationale | Example (`raw` → `norm`) |
|---|---|---|---|---|
| `mata_1748` | `chz`, `tz`, `thz` | `ts` | Alveolar affricate `/ts/` written with superscript `z` | `Chzaluch` → `tsaluch` |
| `mata_1748` | `ñg`, `ngue`, `ngui` | `ng`, `nge`, `ngi` | Velar nasal `/ŋ/` ("guturaciones") | `nguech` → `ngech` |
| `mata_1748` | `qu` (+ e/i), `c` (+ a/o/u/C/#) | `k` | Spanish velar stop convention | `Quexùm` → `keshum`, `Cot` → `kot` |
| `mata_1748` | `x` | `sh` | Colonial postalveolar fricative `/ʃ/` | `Xap` → `shap` |
| `mata_1748` | `j` | `h` | Glottal fricative `/h/` (varies with `h` in `-ha`/`-ja`) | `micachja` → `mikachha` |
| `mata_1748` | `y` (word-initial before C) | `i` | Colonial vocalic `y` | `Ychip` → `ichip`, `yton` → `iton` |
| `martinez_companon_1790` | `=`, `pp`, `cc`, `ee` | `∅`, `p`, `k`, `e` | Compound separator & geminate spellings | `acho=ques` → `achokes`, `appa` → `apa`, `peel` → `pel` |
| `martinez_companon_1790` | `quôt` | `kot` | Labialized/colonial `qu` before `o` | `quôt` → `kot` |
| `martinez_companon_1790` | `z`, `c` (+ e/i) | `s` | Sibilant `/s/` | `azot` → `asot`, `cenia` → `senia` |
| `tessmann_1930` | `č`, `š`, `ž` | `ch`, `sh`, `sh` | German/Slavic transcription | `mučičé` → `muchiche`, `mušāpo` → `mushapo` |
| `tessmann_1930` | `lj`, `nj` | `ll`, `ñ` | Palatal lateral `/ʎ/` and nasal `/ɲ/` | `aljgó` → `allgo`, `kinjelšé` → `kiñelshe` |
| `tessmann_1930` | `ā, ē, ī, ō` | `a, e, i, o` | Length/stress diacritics stripped in norm | `kōta` → `kota`, `hīp` → `hip` |

## 4. Changelog

- **v1.0.0 (2026-12-03):** Initial release covering `mata_1748`, `martinez_companon_1790`, and `tessmann_1930`.
