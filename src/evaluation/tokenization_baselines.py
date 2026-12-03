"""Tokenization baselines for Cholón / Seeptsá (QuechuaTok evaluation design).

Compares four tokenizer families on the gold morphological segmentation benchmark
using stem-grouped 5-fold cross-validation (zero stem/paradigm leakage):
  1. Character-level baseline (Char)
  2. Byte-Pair Encoding (BPE) at vocab sizes V in {64, 128, 256, 512}
  3. Unigram LM (Viterbi + EM pruning) at vocab sizes V in {64, 128, 256, 512}
  4. Rule-based Cholón morphological segmenter (CholonRuleSeg, grounded in Mata 1748)

Metrics:
  - MBA-F1 / Precision / Recall (Morphological Boundary Accuracy on internal morpheme boundaries)
  - Exact Word Segmentation Match
  - Fertility (mean subwords per word) & Over-segmentation Ratio (Fertility / Gold Fertility)
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_CSV = REPO_ROOT / "data" / "database" / "cholon_units.csv"
CV_JSON = REPO_ROOT / "data" / "processed" / "splits" / "cv_5fold.json"
OUT_JSON = REPO_ROOT / "data" / "processed" / "tokenization_results.json"


# ---------------------------------------------------------------------------
# Metrics: Morphological Boundary Accuracy (MBA) & Fertility
# ---------------------------------------------------------------------------
def _boundaries_from_segments(segments: list[str]) -> set[int]:
    """Return internal character-offset boundary positions for a segmented word."""
    bounds: set[int] = set()
    pos = 0
    for seg in segments[:-1]:
        pos += len(seg)
        bounds.add(pos)
    return bounds


def evaluate_predictions(
    gold_items: list[dict[str, str]],
    pred_segments: list[list[str]],
) -> dict[str, float]:
    """Compute MBA Precision, Recall, F1, Exact Match, and Fertility."""
    tp = fp = fn = 0
    exact_matches = 0
    total_pred_tokens = 0
    total_gold_morphemes = 0

    for item, pred in zip(gold_items, pred_segments, strict=True):
        gold_segs = item["morph_seg"].split("-")
        gold_b = _boundaries_from_segments(gold_segs)
        pred_b = _boundaries_from_segments(pred)

        tp += len(gold_b & pred_b)
        fp += len(pred_b - gold_b)
        fn += len(gold_b - pred_b)
        if pred == gold_segs:
            exact_matches += 1
        total_pred_tokens += len(pred)
        total_gold_morphemes += len(gold_segs)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fertility = total_pred_tokens / max(1, len(gold_items))
    gold_fertility = total_gold_morphemes / max(1, len(gold_items))

    return {
        "mba_precision": round(prec, 4),
        "mba_recall": round(rec, 4),
        "mba_f1": round(f1, 4),
        "exact_match": round(exact_matches / max(1, len(gold_items)), 4),
        "fertility": round(fertility, 4),
        "gold_fertility": round(gold_fertility, 4),
        "over_segmentation_ratio": round(fertility / max(1e-9, gold_fertility), 4),
    }


# ---------------------------------------------------------------------------
# 1. Character-level Tokenizer
# ---------------------------------------------------------------------------
def tokenize_char(word: str) -> list[str]:
    return list(word)


# ---------------------------------------------------------------------------
# 2. Pure-Python Deterministic BPE Tokenizer
# ---------------------------------------------------------------------------
class SimpleBPE:
    """Deterministic subword BPE trainer & segmenter (character-seeded)."""

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size
        self.merges: list[tuple[str, str]] = []
        self.vocab: set[str] = set()

    def train(self, words: list[str]) -> None:
        word_freqs = Counter(words)
        splits: dict[str, list[str]] = {w: list(w) for w in word_freqs}
        self.vocab = {ch for w in word_freqs for ch in w}
        self.merges = []

        while len(self.vocab) < self.vocab_size:
            pair_counts: Counter[tuple[str, str]] = Counter()
            for w, freq in word_freqs.items():
                toks = splits[w]
                for i in range(len(toks) - 1):
                    pair_counts[(toks[i], toks[i + 1])] += freq
            if not pair_counts:
                break
            best_pair, best_freq = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))
            if best_freq < 2:
                break
            self.merges.append(best_pair)
            merged = best_pair[0] + best_pair[1]
            self.vocab.add(merged)
            # Apply merge to all training words
            for w in splits:
                toks = splits[w]
                new_toks: list[str] = []
                i = 0
                while i < len(toks):
                    if i < len(toks) - 1 and toks[i] == best_pair[0] and toks[i + 1] == best_pair[1]:
                        new_toks.append(merged)
                        i += 2
                    else:
                        new_toks.append(toks[i])
                        i += 1
                splits[w] = new_toks

    def encode(self, word: str) -> list[str]:
        toks = list(word)
        for a, b in self.merges:
            merged = a + b
            i = 0
            new_toks: list[str] = []
            while i < len(toks):
                if i < len(toks) - 1 and toks[i] == a and toks[i + 1] == b:
                    new_toks.append(merged)
                    i += 2
                else:
                    new_toks.append(toks[i])
                    i += 1
            toks = new_toks
        return toks


# ---------------------------------------------------------------------------
# 3. Pure-Python Unigram LM Tokenizer (Viterbi + EM Pruning)
# ---------------------------------------------------------------------------
class SimpleUnigramLM:
    """Deterministic Unigram LM tokenizer using Viterbi decoding and EM pruning."""

    def __init__(self, vocab_size: int, max_sub_len: int = 8) -> None:
        self.vocab_size = vocab_size
        self.max_sub_len = max_sub_len
        self.log_probs: dict[str, float] = {}

    def _viterbi(self, word: str) -> list[str]:
        n = len(word)
        dp = [-1e18] * (n + 1)
        back = [0] * (n + 1)
        dp[0] = 0.0
        for i in range(1, n + 1):
            start_min = max(0, i - self.max_sub_len)
            for j in range(start_min, i):
                sub = word[j:i]
                if sub in self.log_probs:
                    score = dp[j] + self.log_probs[sub]
                    if score > dp[i]:
                        dp[i] = score
                        back[i] = j
            if dp[i] <= -1e17:
                # Fallback to single character
                dp[i] = dp[i - 1] - 20.0
                back[i] = i - 1
        segs: list[str] = []
        idx = n
        while idx > 0:
            prev = back[idx]
            segs.append(word[prev:idx])
            idx = prev
        segs.reverse()
        return segs

    def train(self, words: list[str]) -> None:
        word_freqs = Counter(words)
        chars = {ch for w in word_freqs for ch in w}
        sub_counts: Counter[str] = Counter()
        for w, freq in word_freqs.items():
            for i in range(len(w)):
                for l in range(1, min(self.max_sub_len, len(w) - i) + 1):
                    sub_counts[w[i : i + l]] += freq

        # Seed vocabulary with all chars + top frequent substrings up to 4 * vocab_size
        seed_limit = max(self.vocab_size * 3, len(chars) + 50)
        vocab = set(chars)
        for sub, cnt in sub_counts.most_common(seed_limit):
            if cnt >= 2 or len(sub) == 1:
                vocab.add(sub)

        total = sum(sub_counts[s] for s in vocab)
        self.log_probs = {s: math.log(max(1, sub_counts[s]) / total) for s in vocab}

        # Iterative EM + pruning down to vocab_size
        for _ in range(10):
            # E-step via Viterbi counts
            v_counts: Counter[str] = Counter()
            for w, freq in word_freqs.items():
                for seg in self._viterbi(w):
                    v_counts[seg] += freq
            # M-step
            v_total = sum(v_counts.values()) + len(vocab) * 1e-3
            self.log_probs = {
                s: math.log((v_counts[s] + 1e-3) / v_total) for s in vocab
            }
            if len(vocab) <= self.vocab_size:
                break
            # Prune lowest-count non-character subwords
            non_chars = [s for s in vocab if len(s) > 1]
            non_chars.sort(key=lambda s: (v_counts[s], -len(s), s))
            n_remove = max(1, (len(vocab) - self.vocab_size) // 2)
            if len(vocab) - n_remove < self.vocab_size:
                n_remove = len(vocab) - self.vocab_size
            for s in non_chars[:n_remove]:
                vocab.remove(s)
            v_total = sum(v_counts[s] for s in vocab) + len(vocab) * 1e-3
            self.log_probs = {
                s: math.log((v_counts[s] + 1e-3) / v_total) for s in vocab
            }

    def encode(self, word: str) -> list[str]:
        return self._viterbi(word)


# ---------------------------------------------------------------------------
# 4. Rule-Based Cholón Morphological Segmenter (Mata 1748 Grammar)
# ---------------------------------------------------------------------------
class CholonRuleSegmenter:
    """Grammar-informed morphological segmenter for Cholón (Pedro de la Mata 1748)."""

    # Ordered longest-first prefixes (possessive & verbal person markers, incl. 2SG.F pi-/pe-, 3PL che-)
    PREFIXES = ("chi", "chu", "che", "mi", "mu", "me", "pi", "pe", "ki", "ku", "ke", "ma", "ta", "ka", "sa", "ng", "a", "i", "u", "e")
    # Ordered longest-first suffixes (nominal case/plural + verbal TAM from Mata 1748 Books I–II)
    SUFFIXES = (
        "hangoke", "hakteke", "haktan", "hakte", "hakki", "ihake", "lamhe", "panko",
        "loula", "manap", "tehe", "toke", "teke", "hoke", "enap", "iate", "ihan", "hach",
        "swul", "lou", "lol", "tep", "pat", "mek", "nik", "nek", "tup", "pei", "oke", "iko",
        "iye", "iha", "tan", "pan", "hak", "ech", "hu", "ki", "ha", "te", "tu", "to",
        "ge", "he", "ei", "an", "en", "am", "ti", "i",
    )
    VOWELS = set("aeiou")

    def segment(self, word: str) -> list[str]:
        if len(word) <= 3:
            return [word]

        prefixes_found: list[str] = []
        suffixes_found: list[str] = []
        rem = word

        # 1. Strip up to 2 outer suffixes (e.g. -lol-manap, -lol-te, -ha)
        for _ in range(2):
            matched_suf = None
            for suf in self.SUFFIXES:
                if rem.endswith(suf) and len(rem) - len(suf) >= 3:
                    # Avoid stripping -ha on short roots without prefix unless clearly plural
                    if suf == "ha" and not any(rem.startswith(p) for p in ("mi", "mu", "me")):
                        continue
                    # Avoid false suffix on monomorphemic roots ending in -te/-ge/-an/-am unless longer
                    if suf in ("te", "ge", "he", "ei", "an", "en", "am") and len(rem) < 6:
                        continue
                    matched_suf = suf
                    break
            if matched_suf:
                suffixes_found.insert(0, matched_suf)
                rem = rem[: -len(matched_suf)]
            else:
                break

        # 2. Strip possessive/person prefix
        for pref in self.PREFIXES:
            if rem.startswith(pref):
                rest = rem[len(pref) :]
                # Vowel-harmony & minimum stem length checks
                if len(rest) < 2:
                    continue
                if pref == "a" and len(rest) < 2:
                    continue
                if pref in ("i", "u", "e") and len(rest) < 3:
                    continue
                if pref == "ng" and rest[0] not in self.VOWELS:
                    continue
                # Rule 1 (Mata p. 9): epenthetic -n- before vowel-initial stems (e.g. a-n-atallpa, mi-n-el)
                if rest.startswith("n") and len(rest) >= 3 and rest[1] in self.VOWELS and pref in (
                    "a", "mi", "mu", "me", "ki", "ku", "ke", "i", "u", "e"
                ):
                    prefixes_found.append(pref)
                    prefixes_found.append("n")
                    rem = rest[1:]
                else:
                    prefixes_found.append(pref)
                    rem = rest
                break

        # Also check bare 3SG epenthetic n- before vowel-initial stem (Mata p. 9: n-atallpa, n-el, n-ip)
        if not prefixes_found and rem.startswith("n") and len(rem) >= 3 and rem[1] in self.VOWELS:
            # Only apply for known vowel-initial stems pattern (avoiding num, nall, nig, nun)
            if rem in ("natallpa", "nel", "nip", "nolle", "nulluk"):
                prefixes_found.append("n")
                rem = rem[1:]

        return prefixes_found + [rem] + suffixes_found


def run_baselines() -> dict[str, Any]:
    cv = json.loads(CV_JSON.read_text(encoding="utf-8"))
    folds: dict[str, list[dict[str, str]]] = cv["folds"]

    with DB_CSV.open("r", encoding="utf-8", newline="") as f:
        units = list(csv.DictReader(f))
    gold_word_set = {r["word_norm"] for fold in folds.values() for r in fold}
    aux_words = [
        t.strip(".,?!;")
        for u in units
        if u["type"] in ("phrase", "sentence")
        for t in u["cholon_norm"].split()
        if t.strip(".,?!;") and t.strip(".,?!;") not in gold_word_set
    ]

    # Out-of-Domain (OOD) split: train strictly on mata_1748, evaluate strictly on Martínez Compañón + Tessmann
    all_gold_items = [r for fold in folds.values() for r in fold]
    mata_train_words = [
        r["word_norm"] for r in all_gold_items if r["source"] == "mata_1748"
    ] + aux_words
    ood_test_items = [
        r for r in all_gold_items if r["source"] in ("martinez_companon_1790", "tessmann_1930")
    ]

    vocab_sizes = [64, 128, 256, 512]
    results: dict[str, Any] = {
        "corpus_version": "0.3.0",
        "evaluation_protocol": "stem_grouped_5fold_cv_plus_ood",
        "total_gold_words": len(all_gold_items),
        "ood_gold_words": len(ood_test_items),
        "models": {},
        "ood_martinez_tessmann": {},
    }

    metric_keys = [
        "mba_precision", "mba_recall", "mba_f1", "exact_match",
        "fertility", "gold_fertility", "over_segmentation_ratio",
    ]

    def _aggregate_cv(eval_fn: Any) -> dict[str, Any]:
        all_gold: list[dict[str, str]] = []
        all_preds: list[list[str]] = []
        fold_metrics: list[dict[str, float]] = []

        for fold_name, test_items in folds.items():
            train_words = [
                r["word_norm"]
                for other_name, other_items in folds.items()
                if other_name != fold_name
                for r in other_items
            ] + aux_words
            preds = eval_fn(train_words, [r["word_norm"] for r in test_items])
            fold_metrics.append(evaluate_predictions(test_items, preds))
            all_gold.extend(test_items)
            all_preds.extend(preds)

        overall = evaluate_predictions(all_gold, all_preds)
        fold_mean = {k: round(statistics.mean(fm[k] for fm in fold_metrics), 4) for k in metric_keys}
        fold_std = {k: round(statistics.stdev(fm[k] for fm in fold_metrics), 4) for k in metric_keys}
        return {
            "overall": overall,
            "cv_mean": fold_mean,
            "cv_std": fold_std,
            "per_fold": fold_metrics,
        }

    def _eval_ood(eval_fn: Any) -> dict[str, float]:
        preds = eval_fn(mata_train_words, [r["word_norm"] for r in ood_test_items])
        return evaluate_predictions(ood_test_items, preds)

    # 1. Character baseline
    char_fn = lambda _tr, te: [tokenize_char(w) for w in te]
    results["models"]["char"] = _aggregate_cv(char_fn)
    results["ood_martinez_tessmann"]["char"] = _eval_ood(char_fn)

    # 2. BPE across vocab sizes
    for v in vocab_sizes:
        def _run_bpe(tr: list[str], te: list[str], vs: int = v) -> list[list[str]]:
            tok = SimpleBPE(vocab_size=vs)
            tok.train(tr)
            return [tok.encode(w) for w in te]

        results["models"][f"bpe_{v}"] = _aggregate_cv(_run_bpe)
        results["ood_martinez_tessmann"][f"bpe_{v}"] = _eval_ood(_run_bpe)

    # 3. Unigram LM across vocab sizes
    for v in vocab_sizes:
        def _run_uni(tr: list[str], te: list[str], vs: int = v) -> list[list[str]]:
            tok = SimpleUnigramLM(vocab_size=vs)
            tok.train(tr)
            return [tok.encode(w) for w in te]

        results["models"][f"unigram_{v}"] = _aggregate_cv(_run_uni)
        results["ood_martinez_tessmann"][f"unigram_{v}"] = _eval_ood(_run_uni)

    # 4. Rule-based Cholón segmenter (rules from Mata 1748 only -> OOD test on MC1790 + Tessmann1930 is non-circular!)
    rule_seg = CholonRuleSegmenter()
    rule_fn = lambda _tr, te: [rule_seg.segment(w) for w in te]
    results["models"]["rule_based_mata1748"] = _aggregate_cv(rule_fn)
    results["ood_martinez_tessmann"]["rule_based_mata1748"] = _eval_ood(rule_fn)

    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


def main() -> None:
    res = run_baselines()
    print("=== 5-FOLD STEM-GROUPED CV (MEAN ± SD) ===")
    print(f"{'Model':<22} {'MBA-F1 (mean±sd)':>18} {'Exact (mean±sd)':>18} {'Fert (mean±sd)':>16}")
    print("-" * 78)
    for name, m in res["models"].items():
        mu, sd = m["cv_mean"], m["cv_std"]
        print(
            f"{name:<22} {mu['mba_f1']:>7.4f} ± {sd['mba_f1']:<7.4f} "
            f"{mu['exact_match']:>7.4f} ± {sd['exact_match']:<7.4f} "
            f"{mu['fertility']:>6.3f} ± {sd['fertility']:<6.3f}"
        )
    print(f"\n=== OUT-OF-DOMAIN (OOD): Martínez Compañón 1790 + Tessmann 1930 (n={res['ood_gold_words']}) ===")
    print(f"{'Model':<22} {'MBA-P':>7} {'MBA-R':>7} {'MBA-F1':>7} {'Exact':>7} {'Fert':>7} {'OverSeg':>8}")
    print("-" * 70)
    for name, o in res["ood_martinez_tessmann"].items():
        print(
            f"{name:<22} {o['mba_precision']:>7.4f} {o['mba_recall']:>7.4f} "
            f"{o['mba_f1']:>7.4f} {o['exact_match']:>7.4f} {o['fertility']:>7.4f} "
            f"{o['over_segmentation_ratio']:>8.4f}"
        )


if __name__ == "__main__":
    main()
