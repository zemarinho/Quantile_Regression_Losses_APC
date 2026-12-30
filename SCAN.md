# Source Code Review

**Review date:** 2026-12-30  
**Scope:** Tracked Python source files  
**Outcome:** The core design is understandable, but the issues below are worth addressing. No source code was changed as part of this review.

Syntax parsing passed for all 13 tracked `.py` files. No automated test suite was found.

## Highest-priority findings

1. **Metric functions can silently accept mismatched array lengths.** Interval and crossing calculations rely on NumPy operations without checking that inputs have equal lengths. Length-one arrays can broadcast against longer arrays and produce plausible but incorrect metrics. Validate equal, non-empty inputs in the shared helper in [`src/evaluation.py`](src/evaluation.py#L16).
2. **QRF prediction needs to validate `chunk_size`.** In [`src/models.py`](src/models.py#L187), zero raises an unhelpful `range()` error; a negative value skips the loop and returns uninitialized output arrays. Reject values less than 1.
3. **The split helper checks lengths, but not feature/target index alignment.** Same-length `X` and `y` with different row order can be split positionally and pair the wrong labels with features. Enforce matching indexes or explicitly align them in [`src/preprocessing.py`](src/preprocessing.py#L20).

## Methodology and reliability

- **The fixed random split can put duplicate feature records on both sides.** [`src/analysis.py`](src/analysis.py#L324) separately counts feature-identical rows with different targets, but its split-leakage check covers only exact full-row duplicates. Consider a feature-grouped split or report a grouped-split sensitivity result.
- **`fit_time_s` is mislabeled.** In [`src/tuning.py`](src/tuning.py#L70), the timer wraps the entire grid search (all candidates and folds), not just fitting the selected model. Rename it to tuning/search duration, or measure final-fit time separately.
- **Dataset fallback errors are swallowed.** [`src/data.py`](src/data.py#L124) catches broad `Exception`s and silently switches sources. Narrow the exceptions and make fallback use visible; otherwise API/schema problems can be mistaken for an ordinary network failure.
- **Dependencies only have lower bounds.** [`requirements.txt`](requirements.txt) permits future versions, which weakens reproducibility for a results-oriented project. Pin or lock the versions used to generate the reported results.

## Repository cleanup

- The tracked [`src/processing.py`](src/processing.py) is empty and appears unused; remove it if it is not a planned module.
- Tracked generated artifacts should generally be removed: the checkpoint scripts in [`src/.ipynb_checkpoints/`](src/.ipynb_checkpoints/) and Python bytecode in [`src/__pycache__/`](src/__pycache__/). Add ignore rules so they do not return.

## Summary

No obvious malicious or unrelated executable source file was found. The most important fixes are the metric length checks and QRF `chunk_size` guard; the remaining findings concern evaluation rigor, diagnostics, reproducibility, and repository hygiene.
