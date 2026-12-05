# ERP v0.14.0 validation — 5 December 2026

- Fast regression: **82 passed** (including seven new tests).
- Historical Rates v0.8 port and v0.9: **8 passed**.
- Full five-family Rates grid: **1 passed**.
- **Total: 91 passed**, three separate test runs with single-thread BLAS.
- All four checked-out notebooks and two embedded portable notebooks validated against nbformat, all code cells compiled; both embedded notebooks actually extracted and imported ERP 0.14.0.
- New tests cover LP centered-PCA equality and mean-pricing objective, profiled SDF GMM rank/J and refit inference, strict common calendars and perturbation invariance, P/Q recursion and arithmetic return forecasts, constant-risk-price restriction, bond RP gross exposures and timing, original MacroAnchor panel hash and curve future-data perturbation invariance, and matched FB/affine comparisons.
- MacroAnchor source functions extracted verbatim from original source, exact reference panel bytes hash verified; test of bridge uses actual frozen macro series and a synthetic yield curve. It is not a new real zero-curve result.
- Historical executed evidence and provenance unchanged. At the original technical-validation stage no new market numbers were asserted; the subsequent author-executed runs are documented in [v0.14 empirical results](../results/v014/README.md).

Commands (from root):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PYTHONPATH=src pytest -q --ignore=tests/test_rates_full_grid_short.py --ignore=tests/test_rates_v08_port.py --ignore=tests/test_rates_v09.py
PYTHONPATH=src pytest -q tests/test_rates_v08_port.py tests/test_rates_v09.py
PYTHONPATH=src pytest -q tests/test_rates_full_grid_short.py
python scripts/build_v014_notebooks.py
python scripts/build_results.py
```

Live provider downloads failed in the packaging environment. At the original packaging stage, the Equity and Rates notebooks had not yet been run on real data. They were subsequently completed in Colab by the author; test outcomes remain offline functional/regression evidence, not empirical significance. Full published analytical RP-PCA/Giglio–Xiu inference and stock-level independent validation remain incomplete.
