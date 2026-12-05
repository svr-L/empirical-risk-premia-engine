# v0.14 empirical publication audit

5 December 2026. This is a publication-only consolidation of the previously delivered ERP v0.14.0, now with the author's executed Colab evidence.

- All 20 Python modules in `src/erp/` are byte-identical to the delivered v0.14 ZIP. No estimator, portfolio, forecast, parameter or trading rule was altered.
- Both executed notebooks validate under nbformat and have no analytical error outputs. Interactive Colab MIME entries and transient metadata were removed; the original hashes and published hashes are recorded in `results/v014/evidence/manifest.json`.
- 38 source export files are exact-byte copies from the two author-supplied result archives. Their hashes, member paths and complete archive hashes are recorded in the manifest. Five derived tables and eight figures are generated from these checked exports.
- Offline fast regression: **82 passed** during publication. The 8 historical Rates tests and 1 full-grid test passed in the previous v0.14 technical validation; they were not repeated during this documentation-only packaging. See [technical validation](validation-v014.md).
- Historical v0.13 / v0.2.5 reports and notebooks are retained; they are not current performance claims.
- No new market-data run occurred during publication. The public reports reproduce from archived score/inference exports, not from all raw asset/forecast observations. The two complete original ZIPs are retained separately by the author. Remote GitHub Actions has not yet been executed for this packaging.
