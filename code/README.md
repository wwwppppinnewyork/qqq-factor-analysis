# Analysis code

The report uses `qqq_dataset/qqq_spy_ff_monthly_crisis.csv`. Rebuild it from the frozen raw data with `python code/01_fetch_clean.py --offline`. To download updated inputs and analyze them in a separate directory, follow the [project instructions](../README.md#reproduce-the-report).

Run in this order from the project folder (or open a script in VS Code and run its `# %%` cells):

| Script | What it does | Packages |
|---|---|---|
| `01_fetch_clean.py` | clean the bundled data and build Past24 / Crisis; `--refresh` downloads a new snapshot | pandas, numpy, yfinance (refresh only) |
| `02_eda.py` | Tables 1-3, Figures 1-5 | pandas, numpy, matplotlib |
| `03_models.py` | M1-M4, model comparison, final model summary | + statsmodels |
| `04_diagnostics.py` | residual checks, VIF, influence, Newey-West, orthogonalization, ridge trace | + statsmodels, scipy |
| `05_tests.py` | Q1-Q4 hypothesis tests | + statsmodels |
| `06_backtest.py` | 70/30 split, rolling betas, hedging backtest, all-subsets | pandas, numpy, matplotlib |
| `07_robustness.py` | drop influential months / 2000-02, Huber, Q4 with 3 state definitions (run after 04) | + statsmodels |

For Table 8, each month’s trailing 24-month market return is compared with the bottom-third cutoff from earlier trailing returns. The cutoff requires at least 36 prior observations. The table reports the number of months in each group.

`common.py` holds paths, the data loader (long csv names -> short names such as EX_QQQ, MKT, CRISIS) and helpers. Report figures (graphic1-5, from `graphic.py`) go to `output/figures`; exploratory and diagnostic plots from 02/04/06 go to `output/extra_figures`; tables go to `output/tables`.

Install the tested package versions from the project root with `python -m pip install -r requirements.txt`.
