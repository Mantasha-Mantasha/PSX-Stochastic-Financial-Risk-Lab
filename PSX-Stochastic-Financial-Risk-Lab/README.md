# PSX Stochastic Financial Risk Lab

A public Streamlit application for exploring historical PSX fertilizer-company prices, stochastic stock-price scenarios, portfolio construction and model-based risk measures.

## Included default companies
- FFC — Fauji Fertilizer Company
- EFERT — Engro Fertilizers
- FATIMA — Fatima Fertilizer
- AGL — Agritech Limited

The default dataset is included in `data/` so the hosted app can load it automatically. Because this repository is intended to be public, anyone can inspect and download the included dataset. Confirm the data provider's attribution and redistribution terms before publishing it. If permission is not clear, remove the files in `data/` and use the custom CSV upload mode instead.

## Features
- Default four-company dataset and custom CSV upload mode
- Date/price validation, duplicate removal and common-date alignment
- Daily log returns, annualized drift and volatility
- Correlation matrix
- Correlated Geometric Brownian Motion using Cholesky decomposition
- Monte Carlo simulation
- Adjustable portfolio weights and initial investment
- Value at Risk (VaR) and Expected Shortfall (ES)
- PDF analysis/progress report
- Downloadable ZIP of processed data, returns, terminal scenarios and summary

## Run locally
Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository.
2. Upload the contents of this folder (not the outer ZIP file).
3. Ensure `app.py`, `requirements.txt`, and the `data/` folder are at the repository root.
4. Open https://share.streamlit.io/ and sign in with GitHub.
5. Choose the repository, branch, and `app.py`.
6. Deploy.

## Custom CSV upload format
Upload one CSV per company, or a combined long-format CSV. Each CSV must contain:
- A date column (`date` or `Date`)
- A closing price column (`close_adjusted`, `adjusted_close`, `adj_close`, or `close`)

Optional columns:
- `open`, `high`, `low`, `volume`
- `company`, `ticker`, or `symbol`

If no company/ticker column exists, the uploaded filename (without `.csv`) becomes the company ticker. For multiple companies in one file, include a company/ticker column.

## Data processing
- Daily returns are calculated as `ln(Pt/Pt-1)`.
- Annualization uses 252 trading days.
- Annual drift estimate: `252 * mean(daily log return) + 0.5 * annualized volatility^2`.
- GBM: `dS = mu*S*dt + sigma*S*dW`.
- Correlated random innovations are generated from the historical return correlation matrix.
- VaR is reported as a positive loss estimate at the selected confidence level; Expected Shortfall is the average loss in the tail beyond VaR.

## Privacy and data handling
- Uploaded CSV files are processed in the active app session. The app code does not intentionally write uploaded CSV files to disk or commit them to GitHub.
- The app does not implement user accounts, private workspaces, or a data-retention guarantee. Do not upload confidential or personally identifiable data.
- The public default dataset is part of the repository and is publicly downloadable.
- Public Streamlit applications can be accessed by anyone with the app URL.

## Important limitations
GBM assumes constant drift and volatility and normally distributed log-return innovations. It does not fully model jumps, regime changes, liquidity, transaction costs, taxes or all corporate actions. Simulations are hypothetical scenarios, not guaranteed forecasts or investment recommendations. Historical estimates are not a promise of future performance.

## Suggested academic extensions
- Compare GBM scenarios with historical bootstrap simulation.
- Add stress scenarios and sensitivity analysis.
- Compare parametric VaR with historical VaR.
- Discuss model risk and limitations in the final presentation.
