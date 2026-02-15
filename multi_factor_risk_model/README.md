# Multi-Factor Risk Model (Fama-French / Carhart)

This project implements a professional-grade risk decomposition model based on the **Fama-French 3-Factor Model**, extended with the **Momentum** factor (Carhart 4-Factor Model).

The model quantifies the exposure of a given asset to systematic risk factors, separating market-driven volatility from idiosyncratic (company-specific) risk.

## Key Features

- **Automated Data Feed**: Fetches factor data directly from [Kenneth French's Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).
- **Static & Rolling Analysis**: Performs both full-history OLS regression and rolling window regression (default: 36 months) to track factor exposure stability over time.
- **Risk Decomposition**: Calculates Total Volatility, Systematic Volatility (R²), and Idiosyncratic Volatility.
- **Visualization**: Generates charts for cumulative factor contribution and rolling betas.

## Methodology

The model estimates the following regression:

$$ R_i - R_f = \alpha + \beta_{Mkt}(R_m - R_f) + \beta_{SMB}SMB + \beta_{HML}HML + \beta_{Mom}Mom + \epsilon $$

Where:
- $R_i$: Asset return
- $R_f$: Risk-free rate
- $R_m - R_f$: Market Risk Premium
- $SMB$: Small Minus Big (Size Factor)
- $HML$: High Minus Low (Value Factor)
- $Mom$: Momentum Factor

## Usage

1. Ensure dependencies are installed:
   ```bash
   pip install -r ../requirements.txt
   ```

2. Run the analysis script (defaults to AAPL):
   ```bash
   python multi_factor_risk_model.py
   ```

3. **Outputs**:
   - Console: Regression summary and risk decomposition metrics.
   - Images: `carhart_4_factor_output.png`, `carhart_rolling_risk_output.png`.

## Code Functionality

- `fetch_fama_french_factors()`: Retrieves and parses ZIP files from Dartmouth.
- `fetch_stock_returns()`: Gets adjusted close prices via `yfinance`.
- `align_data()`: Merges datasets on monthly frequency.
- `calculate_risk_decomposition()`: Computes variance explained by model vs residuals.
- `run_rolling_regression()`: Time-series analysis of factor loadings.
