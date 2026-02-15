# Quantitative Finance Projects

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

## Overview

This repository contains a collection of professional-grade quantitative finance projects implemented in Python. These modules demonstrate advanced concepts in risk management, derivatives pricing, and portfolio optimization, utilizing rigorous statistical methods and financial theory.

The projects are designed to be modular, scalable, and illustrative of industry-standard quantitative workflows.

## Projects

### 1. [Multi-Factor Risk Model](./multi_factor_risk_model)
A sophisticated implementation of the **Fama-French 3-Factor Model** (expanded to Carhart 4-Factor) to decompose asset returns into systematic risk factors (Market, Size, Value, Momentum) and idiosyncratic alpha.
- **Key Features**: Automated data fetching from Kenneth French's library, Rolling OLS regression, Risk Decomposition.

### 2. [Options Pricing Engine](./options_pricing_engine)
An institutional-grade options analysis tool capable of real-time pricing and volatility surface construction.
- **Key Features**: **Black-Scholes** pricing, Greeks calculation (Delta, Gamma, Vega, Theta, Rho), 3D Volatility Surface rendering, Volatility Smile/Skew analysis.

### 3. [Portfolio Optimizer](./portfolio_optimizer)
A systematic portfolio allocation engine implementing modern portfolio theory and machine learning-based approaches.
- **Key Features**: Mean-Variance Optimization (Max Sharpe, Min Volatility), **Hierarchical Risk Parity (HRP)** using clustering algorithms, Comparative Backtesting.

## Installation

To set up the environment for these projects, it is recommended to use a virtual environment.

```bash
# Clone the repository
git clone https://github.com/yourusername/Finance_Projects_CV.git
cd Finance_Projects_CV

# Create a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

Each project is self-contained in its respective directory. Please refer to the `README.md` within each project folder for specific usage instructions and examples.

## Technologies

- **Core**: `numpy`, `pandas`, `scipy`
- **Data**: `yfinance`, `requests`
- **Statistics**: `statsmodels`
- **Visualization**: `matplotlib`, `seaborn`

---
*Disclaimer: These projects are for educational and research purposes only. They do not constitute financial advice.*
