# Portfolio Optimizer (HRP & Mean-Variance)

This project implements a comprehensive portfolio optimization framework comparing classical **Markowitz Mean-Variance Optimization** with modern **Hierarchical Risk Parity (HRP)**.

The engine uses machine learning (clustering) to address the instability issues of traditional optimization methods, offering a robust alternative for asset allocation.

## Key Features

- **Efficient Frontier Analysis**: Calculates Max Sharpe Ratio and Minimum Volatility portfolios.
- **Hierarchical Risk Parity (HRP)**: Implements the HRP algorithm using single-linkage clustering and recursive bisection.
- **Dendrogram Visualization**: Plots the hierarchical correlation structure of the asset universe.
- **Backtesting Engine**: Simulates portfolio performance (Cumulative Returns) against an Equal-Weight benchmark.

## Methodology

### Mean-Variance Optimization
traditional optimization solving for weights $w$ that minimize portfolio variance $\sigma_p^2 = w^T \Sigma w$ subject to return constraints.

### Hierarchical Risk Parity (HRP)
HRP constructs a diversified portfolio by:
1. **Tree Clustering**: Grouping assets based on correlation distance.
2. **Quasi-Diagonalization**: Reordering the covariance matrix.
3. **Recursive Bisection**: Allocating capital inversely proportional to cluster variance.

## Usage

1. Ensure dependencies are installed:
   ```bash
   pip install -r ../requirements.txt
   ```

2. Run the optimizer (defaults to a diversified ETF universe):
   ```bash
   python portfolio_optimizer.py
   ```

3. **Outputs**:
   - Console: Performance metrics (Sharpe Ratio, Volatility, Annual Return) and Top Holdings.
   - Images: `portfolio_dendrogram.png`, `portfolio_backtest_comparison.png`.

## Code Functionality

- `optimize_mean_variance()`: Solves the quadratic programming problem using `scipy.optimize`.
- `optimize_hrp()`: Executes the 3-step HRP algorithm.
- `plot_dendrogram()`: Visualizes asset clusters.
- `run_backtest()`: Historical simulation of strategy performance.
