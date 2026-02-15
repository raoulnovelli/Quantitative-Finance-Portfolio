import yfinance as yf
import pandas as pd
import numpy as np
import scipy.optimize as sco
import scipy.cluster.hierarchy as sch
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Optional, Tuple
import time

class PortfolioOptimizer:
    """
    A professional-grade Systematic Portfolio Optimizer.
    
    Features:
    - Mean-Variance Optimization (Max Sharpe, Min Vol)
    - Hierarchical Risk Parity (HRP) using Clustering (Machine Learning)
    - Comprehensive Backtesting and Visualization
    
    Attributes:
        tickers (List[str]): List of asset tickers in the portfolio.
        start_date (str): Start date for historical data.
        end_date (str): End date for historical data.
        data (pd.DataFrame): Historical adjusted close prices.
        returns (pd.DataFrame): Daily log returns.
    """
    
    def __init__(self, tickers: List[str], start_date: str = '2018-01-01', end_date: Optional[str] = None):
        self.tickers = tickers
        self.start_date = start_date
        self.end_date = end_date if end_date else pd.Timestamp.today().strftime('%Y-%m-%d')
        self.data: Optional[pd.DataFrame] = None
        self.returns: Optional[pd.DataFrame] = None
        self.results: Dict[str, Dict] = {}

    def fetch_data(self) -> None:
        """
        Fetches historical data from yfinance with retry logic and robust error handling.
        """
        print(f"Fetching data for universe: {self.tickers}...")
        max_retries = 3
        
        for i in range(max_retries):
            try:
                raw_data = yf.download(self.tickers, start=self.start_date, end=self.end_date, progress=False, group_by='ticker', auto_adjust=False)
                
                # Reshape data to get a single DataFrame of Adj Close prices
                prices = pd.DataFrame()
                for ticker in self.tickers:
                    # Handle MultiIndex logic
                    if isinstance(raw_data.columns, pd.MultiIndex):
                        try:
                            # Try fetching Adj Close for specific ticker
                            if ticker in raw_data.columns.get_level_values(0):
                                ticker_data = raw_data[ticker]
                            else: 
                                # Fallback if structure is flipped
                                ticker_data = raw_data.xs(ticker, level=1, axis=1)
                                
                            if 'Adj Close' in ticker_data.columns:
                                prices[ticker] = ticker_data['Adj Close']
                            elif 'Close' in ticker_data.columns:
                                prices[ticker] = ticker_data['Close']
                        except KeyError:
                            print(f"Warning: Could not extract data for {ticker}")
                    else:
                        # Fallback for simple structure (rare with multiple tickers)
                        if 'Adj Close' in raw_data.columns:
                             prices = raw_data['Adj Close']
                        elif 'Close' in raw_data.columns:
                             prices = raw_data['Close']
                             
                self.data = prices.dropna()
                self.returns = np.log(self.data / self.data.shift(1)).dropna()
                print(f"Data fetched successfully. Rows: {len(self.data)}")
                break
                
            except Exception as e:
                print(f"Attempt {i+1} failed: {e}. Retrying...")
                time.sleep(2)
        
        if self.data is None or self.data.empty:
            raise ValueError("Failed to fetch data for the defined universe.")

    def optimize_mean_variance(self, risk_free_rate: float = 0.04) -> None:
        """
        Performs classic Mean-Variance Optimization (Max Sharpe & Min Volatility).
        """
        print("\nRunning Mean-Variance Optimization...")
        num_assets = len(self.tickers)
        mean_returns = self.returns.mean() * 252
        cov_matrix = self.returns.cov() * 252
        
        def portfolio_performance(weights):
            weights = np.array(weights)
            ret = np.sum(mean_returns * weights)
            vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
            return ret, vol

        def neg_sharpe(weights):
            p_ret, p_vol = portfolio_performance(weights)
            return -(p_ret - risk_free_rate) / p_vol

        def portfolio_vol(weights):
            return portfolio_performance(weights)[1]

        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
        bounds = tuple((0.0, 1.0) for _ in range(num_assets))
        init_guess = num_assets * [1. / num_assets,]

        # Max Sharpe
        opt_sharpe = sco.minimize(neg_sharpe, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)
        
        # Min Volatility
        opt_vol = sco.minimize(portfolio_vol, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)

        self.results['Max Sharpe'] = {
            'weights': dict(zip(self.tickers, np.round(opt_sharpe.x, 4))),
            'return': portfolio_performance(opt_sharpe.x)[0],
            'volatility': portfolio_performance(opt_sharpe.x)[1],
            'sharpe': -opt_sharpe.fun
        }
        
        self.results['Min Volatility'] = {
            'weights': dict(zip(self.tickers, np.round(opt_vol.x, 4))),
            'return': portfolio_performance(opt_vol.x)[0],
            'volatility': portfolio_performance(opt_vol.x)[1],
            'sharpe': (portfolio_performance(opt_vol.x)[0] - risk_free_rate) / portfolio_performance(opt_vol.x)[1]
        }
        
    def _get_quasi_diag_matrix(self, link) -> List[int]:
        """Sorts clustered items by distance (Quasi-Diagonalization)."""
        link = link.astype(int)
        sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
        num_items = link[-1, 3]
        while sort_ix.max() >= num_items:
            sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
            df0 = sort_ix[sort_ix >= num_items]
            i = df0.index
            j = df0.values - num_items
            sort_ix[i] = link[j, 0]
            df0 = pd.Series(link[j, 1], index=i + 1)
            sort_ix = pd.concat([sort_ix, df0])
            sort_ix = sort_ix.sort_index()
            sort_ix.index = range(sort_ix.shape[0])
        return sort_ix.tolist()

    def _get_cluster_var(self, cov, c_items) -> float:
        """Calculating variance per cluster."""
        cov_slice = cov.loc[c_items, c_items] # Use .loc for tickers
        w = 1 / np.diag(cov_slice) # Inverse variance weights
        w /= w.sum()
        return np.dot(np.dot(w.T, cov_slice), w)

    def _get_rec_bipart(self, cov, sort_ix) -> pd.Series:
        """Recursive Bisection for HRP weight allocation."""
        w = pd.Series(1, index=sort_ix)
        c_items = [sort_ix]
        while len(c_items) > 0:
            c_items = [i[j:k] for i in c_items for j, k in ((0, len(i) // 2), (len(i) // 2, len(i))) if len(i) > 1]
            for i in range(0, len(c_items), 2):
                c_items0 = c_items[i]
                c_items1 = c_items[i + 1]
                c_var0 = self._get_cluster_var(cov, c_items0)
                c_var1 = self._get_cluster_var(cov, c_items1)
                alpha = 1 - c_var0 / (c_var0 + c_var1)
                w[c_items0] *= alpha
                w[c_items1] *= 1 - alpha
        return w

    def optimize_hrp(self) -> None:
        """
        Implements Hierarchical Risk Parity (HRP).
        Uses Single-Linkage Clustering to allocate capital based on hierarchical correlation structure.
        """
        print("\nRunning Hierarchical Risk Parity (HRP) Optimization...")
        
        # 1. Correlation & Distances
        corr = self.returns.corr()
        cov = self.returns.cov()
        dist = np.sqrt((1 - corr) / 2)
        
        # 2. Clustering (Dendrogram)
        link = sch.linkage(sch.distance.squareform(dist), 'single')
        self.plot_dendrogram(link)
        
        # 3. Quasi-Diagonalization
        sort_ix = self._get_quasi_diag_matrix(link)
        sort_ix = corr.index[sort_ix].tolist()
        
        # 4. Recursive Bisection (Allocation)
        hrp_weights = self._get_rec_bipart(cov, sort_ix)
        hrp_weights = hrp_weights[self.tickers] # Reorder to match tickers list
        
        # Calculate stats
        mean_ret = self.returns.mean() * 252
        p_ret = np.sum(mean_ret * hrp_weights)
        p_vol = np.sqrt(np.dot(hrp_weights.T, np.dot(cov * 252, hrp_weights)))
        
        self.results['HRP'] = {
            'weights': hrp_weights.to_dict(),
            'return': p_ret,
            'volatility': p_vol,
            'sharpe': (p_ret - 0.04) / p_vol
        }

    def plot_dendrogram(self, link) -> None:
        """Plots the clustering dendrogram to show asset relationships."""
        plt.figure(figsize=(12, 7))
        sch.dendrogram(link, labels=self.returns.columns, leaf_rotation=90)
        plt.title('Hierarchical Clustering Dendrogram (Asset Correlation Structure)')
        plt.xlabel('Assets')
        plt.ylabel('Distance')
        plt.tight_layout()
        plt.savefig("portfolio_dendrogram.png")
        print("[SUCCESS] Dendrogram saved to portfolio_dendrogram.png")

    def run_backtest(self) -> None:
        """
        Didactic Backtest: Compares Cumulative Returns of Max Sharpe, Min Vol, HRP, and Equal Weight.
        """
        print("\nRunning Comparative Backtest...")
        
        # Generate Equal Weights
        num_assets = len(self.tickers)
        eq_weights = np.array([1/num_assets] * num_assets)
        
        # Calculate Cumulative Returns
        cum_ret = (1 + self.returns).cumprod()
        
        # Portfolio Curves
        portfolio_curves = pd.DataFrame(index=self.returns.index)
        
        # 1. Equal Weight
        portfolio_curves['Equal Weight'] = (1 + self.returns.dot(eq_weights)).cumprod()
        
        # 2. Max Sharpe
        w_sharpe = np.array([self.results['Max Sharpe']['weights'][t] for t in self.tickers])
        portfolio_curves['Max Sharpe'] = (1 + self.returns.dot(w_sharpe)).cumprod()
        
        # 3. Min Vol
        w_vol = np.array([self.results['Min Volatility']['weights'][t] for t in self.tickers])
        portfolio_curves['Min Volatility'] = (1 + self.returns.dot(w_vol)).cumprod()
        
        # 4. HRP
        w_hrp = np.array([self.results['HRP']['weights'][t] for t in self.tickers])
        portfolio_curves['HRP'] = (1 + self.returns.dot(w_hrp)).cumprod()
        
        # Plot
        plt.figure(figsize=(12, 8))
        for col in portfolio_curves.columns:
            plt.plot(portfolio_curves.index, portfolio_curves[col], label=col,
                     linewidth=2.5 if col == 'HRP' else 1.5)
            
        plt.title('Portfolio Strategy Comparison: HRP vs Markowitz vs Equal Weight')
        plt.ylabel('Cumulative Return (Growth of $1)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("portfolio_backtest_comparison.png")
        print("[SUCCESS] Backtest plot saved to portfolio_backtest_comparison.png")

    def print_summary(self) -> None:
        """Prints a professional summary of the results."""
        print("\n" + "="*80)
        print(" INSTITUTIONAL PORTFOLIO OPTIMIZATION REPORT")
        print("="*80)
        
        for strategy, res in self.results.items():
            print(f"\n>> Strategy: {strategy}")
            print(f"   Annual Return:     {res['return']:.2%}")
            print(f"   Annual Volatility: {res['volatility']:.2%}")
            print(f"   Sharpe Ratio:      {res['sharpe']:.2f}")
            print("   Top 3 Holdings:")
            
            # Sort weights desc
            sorted_weights = sorted(res['weights'].items(), key=lambda x: x[1], reverse=True)[:3]
            for ticker, w in sorted_weights:
                print(f"      - {ticker}: {w:.2%}")
        print("="*80)
        print("Plots generated: portfolio_dendrogram.png, portfolio_backtest_comparison.png")

if __name__ == "__main__":
    # Institutional Asset Universe (Diversified)
    universe = [
        'SPY', # US Equities
        'QQQ', # Tech / Growth
        'EEM', # Emerging Markets
        'TLT', # Long-Term Treasury (Safe Haven)
        'GLD', # Gold (Inflation Hedge)
        'VNQ', # Real Estate
        'LQD'  # Corporate Bonds
    ]
    
    print("Initializing Institutional Portfolio Optimizer...")
    optimizer = PortfolioOptimizer(universe, start_date='2018-01-01')
    optimizer.fetch_data()
    optimizer.optimize_mean_variance()
    optimizer.optimize_hrp()
    optimizer.run_backtest()
    optimizer.print_summary()
