import yfinance as yf
import pandas as pd
import requests
import io
import zipfile
import datetime
import time
import statsmodels.api as sm
import matplotlib.pyplot as plt
from typing import Optional, Tuple, List

class MultiFactorModel:
    """
    A professional-grade implementation of the Fama-French 3-Factor Risk Model.
    
    Attributes:
        ticker (str): The stock ticker symbol to analyze.
        start_date (str): Start date for data analysis (YYYY-MM-DD).
        end_date (str): End date for data analysis (YYYY-MM-DD).
        factors (pd.DataFrame): Fama-French factor data.
        stock_returns (pd.Series): Monthly stock returns.
        results (statsmodels.regression.linear_model.RegressionResultsWrapper): OLS regression results.
    """
    
    def __init__(self, ticker: str, start_date: str = '2019-01-01', end_date: Optional[str] = None):
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date if end_date else datetime.datetime.now().strftime('%Y-%m-%d')
        self.momentum: Optional[pd.DataFrame] = None

    def fetch_fama_french_factors(self) -> None:
        """
        Fetches Fama-French 3 Factors from Kenneth French's data library via direct URL.
        """
        print("Fetching Fama-French 3-Factor data...")
        url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip"
        self.factors = self._fetch_kenneth_french_data(url, ["Mkt-RF", "SMB", "HML", "RF"])

    def fetch_momentum_factor(self) -> None:
        """
        Fetches Momentum Factor (Mom) from Kenneth French's data library.
        """
        print("Fetching Momentum Factor data...")
        url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip"
        self.momentum = self._fetch_kenneth_french_data(url, ["Mom"])

    def _fetch_kenneth_french_data(self, url: str, columns: List[str]) -> Optional[pd.DataFrame]:
        """Helper to fetch and parse Kenneth French CSV zips."""
        try:
            response = requests.get(url)
            response.raise_for_status()
            
            with zipfile.ZipFile(io.BytesIO(response.content)) as z:
                # Find the correct file in the zip
                file_list = z.namelist()
                csv_file = [f for f in file_list if f.lower().endswith('.csv') or f.lower().endswith('.txt')][0]
                
                with z.open(csv_file) as f:
                    lines = f.readlines()
                    # Find start of monthly data (skipping header text)
                    start_row = 0
                    for i, line in enumerate(lines):
                        line_str = line.decode('utf-8')
                        if "192701" in line_str or "192607" in line_str:
                             # Check if it looks like a data row
                             parts = line_str.split(',')
                             if len(parts) > 1:
                                 start_row = i
                                 break
                    
                    if start_row == 0:
                         # Fallback search for header
                         for i, line in enumerate(lines):
                            if columns[0] in line.decode('utf-8'):
                                start_row = i + 1
                                break

                    data_str = "".join([line.decode('utf-8') for line in lines[start_row:]])
                    from io import StringIO
                    df = pd.read_csv(StringIO(data_str), index_col=0, header=None)
                    
                    # Cleanup: stop at annual data
                    if ' Annual Factors: January-December ' in df.index:
                        df = df.iloc[:df.index.get_loc(' Annual Factors: January-December ')]
                    
                    # Filter out any non-numeric rows
                    df = df[pd.to_numeric(df.index, errors='coerce').notnull()]

            # Filter valid monthly rows (YYYYMM = 6 digits)
            # This handles the case where "Annual Factors" text is different or missing
            # and prevents parsing "1927" (annual) as a date.
            df = df[df.index.astype(str).str.strip().str.len() == 6]

            # Index is YYYYMM
            df.index = pd.to_datetime(df.index.astype(str).str.strip(), format='%Y%m')
            df.index = df.index + pd.offsets.MonthEnd(0)
            
            # Convert to decimal
            df = df.astype(float) / 100.0
            
            # Rename columns if valid
            if len(df.columns) == len(columns):
                df.columns = columns
            
            # Filter by date
            df = df[(df.index >= self.start_date) & (df.index <= self.end_date)]
            return df
            
        except Exception as e:
            print(f"Error fetching data from {url}: {e}")
            return None

    def fetch_stock_returns(self) -> None:
        """
        Fetches monthly adjusted close prices using yfinance with retry logic.
        """
        print(f"Fetching data for {self.ticker}...")
        stock_data = pd.DataFrame()
        max_retries = 5
        
        for i in range(max_retries):
            try:
                stock_data = yf.download(self.ticker, start=self.start_date, end=self.end_date, progress=False, auto_adjust=False)
                if not stock_data.empty:
                    break
                time.sleep(1)
            except Exception:
                time.sleep(1)
        
        if stock_data.empty:
            print(f"No data for {self.ticker}")
            self.stock_returns = None
            return
            
        # Handle MultiIndex / Adj Close
        try:
            if isinstance(stock_data.columns, pd.MultiIndex):
                try:
                    prices = stock_data.xs('Adj Close', level=0, axis=1)
                except KeyError:
                    prices = stock_data.xs('Close', level=0, axis=1)
                prices = prices.iloc[:, 0] if isinstance(prices, pd.DataFrame) else prices
            else:
                prices = stock_data['Adj Close'] if 'Adj Close' in stock_data.columns else stock_data['Close']
        except Exception:
             # Last resort
             prices = stock_data.iloc[:, 0]

        prices = prices.resample('ME').last()
        self.stock_returns = prices.pct_change().dropna()
        self.stock_returns.name = self.ticker

    def align_data(self) -> bool:
        """Aligns stock returns, 3-factors, and Momentum."""
        if self.factors is None or self.stock_returns is None or self.momentum is None:
            return False
            
        # Align indices
        self.stock_returns.index = self.stock_returns.index.to_period('M').to_timestamp('M')
        self.factors.index = self.factors.index.to_period('M').to_timestamp('M')
        self.momentum.index = self.momentum.index.to_period('M').to_timestamp('M')
        
        # Merge all
        self.merged_data = pd.concat([self.stock_returns, self.factors, self.momentum], axis=1).dropna()
        
        if self.merged_data.empty:
            print("Error: No overlapping data.")
            return False
            
        self.merged_data['Excess_Ret'] = self.merged_data[self.ticker] - self.merged_data['RF']
        return True

    def run_static_regression(self) -> None:
        """Runs OLS regression with Carhart 4-Factor Model."""
        if self.merged_data is None: return

        X = self.merged_data[['Mkt-RF', 'SMB', 'HML', 'Mom']]
        X = sm.add_constant(X)
        y = self.merged_data['Excess_Ret']
        
        self.model = sm.OLS(y, X).fit()
        
        print("\n" + "="*70)
        print(f" Carhart 4-Factor Model (Market, Size, Value, Momentum) for {self.ticker}")
        print("="*70)
        print(self.model.summary())
        
        # Visualize Contribution
        betas = self.model.params
        data = self.merged_data
        
        contribs = pd.DataFrame({
            'Market': data['Mkt-RF'] * betas['Mkt-RF'],
            'Size (SMB)': data['SMB'] * betas['SMB'],
            'Value (HML)': data['HML'] * betas['HML'],
            'Momentum (Mom)': data['Mom'] * betas['Mom'],
            'Alpha': betas['const']
        })
        
        cum_contrib = (1 + contribs).cumprod() - 1
        
        plt.figure(figsize=(12, 6))
        for col in cum_contrib.columns:
            plt.plot(cum_contrib.index, cum_contrib[col], label=col)
            
        plt.title(f'Cumulative 4-Factor Return Contribution for {self.ticker}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("carhart_4_factor_output.png")
        print("[SUCCESS] Static analysis plot saved to carhart_4_factor_output.png")
        
        self.calculate_risk_decomposition()

    def calculate_risk_decomposition(self):
        """Calculates Systematic vs Idiosyncratic Risk."""
        if self.model is None: return
        
        # Total Variance of the stock (Excess Returns)
        total_risk = self.merged_data['Excess_Ret'].var()
        
        # Systematic Variance (Explained by Model)
        # Var(Predictions)
        predictions = self.model.predict() 
        systematic_risk = predictions.var()
        
        # Idiosyncratic Variance (Residuals)
        idiosyncratic_risk = self.model.resid.var()
        
        # R-Squared is literally Systematic / Total
        r2 = self.model.rsquared
        
        print("\n" + "-"*40)
        print(" ADVANCED RISK DECOMPOSITION")
        print("-" * 40)
        print(f"Total Volatility (Ann.):       {(total_risk**0.5 * (12**0.5)):.2%}")
        print(f"Systematic Volatility (Ann.):  {(systematic_risk**0.5 * (12**0.5)):.2%} (Market/Factor Driven)")
        print(f"Idiosyncratic Volatility:      {(idiosyncratic_risk**0.5 * (12**0.5)):.2%} (Company Specific)")
        print(f"Systematic Risk Ratio (R²):    {r2:.2%} (Diversity won't help here)")
        print("-" * 40)

    def run_rolling_regression(self, window_months: int = 36) -> None:
        """Rolling OLS with 4 Factors."""
        if self.merged_data is None: return
            
        print(f"\nRunning Rolling 4-Factor Regression ({window_months}M Window)...")
        
        rolling_res = {'Date': [], 'Alpha': [], 'Mkt-RF': [], 'SMB': [], 'HML': [], 'Mom': []}
        data = self.merged_data
        
        for i in range(window_months, len(data)):
            win = data.iloc[i-window_months:i]
            if len(win) < window_months: continue
            
            y = win['Excess_Ret']
            X = sm.add_constant(win[['Mkt-RF', 'SMB', 'HML', 'Mom']])
            try:
                res = sm.OLS(y, X).fit()
                rolling_res['Date'].append(data.index[i])
                rolling_res['Alpha'].append(res.params['const'] * 12)
                rolling_res['Mkt-RF'].append(res.params['Mkt-RF'])
                rolling_res['SMB'].append(res.params['SMB'])
                rolling_res['HML'].append(res.params['HML'])
                rolling_res['Mom'].append(res.params['Mom'])
            except: continue
                
        res_df = pd.DataFrame(rolling_res).set_index('Date')
        
        # Plot 5 subplots (Alpha + 4 Factors)
        plt.figure(figsize=(15, 12))
        factors = [
            ('Alpha', 'green', 'Ann. Alpha'),
            ('Mkt-RF', 'blue', 'Market Beta'),
            ('SMB', 'orange', 'Size (SMB)'),
            ('HML', 'red', 'Value (HML)'),
            ('Mom', 'purple', 'Momentum (Mom)')
        ]
        
        for i, (col, color, title) in enumerate(factors, 1):
            plt.subplot(3, 2, i)
            plt.plot(res_df.index, res_df[col], color=color)
            plt.title(f"Rolling {title}")
            plt.axhline(0 if col != 'Mkt-RF' else 1, color='black', linestyle='--', lw=0.8)
            plt.grid(True, alpha=0.3)
            
        plt.tight_layout()
        plt.savefig("carhart_rolling_risk_output.png")
        print("[SUCCESS] Rolling analysis saved to carhart_rolling_risk_output.png")

    def run_analysis(self) -> None:
        self.fetch_fama_french_factors()
        self.fetch_momentum_factor()
        self.fetch_stock_returns()
        if self.align_data():
            self.run_static_regression()
            self.run_rolling_regression()


if __name__ == "__main__":
    ticker = 'AAPL'
    print(f"Initializing Professional Risk Model for {ticker}...")
    model = MultiFactorModel(ticker, start_date='2015-01-01')
    model.run_analysis()
