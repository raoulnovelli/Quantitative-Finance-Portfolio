import yfinance as yf
import pandas as pd
import numpy as np
import scipy.stats as si
from datetime import datetime
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
import time
from typing import Optional, Tuple, Dict, List

class OptionsPricingEngine:
    """
    A professional-grade Options Pricing & Volatility Analysis Engine.
    
    Features:
    - Real-time Option Chain Fetching (Calls & Puts)
    - Black-Scholes Pricing & Greeks Calculation (Delta, Gamma, Vega, Theta, Rho)
    - Volatility Surface 3D Visualization
    - Volatility Smile/Skew Analysis
    - Greeks Exposure Heatmap
    
    Attributes:
        ticker (str): Underlying asset ticker.
        risk_free_rate (float): Annualized risk-free rate.
        options_data (pd.DataFrame): Fetched option chain data.
        spot_price (float): Current underlying price.
    """
    
    def __init__(self, ticker: str, risk_free_rate: float = 0.045):
        self.ticker = ticker
        self.risk_free_rate = risk_free_rate
        self.options_data: Optional[pd.DataFrame] = None
        self.spot_price: Optional[float] = None

    def fetch_data(self) -> None:
        """
        Fetches the option chain for the ticker using yfinance.
        Strategically selects expirations to build a comprehensive surface.
        """
        print(f"Fetching option chain for {self.ticker}...")
        tk = yf.Ticker(self.ticker)
        
        try:
            expirations = tk.options
        except (IndexError, TypeError):
            print(f"No options found for {self.ticker}")
            return
            
        if not expirations:
            print(f"No expirations found for {self.ticker}")
            return

        print(f"Found {len(expirations)} expiration dates. Fetching data...")
        
        # Get Stock Price
        hist = tk.history(period="1d")
        if hist.empty:
            print(f"Could not fetch spot price for {self.ticker}")
            return
        self.spot_price = hist['Close'].iloc[-1]
        print(f"Spot Price: ${self.spot_price:.2f}")

        all_options = []
        # Fetch first 6 expirations for a good surface without rate limiting
        for date in expirations[:6]:
            try:
                opt = tk.option_chain(date)
                calls = opt.calls.copy()
                calls['Type'] = 'Call'
                calls['Expiration'] = date
                
                puts = opt.puts.copy()
                puts['Type'] = 'Put'
                puts['Expiration'] = date
                
                all_options.extend([calls, puts])
                time.sleep(0.5) # Gentle rate limiting
            except Exception as e:
                print(f"Failed to fetch {date}: {e}")
                continue
                
        if not all_options:
            print("No option data fetched.")
            return
            
        self.options_data = pd.concat(all_options, ignore_index=True)
        
        # Pre-process Data
        today = datetime.now()
        self.options_data['T'] = (pd.to_datetime(self.options_data['Expiration']) - today).dt.days / 365.0
        self.options_data = self.options_data[self.options_data['T'] > 0.004] # Filter expiring today
        self.options_data['Moneyness'] = self.options_data['strike'] / self.spot_price

    def calculate_greeks(self) -> None:
        """
        Calculates Black-Scholes Price and Greeks for all fetched options.
        Vectorized implementation would be faster, but loop is clearer for educational/audit purposes.
        """
        if self.options_data is None: return
        print("Calculating Greeks (Delta, Gamma, Vega, Theta, Rho)...")
        
        greeks_list = []
        
        for _, row in self.options_data.iterrows():
            S = self.spot_price
            K = row['strike']
            T = row['T']
            r = self.risk_free_rate
            sigma = row['impliedVolatility']
            flag = row['Type']
            
            # Simple BS implementation
            if sigma <= 0 or T <= 0:
                greeks_list.append({'BS_Price': 0, 'Delta': 0, 'Gamma': 0, 'Vega': 0, 'Theta': 0, 'Rho': 0})
                continue

            d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
            d2 = d1 - sigma * np.sqrt(T)
            
            if flag == 'Call':
                price = S * si.norm.cdf(d1) - K * np.exp(-r * T) * si.norm.cdf(d2)
                delta = si.norm.cdf(d1)
                rho = K * T * np.exp(-r * T) * si.norm.cdf(d2)
                theta = (-S * si.norm.pdf(d1) * sigma / (2 * np.sqrt(T)) 
                         - r * K * np.exp(-r * T) * si.norm.cdf(d2)) / 365
            else: # Put
                price = K * np.exp(-r * T) * si.norm.cdf(-d2) - S * si.norm.cdf(-d1)
                delta = si.norm.cdf(d1) - 1
                rho = -K * T * np.exp(-r * T) * si.norm.cdf(-d2)
                theta = (-S * si.norm.pdf(d1) * sigma / (2 * np.sqrt(T)) 
                         + r * K * np.exp(-r * T) * si.norm.cdf(-d2)) / 365
                
            gamma = si.norm.pdf(d1) / (S * sigma * np.sqrt(T))
            vega = S * si.norm.pdf(d1) * np.sqrt(T) / 100
            
            greeks_list.append({
                'BS_Price': price,
                'Delta': delta,
                'Gamma': gamma,
                'Vega': vega,
                'Theta': theta,
                'Rho': rho
            })
            
        greeks_df = pd.DataFrame(greeks_list)
        self.options_data = pd.concat([self.options_data.reset_index(drop=True), greeks_df], axis=1)

    def plot_volatility_surface(self) -> None:
        """Plots the 3D Implied Volatility Surface for Calls."""
        if self.options_data is None: return
        
        # Filter for Calls and reasonable OTM/ITM/IV range
        df = self.options_data[
            (self.options_data['Type'] == 'Call') &
            (self.options_data['impliedVolatility'] > 0.05) &
            (self.options_data['impliedVolatility'] < 1.5) &
            (self.options_data['Moneyness'] > 0.7) &
            (self.options_data['Moneyness'] < 1.3)
        ]
        
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        ax.plot_trisurf(df['strike'], df['T'], df['impliedVolatility'], cmap='viridis', edgecolor='none')
        
        ax.set_xlabel('Strike Price')
        ax.set_ylabel('Time to Maturity (Years)')
        ax.set_zlabel('Implied Volatility')
        ax.set_title(f'Volatility Surface for {self.ticker} (Calls)')
        plt.tight_layout()
        plt.savefig("volatility_surface_3d.png")
        print("[SUCCESS] Volatility Surface saved to volatility_surface_3d.png")

    def plot_volatility_smile(self) -> None:
        """Plots the Volatility Smile (IV vs Strike) for different maturities."""
        if self.options_data is None: return
        
        df = self.options_data[
            (self.options_data['Type'] == 'Call') &
            (self.options_data['impliedVolatility'] > 0.01)
        ]
        
        expiries = df['Expiration'].unique()
        # Pick 3 expirations: Near-term, Medium-term, Long-term
        selected_expiries = [expiries[0], expiries[len(expiries)//2], expiries[-1]] if len(expiries) > 2 else expiries
        
        plt.figure(figsize=(10, 6))
        for exp in selected_expiries:
            subset = df[df['Expiration'] == exp].sort_values('strike')
            plt.plot(subset['strike'], subset['impliedVolatility'], marker='o', markersize=3, label=f'Exp: {exp}')
            
        plt.axvline(self.spot_price, color='black', linestyle='--', label='Spot Price')
        plt.title(f'Volatility Smile/Skew for {self.ticker}')
        plt.xlabel('Strike Price')
        plt.ylabel('Implied Volatility')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("volatility_smile_skew.png")
        print("[SUCCESS] Volatility Smile saved to volatility_smile_skew.png")

    def plot_greeks_heatmap(self, greek: str = 'Gamma') -> None:
        """Generates a Heatmap for a specific Greek (Strike vs Expiry)."""
        if self.options_data is None: return
        
        # Pivot table for heatmap
        df = self.options_data[self.options_data['Type'] == 'Call']
        pivot = df.pivot_table(index='Expiration', columns='strike', values=greek)
        
        # Filter sparse columns (keep ATM range)
        atm_strike = self.options_data.iloc[(self.options_data['strike'] - self.spot_price).abs().argsort()[:1]]['strike'].values[0]
        lower_bound = atm_strike * 0.8
        upper_bound = atm_strike * 1.2
        pivot = pivot.loc[:, (pivot.columns >= lower_bound) & (pivot.columns <= upper_bound)]
        
        plt.figure(figsize=(12, 6))
        sns.heatmap(pivot, cmap='inferno', annot=False)
        plt.title(f'{greek} Exposure Heatmap (Calls) - {self.ticker}')
        plt.ylabel('Expiration Date')
        plt.xlabel('Strike Price')
        plt.tight_layout()
        plt.savefig(f"greeks_heatmap_{greek.lower()}.png")
        print(f"[SUCCESS] {greek} Heatmap saved to greeks_heatmap_{greek.lower()}.png")

if __name__ == "__main__":
    print("Initializing Institutional Options Pricing Engine...")
    # Using SPY as it has a rich option chain
    engine = OptionsPricingEngine('SPY')
    engine.fetch_data()
    engine.calculate_greeks()
    engine.plot_volatility_surface()
    engine.plot_volatility_smile()
    engine.plot_greeks_heatmap('Gamma')
    engine.plot_greeks_heatmap('Delta')

