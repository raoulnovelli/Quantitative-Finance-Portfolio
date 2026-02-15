# Institutional Options Pricing Engine

This project is a high-performance options pricing and volatility analysis engine. It provides real-time fetching of option chains and applies the **Black-Scholes-Merton** model to calculate theoretical prices and risk sensitivities (Greeks).

The engine is designed for derivatives analysis, featuring advanced visualization capabilities for Volatility Surfaces and Smiles.

## Key Features

- **Real-Time Data**: Fetches full option chains (Calls & Puts) across multiple expirations using `yfinance`.
- **Black-Scholes Pricing**: Implements the closed-form solutions for European options pricing.
- **Greeks Calculation**: Computes Delta ($\Delta$), Gamma ($\Gamma$), Theta ($\Theta$), Vega ($\nu$), and Rho ($\rho$).
- **3D Volatility Surface**: Interactive-style 3D plotting of Implied Volatility against Strike and Time to Maturity.
- **Skew/Smile Analysis**: Visualizes the volatility smile to identify market sentiment and tail risk.

## Methodology

### Black-Scholes Formula (Call Option)
$$ C = S N(d_1) - K e^{-rT} N(d_2) $$

Where:
$$ d_1 = \frac{\ln(S/K) + (r + \sigma^2/2)T}{\sigma\sqrt{T}} $$
$$ d_2 = d_1 - \sigma\sqrt{T} $$

## Usage

1. Ensure dependencies are installed:
   ```bash
   pip install -r ../requirements.txt
   ```

2. Run the pricing engine (defaults to SPY):
   ```bash
   python options_pricing_engine.py
   ```

3. **Outputs**:
   - `volatility_surface_3d.png`: 3D view of the IV surface.
   - `volatility_smile_skew.png`: IV curves across strikes.
   - `greeks_heatmap_gamma.png`: Heatmap of Gamma exposure.
   - `greeks_heatmap_delta.png`: Heatmap of Delta exposure.

## Code Functionality

- `fetch_data()`: Retrieves option chains and filters for liquidity.
- `calculate_greeks()`: Vectorized computation of option metrics.
- `plot_volatility_surface()`: 3D modeling of the volatility term structure.
- `plot_greeks_heatmap()`: Risk visualization across the option chain.
