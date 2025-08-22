import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def get_stock_image_url(category):
    """Get stock image URL based on category"""
    image_urls = {
        "business_finance_analytics": "https://pixabay.com/get/ga216af68b5210dc37b75eedbf909f23137b4a0741659c2b5489db25975f22a4e4042884d6302fb1bf47a8f0995934669496348b4cea3c59b1a92fe1193bf4761_1280.jpg",
        "credit_score_dashboard": "https://pixabay.com/get/g3493dbd4240860bea0a1ce040de27286a0aaa9845812a310e5d0805dba48b58ca8c8a39464d48a3c017ecfacd7df6d5dd39c5d738eb821a99f9548f91528143e_1280.jpg",
        "financial_data_visualization": "https://pixabay.com/get/gbfeaddffb90e2a32f08e9926f17bfe0cf792a225ff6b84e0989f3fd78c6fa1e229d50cda855cdd5060941af3bb9a988d9b4a975eb1a4b01de63bbd08c444b317_1280.jpg"
    }
    
    return image_urls.get(category, image_urls["credit_score_dashboard"])

def format_currency(amount):
    """Format number as currency"""
    if amount >= 1e9:
        return f"${amount/1e9:.2f}B"
    elif amount >= 1e6:
        return f"${amount/1e6:.2f}M"
    elif amount >= 1e3:
        return f"${amount/1e3:.2f}K"
    else:
        return f"${amount:.2f}"

def calculate_rsi(prices, window=14):
    """Calculate Relative Strength Index (RSI)"""
    try:
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    except:
        return pd.Series([50] * len(prices), index=prices.index)

def get_volatility(prices, window=30):
    """Calculate rolling volatility (annualized)"""
    try:
        returns = prices.pct_change()
        volatility = returns.rolling(window=window).std() * np.sqrt(252)
        return volatility
    except:
        return pd.Series([0.2] * len(prices), index=prices.index)

def calculate_moving_average(prices, window):
    """Calculate simple moving average"""
    try:
        return prices.rolling(window=window).mean()
    except:
        return prices

def get_support_resistance(prices, window=20):
    """Identify support and resistance levels"""
    try:
        rolling_max = prices.rolling(window=window).max()
        rolling_min = prices.rolling(window=window).min()
        
        resistance = rolling_max.iloc[-1]
        support = rolling_min.iloc[-1]
        
        return support, resistance
    except:
        current_price = prices.iloc[-1] if len(prices) > 0 else 100
        return current_price * 0.95, current_price * 1.05

def calculate_bollinger_bands(prices, window=20, num_std=2):
    """Calculate Bollinger Bands"""
    try:
        rolling_mean = prices.rolling(window=window).mean()
        rolling_std = prices.rolling(window=window).std()
        
        upper_band = rolling_mean + (rolling_std * num_std)
        lower_band = rolling_mean - (rolling_std * num_std)
        
        return lower_band, rolling_mean, upper_band
    except:
        # Return simple bands based on current price
        current_price = prices.iloc[-1] if len(prices) > 0 else 100
        return (
            pd.Series([current_price * 0.9] * len(prices), index=prices.index),
            pd.Series([current_price] * len(prices), index=prices.index),
            pd.Series([current_price * 1.1] * len(prices), index=prices.index)
        )

def normalize_score(value, min_val, max_val, target_min=0, target_max=100):
    """Normalize a value to a target range"""
    try:
        if max_val == min_val:
            return target_min + (target_max - target_min) / 2
        
        normalized = (value - min_val) / (max_val - min_val)
        return target_min + normalized * (target_max - target_min)
    except:
        return 50  # Default middle value

def get_sentiment_color(sentiment_score):
    """Get color code based on sentiment score"""
    if sentiment_score > 0.1:
        return "#28a745"  # Green for positive
    elif sentiment_score < -0.1:
        return "#dc3545"  # Red for negative
    else:
        return "#ffc107"  # Yellow for neutral

def format_percentage(value, decimals=2):
    """Format value as percentage"""
    try:
        return f"{value:.{decimals}f}%"
    except:
        return "0.00%"

def get_risk_level(volatility):
    """Determine risk level based on volatility"""
    if volatility < 0.15:
        return "Low Risk", "#28a745"
    elif volatility < 0.30:
        return "Moderate Risk", "#ffc107"
    else:
        return "High Risk", "#dc3545"

def calculate_sharpe_ratio(returns, risk_free_rate=0.02):
    """Calculate Sharpe ratio"""
    try:
        excess_returns = returns.mean() * 252 - risk_free_rate  # Annualized
        volatility = returns.std() * np.sqrt(252)  # Annualized
        
        if volatility == 0:
            return 0
        
        return excess_returns / volatility
    except:
        return 0

def get_trading_signal(current_price, ma_short, ma_long, rsi):
    """Generate simple trading signal"""
    try:
        signals = []
        
        # Moving average crossover
        if ma_short > ma_long:
            signals.append("Bullish MA")
        else:
            signals.append("Bearish MA")
        
        # RSI levels
        if rsi < 30:
            signals.append("Oversold RSI")
        elif rsi > 70:
            signals.append("Overbought RSI")
        else:
            signals.append("Neutral RSI")
        
        # Overall signal
        if "Bullish MA" in signals and ("Oversold RSI" in signals or "Neutral RSI" in signals):
            overall = "Buy Signal"
            color = "#28a745"
        elif "Bearish MA" in signals and ("Overbought RSI" in signals or "Neutral RSI" in signals):
            overall = "Sell Signal" 
            color = "#dc3545"
        else:
            overall = "Hold Signal"
            color = "#ffc107"
        
        return {
            "overall": overall,
            "color": color,
            "signals": signals
        }
    except:
        return {
            "overall": "Hold Signal",
            "color": "#ffc107", 
            "signals": ["Insufficient Data"]
        }

def validate_ticker(ticker):
    """Basic ticker validation"""
    if not ticker:
        return False, "Ticker cannot be empty"
    
    if len(ticker) < 1 or len(ticker) > 5:
        return False, "Ticker should be 1-5 characters"
    
    if not ticker.isalpha():
        return False, "Ticker should contain only letters"
    
    return True, "Valid ticker"

def get_market_cap_category(market_cap):
    """Categorize market cap"""
    try:
        if market_cap >= 200e9:
            return "Mega Cap", "#1f77b4"
        elif market_cap >= 10e9:
            return "Large Cap", "#ff7f0e"
        elif market_cap >= 2e9:
            return "Mid Cap", "#2ca02c"
        elif market_cap >= 300e6:
            return "Small Cap", "#d62728"
        else:
            return "Micro Cap", "#9467bd"
    except:
        return "Unknown", "#7f7f7f"

def format_large_number(number):
    """Format large numbers with appropriate suffixes"""
    try:
        if abs(number) >= 1e12:
            return f"{number/1e12:.2f}T"
        elif abs(number) >= 1e9:
            return f"{number/1e9:.2f}B"
        elif abs(number) >= 1e6:
            return f"{number/1e6:.2f}M"
        elif abs(number) >= 1e3:
            return f"{number/1e3:.2f}K"
        else:
            return f"{number:.2f}"
    except:
        return "N/A"

def calculate_correlation(series1, series2):
    """Calculate correlation between two series"""
    try:
        correlation = np.corrcoef(series1, series2)[0, 1]
        return correlation if not np.isnan(correlation) else 0
    except:
        return 0

def get_date_range_options():
    """Get common date range options"""
    return {
        "1D": "1d",
        "5D": "5d", 
        "1M": "1mo",
        "3M": "3mo",
        "6M": "6mo",
        "1Y": "1y",
        "2Y": "2y",
        "5Y": "5y",
        "10Y": "10y",
        "Max": "max"
    }

def is_market_hours():
    """Check if current time is within market hours (approximate)"""
    try:
        now = datetime.now()
        # Simple check for weekdays and approximate US market hours
        if now.weekday() >= 5:  # Weekend
            return False
        
        # Approximate market hours (9:30 AM - 4:00 PM ET)
        market_open = now.replace(hour=9, minute=30, second=0, microsecond=0)
        market_close = now.replace(hour=16, minute=0, second=0, microsecond=0)
        
        return market_open <= now <= market_close
    except:
        return False

# Example usage and testing
if __name__ == "__main__":
    # Test utility functions
    print("Testing utility functions...")
    
    # Test currency formatting
    print(f"Currency test: {format_currency(1234567.89)}")
    
    # Test percentage formatting
    print(f"Percentage test: {format_percentage(12.3456)}")
    
    # Test risk level
    risk, color = get_risk_level(0.25)
    print(f"Risk test: {risk} ({color})")
    
    # Test ticker validation
    valid, msg = validate_ticker("AAPL")
    print(f"Ticker validation: {valid} - {msg}")
    
    print("All utility functions loaded successfully!")
