import yfinance as yf
import pandas as pd

stocks = [
    'AAPL',
    'MSFT',
    'NVDA',
    'AMZN',
    'GOOGL',
    'META',
    'TSLA',
    'NFLX',
    'AMD',
    'INTC'
]
data = yf.download(
    stocks,
    start='2024-01-01',
    end='2025-01-01'
)
prices = data['Close']
prices.to_csv('stock_prices.csv')
print("Stock data downloaded successfully!")