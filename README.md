# Stock Trend Prediction

LSTM-based web app that predicts stock closing price trends using historical data.

## Features
- Fetches live historical data via yfinance
- Visualizes closing price with 100-day and 200-day moving averages
- LSTM model trained on 70% historical split, tested on remaining 30%
- Streamlit UI — enter any ticker symbol

## Tech Stack
Python, TensorFlow/Keras, Streamlit, yfinance, scikit-learn, pandas, matplotlib

## Run locally
\`\`\`bash
pip install -r requirements.txt
streamlit run Stock-Trend_prediction.py
\`\`\`

## Model
LSTM with 4 stacked layers (50→60→80→120 units) + dropout, trained on Close price, 100-day lookback window.

## Screenshots
(add 1-2 screenshots of the charts/predictions here)
