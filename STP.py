import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import streamlit as st
from keras.layers import Dense, Dropout, LSTM
from keras.models import Sequential
from sklearn.preprocessing import MinMaxScaler

start = '2010-01-01'
end = '2026-05-31'

st.title('Stock Trend Prediction')

user_input = st.text_input('Enter Stock Ticker', 'AAPL')

# --- Error handling around the download ---
try:
    df = yf.download(user_input, start=start, end=end)
except Exception as e:
    st.error(f"Failed to download data for '{user_input}': {e}")
    st.stop()

if df is None or df.empty:
    st.error(f"No data found for ticker '{user_input}'. Check the symbol and try again.")
    st.stop()

# --- Describing Data ---
st.subheader(f'Data from {start[:4]} - {end[:4]}')
st.write(df.describe())

# --- Visualizations ---
st.subheader('Closing Price vs Time Chart')
fig = plt.figure(figsize=(12, 6))
plt.plot(df.Close)
st.pyplot(fig)

st.subheader('Closing Price vs Time Chart with 100MA and 200MA')
ma100 = df.Close.rolling(100).mean()
ma200 = df.Close.rolling(200).mean()
fig = plt.figure(figsize=(12, 6))
plt.plot(ma100, 'r', label='100MA')
plt.plot(ma200, 'g', label='200MA')
plt.plot(df.Close, 'b', label='Closing Price')
plt.legend()
st.pyplot(fig)

if len(df) < 200:
    st.warning("Less than 200 days of data — moving averages and predictions may look sparse.")

# --- Splitting data into training and testing ---
data_training = pd.DataFrame(df['Close'][0:int(len(df) * 0.70)])
data_testing = pd.DataFrame(df['Close'][int(len(df) * 0.70):int(len(df))])

if len(data_testing) <= 100:
    st.error("Not enough test-period data (need more than 100 rows after the 70/30 split). "
              "Try a ticker with a longer history.")
    st.stop()

# Fit the scaler ONCE on training data only — this is what gets reused for testing,
# instead of re-fitting on final_df (that re-fit was leaking test-set min/max into the scaler).
scaler = MinMaxScaler(feature_range=(0, 1))
data_training_array = scaler.fit_transform(data_training)

st.write("✅ Charts completed")

# --- Rebuild the model architecture and load weights only ---
# (Avoids TF/Keras version mismatch errors from keras.models.load_model on older machines
#  that can't run newer TensorFlow builds.)
st.write("✅ Loading model...")
try:
    model = Sequential()
    model.add(LSTM(units=50, activation='relu', return_sequences=True, input_shape=(100, 1)))
    model.add(Dropout(0.2))
    model.add(LSTM(units=60, activation='relu', return_sequences=True))
    model.add(Dropout(0.3))
    model.add(LSTM(units=80, activation='relu', return_sequences=True))
    model.add(Dropout(0.4))
    model.add(LSTM(units=120, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(units=1))
    model.load_weights("keras_model.h5")
except Exception as e:
    st.error(f"Failed to load model weights: {e}")
    st.stop()
st.write("✅ Model loaded")

# --- Testing part ---
past_100_days = data_training.tail(100)
final_df = pd.concat([past_100_days, data_testing], ignore_index=True)

# Reuse the scaler already fit on training data — do NOT re-fit on final_df.
input_data = scaler.transform(final_df)

x_test = []
y_test = []

for i in range(100, input_data.shape[0]):
    x_test.append(input_data[i - 100:i])
    y_test.append(input_data[i, 0])

x_test, y_test = np.array(x_test), np.array(y_test)

try:
    y_predicted = model.predict(x_test)
except Exception as e:
    st.error(f"Prediction failed: {e}")
    st.stop()

scale_factor = 1 / scaler.scale_[0]
y_predicted = y_predicted * scale_factor
y_test = y_test * scale_factor

# --- Final graph ---
st.subheader('Predictions vs Original')
fig2 = plt.figure(figsize=(12, 6))
plt.plot(y_test, 'b', label='Original Price')
plt.plot(y_predicted, 'r', label='Predicted Price')
plt.xlabel('Time')
plt.ylabel('Price')
plt.legend()
st.pyplot(fig2)