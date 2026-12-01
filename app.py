
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

from tensorflow.keras.models import load_model


# Sayfa ayarları
st.set_page_config(
    page_title="Stock Price Prediction",
    page_icon="📈",
    layout="wide"
)

# Model ve scaler yükleme
@st.cache_resource
def load_files():
    model = load_model("stock_price_model.keras")
    scaler = joblib.load("stock_scaler.pkl")
    return model, scaler


model, scaler = load_files()

# Veri yükleme
df = pd.read_csv("stocks.csv")
df["Date"] = pd.to_datetime(df["Date"])

# Başlık
st.title("📈 Stock Price Prediction")
st.write("LSTM modeli ile hisse senedi fiyat tahmini")

# Hisse seçimi
tickers = sorted(df["Ticker"].unique())

selected_ticker = st.selectbox(
    "Hisse senedi seçin:",
    tickers
)

# Seçilen hisseyi filtreleme
stock_df = df[df["Ticker"] == selected_ticker].copy()
stock_df = stock_df.sort_values("Date")

if len(stock_df) < 10:
    st.error("Tahmin için yeterli veri bulunmuyor.")
    st.stop()

# Kapanış fiyatlarını ölçeklendirme
close_prices = stock_df[["Close"]].values
scaled_prices = scaler.transform(close_prices)

# Son 10 günlük veriyi alma
sequence = scaled_prices[-10:].reshape(1, 10, 1)

# Gelecek işlem günü sayısı
forecast_days = st.slider(
    "Kaç işlem günü tahmin edilsin?",
    min_value=1,
    max_value=10,
    value=5
)

# Tahmin
predictions = []

for _ in range(forecast_days):

    prediction = model.predict(sequence, verbose=0)

    predictions.append(prediction[0, 0])

    # Yeni tahmini sonraki adıma ekleme
    sequence = np.append(
        sequence[:, 1:, :],
        prediction.reshape(1, 1, 1),
        axis=1
    )

# Tahminleri gerçek fiyat ölçeğine çevirme
predictions = np.array(predictions).reshape(-1, 1)
predictions = scaler.inverse_transform(predictions).flatten()

# Gelecek işlem günleri
future_dates = pd.bdate_range(
    start=stock_df["Date"].iloc[-1] + pd.offsets.BDay(1),
    periods=forecast_days
)

forecast_df = pd.DataFrame({
    "Date": future_dates,
    "Predicted Close": predictions
})

# Özet bilgiler
current_price = float(stock_df["Close"].iloc[-1])
last_prediction = float(predictions[-1])

change = last_prediction - current_price
change_percent = (change / current_price) * 100

col1, col2, col3 = st.columns(3)

col1.metric(
    "Son kapanış fiyatı",
    f"${current_price:.2f}"
)

col2.metric(
    f"{forecast_days}. gün tahmini",
    f"${last_prediction:.2f}"
)

col3.metric(
    "Tahmini değişim",
    f"{change_percent:.2f}%"
)

# Grafik
st.subheader(f"{selected_ticker} - Fiyat Grafiği")

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=stock_df["Date"],
    y=stock_df["Close"],
    mode="lines",
    name="Gerçek Kapanış Fiyatı"
))

fig.add_trace(go.Scatter(
    x=forecast_df["Date"],
    y=forecast_df["Predicted Close"],
    mode="lines+markers",
    name="LSTM Tahmini",
    line=dict(dash="dash")
))

fig.update_layout(
    xaxis_title="Tarih",
    yaxis_title="Kapanış Fiyatı (USD)",
    hovermode="x unified",
    template="plotly_white"
)

st.plotly_chart(fig, use_container_width=True)

# Tahmin tablosu
st.subheader("Gelecek Günlerin Tahminleri")

st.dataframe(
    forecast_df.style.format({
        "Predicted Close": "${:.2f}"
    }),
    use_container_width=True
)

st.caption(
    "Tahminler modelin geçmiş fiyat örüntülerine dayalıdır. "
    "Yatırım tavsiyesi değildir."
)
