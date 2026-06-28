# 📈 Stock Price Predictor

### BCA 2nd Year Internship Project | Pure Python | Zero Installs

---

## What This Project Does

Predicts future stock prices using 4 different algorithms, back-tests their accuracy, and displays results with ASCII charts — all in the terminal with zero external libraries.

---

## Project Structure

```
stock_predictor/
  main.py             ← Run this  →  python main.py
  data.py             ← 8 stocks, 60 days of prices each
  models.py           ← 4 prediction algorithms + accuracy metrics
  visualiser.py       ← ASCII price charts in the terminal
  test_predictor.py   ← 55+ tests  →  python test_predictor.py
  requirements.txt    ← Nothing to install
  README.md           ← This file
```

---

## How to Run

```bash
cd stock_predictor
python main.py
```

Run tests:

```bash
python test_predictor.py
```

---

## Stocks Included

| Symbol   | Company                   | Sector          |
| -------- | ------------------------- | --------------- |
| TCS      | Tata Consultancy Services | IT              |
| INFY     | Infosys Limited           | IT              |
| RELIANCE | Reliance Industries       | Energy          |
| HDFC     | HDFC Bank                 | Banking         |
| WIPRO    | Wipro Limited             | IT              |
| BAJAJ    | Bajaj Finance             | Finance         |
| SBIN     | State Bank of India       | Banking (PSU)   |
| AAPL     | Apple Inc                 | Technology (US) |

---

## Prediction Models

### 1. Simple Moving Average (SMA)

```
SMA = (P1 + P2 + P3 + P4 + P5) / 5
```

Average of last N prices. Simple baseline.

### 2. Weighted Moving Average (WMA)

```
WMA = (1×P1 + 2×P2 + 3×P3 + 4×P4 + 5×P5) / (1+2+3+4+5)
```

Recent prices get more weight. Better than SMA for trending stocks.

### 3. Linear Regression ⭐ (Core ML Technique)

```
y = m × x + b

m = Σ(xi - x̄)(yi - ȳ) / Σ(xi - x̄)²
b = ȳ - m × x̄
```

Fits a straight line through all prices and extends it forward. The main machine learning model in this project.

### 4. Momentum Model

```
avg_daily_change = mean of last 10 daily % changes
prediction = last_price × (1 + avg_daily_change)^days
```

Assumes the recent rate of change will continue.

### Ensemble (Bonus)

Average of all 4 models — often more accurate than any single model.

---

## Accuracy Metrics

| Metric | Formula                           | Meaning                     |
| ------ | --------------------------------- | --------------------------- |
| MAE    | Σ\|actual-pred\| / n              | Average error in rupees     |
| MAPE   | Σ\|actual-pred\|/actual × 100 / n | Average % error             |
| R²     | 1 - SS_res / SS_tot               | Fit quality (1.0 = perfect) |

---

## Technical Indicators

- **RSI** — Relative Strength Index (> 70 = overbought, < 30 = oversold)
- **Support** — Recent price floor (where buyers step in)
- **Resistance** — Recent price ceiling (where sellers step in)
- **Trend** — Uptrend / Downtrend / Sideways over last 5 days

---

## Menu Options

```
1 → Stock Summary   — all stocks, current prices, % change
2 → Price Chart     — ASCII graph of 60-day price history
3 → Predict Price   — run all 4 models + ensemble + charts
4 → Back-Testing    — measure accuracy on last 10 days
5 → Custom Stock    — enter your own prices and predict
6 → How It Works    — full algorithm explanation
```

---

## Future Improvements

| #   | Idea                              | Library      |
| --- | --------------------------------- | ------------ |
| 1   | Load real CSV data from NSE/BSE   | pandas       |
| 2   | Fetch live prices automatically   | yfinance     |
| 3   | Matplotlib graphs (proper charts) | matplotlib   |
| 4   | Support Vector Regression (SVR)   | scikit-learn |
| 5   | Random Forest prediction          | scikit-learn |
| 6   | LSTM Neural Network               | tensorflow   |
| 7   | Flask web dashboard               | flask        |

---

## Viva Q&A

**Q: What is Linear Regression?**
A: A method that fits a straight line (y = mx + b) through data points to model the relationship between day number (x) and price (y), then extends the line to predict future prices.

**Q: What does R² mean?**
A: Coefficient of determination. R²=1.0 means the model perfectly explains all price variation. R²=0.0 means it's no better than just guessing the average.

**Q: What is the Cold Start Problem here?**
A: With fewer historical data points, predictions are less reliable. Linear regression needs at least 5-10 data points to give meaningful slope estimates.

**Q: Why use an ensemble?**
A: Different models have different weaknesses. Averaging them often reduces error because their mistakes cancel out.

**Q: Can this model predict stocks perfectly?**
A: No. Stock prices are affected by news, emotions, and global events that no mathematical model can capture. This is for educational purposes only.

---

## Author

Name : Chaitali Khadke
Course : BCA
College : Kdk college of engineering , Nagpur
Year : 2026

---

> ⚠️ DISCLAIMER: This project is for educational purposes only.
> Do NOT make real investment decisions based on these predictions.
