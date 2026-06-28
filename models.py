# models.py
# ============================================================
#  Stock Price Prediction Models
#  Built using ONLY Python built-in math — no numpy/pandas
#
#  Models implemented:
#  1. Simple Moving Average (SMA)      — beginner-level
#  2. Linear Regression                — core ML technique
#  3. Weighted Moving Average (WMA)    — recent data matters more
#  4. Momentum Model                   — trend acceleration
# ============================================================

import math


# ─────────────────────────────────────────────────────────────
# HELPER: Basic statistics from scratch
# ─────────────────────────────────────────────────────────────

def mean(values):
    """Average of a list."""
    return sum(values) / len(values)


def variance(values):
    """How spread out values are from the mean."""
    m = mean(values)
    return sum((v - m) ** 2 for v in values) / len(values)


def std_dev(values):
    """Standard deviation (square root of variance)."""
    return math.sqrt(variance(values))


# ─────────────────────────────────────────────────────────────
# MODEL 1: Simple Moving Average (SMA)
# ─────────────────────────────────────────────────────────────

def simple_moving_average(prices, window=5):
    """
    Average of the last N prices.

    Idea: If prices were 100, 102, 104, 106, 108
          SMA(5) = (100+102+104+106+108) / 5 = 104
          Next day prediction = 104

    Window = how many recent days to include.
    Larger window → smoother but slower to react.
    Smaller window → reacts faster but more noisy.
    """
    if len(prices) < window:
        window = len(prices)
    recent = prices[-window:]
    prediction = mean(recent)
    return round(prediction, 2)


# ─────────────────────────────────────────────────────────────
# MODEL 2: Linear Regression
# ─────────────────────────────────────────────────────────────

def linear_regression(prices, days_ahead=1):
    """
    Fit a straight line through historical prices.
    Extend that line to predict future prices.

    Math:
      y = m*x + b     ← equation of a straight line

      m (slope)     = Σ(xi - x̄)(yi - ȳ) / Σ(xi - x̄)²
      b (intercept) = ȳ - m * x̄

    Where:
      x = day number (1, 2, 3, ...)
      y = stock price

    Returns:
      prediction for `days_ahead` days in the future,
      plus slope (m) and intercept (b) for reference.
    """
    n = len(prices)
    x_vals = list(range(1, n + 1))   # [1, 2, 3, ..., n]
    y_vals = prices

    x_mean = mean(x_vals)
    y_mean = mean(y_vals)

    # Numerator:   Σ (xi - x̄)(yi - ȳ)
    numerator = sum(
        (x_vals[i] - x_mean) * (y_vals[i] - y_mean)
        for i in range(n)
    )

    # Denominator: Σ (xi - x̄)²
    denominator = sum(
        (x_vals[i] - x_mean) ** 2
        for i in range(n)
    )

    if denominator == 0:
        return y_mean, 0, y_mean   # flat line

    slope     = numerator / denominator          # m
    intercept = y_mean - slope * x_mean          # b

    # Predict for day (n + days_ahead)
    future_x   = n + days_ahead
    prediction = slope * future_x + intercept

    return round(prediction, 2), round(slope, 4), round(intercept, 2)


# ─────────────────────────────────────────────────────────────
# MODEL 3: Weighted Moving Average (WMA)
# ─────────────────────────────────────────────────────────────

def weighted_moving_average(prices, window=5):
    """
    Like SMA but recent prices get MORE weight.

    With window=5, weights are: 1, 2, 3, 4, 5
    (most recent day gets weight 5, oldest gets weight 1)

    Formula:
      WMA = Σ(weight_i × price_i) / Σ(weights)

    Why better than SMA?
      SMA treats all days equally.
      WMA gives more importance to recent prices,
      which usually reflects current market mood better.
    """
    if len(prices) < window:
        window = len(prices)

    recent  = prices[-window:]
    weights = list(range(1, window + 1))   # [1, 2, 3, 4, 5]

    weighted_sum  = sum(w * p for w, p in zip(weights, recent))
    total_weights = sum(weights)

    prediction = weighted_sum / total_weights
    return round(prediction, 2)


# ─────────────────────────────────────────────────────────────
# MODEL 4: Momentum Model
# ─────────────────────────────────────────────────────────────

def momentum_model(prices, days_ahead=1):
    """
    Uses the recent rate of change (momentum) to predict direction.

    Momentum = (current price - price N days ago) / price N days ago × 100

    If momentum is positive → stock is going up → predict higher
    If momentum is negative → stock is going down → predict lower

    Prediction = last price × (1 + avg_daily_change × days_ahead)
    """
    if len(prices) < 2:
        return prices[-1]

    # Calculate daily % changes
    daily_changes = [
        (prices[i] - prices[i - 1]) / prices[i - 1]
        for i in range(1, len(prices))
    ]

    # Use last 10 days of changes for recent momentum
    recent_changes = daily_changes[-10:]
    avg_change     = mean(recent_changes)

    last_price = prices[-1]
    prediction = last_price * ((1 + avg_change) ** days_ahead)

    momentum_pct = avg_change * 100

    return round(prediction, 2), round(momentum_pct, 4)


# ─────────────────────────────────────────────────────────────
# ACCURACY METRICS
# ─────────────────────────────────────────────────────────────

def mean_absolute_error(actual, predicted):
    """
    MAE = average of |actual - predicted|

    Lower is better. Same unit as the stock price.
    Example: MAE = 15.3 means predictions are off by ₹15.3 on average.
    """
    if len(actual) != len(predicted):
        n = min(len(actual), len(predicted))
        actual    = actual[:n]
        predicted = predicted[:n]
    errors = [abs(a - p) for a, p in zip(actual, predicted)]
    return round(mean(errors), 2)


def mean_absolute_percentage_error(actual, predicted):
    """
    MAPE = average of |actual - predicted| / actual × 100

    Returns a percentage. Lower is better.
    Example: MAPE = 1.2% means predictions are ~1.2% off on average.
    """
    if len(actual) != len(predicted):
        n = min(len(actual), len(predicted))
        actual    = actual[:n]
        predicted = predicted[:n]
    errors = [abs(a - p) / a * 100 for a, p in zip(actual, predicted)]
    return round(mean(errors), 4)


def r_squared(actual, predicted):
    """
    R² (coefficient of determination)

    Measures how well the model fits the data.
      R² = 1.0  → perfect fit
      R² = 0.0  → model is no better than just using the mean
      R² < 0    → model is worse than using the mean

    Formula:
      SS_res = Σ (actual - predicted)²
      SS_tot = Σ (actual - mean(actual))²
      R²     = 1 - SS_res / SS_tot
    """
    if len(actual) != len(predicted):
        n = min(len(actual), len(predicted))
        actual    = actual[:n]
        predicted = predicted[:n]

    actual_mean = mean(actual)
    ss_res = sum((a - p) ** 2 for a, p in zip(actual, predicted))
    ss_tot = sum((a - actual_mean) ** 2 for a in actual)

    if ss_tot == 0:
        return 1.0

    return round(1 - ss_res / ss_tot, 4)


# ─────────────────────────────────────────────────────────────
# BACK-TESTING: Test model on historical data
# ─────────────────────────────────────────────────────────────

def backtest_linear_regression(prices, test_days=10):
    """
    Test linear regression accuracy on the last `test_days` prices.

    Method:
      - Use prices[0 : n-test_days] as training data
      - Predict each of the last `test_days` prices one by one
      - Compare predictions to actual prices

    Returns actual prices, predicted prices, and accuracy metrics.
    """
    n          = len(prices)
    train_end  = n - test_days
    actual     = []
    predicted  = []

    for i in range(test_days):
        train_data = prices[:train_end + i]
        pred, _, _ = linear_regression(train_data, days_ahead=1)
        actual.append(prices[train_end + i])
        predicted.append(pred)

    mae  = mean_absolute_error(actual, predicted)
    mape = mean_absolute_percentage_error(actual, predicted)
    r2   = r_squared(actual, predicted)

    return actual, predicted, mae, mape, r2


def backtest_wma(prices, window=5, test_days=10):
    """Back-test Weighted Moving Average model."""
    n         = len(prices)
    train_end = n - test_days
    actual    = []
    predicted = []

    for i in range(test_days):
        train_data = prices[:train_end + i]
        pred       = weighted_moving_average(train_data, window)
        actual.append(prices[train_end + i])
        predicted.append(pred)

    mae  = mean_absolute_error(actual, predicted)
    mape = mean_absolute_percentage_error(actual, predicted)
    r2   = r_squared(actual, predicted)

    return actual, predicted, mae, mape, r2


# ─────────────────────────────────────────────────────────────
# UTILITY: Technical indicators
# ─────────────────────────────────────────────────────────────

def calculate_rsi(prices, period=14):
    """
    RSI (Relative Strength Index) — momentum oscillator.

    RSI ranges from 0 to 100:
      RSI > 70 → stock is OVERBOUGHT (might fall soon)
      RSI < 30 → stock is OVERSOLD   (might rise soon)
      RSI 40-60 → neutral

    Formula:
      RS  = average gain / average loss (over last N days)
      RSI = 100 - (100 / (1 + RS))
    """
    if len(prices) < period + 1:
        return None

    # Daily price changes
    changes = [prices[i] - prices[i - 1] for i in range(1, len(prices))]
    recent  = changes[-period:]

    gains  = [c for c in recent if c > 0]
    losses = [abs(c) for c in recent if c < 0]

    avg_gain = mean(gains)  if gains  else 0.0001
    avg_loss = mean(losses) if losses else 0.0001

    rs  = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    return round(rsi, 2)


def price_trend(prices, days=5):
    """
    Quick trend check over last N days.
    Returns: 'Uptrend', 'Downtrend', or 'Sideways'
    """
    recent = prices[-days:]
    first  = recent[0]
    last   = recent[-1]
    change = (last - first) / first * 100

    if change > 1.0:
        return f"Uptrend   (+{change:.2f}%)"
    elif change < -1.0:
        return f"Downtrend ({change:.2f}%)"
    else:
        return f"Sideways  ({change:+.2f}%)"


def support_resistance(prices):
    """
    Find approximate support (floor) and resistance (ceiling) levels.
    Support    = lowest recent price (where buyers step in)
    Resistance = highest recent price (where sellers step in)
    """
    recent     = prices[-20:]   # Last 20 days
    support    = min(recent)
    resistance = max(recent)
    return support, resistance