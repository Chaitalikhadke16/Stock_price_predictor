# main.py
# ============================================================
#  Stock Price Predictor — Terminal Application
#  BCA Internship Project
#
#  Run:    python main.py
#  Needs:  Python 3.x only (zero pip installs)
# ============================================================

from data       import STOCKS, STOCK_SYMBOLS
from models     import (
    simple_moving_average,
    weighted_moving_average,
    linear_regression,
    momentum_model,
    backtest_linear_regression,
    backtest_wma,
    calculate_rsi,
    price_trend,
    support_resistance,
)
from visualiser import (
    draw_price_chart,
    draw_prediction_chart,
    draw_comparison_bar,
    draw_accuracy_table,
)


# ── HELPERS ──────────────────────────────────────────────────

def line(n=58):
    print("─" * n)

def header(title):
    print()
    print("═" * 58)
    print(f"  {title}")
    print("═" * 58)

def pause():
    input("\n  Press ENTER to continue...")

def pick_stock():
    """Show stock list and let user pick one. Returns symbol string."""
    print()
    print("  Available Stocks:")
    print()
    for i, sym in enumerate(STOCK_SYMBOLS, 1):
        s = STOCKS[sym]
        last  = s["prices"][-1]
        prev  = s["prices"][-2]
        chg   = last - prev
        pct   = chg / prev * 100
        arrow = "▲" if chg >= 0 else "▼"
        print(f"  {i}. {sym:<12} {s['name']:<32}  ₹{last:,.2f}  {arrow} {abs(pct):.2f}%")

    print()
    try:
        choice = int(input("  Enter number (1-{}): ".format(len(STOCK_SYMBOLS))).strip())
        if 1 <= choice <= len(STOCK_SYMBOLS):
            return STOCK_SYMBOLS[choice - 1]
        else:
            print("  Invalid choice.")
            return None
    except ValueError:
        print("  Please enter a number.")
        return None


# ── MENU 1: Quick Summary ─────────────────────────────────────

def menu_summary():
    header("STOCK SUMMARY — ALL STOCKS")
    print()
    print(f"  {'#':<3} {'Symbol':<12} {'Name':<30} {'Last Price':>12} {'Change':>10} {'5D Trend'}")
    line()
    for i, sym in enumerate(STOCK_SYMBOLS, 1):
        s      = STOCKS[sym]
        prices = s["prices"]
        last   = prices[-1]
        prev   = prices[-2]
        chg    = last - prev
        pct    = chg / prev * 100
        arrow  = "▲" if chg >= 0 else "▼"
        trend  = price_trend(prices, days=5)
        print(f"  {i:<3} {sym:<12} {s['name']:<30} ₹{last:>9,.2f}  {arrow}{abs(pct):>5.2f}%  {trend}")
    line()
    print()
    pause()


# ── MENU 2: Price Chart ───────────────────────────────────────

def menu_chart():
    header("PRICE CHART")
    sym = pick_stock()
    if not sym:
        return
    s      = STOCKS[sym]
    prices = s["prices"]
    title  = f"{sym} — {s['name']} — Last {len(prices)} Days"
    draw_price_chart(prices, title=title, width=58, height=14)
    pause()


# ── MENU 3: Predict Next Price ────────────────────────────────

def menu_predict():
    header("PREDICT NEXT PRICE")
    sym = pick_stock()
    if not sym:
        return
    s      = STOCKS[sym]
    prices = s["prices"]

    print()
    print(f"  Stock  : {sym} — {s['name']}")
    print(f"  Sector : {s['sector']}")
    print(f"  Current Price: ₹{prices[-1]:,.2f}")
    line()

    # Get days ahead
    try:
        days = int(input("  Predict how many days ahead? (1-30): ").strip())
        days = max(1, min(30, days))
    except ValueError:
        days = 1

    # ── Run all models ──
    sma_pred                  = simple_moving_average(prices, window=5)
    wma_pred                  = weighted_moving_average(prices, window=5)
    lr_pred, lr_slope, lr_int = linear_regression(prices, days_ahead=days)
    mom_pred, mom_pct         = momentum_model(prices, days_ahead=days)
    rsi                       = calculate_rsi(prices)
    support, resistance       = support_resistance(prices)

    # Ensemble: average of all model predictions
    all_preds = [sma_pred, wma_pred, lr_pred, mom_pred]
    ensemble  = round(sum(all_preds) / len(all_preds), 2)

    current   = prices[-1]

    def change_str(pred):
        chg = pred - current
        pct = chg / current * 100
        arrow = "▲" if chg >= 0 else "▼"
        return f"{arrow} ₹{abs(chg):,.2f}  ({abs(pct):.2f}%)"

    print()
    print(f"  PREDICTIONS for {sym}  ({days} day(s) ahead)")
    line()
    print(f"  Current Price          : ₹{current:,.2f}")
    print()
    print(f"  1. Simple Moving Avg   : ₹{sma_pred:,.2f}  {change_str(sma_pred)}")
    print(f"  2. Weighted Moving Avg : ₹{wma_pred:,.2f}  {change_str(wma_pred)}")
    print(f"  3. Linear Regression   : ₹{lr_pred:,.2f}  {change_str(lr_pred)}")
    print(f"     (slope = {lr_slope:+.2f} per day, intercept = {lr_int:.2f})")
    print(f"  4. Momentum Model      : ₹{mom_pred:,.2f}  {change_str(mom_pred)}")
    print(f"     (avg daily change: {mom_pct:+.4f}%)")
    print()
    print(f"  ★  ENSEMBLE (avg)      : ₹{ensemble:,.2f}  {change_str(ensemble)}")
    line()

    # Technical indicators
    print()
    print(f"  TECHNICAL INDICATORS")
    line()
    print(f"  RSI (14-day)     : {rsi if rsi else 'N/A'}", end="")
    if rsi:
        if rsi > 70:
            print("  ← Overbought (might fall)", end="")
        elif rsi < 30:
            print("  ← Oversold (might rise)", end="")
        else:
            print("  ← Neutral", end="")
    print()
    print(f"  Support Level    : ₹{support:,.2f}  (recent floor)")
    print(f"  Resistance Level : ₹{resistance:,.2f}  (recent ceiling)")
    print(f"  5-Day Trend      : {price_trend(prices, days=5)}")
    line()

    # Bar chart comparison
    draw_comparison_bar({
        "SMA (5-day)   ": sma_pred,
        "WMA (5-day)   ": wma_pred,
        "Linear Reg.   ": lr_pred,
        "Momentum      ": mom_pred,
        "Ensemble (avg)": ensemble,
    })

    # Prediction chart
    draw_prediction_chart(
        prices[-30:],
        [ensemble],
        days_ahead=days,
        title=f"{sym} — Last 30 Days + Ensemble Prediction",
    )

    pause()


# ── MENU 4: Back-Testing ──────────────────────────────────────

def menu_backtest():
    header("BACK-TESTING — HOW ACCURATE ARE THE MODELS?")
    sym = pick_stock()
    if not sym:
        return
    s      = STOCKS[sym]
    prices = s["prices"]

    print()
    print(f"  Stock  : {sym} — {s['name']}")
    print(f"  Testing on last 10 days of data...")
    print()

    # Linear Regression back-test
    lr_actual, lr_predicted, lr_mae, lr_mape, lr_r2 = backtest_linear_regression(prices, test_days=10)

    # WMA back-test
    wma_actual, wma_predicted, wma_mae, wma_mape, wma_r2 = backtest_wma(prices, window=5, test_days=10)

    # Print day-by-day comparison
    print(f"  {'Day':<5} {'Actual':>10} {'LR Pred':>10} {'LR Error':>10}  {'WMA Pred':>10} {'WMA Error':>10}")
    line()
    for i in range(10):
        lr_err  = lr_predicted[i]  - lr_actual[i]
        wma_err = wma_predicted[i] - wma_actual[i]
        print(
            f"  {i+1:<5} ₹{lr_actual[i]:>8,.2f}"
            f"  ₹{lr_predicted[i]:>8,.2f}  {lr_err:>+9.2f}"
            f"   ₹{wma_predicted[i]:>8,.2f}  {wma_err:>+9.2f}"
        )

    # Accuracy table
    draw_accuracy_table([
        ("Linear Regression", lr_mae,  lr_mape,  lr_r2),
        ("Weighted MA (W=5)", wma_mae, wma_mape, wma_r2),
    ])

    # Which model won?
    winner = "Linear Regression" if lr_mae < wma_mae else "Weighted Moving Average"
    print(f"  ✔  Best model for {sym}: {winner}")
    print(f"     (based on lowest MAE)")
    print()
    pause()


# ── MENU 5: Add Custom Stock ──────────────────────────────────

def menu_custom():
    header("ADD YOUR OWN STOCK DATA")
    print()
    print("  Enter prices one by one (type 'done' when finished)")
    print("  You need at least 10 prices for a good prediction.")
    print()
    name = input("  Stock name/symbol: ").strip().upper() or "CUSTOM"
    prices = []

    while True:
        raw = input(f"  Day {len(prices)+1} price (or 'done'): ").strip()
        if raw.lower() in ("done", "d", "q"):
            break
        try:
            price = float(raw)
            if price <= 0:
                print("  Price must be positive.")
                continue
            prices.append(price)
        except ValueError:
            print("  Please enter a valid number.")

    if len(prices) < 3:
        print("  Need at least 3 prices. Returning to menu.")
        return

    print()
    print(f"  {len(prices)} prices entered for {name}.")
    print(f"  Latest price: ₹{prices[-1]:,.2f}")

    # Run predictions
    lr_pred, slope, intercept = linear_regression(prices, days_ahead=1)
    wma_pred = weighted_moving_average(prices)
    mom_result = momentum_model(prices, days_ahead=1)
    mom_pred   = mom_result[0] if isinstance(mom_result, tuple) else mom_result

    print()
    print(f"  PREDICTIONS for {name} (next 1 day):")
    line()
    print(f"  Linear Regression   : ₹{lr_pred:,.2f}  (slope: {slope:+.4f}/day)")
    print(f"  Weighted Moving Avg : ₹{wma_pred:,.2f}")
    print(f"  Momentum Model      : ₹{mom_pred:,.2f}")
    print()

    if len(prices) >= 5:
        draw_price_chart(prices, title=f"{name} — Custom Data", width=50, height=10)

    pause()


# ── MENU 6: How It Works ──────────────────────────────────────

def menu_explanation():
    header("HOW THE PREDICTION MODELS WORK")
    print("""
  ═══════════════════════════════════════════════
  1. SIMPLE MOVING AVERAGE (SMA)
  ═══════════════════════════════════════════════
  Formula:  SMA = (P1 + P2 + P3 + P4 + P5) / 5
  
  Uses the average of the last N days as prediction.
  Simple but ignores trend direction.

  Example:
    Prices: 100, 102, 104, 106, 108
    SMA(5) = (100+102+104+106+108)/5 = 104  ← prediction

  ═══════════════════════════════════════════════
  2. LINEAR REGRESSION
  ═══════════════════════════════════════════════
  Formula:  y = m*x + b

  Fits a straight line through all historical prices.
  Extends that line into the future.

  m (slope)     = Σ(xi-x̄)(yi-ȳ) / Σ(xi-x̄)²
  b (intercept) = ȳ - m*x̄

  m > 0 → upward trend
  m < 0 → downward trend
  m ≈ 0 → flat / sideways

  ═══════════════════════════════════════════════
  3. WEIGHTED MOVING AVERAGE (WMA)
  ═══════════════════════════════════════════════
  Formula:  WMA = Σ(weight × price) / Σ(weights)
  
  Like SMA but recent prices get MORE weight.
  Weights: oldest=1, next=2, ..., newest=N

  Example (window=3):
    Prices: 100, 102, 105
    Weights:   1,   2,   3
    WMA = (1×100 + 2×102 + 3×105) / (1+2+3)
        = (100 + 204 + 315) / 6
        = 619 / 6 ≈ 103.2

  ═══════════════════════════════════════════════
  4. MOMENTUM MODEL
  ═══════════════════════════════════════════════
  Idea: If a stock is going up at 0.1%/day,
        it will likely continue at 0.1%/day.

  avg_change = mean of last 10 daily % changes
  prediction = last_price × (1 + avg_change)^days

  ═══════════════════════════════════════════════
  5. ACCURACY METRICS
  ═══════════════════════════════════════════════
  MAE  = Σ|actual - predicted| / n
         (average error in rupees; lower = better)

  MAPE = Σ|actual-predicted|/actual × 100 / n
         (error as a percentage; lower = better)

  R²   = 1 - SS_residual / SS_total
         (1.0 = perfect fit, 0.0 = no fit)

  ═══════════════════════════════════════════════
  6. RSI (Relative Strength Index)
  ═══════════════════════════════════════════════
  RSI = 100 - (100 / (1 + avg_gain/avg_loss))

  RSI > 70 → Overbought → possible price fall
  RSI < 30 → Oversold   → possible price rise
  RSI 40-60 → Neutral

  ═══════════════════════════════════════════════
  DISCLAIMER (important for viva!)
  ═══════════════════════════════════════════════
  These models work on historical patterns.
  Real stock prices are affected by:
    - Company news and earnings
    - Government policies
    - Global events (war, pandemic)
    - Market sentiment / investor psychology

  NO model can predict stock prices with 100% accuracy.
  This project is for EDUCATIONAL purposes only.
  Never invest real money based solely on a model!
    """)
    pause()


# ── MAIN LOOP ─────────────────────────────────────────────────

def main():
    print()
    print("=" * 58)
    print("     📈  STOCK PRICE PREDICTOR  📈")
    print("     BCA Internship Project | Python")
    print("     Zero external libraries needed")
    print("=" * 58)

    while True:
        print()
        line()
        print("  MAIN MENU")
        line()
        print("  1. Stock Summary  — live overview of all stocks")
        print("  2. Price Chart    — ASCII graph of price history")
        print("  3. Predict Price  — forecast using 4 models")
        print("  4. Back-Testing   — measure model accuracy")
        print("  5. Custom Stock   — enter your own price data")
        print("  6. How It Works   — explanation of algorithms")
        print("  0. Exit")
        line()

        choice = input("  Enter choice (0-6): ").strip()

        if   choice == "1": menu_summary()
        elif choice == "2": menu_chart()
        elif choice == "3": menu_predict()
        elif choice == "4": menu_backtest()
        elif choice == "5": menu_custom()
        elif choice == "6": menu_explanation()
        elif choice == "0":
            print()
            print("  Thank you! Happy investing (with caution)! 📈")
            print()
            break
        else:
            print("  Invalid choice. Enter 0 to 6.")


if __name__ == "__main__":
    main()