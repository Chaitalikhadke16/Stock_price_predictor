# test_predictor.py
# ============================================================
#  Run:  python test_predictor.py
#  No external library needed
# ============================================================

import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))

from data    import STOCKS, STOCK_SYMBOLS
from models  import (
    mean, variance, std_dev,
    simple_moving_average,
    weighted_moving_average,
    linear_regression,
    momentum_model,
    mean_absolute_error,
    mean_absolute_percentage_error,
    r_squared,
    backtest_linear_regression,
    backtest_wma,
    calculate_rsi,
    price_trend,
    support_resistance,
)

passed = 0
failed = 0

def check(desc, got, expected):
    global passed, failed
    if got == expected:
        print(f"  PASS  {desc}")
        passed += 1
    else:
        print(f"  FAIL  {desc}")
        print(f"        Expected : {expected!r}")
        print(f"        Got      : {got!r}")
        failed += 1

def check_true(desc, condition):
    global passed, failed
    if condition:
        print(f"  PASS  {desc}")
        passed += 1
    else:
        print(f"  FAIL  {desc}")
        failed += 1

def close(a, b, tol=1e-6):
    return abs(a - b) < tol


print()
print("=" * 55)
print("   Stock Price Predictor — Test Suite")
print("=" * 55)


# ── Data Tests ────────────────────────────────────────────────
print("\n[ Data Integrity ]")
check_true("STOCKS dict not empty",               len(STOCKS) > 0)
check_true("At least 7 stocks",                   len(STOCK_SYMBOLS) >= 7)
check_true("All stocks have 'prices' key",        all("prices" in s for s in STOCKS.values()))
check_true("All stocks have 60 price points",     all(len(s["prices"]) == 60 for s in STOCKS.values()))
check_true("All prices are positive",             all(p > 0 for s in STOCKS.values() for p in s["prices"]))
check_true("All stocks have 'name' and 'sector'", all("name" in s and "sector" in s for s in STOCKS.values()))


# ── Math Helpers ──────────────────────────────────────────────
print("\n[ Math Helpers ]")
check("mean([1,2,3,4,5])",          mean([1,2,3,4,5]),    3.0)
check("mean([10,10,10])",           mean([10,10,10]),     10.0)
check_true("variance([2,4,4,4,5,5,7,9]) ≈ 4.0",
           close(variance([2,4,4,4,5,5,7,9]), 4.0))
check_true("std_dev([2,4,4,4,5,5,7,9]) ≈ 2.0",
           close(std_dev([2,4,4,4,5,5,7,9]), 2.0))


# ── SMA ───────────────────────────────────────────────────────
print("\n[ Simple Moving Average ]")
prices_flat   = [100, 100, 100, 100, 100]
prices_rising = [100, 102, 104, 106, 108]

check("SMA of flat series = 100.0",    simple_moving_average(prices_flat,   5), 100.0)
check("SMA of rising series = 104.0",  simple_moving_average(prices_rising, 5), 104.0)
check_true("SMA window=3 uses last 3", simple_moving_average([100,200,300,400,500], 3) == 400.0)
check_true("SMA on TCS data is float", isinstance(simple_moving_average(STOCKS["TCS"]["prices"]), float))
check_true("SMA on TCS > 0",           simple_moving_average(STOCKS["TCS"]["prices"]) > 0)


# ── WMA ───────────────────────────────────────────────────────
print("\n[ Weighted Moving Average ]")
# With [100,200,300] and window=3:  (1×100 + 2×200 + 3×300) / 6 = 1400/6 ≈ 233.33
check_true("WMA weights recent higher",
           weighted_moving_average([100, 200, 300], 3) > simple_moving_average([100,200,300], 3))
check("WMA flat series = 100.0",       weighted_moving_average([100,100,100,100,100], 5), 100.0)
check_true("WMA on INFY > 0",          weighted_moving_average(STOCKS["INFY"]["prices"]) > 0)
check_true("WMA >= SMA on rising data",
           weighted_moving_average(prices_rising, 5) >= simple_moving_average(prices_rising, 5))


# ── Linear Regression ─────────────────────────────────────────
print("\n[ Linear Regression ]")
# Perfect linear data: y = 2x + 0 → day 6 should predict ≈ 12
linear_data = [2, 4, 6, 8, 10]
lr_pred, slope, intercept = linear_regression(linear_data, days_ahead=1)
check_true("LR on perfect linear data ≈ 12", close(lr_pred, 12.0, tol=0.01))
check_true("Slope is positive for rising data",  slope > 0)
check_true("LR prediction > 0 for TCS",
           linear_regression(STOCKS["TCS"]["prices"], 1)[0] > 0)
check_true("LR returns tuple of 3",
           len(linear_regression([10,20,30], 1)) == 3)

# Flat data: slope should be 0
flat_data = [500] * 20
_, flat_slope, _ = linear_regression(flat_data)
check_true("LR slope ≈ 0 for flat prices",      abs(flat_slope) < 0.01)

# Predict further ahead
lr_1, _, _  = linear_regression(prices_rising, days_ahead=1)
lr_5, _, _  = linear_regression(prices_rising, days_ahead=5)
check_true("5-day prediction > 1-day for rising data", lr_5 > lr_1)


# ── Momentum Model ────────────────────────────────────────────
print("\n[ Momentum Model ]")
mom_result = momentum_model(prices_rising, days_ahead=1)
check_true("Momentum returns a tuple",          isinstance(mom_result, tuple))
mom_pred, mom_pct = mom_result
check_true("Momentum prediction > 0",           mom_pred > 0)
check_true("Momentum pct is positive for rising", mom_pct > 0)

flat_prices = [200] * 20
flat_mom, flat_pct = momentum_model(flat_prices)
check_true("Flat data → momentum ≈ 0%",         abs(flat_pct) < 0.01)
check_true("Flat data → prediction ≈ 200",      abs(flat_mom - 200) < 1)


# ── Accuracy Metrics ──────────────────────────────────────────
print("\n[ Accuracy Metrics ]")
actual    = [100, 200, 300, 400, 500]
perfect   = [100, 200, 300, 400, 500]
off_by_10 = [110, 210, 310, 410, 510]

check("MAE of perfect prediction = 0.0",     mean_absolute_error(actual, perfect), 0.0)
check("MAE off by 10 each = 10.0",           mean_absolute_error(actual, off_by_10), 10.0)
check("MAPE of perfect prediction = 0.0",    mean_absolute_percentage_error(actual, perfect), 0.0)
check("R² of perfect prediction = 1.0",      r_squared(actual, perfect), 1.0)
check_true("R² off predictions < 1.0",       r_squared(actual, off_by_10) < 1.0)
check_true("MAE is always non-negative",      mean_absolute_error(actual, off_by_10) >= 0)


# ── Back-Testing ──────────────────────────────────────────────
print("\n[ Back-Testing ]")
tcs_prices = STOCKS["TCS"]["prices"]
lr_actual, lr_pred_list, lr_mae, lr_mape, lr_r2 = backtest_linear_regression(tcs_prices, test_days=10)
check_true("LR backtest returns 10 actual points",    len(lr_actual) == 10)
check_true("LR backtest returns 10 predicted points", len(lr_pred_list) == 10)
check_true("LR backtest MAE > 0",                    lr_mae > 0)
check_true("LR backtest R² between -1 and 1",        -1 <= lr_r2 <= 1)
check_true("LR backtest MAPE >= 0",                  lr_mape >= 0)

wma_actual, wma_pred_list, wma_mae, wma_mape, wma_r2 = backtest_wma(tcs_prices, test_days=10)
check_true("WMA backtest returns 10 points",          len(wma_actual) == 10)
check_true("WMA MAE > 0",                             wma_mae > 0)


# ── Technical Indicators ──────────────────────────────────────
print("\n[ Technical Indicators ]")
rsi = calculate_rsi(STOCKS["TCS"]["prices"])
check_true("RSI is not None for 60 prices",  rsi is not None)
check_true("RSI between 0 and 100",          0 <= rsi <= 100)

short_prices = [100, 102, 101]
check("RSI returns None for <15 prices",    calculate_rsi(short_prices), None)

trend = price_trend(prices_rising)
check_true("Uptrend detected on rising data", "Uptrend" in trend)

falling = [500, 490, 480, 470, 460]
trend_f = price_trend(falling)
check_true("Downtrend detected on falling data", "Downtrend" in trend_f)

sup, res = support_resistance(STOCKS["HDFC"]["prices"])
check_true("Support <= Resistance",          sup <= res)
check_true("Support > 0",                   sup > 0)
check_true("Resistance is recent max",       res == max(STOCKS["HDFC"]["prices"][-20:]))


# ── End-to-End Check ──────────────────────────────────────────
print("\n[ End-to-End Prediction Check ]")
for sym in STOCK_SYMBOLS:
    prices = STOCKS[sym]["prices"]
    lr_p, _, _ = linear_regression(prices, days_ahead=1)
    wma_p      = weighted_moving_average(prices)
    check_true(f"{sym}: LR prediction is a positive number", lr_p > 0)
    check_true(f"{sym}: WMA prediction is a positive number", wma_p > 0)


# ── Summary ───────────────────────────────────────────────────
print()
print("=" * 55)
total = passed + failed
print(f"  TOTAL  : {total} tests")
print(f"  PASSED : {passed}")
print(f"  FAILED : {failed}")
print("=" * 55)
print()
if failed == 0:
    print("  All tests passed! System working correctly.")
else:
    print("  Some tests failed. Check output above.")
print()