# visualiser.py
# ============================================================
#  ASCII Chart — Draw stock price graphs in the terminal
#  No matplotlib or any external library needed!
# ============================================================


def draw_price_chart(prices, title="Price Chart", width=60, height=15, symbol="●"):
    """
    Draw an ASCII line chart of prices in the terminal.

    Example output:

      TCS Stock Price — Last 60 Days
      4075 ┤                                              ●●●
      3980 ┤                              ●●●●●●●●●●●●●●●
      3885 ┤            ●●●●●●●●●●●●●●●●●
      3790 ┤  ●●●●●●●●●●
      3695 ┼●●
           └──────────────────────────────────────────────────
           Day 1                                        Day 60

    Parameters:
      prices : list of float/int — the price series
      title  : chart heading
      width  : number of columns in the chart
      height : number of rows in the chart
      symbol : character used to plot data points
    """
    if not prices:
        print("  No data to plot.")
        return

    n       = len(prices)
    min_p   = min(prices)
    max_p   = max(prices)
    p_range = max_p - min_p if max_p != min_p else 1

    # Downsample or upsample prices to fit `width` columns
    sampled = []
    for col in range(width):
        idx = int(col * (n - 1) / (width - 1)) if width > 1 else 0
        sampled.append(prices[idx])

    # Map each price to a row (0 = bottom, height-1 = top)
    def to_row(price):
        return int((price - min_p) / p_range * (height - 1))

    # Build a 2D grid: grid[row][col]
    grid = [[" "] * width for _ in range(height)]

    # Plot each column
    for col, price in enumerate(sampled):
        row = to_row(price)
        grid[row][col] = symbol

    # Connect adjacent points vertically to make it look like a line
    for col in range(1, width):
        row_prev = to_row(sampled[col - 1])
        row_curr = to_row(sampled[col])
        lo = min(row_prev, row_curr)
        hi = max(row_prev, row_curr)
        for r in range(lo, hi + 1):
            if grid[r][col] == " ":
                grid[r][col] = "│"

    # Print the chart top to bottom
    print()
    print(f"  {title}")
    print()

    for row in range(height - 1, -1, -1):
        # Y-axis label
        label_price = min_p + (row / (height - 1)) * p_range
        label = f"{label_price:>8.0f}"

        if row == height - 1:
            axis_char = "┤"
        elif row == 0:
            axis_char = "┼"
        else:
            axis_char = "┤"

        row_str = "".join(grid[row])
        print(f"  {label} {axis_char}{row_str}")

    # X-axis line
    print(f"  {'':>8}  └{'─' * width}")
    print(f"  {'':>9}  Day 1{' ' * (width - 10)}Day {n}")
    print()


def draw_prediction_chart(prices, predictions, days_ahead, title="Prediction"):
    """
    Show historical prices + predicted future prices side by side.
    Historical prices shown with ● and predictions with ◆.
    """
    # Combine for scaling
    all_vals = prices + predictions
    min_p    = min(all_vals)
    max_p    = max(all_vals)
    p_range  = max_p - min_p if max_p != min_p else 1

    hist_width = min(50, len(prices))
    pred_width = min(10, days_ahead)
    width      = hist_width + pred_width
    height     = 12

    # Build grid
    grid = [[" "] * width for _ in range(height)]

    def to_row(price):
        return int((price - min_p) / p_range * (height - 1))

    # Downsample history to hist_width columns
    n = len(prices)
    sampled_hist = []
    for col in range(hist_width):
        idx = int(col * (n - 1) / (hist_width - 1)) if hist_width > 1 else 0
        sampled_hist.append(prices[idx])

    # Plot history
    for col, price in enumerate(sampled_hist):
        r = to_row(price)
        grid[r][col] = "●"

    # Connect history vertically
    for col in range(1, hist_width):
        lo = min(to_row(sampled_hist[col-1]), to_row(sampled_hist[col]))
        hi = max(to_row(sampled_hist[col-1]), to_row(sampled_hist[col]))
        for r in range(lo, hi + 1):
            if grid[r][col] == " ":
                grid[r][col] = "│"

    # Separator
    for r in range(height):
        grid[r][hist_width] = "┊"

    # Plot predictions
    if len(predictions) == 1:
        r = to_row(predictions[0])
        for pc in range(hist_width + 1, width):
            grid[r][pc] = "◆"
    else:
        sampled_pred = []
        for col in range(pred_width):
            idx = int(col * (len(predictions) - 1) / (pred_width - 1)) if pred_width > 1 else 0
            sampled_pred.append(predictions[idx])
        for col, price in enumerate(sampled_pred):
            r = to_row(price)
            grid[r][hist_width + 1 + col] = "◆"

    # Print
    print()
    print(f"  {title}")
    print(f"  ● = Historical Prices     ◆ = Predicted Prices")
    print()

    for row in range(height - 1, -1, -1):
        label_price = min_p + (row / (height - 1)) * p_range
        label       = f"{label_price:>8.0f}"
        axis_char   = "┤" if row != 0 else "┼"
        row_str     = "".join(grid[row])
        print(f"  {label} {axis_char}{row_str}")

    print(f"  {'':>8}  └{'─' * width}")
    past_label  = f"  {'':>9}  Past {len(prices)} days"
    future_label = f"Next {days_ahead} day(s)"
    gap = width - len(past_label) - len(future_label) + 12
    print(past_label + " " * max(1, gap) + future_label)
    print()


def draw_comparison_bar(models_dict):
    """
    Horizontal bar chart comparing multiple model predictions.

    models_dict = {"Linear Regression": 4080, "WMA": 4072, ...}
    """
    print()
    print("  Model Comparison — Predicted Prices")
    print("  " + "─" * 52)

    if not models_dict:
        return

    values = list(models_dict.values())
    min_v  = min(values)
    max_v  = max(values)
    v_range = max_v - min_v if max_v != min_v else 1
    bar_width = 30

    for model_name, pred in models_dict.items():
        bar_len = int((pred - min_v) / v_range * bar_width) if v_range else bar_width
        bar     = "█" * max(1, bar_len)
        print(f"  {model_name:<22} {bar:<32} ₹{pred:,.2f}")

    print("  " + "─" * 52)
    print()


def draw_accuracy_table(results):
    """
    Print a table of back-test accuracy metrics.

    results = [
      ("Linear Regression", mae, mape, r2),
      ("WMA",               mae, mape, r2),
    ]
    """
    print()
    print("  ┌─────────────────────────┬──────────┬──────────┬──────────┐")
    print("  │ Model                   │  MAE (₹) │ MAPE (%) │    R²    │")
    print("  ├─────────────────────────┼──────────┼──────────┼──────────┤")
    for name, mae, mape, r2 in results:
        print(f"  │ {name:<23} │ {mae:>8.2f} │ {mape:>8.4f} │ {r2:>8.4f} │")
    print("  └─────────────────────────┴──────────┴──────────┴──────────┘")
    print()
    print("  MAE  = Mean Absolute Error (lower is better, in rupees)")
    print("  MAPE = Mean Absolute % Error (lower is better)")
    print("  R²   = R-Squared (closer to 1.0 is better)")
    print()