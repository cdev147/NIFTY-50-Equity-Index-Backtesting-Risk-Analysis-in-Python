import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#Style
plt.style.use("seaborn-v0_8")
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#333333",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "#333333",
    "font.size": 11
})

def make_axes_visible(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#333333")
        spine.set_linewidth(1.0)

# 2) Data loading and cleaning
data_path = "../data/nifty50_index.csv"
df = pd.read_csv(data_path)
df.columns = df.columns.str.strip()
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.dropna(subset=["Date"])
df = df.sort_values("Date").set_index("Date")

for col in ["Open", "High", "Low", "Close"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df[["Open", "High", "Low", "Close"]].dropna()

# 3) Returns, equity curve, drawdown 
df["return"] = df["Close"].pct_change().fillna(0.0)
df["equity_bh"] = (1 + df["return"]).cumprod()

n_days = df.shape[0]
years = n_days / 252 if n_days > 0 else np.nan

total_return_bh = df["equity_bh"].iloc[-1] - 1
ann_return_bh = (1 + total_return_bh) ** (1 / years) - 1 if years and years > 0 else np.nan

cum_max = df["equity_bh"].cummax()
drawdown = df["equity_bh"] / cum_max - 1
max_dd = drawdown.min()

print("\n=== NIFTY 50 Buy & Hold – Performance Summary ===")
print(f"Sample period: {df.index[0].date()} to {df.index[-1].date()}  ({years:.2f} years)")
print(f"Total return:          {total_return_bh:.2%}")
print(f"Annualised return:     {ann_return_bh:.2%}")
print(f"Max drawdown:          {max_dd:.2%}")

# 4) Price and moving averages plot
short_window = 50
long_window = 200
df["MA_short"] = df["Close"].rolling(window=short_window, min_periods=1).mean()
df["MA_long"] = df["Close"].rolling(window=long_window, min_periods=1).mean()

fig, ax = plt.subplots(figsize=(12, 6))
make_axes_visible(ax)
ax.plot(df.index, df["Close"], label="NIFTY Close", color="#1f77b4", linewidth=1.4)
ax.plot(df.index, df["MA_short"], label=f"{short_window}-day MA", color="#2ca02c", linewidth=1.1)
ax.plot(df.index, df["MA_long"], label=f"{long_window}-day MA", color="#d62728", linewidth=1.1)
ax.set_title("NIFTY 50 – Price and Moving Averages", fontsize=14, weight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Index Level")
ax.legend(loc="upper left")
fig.autofmt_xdate()
plt.tight_layout()
plt.show()

# 5) Equity curve plot
fig, ax = plt.subplots(figsize=(12, 6))
make_axes_visible(ax)
ax.plot(df.index, df["equity_bh"], label="Buy & Hold", color="#1f77b4", linewidth=1.6)
ax.set_title("NIFTY 50 – Buy & Hold Equity Curve (Rebased to 1.0)", fontsize=14, weight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Portfolio Value (× starting capital)")
ax.legend(loc="upper left")
fig.autofmt_xdate()
plt.tight_layout()
plt.show()

# 6) Drawdown plot
fig, ax = plt.subplots(figsize=(12, 4))
make_axes_visible(ax)
ax.plot(df.index, drawdown, color="#d62728", linewidth=1.2)
ax.axhline(0, color="#333333", linewidth=0.8)
ax.set_title("NIFTY 50 – Buy & Hold Drawdown", fontsize=14, weight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Drawdown (from peak)")
fig.autofmt_xdate()
plt.tight_layout()
plt.show()

# 7) Distribution of daily returns 
fig, ax = plt.subplots(figsize=(8, 4))

make_axes_visible(ax)


ax.hist(
    df["return"],
    bins=40,
    color="#1f77b4",
    alpha=0.75,
    edgecolor="white",
    linewidth=0.6
)


mean_ret = df["return"].mean()
ax.axvline(0, color="#333333", linestyle="--", linewidth=0.8, label="0%")
ax.axvline(mean_ret, color="#ff7f0e", linestyle="--", linewidth=1.0,
           label=f"Mean: {mean_ret:.2%}")

ax.set_title("NIFTY 50 – Distribution of Daily Returns",
             fontsize=14, weight="bold")
ax.set_xlabel("Daily Return")
ax.set_ylabel("Frequency")


xmin, xmax = df["return"].quantile(0.001), df["return"].quantile(0.999)
ax.set_xlim(xmin, xmax)

ax.legend(loc="upper right")
plt.tight_layout()
plt.show()

skew = df["return"].skew()
kurt = df["return"].kurtosis()
print(f"Skewness (daily returns): {skew:.2f}")
print(f"Kurtosis (daily returns): {kurt:.2f}")

