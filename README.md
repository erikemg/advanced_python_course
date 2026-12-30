# Algo trading hackathon strategy

## Idea
Equal-weight blend of five signals, each position scaled by 1 / 60-day volatility:

1. **Breakout:** position of the close within its 20, 60, 120 and 250 day high-low range.
2. **Long-term reversal:** against relative performance from three years ago up to one year ago.
3. **Skew:** against assets with large upward spikes, for assets with large downward ones.
4. **Monte Carlo:** block bootstrap of the last 250 days. Signal = P(up) - P(down).
5. **Machine learning:** ridge regression on past momentum, retrained every 20 days.

## How Polars is used

Polars handles the data tables. NumPy does the signal calculations.

Loading (`load_prices`) reads the long CSV and pivots it to one close-price column per asset:

```python
bars = pl.read_csv(path, try_parse_dates=True)
prices = bars.pivot(on="asset", index="date", values="close").rename({"date": DATE})
```

Inside `my_strategy`, the price columns are converted to a NumPy array:

```python
close = prices.drop(DATE).to_numpy().astype(float)
```

The finished positions are turned back into a Polars DataFrame with the dates and one column per asset:

```python
return prices.select(DATE).with_columns([pl.Series(a, units[:, i]) for i, a in enumerate(assets)])
```

## Monte Carlo and machine learning in brief

**Monte Carlo** simulates many possible futures instead of predicting one. For each asset it takes
the daily moves of the last year, picks two random 10-day blocks to form a possible next 20 days, and
repeats this 1000 times. If most of these paths go up, the signal is positive (long); if most go down,
it is negative (short). The closer to an even split, the smaller the position.

**Machine learning** learns from history how much past momentum says about the next move. It looks at
momentum over five horizons and uses ridge regression (linear regression that keeps the weights small
to reduce overfitting) to find one weight for each. It applies these weights to today's momentum to get
a long or short signal. It relearns every 20 days, using only data known at that time.

## How the strategies work

### Notation

| Symbol | Meaning |
|---|---|
| `P(t)` | close price of one asset on day t |
| `σ(t)` | standard deviation of the daily price changes over the last 60 days (at least about 20) |
| `z(t)` | standardised daily change: `(P(t) - P(t-1)) / σ(t-1)` |
| `S_n(t)` | sum of the last n values of `z` (fewer at the start of the data) |

Dividing by `σ` puts calm and volatile assets on the same scale. `tanh(x)` is about `x` for small `x`
and levels off at -1 and +1, so one extreme move cannot create a huge position.
A positive signal means long, a negative one means short.

### 1. Breakout

    b_n      = 2 * (P(t) - low_n) / (high_n - low_n) - 1
    breakout = average of b_n over n in {20, 60, 120, 250}

`low_n` and `high_n` are the lowest and highest close in the last n days. `b_n` is +1 at the n-day
high, -1 at the n-day low and 0 in the middle. It starts after 20 days of data.
**Why it might work:** prices can keep moving as investors react slowly to information.
**Weakness:** false breakouts, sudden reversals and sideways markets.

### 2. Long-term reversal

    past     = S_750 - S_250
    reversal = -tanh( (past - mean of past over all assets) / √500 )

`past` covers the 500 days from about three years ago to one year ago. The minus sign means we buy
assets that lagged the others in that period and sell those that led. The latest year is left out so it
does not overlap with short-term momentum. The signal is zero until there are more than 250 days of data.
**Why it might work:** long periods of out- or underperformance have sometimes partly reversed.
**Weakness:** lasting structural changes, where a weak asset stays weak.

### 3. Skew

    g    = skewness of z over the last 250 days (at least 60)
    skew = -tanh(g)

`g` is positive when the largest moves are mostly upward and negative when they are mostly downward
(bias-corrected sample skewness).
**Why it might work:** investors may overpay for assets that can jump up, and demand a premium for
holding assets that can fall sharply.
**Weakness:** it loses when the assets with large drops keep falling, and a few days can change `g` a lot.

### 4. Monte Carlo (block bootstrap)

For each day t:

1. Take the last 250 values of `z`.
2. Draw two random blocks of 10 consecutive days and join them into one possible 20-day future.
3. Repeat 1000 times. The same days are drawn for all assets.
4. `mc = share of paths with a positive sum - share with a negative sum`

The result is between -1 and +1. Blocks keep some of the short-term dependence between days.
The random seed is fixed, so every run gives the same result. It is zero for the first 250 days.
**Limitation:** it assumes the near future resembles the last year, so it behaves much like a smoothed
momentum signal rather than a truly independent source.

### 5. Machine learning (walk-forward ridge regression)

    features x_n = S_n / √n  for n in {5, 20, 60, 120, 250}
    target   y   = (sum of z from day t+3 to day t+22) / √20
    weights  w   = (X'X + 1000 I)^-1 X'y
    ml(t)        = tanh( x(t)·w / standard deviation of the fitted values )

The model learns which horizons have predicted later moves. All assets are pooled, giving five weights
and no intercept. The penalty shrinks the weights toward zero to limit overfitting. It is refitted every
20 days, only on rows whose target is already known, and is zero for the first 500 days.
The horizon, refit interval and penalty were set once and not tuned.
**Weakness:** the relationship in past data may not hold. On its own it had Sharpe -0.12 on train and
0.89 on 2023, so there is little evidence that it has a stable edge.

### Combining them

    signal(t)   = (breakout + reversal + skew + mc + ml) / 5
    position(t) = signal(t) / σ(t)

Equal weights avoid fitting weights to past data. Dividing by `σ` gives each asset a similar amount of
risk per unit of signal. The position dated day t uses data up to day t and is traded on day t+2.
Sharpe does not change if all positions are multiplied by the same constant.

## Limiting overfitting
Conventional horizons, equal weights and no parameter optimisation for these signals.

## Testing
Output of `python3 strategy.py`, which runs `evaluation.py`:

| Key figure | Train 2015-2022 | Open validation 2023 |
|---|---|---|
| Sharpe | 0.76 | 0.67 |
| Sharpe with 1 day extra lag | 0.67 | 0.91 |
| Adjusted Sharpe | 0.53 | 0.66 |
| Average holding (days) | 11.4 | 10.2 |
| Position bias | 0.41 | -0.02 |
| Skewness (daily) | -0.91 | -0.02 |
| Kurtosis (daily) | 11.05 | 3.85 |

A separate NumPy/pandas copy of the evaluation formulas gave a 2016-2022 Sharpe of 0.81, with a 90%
block-bootstrap interval of 0.1 to 1.5. In that copy, positions computed on shorter samples equal those
computed on all data (no look-ahead found).

Without the machine-learning signal the Sharpe was 1.00 on train and 0.32 on 2023. Many signals were
compared and 2023 was visible during development, so the figures are likely optimistic.

## When it might fail
- Sharpe differs a lot between periods: there may be no edge in a new period.
- Sharp reversals and sideways markets.
- Losses can be large and sudden (negative skewness, fat tails in train).
- Assets are strongly correlated, so diversification is limited.
- Long-term reversal needs about three years of history.
