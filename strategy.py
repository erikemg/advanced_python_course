import numpy as np
import polars as pl

import evaluation as ev

DATE = ev.DATE  # "AsOfDate"


def load_prices(path: str) -> pl.DataFrame:
    """Reads a long csv (date, asset, open, high, low, close, volume) and returns
    the format evaluation.py wants: AsOfDate + one close-price column per asset."""
    bars = pl.read_csv(path, try_parse_dates=True)
    prices = bars.pivot(on="asset", index="date", values="close").rename({"date": DATE})
    return prices.with_columns(pl.col(DATE).cast(pl.Date)).sort(DATE)


def rolling_sum(x: np.ndarray, n: int) -> np.ndarray:
    """Sum of the last n rows (fewer at the start of the data)."""
    c = np.cumsum(x, axis=0)
    c[n:] = c[n:] - c[:-n]
    return c


def demean(x: np.ndarray) -> np.ndarray:
    """Each asset relative to the average of all assets the same day."""
    return x - x.mean(axis=1, keepdims=True)


def monte_carlo(z: np.ndarray, window=250, horizon=20, block=10, paths=1000) -> np.ndarray:
    rng = np.random.default_rng(1)
    starts = rng.integers(0, window - block + 1, (paths, horizon // block))
    idx = (starts[:, :, None] + np.arange(block)).reshape(paths, -1)
    signal = np.zeros(z.shape)
    for t in range(window, len(z)):
        simulated = z[t - window + 1 : t + 1][idx].sum(axis=1)
        signal[t] = np.sign(simulated).mean(axis=0)
    return signal


def ridge_ml(z: np.ndarray, horizon=20, refit=20, penalty=1000.0, first=500) -> np.ndarray:
    windows = (5, 20, 60, 120, 250)
    x = np.stack([rolling_sum(z, n) / n**0.5 for n in windows], axis=2)  # days, assets, features
    total = np.cumsum(z, axis=0)
    y = np.zeros(z.shape)
    y[: -(horizon + 2)] = (total[horizon + 2 :] - total[2:-horizon]) / horizon**0.5

    signal = np.zeros(z.shape)
    for t in range(first, len(z), refit):
        known = t - horizon - 1  # targets of rows before this are fully observed on day t
        a = x[250:known].reshape(-1, len(windows))
        b = y[250:known].ravel()
        weights = np.linalg.solve(a.T @ a + penalty * np.eye(len(windows)), a.T @ b)
        scale = (a @ weights).std()
        if scale > 0:
            signal[t : t + refit] = np.tanh(x[t : t + refit] @ weights / scale)
    return signal


def my_strategy(prices: pl.DataFrame) -> pl.DataFrame:
    """Equal-weight blend of five signals, each sized by inverse volatility.

    A position dated day t uses closes up to day t only.
    """
    assets = [c for c in prices.columns if c != DATE]
    close = prices.drop(DATE).to_numpy().astype(float)

    change = np.diff(close, axis=0, prepend=np.nan)
    vol = np.full(close.shape, np.nan)  # 60-day std of daily price changes
    for t in range(20, len(close)):
        vol[t] = np.nanstd(change[max(1, t - 59) : t + 1], axis=0, ddof=1)
    vol[vol == 0] = np.nan

    # daily change in units of yesterday's volatility
    z = np.nan_to_num(change / np.vstack([vol[:1], vol[:-1]]))

    horizons = (20, 60, 120, 250)

    # breakout: where today's close sits in its n-day high-low range, from -1 to +1
    breakout = np.zeros(close.shape)
    for t in range(19, len(close)):
        for n in horizons:
            recent = close[max(0, t - n + 1) : t + 1]
            low, high = recent.min(axis=0), recent.max(axis=0)
            breakout[t] += (2 * (close[t] - low) / np.where(high > low, high - low, np.nan) - 1) / 4
    breakout = np.nan_to_num(breakout)

    # long-term reversal: against relative performance from 3 years ago up to 1 year ago
    past = rolling_sum(z, 750) - rolling_sum(z, 250)
    reversal = -np.tanh(demean(past) / 500**0.5)

    # skew: against assets with large upward spikes, for assets with large downward ones
    skew = np.zeros(z.shape)
    for t in range(59, len(z)):
        recent = z[max(0, t - 249) : t + 1]
        n = len(recent)
        dev = recent - recent.mean(axis=0)
        m2 = (dev**2).mean(axis=0)
        g1 = (dev**3).mean(axis=0) / np.where(m2 > 0, m2, np.nan) ** 1.5
        skew[t] = -np.tanh(g1 * (n * (n - 1)) ** 0.5 / (n - 2))
    skew = np.nan_to_num(skew)

    signal = (breakout + reversal + skew + monte_carlo(z) + ridge_ml(z)) / 5
    units = np.nan_to_num(signal / vol)

    return prices.select(DATE).with_columns([pl.Series(a, units[:, i]) for i, a in enumerate(assets)])


if __name__ == "__main__":
    train = load_prices("train.csv")
    val = load_prices("open_validation.csv")
    full = pl.concat([train, val])  # train is history for the rolling windows in validation
    val_start = val[DATE][0]

    print("Train:", ev.calc_key_figures(my_strategy(train), train))

    val_positions = my_strategy(full).filter(pl.col(DATE) >= val_start)
    print("Open validation:", ev.calc_key_figures(val_positions, full))
