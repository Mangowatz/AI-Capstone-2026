"""
Data pipeline for TWAP/VWAP imitation learning.

APPROACH: Sliding-window episodes.
  Rather than running ONE agent over the entire day (which gives only ~10 BUY labels
  out of 49k steps), we slice the day into many short, overlapping episodes.
  Each episode gets a fresh agent instance and produces a realistic mix of
  HOLD and BUY actions.

Episode design:
  - episode_len: number of steps per episode (e.g. 500)
  - stride: step between episode starts (e.g. 250) → overlapping episodes
  - Within each episode the agent tries to execute `total_qty` shares in
    `total_steps=episode_len` steps using batch_size lots.
  - Features are computed fresh per-episode (time / volume fractions restart).

Train/test split:
  - The LAST `TEST_EPISODES` non-overlapping episodes (or the final 100 raw steps,
    whichever we use for held-out evaluation).  We hold out the final 100 raw steps
    as a held-out test environment, and use all other episodes for training.

Usage:
    uv run python "Part 3/data_pipeline.py"
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict

PART3_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PART3_DIR)
from baseline_agent import BaselineAgent, ACTION_HOLD, ACTION_MARKET_BUY

SCALE_PRICE   = 10_000.0
HELD_OUT_STEPS  = 100   # kept for backward compat (used in train.py label sizing)
HELD_OUT_SECONDS = 300  # duration of held-out test window in seconds (default 5 min)

# Episode parameters
EPISODE_LEN   = 500         # steps per episode
STRIDE        = 100         # stride between episode starts
TOTAL_QTY     = 500         # shares each episode tries to execute
BATCH_SIZE    = 50          # lot size per trade → 10 batches of 50 = 500 shares
WINDOW        = 10          # lag window for CNN/GRU


# ── Data Loading ──────────────────────────────────────────────────────────────

def load_lobster(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    msg_files = glob.glob(os.path.join(data_dir, "*message*.csv"))
    ob_files  = glob.glob(os.path.join(data_dir, "*orderbook*.csv"))
    if not msg_files or not ob_files:
        raise FileNotFoundError(f"No LOBSTER files in {data_dir}")

    msg_cols  = ["Time", "Type", "OrderID", "Size", "Price", "Direction"]
    messages  = pd.read_csv(msg_files[0], header=None, names=msg_cols)
    orderbook = pd.read_csv(ob_files[0],  header=None)

    col_map = {0: "Ask_P1", 1: "Ask_S1", 2: "Bid_P1", 3: "Bid_S1"}
    orderbook.rename(columns=col_map, inplace=True)

    messages["Price"]   /= SCALE_PRICE
    orderbook["Ask_P1"] /= SCALE_PRICE
    orderbook["Bid_P1"] /= SCALE_PRICE

    # ── Restrict to the first 2 trading hours (9:30–11:30 AM) ────────────────
    # LOBSTER timestamps are seconds after midnight; market open = 34200s
    TWO_HOUR_END = 34200 + 2 * 3600   # = 41400s
    mask = messages["Time"] <= TWO_HOUR_END
    messages  = messages[mask].reset_index(drop=True)
    orderbook = orderbook[mask].reset_index(drop=True)
    # ─────────────────────────────────────────────────────────────────────────

    return messages, orderbook


# ── Per-Episode Feature + Label Builder ───────────────────────────────────────

def episode_features_labels(messages: pd.DataFrame,
                             orderbook: pd.DataFrame,
                             strategy: str,
                             total_qty: int = TOTAL_QTY,
                             batch_size: int = BATCH_SIZE) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build feature matrix and action labels for ONE episode slice.

    messages / orderbook: already sliced to the episode window.
    Returns X (n_steps, n_features) and y (n_steps,).
    """
    n = len(messages)
    if n < 2:
        return np.empty((0, 29)), np.empty(0, dtype=np.int32)

    # Raw arrays
    ask_p = orderbook["Ask_P1"].values.astype(float)
    bid_p = orderbook["Bid_P1"].values.astype(float)
    ask_s = orderbook["Ask_S1"].values.astype(float)
    bid_s = orderbook["Bid_S1"].values.astype(float)
    times = messages["Time"].values.astype(float)
    sizes = messages["Size"].values.astype(float)
    types = messages["Type"].values.astype(int)

    mid    = (ask_p + bid_p) / 2.0
    spread = ask_p - bid_p

    is_trade  = np.isin(types, [4, 5])
    trade_vol = np.where(is_trade, sizes, 0.0)
    cum_vol   = np.cumsum(trade_vol)
    total_vol = max(cum_vol[-1], 1.0)

    t_start  = times[0]
    t_end    = times[-1]
    duration = max(t_end - t_start, 1.0)

    num_batches = (total_qty + batch_size - 1) // batch_size

    # ── Simulate agent ────────────────────────────────────────────────────────
    agent = BaselineAgent(
        strategy    = strategy,
        total_qty   = total_qty,
        batch_size  = batch_size,
        total_steps = n,
        verbose     = False,
    )

    actions   = np.zeros(n, dtype=np.int32)
    remaining = total_qty

    for i in range(n):
        time_remaining_pct = max(0.0, (t_end - times[i]) / duration)
        action, _ = agent.get_action(
            features           = {},
            remaining_qty      = remaining,
            time_remaining_pct = time_remaining_pct,
            direction          = "buy",
            market_volume      = int(cum_vol[i]),
        )
        actions[i] = action
        if action in (1, 3):  # market/limit buy
            remaining = max(0, remaining - batch_size)

    # Map to 3-class: 0=HOLD, 1=BUY, 2=SELL
    y = np.zeros(n, dtype=np.int32)
    y[actions == 1] = 1
    y[actions == 3] = 1
    y[actions == 2] = 2
    y[actions == 4] = 2

    # ── Inventory tracking ────────────────────────────────────────────────────
    remaining_arr = np.zeros(n, dtype=float)
    batches_done  = np.zeros(n, dtype=float)
    rem  = float(total_qty)
    done = 0
    for i in range(n):
        remaining_arr[i] = rem
        batches_done[i]  = done
        if actions[i] in (1, 3):
            rem  = max(0.0, rem - batch_size)
            done += 1

    rem_frac    = remaining_arr / float(total_qty)
    bat_rem_frac = (num_batches - batches_done) / float(num_batches)

    # ── Temporal / volume features ────────────────────────────────────────────
    time_elapsed  = (times - t_start) / duration
    time_remain   = 1.0 - time_elapsed
    vol_frac      = cum_vol / total_vol

    # Rolling stats on mid-price
    mid_s    = pd.Series(mid)
    r5_mean  = mid_s.rolling(5,  min_periods=1).mean().values
    r10_mean = mid_s.rolling(10, min_periods=1).mean().values
    r20_mean = mid_s.rolling(20, min_periods=1).mean().values
    r5_std   = mid_s.rolling(5,  min_periods=2).std().fillna(0).values
    r10_std  = mid_s.rolling(10, min_periods=2).std().fillna(0).values

    mid_delta = np.diff(mid, prepend=mid[0])

    def lag(arr, k):
        out = np.empty_like(arr)
        out[:k] = arr[0]
        out[k:] = arr[:-k]
        return out

    X = np.column_stack([
        mid,                        # 0
        spread,                     # 1
        ask_p,                      # 2
        bid_p,                      # 3
        np.log1p(ask_s),            # 4
        np.log1p(bid_s),            # 5
        np.log1p(trade_vol),        # 6
        np.log1p(cum_vol),          # 7
        vol_frac,                   # 8
        time_elapsed,               # 9
        time_remain,                # 10
        r5_mean,                    # 11
        r10_mean,                   # 12
        r20_mean,                   # 13
        r5_std,                     # 14
        r10_std,                    # 15
        mid_delta,                  # 16
        rem_frac,                   # 17
        bat_rem_frac,               # 18
        lag(mid_delta, 1),          # 19
        lag(mid_delta, 2),          # 20
        lag(mid_delta, 3),          # 21
        lag(mid_delta, 4),          # 22
        lag(mid_delta, 5),          # 23
        lag(trade_vol, 1),          # 24
        lag(trade_vol, 2),          # 25
        lag(trade_vol, 3),          # 26
        lag(trade_vol, 4),          # 27
        lag(trade_vol, 5),          # 28
    ])
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X.astype(np.float32), y


# ── Sliding-window episode builder ────────────────────────────────────────────

def build_episodes(messages: pd.DataFrame,
                   orderbook: pd.DataFrame,
                   strategy: str,
                   episode_len: int = EPISODE_LEN,
                   stride: int = STRIDE) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tile the trading day into overlapping episodes, concatenate features+labels.
    """
    n = len(messages)
    all_X, all_y = [], []

    starts = list(range(0, n - episode_len + 1, stride))
    print(f"  [{strategy}] {len(starts)} episodes × {episode_len} steps "
          f"(stride={stride})")

    for s in starts:
        e  = s + episode_len
        mw = messages.iloc[s:e].reset_index(drop=True)
        ow = orderbook.iloc[s:e].reset_index(drop=True)
        X, y = episode_features_labels(mw, ow, strategy)
        if len(X) > 0:
            all_X.append(X)
            all_y.append(y)

    X_all = np.concatenate(all_X, axis=0)
    y_all = np.concatenate(all_y, axis=0)
    print(f"  [{strategy}] Total samples: {len(X_all)}, "
          f"HOLD={np.sum(y_all==0)}, BUY={np.sum(y_all==1)}, SELL={np.sum(y_all==2)}")
    return X_all, y_all


# ── Normalization ─────────────────────────────────────────────────────────────

def normalize(X_train: np.ndarray, X_test: np.ndarray):
    mu  = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std < 1e-8] = 1.0
    return (X_train - mu) / std, (X_test - mu) / std, mu, std


# ── Windowed dataset (for CNN/GRU) ────────────────────────────────────────────

def make_windowed(X: np.ndarray, y: np.ndarray, window: int = WINDOW):
    N, F = X.shape
    num = N - window
    if num <= 0:
        return np.empty((0, window, F), dtype=np.float32), np.empty(0, dtype=np.int32)
    Xw = np.zeros((num, window, F), dtype=np.float32)
    yw = np.zeros(num, dtype=np.int32)
    for i in range(num):
        Xw[i] = X[i:i + window]
        yw[i] = y[i + window - 1]
    return Xw, yw


# ── Main ──────────────────────────────────────────────────────────────────────

def build_and_save(data_dir: str, out_dir: str,
                   held_out_seconds: float = HELD_OUT_SECONDS):
    """Full pipeline: load → filter → episode-build → time-split → save."""
    os.makedirs(out_dir, exist_ok=True)

    print("Loading LOBSTER data...")
    messages, orderbook = load_lobster(data_dir)
    n = len(messages)

    # Time-based split: hold out the final `held_out_seconds` of data
    t_end   = messages["Time"].iloc[-1]
    t_split = t_end - held_out_seconds
    split_idx = int((messages["Time"] <= t_split).sum())
    print(f"  {n} rows total. "
          f"Split at row {split_idx} "
          f"(hold-out = last {held_out_seconds:.0f}s, "
          f"{n - split_idx} rows).")

    msg_train = messages.iloc[:split_idx].reset_index(drop=True)
    ob_train  = orderbook.iloc[:split_idx].reset_index(drop=True)
    msg_test  = messages.iloc[split_idx:].reset_index(drop=True)
    ob_test   = orderbook.iloc[split_idx:].reset_index(drop=True)

    for strategy in ("time", "volume"):
        tag = "twap" if strategy == "time" else "vwap"
        print(f"\nBuilding {tag.upper()} datasets...")

        # Training data → sliding episodes
        X_train, y_train = build_episodes(msg_train, ob_train, strategy)

        # Test data → single episode over the final 100 steps
        X_test, y_test = episode_features_labels(msg_test, ob_test, strategy)
        print(f"  [{tag}] Test: HOLD={np.sum(y_test==0)}, "
              f"BUY={np.sum(y_test==1)}, SELL={np.sum(y_test==2)}")

        # Normalize
        X_train_n, X_test_n, mu, std = normalize(
            X_train.astype(np.float32),
            X_test.astype(np.float32)
        )

        # Windowed
        Xw_train, yw_train = make_windowed(X_train_n, y_train)
        Xw_test,  yw_test  = make_windowed(X_test_n,  y_test)

        # Save flat
        np.savez_compressed(os.path.join(out_dir, f"{tag}_train.npz"),
                            X=X_train_n, y=y_train, mu=mu, std=std)
        np.savez_compressed(os.path.join(out_dir, f"{tag}_test.npz"),
                            X=X_test_n, y=y_test, mu=mu, std=std)
        # Save windowed
        np.savez_compressed(os.path.join(out_dir, f"{tag}_train_windowed.npz"),
                            X=Xw_train, y=yw_train)
        np.savez_compressed(os.path.join(out_dir, f"{tag}_test_windowed.npz"),
                            X=Xw_test, y=yw_test)

        print(f"  Saved {tag}_train.npz: X={X_train_n.shape}")
        print(f"  Saved {tag}_test.npz:  X={X_test_n.shape}")


if __name__ == "__main__":
    base   = os.path.dirname(PART3_DIR)
    data_d = os.path.join(base, "Datasets", "LOBSTER_SampleFile_GOOG_2012-06-21_1")
    out_d  = os.path.join(PART3_DIR, "data")
    build_and_save(data_d, out_d)
    print("\nData pipeline complete.")
