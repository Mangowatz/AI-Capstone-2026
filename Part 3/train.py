"""
train.py — Main training script for TWAP/VWAP DNN imitation learning.

Trains 5 model architectures on both TWAP and VWAP tasks (10 experiments).
Evaluates each trained model as an agent on the training data slice and the
held-out final-100-step test set.

Usage:
    uv run python "Part 3/train.py"
"""

import os
import sys
import time
import numpy as np

import jax
import jax.numpy as jnp
from flax.training import train_state
import optax

PART3_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PART3_DIR)

from data_pipeline   import (build_and_save, load_lobster,
                              episode_features_labels, normalize, make_windowed,
                              HELD_OUT_SECONDS, TOTAL_QTY, BATCH_SIZE,
                              EPISODE_LEN, STRIDE, WINDOW)
from models          import MODEL_REGISTRY, WINDOWED_MODELS, NUM_CLASSES
from experiment_tracker import ExperimentTracker

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(PART3_DIR)
DATA_DIR   = os.path.join(BASE_DIR, "Datasets", "LOBSTER_SampleFile_GOOG_2012-06-21_1")
OUT_DIR    = os.path.join(PART3_DIR, "data")
EXP_DIR    = os.path.join(PART3_DIR, "experiments")

EPOCHS        = 30
BATCH_SIZE_TR = 256
LEARNING_RATE = 3e-4
SEED          = 42

# ── Test-set size (in seconds of market time) ─────────────────────────────────
# Change this to control how much of the end of the 2-hour window is held out.
# Default: 300s (5 minutes). The pipeline will find the last timestamp and
# subtract HELD_OUT_SECONDS to compute the train/test split row index.
HELD_OUT_SECONDS = 300   # seconds
# ─────────────────────────────────────────────────────────────────────────────

MODELS_TO_TRAIN = ["SimpleDNN", "DeepDNN", "WideDNN"]   # CNN1D/GRU deferred
STRATEGIES      = ["time", "volume"]


# ── Utilities ─────────────────────────────────────────────────────────────────

def make_batches(X, y, batch_size, rng):
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    for s in range(0, len(X), batch_size):
        e = min(s + batch_size, len(X))
        yield X[s:e], y[s:e]


def cross_entropy(logits, labels):
    one_hot  = jax.nn.one_hot(labels, NUM_CLASSES)
    log_prob = jax.nn.log_softmax(logits, axis=-1)
    return -jnp.mean(jnp.sum(one_hot * log_prob, axis=-1))


def accuracy(logits, labels):
    return jnp.mean(jnp.argmax(logits, axis=-1) == labels)


def create_state(model, sample_x, rng, lr):
    init_rng, drop_rng = jax.random.split(rng)
    params = model.init({"params": init_rng, "dropout": drop_rng},
                        sample_x, train=True)
    tx = optax.adam(lr)
    return train_state.TrainState.create(
        apply_fn=model.apply, params=params, tx=tx)


@jax.jit
def train_step(state, x, y, drop_rng):
    def loss_fn(params):
        logits = state.apply_fn(params, x, train=True,
                                rngs={"dropout": drop_rng})
        return cross_entropy(logits, y), logits
    (loss, logits), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    state = state.apply_gradients(grads=grads)
    return state, loss, accuracy(logits, y)


@jax.jit
def eval_step(state, x, y):
    logits = state.apply_fn(state.params, x, train=False)
    return cross_entropy(logits, y), accuracy(logits, y)


# ── Agent Evaluation ──────────────────────────────────────────────────────────

def run_agent_eval(state, X_flat, X_wind, y_true,
                   model_name, messages, orderbook, strategy, tag):
    """
    Predict actions with the trained model and evaluate:
      - action accuracy vs baseline ground truth
      - execution slippage vs TWAP/VWAP benchmark
    """
    SCALE = 10_000.0
    n = len(X_flat)

    # Predict
    if model_name in WINDOWED_MODELS:
        logits  = state.apply_fn(state.params, jnp.asarray(X_wind), train=False)
        pred_w  = np.argmax(np.array(logits), axis=-1)
        pad     = n - len(pred_w)
        pred    = np.concatenate([np.zeros(pad, dtype=np.int32), pred_w])
    else:
        logits = state.apply_fn(state.params, jnp.asarray(X_flat), train=False)
        pred   = np.argmax(np.array(logits), axis=-1)

    act_acc = float(np.mean(pred == y_true))

    # Benchmark price
    ask_p = orderbook["Ask_P1"].values
    bid_p = orderbook["Bid_P1"].values
    types = messages["Type"].values
    sizes = messages["Size"].values
    trade_mask = np.isin(types, [4, 5])

    if strategy == "time":
        mid    = (ask_p + bid_p) / 2.0
        times  = messages["Time"].values.astype(float)
        dts    = np.diff(times, prepend=times[0])
        dts    = np.where(dts > 0, dts, 0)
        total_d = dts.sum()
        bench   = float(np.sum(mid * dts) / total_d) if total_d > 0 else float(mid.mean())
    else:
        prices_raw = messages["Price"].values
        dv  = (prices_raw * sizes * trade_mask).sum()
        tv  = (sizes * trade_mask).sum()
        bench = float(dv / tv) if tv > 0 else float((ask_p + bid_p).mean() / 2)

    # Simulate execution
    remaining    = TOTAL_QTY
    exec_trades  = []
    for i in range(n):
        if remaining <= 0:
            break
        if pred[i] == 1:   # BUY
            ep  = ask_p[i] if ask_p[i] > 0 else (ask_p[i] + bid_p[i]) / 2
            qty = min(BATCH_SIZE, remaining)
            exec_trades.append({"price": ep, "qty": qty})
            remaining -= qty

    exec_qty  = sum(t["qty"] for t in exec_trades)
    exec_rate = exec_qty / TOTAL_QTY

    if exec_trades and exec_qty > 0:
        avg_exec     = sum(t["price"] * t["qty"] for t in exec_trades) / exec_qty
        slip_bps     = ((avg_exec - bench) / bench) * 10_000
    else:
        slip_bps = float("nan")

    print(f"    [{tag}] action_acc={act_acc:.3f}  exec_rate={exec_rate:.2%}  "
          f"slip={slip_bps:+.1f}bps  bench=${bench:.4f}")
    return {
        "action_acc": act_acc, "slip_bps": slip_bps, "exec_rate": exec_rate,
        "dnn_buys":      (pred == 1).astype(np.int32),
        "baseline_buys": (np.asarray(y_true) == 1).astype(np.int32),
        "mid_prices": (ask_p[:n] + bid_p[:n]) / 2.0,
        "times":      messages["Time"].values[:n].astype(float),
    }


# ── Train One Experiment ──────────────────────────────────────────────────────

def train_model(model_name, strategy,
                X_train, y_train, X_test, y_test,
                Xw_train, Xw_test,
                # Pre-built episode arrays for agent evaluation (avoid size mismatch)
                X_ep_n, y_ep, Xw_ep, msg_ep, ob_ep,
                X_te_n, y_te, Xw_te, msg_te, ob_te,
                rng_key, tracker):

    tag    = "twap" if strategy == "time" else "vwap"
    run_id = f"{model_name}_{tag}"
    print(f"\n{'='*60}")
    print(f"  {run_id}  ({EPOCHS} epochs)")
    print(f"{'='*60}")

    model    = MODEL_REGISTRY[model_name]()
    windowed = model_name in WINDOWED_MODELS

    if windowed:
        sample_x = jnp.ones((1, WINDOW, X_train.shape[-1]))
        Xtr, ytr = Xw_train, y_train[WINDOW - 1:]
        Xvl, yvl = Xw_test,  y_test[WINDOW - 1:] if len(y_test) > WINDOW else y_test
    else:
        sample_x = jnp.ones((1, X_train.shape[-1]))
        Xtr, ytr = X_train, y_train
        Xvl, yvl = X_test,  y_test

    rng_key, init_key = jax.random.split(rng_key)
    state = create_state(model, sample_x, init_key, LEARNING_RATE)

    config = {"epochs": EPOCHS, "batch_size": BATCH_SIZE_TR,
              "lr": LEARNING_RATE, "windowed": windowed}
    exp = tracker.new_experiment(run_id, model_name, tag, config)
    np_rng = np.random.default_rng(SEED)

    for epoch in range(1, EPOCHS + 1):
        # Train
        t_losses, t_accs = [], []
        rng_key, drop_key = jax.random.split(rng_key)
        for xb, yb in make_batches(Xtr, ytr, BATCH_SIZE_TR, np_rng):
            drop_key, dk = jax.random.split(drop_key)
            state, loss, acc = train_step(
                state,
                jnp.asarray(xb, dtype=jnp.float32),
                jnp.asarray(yb, dtype=jnp.int32),
                dk)
            t_losses.append(float(loss)); t_accs.append(float(acc))

        # Eval
        v_losses, v_accs = [], []
        for s in range(0, len(Xvl), BATCH_SIZE_TR):
            e  = min(s + BATCH_SIZE_TR, len(Xvl))
            vl, va = eval_step(
                state,
                jnp.asarray(Xvl[s:e], dtype=jnp.float32),
                jnp.asarray(yvl[s:e], dtype=jnp.int32))
            v_losses.append(float(vl)); v_accs.append(float(va))

        tracker.log_epoch(exp, epoch,
                          float(np.mean(t_losses)), float(np.mean(t_accs)),
                          float(np.mean(v_losses)), float(np.mean(v_accs)))

    # Agent evaluation — use pre-sliced episode arrays (aligned with msg/ob)
    print(f"  Agent evaluation [{run_id}]:")
    tr_res = run_agent_eval(state, X_ep_n, Xw_ep, y_ep,
                            model_name, msg_ep, ob_ep, strategy,
                            f"{run_id}/train")
    te_res = run_agent_eval(state, X_te_n, Xw_te, y_te,
                            model_name, msg_te, ob_te, strategy,
                            f"{run_id}/test")

    slip_train = tr_res["slip_bps"] if not np.isnan(tr_res["slip_bps"]) else 0.0
    slip_test  = te_res["slip_bps"] if not np.isnan(te_res["slip_bps"]) else 0.0

    tracker.finalize(exp,
                     agent_train_acc          = tr_res["action_acc"],
                     agent_test_acc           = te_res["action_acc"],
                     agent_train_slippage_bps = slip_train,
                     agent_test_slippage_bps  = slip_test,
                     train_exec_rate          = tr_res["exec_rate"],
                     test_exec_rate           = te_res["exec_rate"])

    # ── Plots ─────────────────────────────────────────────────────────────────
    tracker.plot_learning_curves()  # saves learning_curve_<run_id>.png

    # Buy timing — train episode
    tracker.plot_buy_timing(
        run_id, strategy,
        mid_prices    = tr_res["mid_prices"],
        times         = tr_res["times"],
        baseline_buys = tr_res["baseline_buys"],
        dnn_buys      = tr_res["dnn_buys"],
        split="train")

    # Buy timing — test window
    tracker.plot_buy_timing(
        run_id, strategy,
        mid_prices    = te_res["mid_prices"],
        times         = te_res["times"],
        baseline_buys = te_res["baseline_buys"],
        dnn_buys      = te_res["dnn_buys"],
        split="test")

    return state


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(EXP_DIR, exist_ok=True)

    # Rebuild datasets
    print("Building datasets (episode-based)...")
    build_and_save(DATA_DIR, OUT_DIR, held_out_seconds=HELD_OUT_SECONDS)

    # Load raw data for agent evaluation
    print("\nLoading raw LOBSTER data...")
    messages, orderbook = load_lobster(DATA_DIR)
    t_end   = messages["Time"].iloc[-1]
    t_split = t_end - HELD_OUT_SECONDS
    split_idx = int((messages["Time"] <= t_split).sum())
    msg_tr = messages.iloc[:split_idx].reset_index(drop=True)
    ob_tr  = orderbook.iloc[:split_idx].reset_index(drop=True)
    msg_te = messages.iloc[split_idx:].reset_index(drop=True)
    ob_te  = orderbook.iloc[split_idx:].reset_index(drop=True)
    print(f"  Train rows: {len(msg_tr)}  |  Test rows: {len(msg_te)} "
          f"({HELD_OUT_SECONDS:.0f}s held out)")

    tracker = ExperimentTracker(EXP_DIR)
    rng     = jax.random.PRNGKey(SEED)

    for strategy in STRATEGIES:
        tag = "twap" if strategy == "time" else "vwap"
        print(f"\n{'#'*60}\n  Strategy: {tag.upper()}\n{'#'*60}")

        tr  = np.load(os.path.join(OUT_DIR, f"{tag}_train.npz"))
        te  = np.load(os.path.join(OUT_DIR, f"{tag}_test.npz"))
        trw = np.load(os.path.join(OUT_DIR, f"{tag}_train_windowed.npz"))
        tew = np.load(os.path.join(OUT_DIR, f"{tag}_test_windowed.npz"))

        X_train, y_train = tr["X"], tr["y"]
        X_test,  y_test  = te["X"], te["y"]
        Xw_train         = trw["X"]
        Xw_test          = tew["X"]

        print(f"  Train X={X_train.shape}  y: HOLD={np.sum(y_train==0)} "
              f"BUY={np.sum(y_train==1)}")
        print(f"  Test  X={X_test.shape}   y: HOLD={np.sum(y_test==0)} "
              f"BUY={np.sum(y_test==1)}")

        # Pre-build episode arrays for agent evaluation
        # Training eval: first EPISODE_LEN steps (a full representative episode)
        mu, std_arr = tr["mu"], tr["std"]
        ep_len = min(EPISODE_LEN, len(msg_tr))
        msg_ep = msg_tr.iloc[:ep_len].reset_index(drop=True)
        ob_ep  = ob_tr.iloc[:ep_len].reset_index(drop=True)
        X_ep, y_ep = episode_features_labels(msg_ep, ob_ep, strategy)
        X_ep_n = ((X_ep - mu) / np.where(std_arr < 1e-8, 1.0, std_arr)).astype(np.float32)
        Xw_ep, _   = make_windowed(X_ep_n, y_ep, WINDOW)

        # Test eval: the held-out 100 steps
        X_te, y_te = episode_features_labels(msg_te, ob_te, strategy)
        X_te_n = ((X_te - mu) / np.where(std_arr < 1e-8, 1.0, std_arr)).astype(np.float32)
        Xw_te, _   = make_windowed(X_te_n, y_te, WINDOW)

        for model_name in MODELS_TO_TRAIN:
            rng, sub = jax.random.split(rng)
            train_model(
                model_name, strategy,
                X_train, y_train,
                X_test,  y_test,
                Xw_train, Xw_test,
                X_ep_n, y_ep, Xw_ep, msg_ep, ob_ep,
                X_te_n, y_te, Xw_te, msg_te, ob_te,
                sub, tracker,
            )

    print("\n" + "="*60)
    print("  Saving results...")
    tracker.save_csv()
    tracker.save_json()
    tracker.plot_final_accuracy()   # bar chart across all 6 runs
    print("Done! Results in:", EXP_DIR)


if __name__ == "__main__":
    main()
