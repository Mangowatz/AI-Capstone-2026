"""
Experiment tracker for TWAP/VWAP DNN training experiments.

Records per-epoch metrics and generates:
  - experiments/results.csv
  - experiments/summary.json
  - experiments/plots/learning_curves_<run>.png   (loss + accuracy vs epoch)
  - experiments/plots/final_accuracy.png           (bar chart across all runs)
  - experiments/plots/buy_timing_<run>.png         (mid-price + buy signals)
"""

import os
import csv
import json
from typing import Dict, List
from dataclasses import dataclass, field


@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float


@dataclass
class ExperimentResult:
    run_id: str
    model_name: str
    strategy: str
    config: Dict = field(default_factory=dict)
    epochs: List[EpochRecord] = field(default_factory=list)
    agent_train_acc: float = 0.0
    agent_test_acc: float  = 0.0
    agent_train_slippage_bps: float = 0.0
    agent_test_slippage_bps: float  = 0.0
    train_exec_rate: float = 0.0
    test_exec_rate: float  = 0.0


class ExperimentTracker:
    def __init__(self, out_dir: str):
        self.out_dir  = out_dir
        self.plot_dir = os.path.join(out_dir, "plots")
        os.makedirs(self.plot_dir, exist_ok=True)
        self.experiments: List[ExperimentResult] = []

    def new_experiment(self, run_id, model_name, strategy, config) -> ExperimentResult:
        exp = ExperimentResult(run_id=run_id, model_name=model_name,
                               strategy=strategy, config=config)
        self.experiments.append(exp)
        return exp

    def log_epoch(self, exp, epoch, train_loss, train_acc, val_loss, val_acc):
        rec = EpochRecord(epoch, train_loss, train_acc, val_loss, val_acc)
        exp.epochs.append(rec)
        print(f"  [{exp.run_id}] epoch {epoch:03d} | "
              f"loss {train_loss:.4f}→{val_loss:.4f} | "
              f"acc  {train_acc:.3f}→{val_acc:.3f}")

    def finalize(self, exp, agent_train_acc, agent_test_acc,
                 agent_train_slippage_bps, agent_test_slippage_bps,
                 train_exec_rate, test_exec_rate):
        exp.agent_train_acc          = agent_train_acc
        exp.agent_test_acc           = agent_test_acc
        exp.agent_train_slippage_bps = agent_train_slippage_bps
        exp.agent_test_slippage_bps  = agent_test_slippage_bps
        exp.train_exec_rate          = train_exec_rate
        exp.test_exec_rate           = test_exec_rate
        print(f"  [{exp.run_id}] agent train_acc={agent_train_acc:.3f} "
              f"test_acc={agent_test_acc:.3f} | "
              f"slip train={agent_train_slippage_bps:+.1f}bps "
              f"test={agent_test_slippage_bps:+.1f}bps")

    # ── Persistence ───────────────────────────────────────────────────────────

    def save_csv(self):
        rows = []
        for exp in self.experiments:
            for rec in exp.epochs:
                rows.append({
                    "run_id": exp.run_id, "model": exp.model_name,
                    "strategy": exp.strategy, "epoch": rec.epoch,
                    "train_loss": round(rec.train_loss, 6),
                    "val_loss":   round(rec.val_loss,   6),
                    "train_acc":  round(rec.train_acc,  4),
                    "val_acc":    round(rec.val_acc,    4),
                    "agent_train_acc":          round(exp.agent_train_acc, 4),
                    "agent_test_acc":           round(exp.agent_test_acc,  4),
                    "agent_train_slippage_bps": round(exp.agent_train_slippage_bps, 2),
                    "agent_test_slippage_bps":  round(exp.agent_test_slippage_bps,  2),
                    "train_exec_rate": round(exp.train_exec_rate, 4),
                    "test_exec_rate":  round(exp.test_exec_rate,  4),
                })
        if not rows:
            return
        csv_path = os.path.join(self.out_dir, "results.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved results CSV → {csv_path}")

    def save_json(self):
        data = [{
            "run_id": e.run_id, "model": e.model_name, "strategy": e.strategy,
            "config": e.config,
            "best_val_acc": max((r.val_acc for r in e.epochs), default=0.0),
            "agent_train_acc": e.agent_train_acc,
            "agent_test_acc":  e.agent_test_acc,
            "agent_train_slippage_bps": e.agent_train_slippage_bps,
            "agent_test_slippage_bps":  e.agent_test_slippage_bps,
            "train_exec_rate": e.train_exec_rate,
            "test_exec_rate":  e.test_exec_rate,
        } for e in self.experiments]
        json_path = os.path.join(self.out_dir, "summary.json")
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Saved summary JSON → {json_path}")

    # ── Plots ─────────────────────────────────────────────────────────────────

    def plot_learning_curves(self):
        """Per-experiment loss + accuracy vs epoch."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for exp in self.experiments:
            if not exp.epochs:
                continue
            epochs     = [r.epoch      for r in exp.epochs]
            train_loss = [r.train_loss  for r in exp.epochs]
            val_loss   = [r.val_loss    for r in exp.epochs]
            train_acc  = [r.train_acc   for r in exp.epochs]
            val_acc    = [r.val_acc     for r in exp.epochs]

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            strat = exp.strategy.upper()
            fig.suptitle(f"{exp.model_name} — {strat} | "
                         f"Final val acc: {val_acc[-1]:.1%}",
                         fontsize=13, fontweight="bold")

            # Loss
            ax1.plot(epochs, train_loss, label="Train", linewidth=1.8)
            ax1.plot(epochs, val_loss,   label="Val",   linewidth=1.8, linestyle="--")
            ax1.set_xlabel("Epoch"); ax1.set_ylabel("Cross-Entropy Loss")
            ax1.set_title("Loss"); ax1.legend(); ax1.grid(alpha=0.3)

            # Accuracy
            ax2.plot(epochs, train_acc, label="Train", linewidth=1.8)
            ax2.plot(epochs, val_acc,   label="Val",   linewidth=1.8, linestyle="--")
            ax2.axhline(1/3, color="grey", linestyle=":", linewidth=1, label="Random (33%)")
            ax2.set_ylim(0, 1.05)
            ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
            ax2.set_title("Accuracy"); ax2.legend(); ax2.grid(alpha=0.3)

            plt.tight_layout()
            fname = os.path.join(self.plot_dir,
                                 f"learning_curve_{exp.run_id}.png")
            plt.savefig(fname, dpi=130, bbox_inches="tight")
            plt.close()
            print(f"  Saved learning curve → {fname}")

    def plot_final_accuracy(self):
        """Bar chart of final train+test accuracy for every experiment."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        if not self.experiments:
            return

        labels     = [e.run_id for e in self.experiments]
        train_accs = [e.agent_train_acc for e in self.experiments]
        test_accs  = [e.agent_test_acc  for e in self.experiments]

        x    = np.arange(len(labels))
        w    = 0.35
        fig, ax = plt.subplots(figsize=(max(10, len(labels) * 1.4), 5))

        bars1 = ax.bar(x - w/2, train_accs, w, label="Train (episode)",
                       color="#4C72B0", alpha=0.85)
        bars2 = ax.bar(x + w/2, test_accs,  w, label="Test (held-out)",
                       color="#DD8452", alpha=0.85)

        ax.axhline(1/3, color="red", linestyle="--", linewidth=1.2,
                   label="Random baseline (33%)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Action Accuracy")
        ax.set_title("Agent Action Accuracy — All Experiments",
                     fontsize=13, fontweight="bold")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        # Value labels on bars
        for bar in list(bars1) + list(bars2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                    f"{h:.1%}", ha="center", va="bottom", fontsize=7)

        plt.tight_layout()
        fname = os.path.join(self.plot_dir, "final_accuracy.png")
        plt.savefig(fname, dpi=130, bbox_inches="tight")
        plt.close()
        print(f"  Saved final accuracy plot → {fname}")

    def plot_buy_timing(self, run_id: str, strategy: str,
                        mid_prices, times,
                        baseline_buys, dnn_buys,
                        split: str = "test"):
        """
        Plot mid-price over time with buy signals for the baseline and a DNN.

        Parameters
        ----------
        mid_prices  : array-like, mid price at each step
        times       : array-like, timestamp (seconds) at each step
        baseline_buys : boolean/int array, 1 where baseline buys
        dnn_buys      : boolean/int array, 1 where DNN buys
        split       : "train" or "test" label for the filename
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        mid   = np.asarray(mid_prices)
        t     = np.asarray(times)
        b_buy = np.asarray(baseline_buys, dtype=bool)
        d_buy = np.asarray(dnn_buys,      dtype=bool)

        fig, ax = plt.subplots(figsize=(14, 4))
        ax.plot(t, mid, color="#888888", linewidth=0.7, label="Mid price", zorder=1)

        # Baseline buys — green triangles below price
        if b_buy.any():
            ax.scatter(t[b_buy], mid[b_buy] - 0.01,
                       marker="^", color="green", s=80, zorder=3,
                       label=f"Baseline BUY  (n={b_buy.sum()})")

        # DNN buys — blue circles above price
        if d_buy.any():
            ax.scatter(t[d_buy], mid[d_buy] + 0.01,
                       marker="o", color="#4C72B0", s=60, zorder=3,
                       label=f"DNN BUY  (n={d_buy.sum()})")

        strat = strategy.upper()
        ax.set_xlabel("Time (seconds after midnight)")
        ax.set_ylabel("Mid Price ($)")
        ax.set_title(f"{run_id} — {strat} Buy Timing ({split} set)",
                     fontsize=12, fontweight="bold")
        ax.legend(loc="upper right")
        ax.grid(alpha=0.2)

        plt.tight_layout()
        fname = os.path.join(self.plot_dir,
                             f"buy_timing_{run_id}_{split}.png")
        plt.savefig(fname, dpi=130, bbox_inches="tight")
        plt.close()
        print(f"  Saved buy-timing plot → {fname}")
