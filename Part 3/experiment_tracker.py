"""
Experiment tracker for TWAP/VWAP DNN training experiments.

Records per-epoch metrics and generates:
  - experiments/results.csv
  - experiments/plots/learning_curves_<run>.png
  - experiments/plots/comparison.png
"""

import os
import csv
import json
from typing import Dict, List, Optional
from dataclasses import dataclass, field, asdict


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
    strategy: str          # "twap" or "vwap"
    config: Dict = field(default_factory=dict)
    epochs: List[EpochRecord] = field(default_factory=list)

    # Final agent evaluation
    agent_train_acc: float = 0.0
    agent_test_acc: float  = 0.0
    agent_train_slippage_bps: float = 0.0
    agent_test_slippage_bps: float  = 0.0
    train_exec_rate: float = 0.0   # fraction of target qty executed on train
    test_exec_rate: float  = 0.0   # fraction of target qty executed on test


class ExperimentTracker:
    def __init__(self, out_dir: str):
        self.out_dir  = out_dir
        self.plot_dir = os.path.join(out_dir, "plots")
        os.makedirs(self.plot_dir, exist_ok=True)
        self.experiments: List[ExperimentResult] = []

    def new_experiment(self, run_id: str, model_name: str,
                       strategy: str, config: Dict) -> ExperimentResult:
        exp = ExperimentResult(run_id=run_id, model_name=model_name,
                               strategy=strategy, config=config)
        self.experiments.append(exp)
        return exp

    def log_epoch(self, exp: ExperimentResult, epoch: int,
                  train_loss: float, train_acc: float,
                  val_loss: float, val_acc: float):
        rec = EpochRecord(epoch, train_loss, train_acc, val_loss, val_acc)
        exp.epochs.append(rec)
        print(f"  [{exp.run_id}] epoch {epoch:03d} | "
              f"loss {train_loss:.4f}→{val_loss:.4f} | "
              f"acc  {train_acc:.3f}→{val_acc:.3f}")

    def finalize(self, exp: ExperimentResult,
                 agent_train_acc: float, agent_test_acc: float,
                 agent_train_slippage_bps: float, agent_test_slippage_bps: float,
                 train_exec_rate: float, test_exec_rate: float):
        exp.agent_train_acc          = agent_train_acc
        exp.agent_test_acc           = agent_test_acc
        exp.agent_train_slippage_bps = agent_train_slippage_bps
        exp.agent_test_slippage_bps  = agent_test_slippage_bps
        exp.train_exec_rate          = train_exec_rate
        exp.test_exec_rate           = test_exec_rate
        print(f"  [{exp.run_id}] agent train_acc={agent_train_acc:.3f} "
              f"test_acc={agent_test_acc:.3f} | "
              f"slippage train={agent_train_slippage_bps:+.1f}bps "
              f"test={agent_test_slippage_bps:+.1f}bps")

    # ── Persistence ───────────────────────────────────────────────────────────

    def save_csv(self):
        csv_path = os.path.join(self.out_dir, "results.csv")
        rows = []
        for exp in self.experiments:
            # Per-epoch rows
            for rec in exp.epochs:
                rows.append({
                    "run_id":          exp.run_id,
                    "model":           exp.model_name,
                    "strategy":        exp.strategy,
                    "epoch":           rec.epoch,
                    "train_loss":      round(rec.train_loss, 6),
                    "val_loss":        round(rec.val_loss,   6),
                    "train_acc":       round(rec.train_acc,  4),
                    "val_acc":         round(rec.val_acc,    4),
                    "agent_train_acc":          round(exp.agent_train_acc,          4),
                    "agent_test_acc":           round(exp.agent_test_acc,           4),
                    "agent_train_slippage_bps": round(exp.agent_train_slippage_bps, 2),
                    "agent_test_slippage_bps":  round(exp.agent_test_slippage_bps,  2),
                    "train_exec_rate":  round(exp.train_exec_rate, 4),
                    "test_exec_rate":   round(exp.test_exec_rate,  4),
                })
        if rows:
            fieldnames = list(rows[0].keys())
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            print(f"Saved results CSV → {csv_path}")

    def save_json(self):
        """Save full experiment configs and final metrics (no epoch data) as JSON."""
        data = []
        for exp in self.experiments:
            entry = {
                "run_id":      exp.run_id,
                "model":       exp.model_name,
                "strategy":    exp.strategy,
                "config":      exp.config,
                "best_val_acc": max((r.val_acc for r in exp.epochs), default=0.0),
                "agent_train_acc":          exp.agent_train_acc,
                "agent_test_acc":           exp.agent_test_acc,
                "agent_train_slippage_bps": exp.agent_train_slippage_bps,
                "agent_test_slippage_bps":  exp.agent_test_slippage_bps,
                "train_exec_rate":          exp.train_exec_rate,
                "test_exec_rate":           exp.test_exec_rate,
            }
            data.append(entry)
        json_path = os.path.join(self.out_dir, "summary.json")
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Saved summary JSON → {json_path}")

    # ── Plotting ──────────────────────────────────────────────────────────────

    def plot_learning_curves(self):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not available — skipping plots.")
            return

        for exp in self.experiments:
            if not exp.epochs:
                continue
            epochs     = [r.epoch     for r in exp.epochs]
            train_loss = [r.train_loss for r in exp.epochs]
            val_loss   = [r.val_loss   for r in exp.epochs]
            train_acc  = [r.train_acc  for r in exp.epochs]
            val_acc    = [r.val_acc    for r in exp.epochs]

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            fig.suptitle(f"{exp.run_id}  ({exp.model_name} / {exp.strategy.upper()})")

            ax1.plot(epochs, train_loss, label="Train")
            ax1.plot(epochs, val_loss,   label="Val",  linestyle="--")
            ax1.set_xlabel("Epoch"); ax1.set_ylabel("Cross-Entropy Loss")
            ax1.set_title("Loss"); ax1.legend()

            ax2.plot(epochs, train_acc, label="Train")
            ax2.plot(epochs, val_acc,   label="Val",  linestyle="--")
            ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
            ax2.set_title("Accuracy"); ax2.legend()

            plt.tight_layout()
            fname = os.path.join(self.plot_dir, f"learning_curve_{exp.run_id}.png")
            plt.savefig(fname, dpi=120)
            plt.close()

    def plot_comparison(self):
        """Bar chart comparing all models on test accuracy and slippage."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import numpy as np
        except ImportError:
            return

        if not self.experiments:
            return

        labels   = [e.run_id for e in self.experiments]
        test_acc = [e.agent_test_acc for e in self.experiments]
        slip_bps = [abs(e.agent_test_slippage_bps) for e in self.experiments]

        x = np.arange(len(labels))
        width = 0.35

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(14, len(labels)*1.5), 5))

        ax1.bar(x, test_acc, width, color="steelblue")
        ax1.set_xticks(x); ax1.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
        ax1.set_ylabel("Test Action Accuracy"); ax1.set_title("Agent Test Accuracy")
        ax1.axhline(1/3, color="red", linestyle="--", label="Random baseline (33%)")
        ax1.legend()

        ax2.bar(x, slip_bps, width, color="darkorange")
        ax2.set_xticks(x); ax2.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
        ax2.set_ylabel("|Slippage| (bps)"); ax2.set_title("Agent Test Slippage (|bps|)")

        plt.tight_layout()
        fname = os.path.join(self.plot_dir, "comparison.png")
        plt.savefig(fname, dpi=120)
        plt.close()
        print(f"Saved comparison plot → {fname}")
