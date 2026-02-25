"""
JAX/Flax DNN model architectures for TWAP/VWAP imitation learning.

Models:
    SimpleDNN  - 2 hidden layers (baseline)
    DeepDNN    - 6 hidden layers
    WideDNN    - 2 wide hidden layers
    CNN1D      - 1D convolutional over sliding window
    GRUModel   - GRU recurrent over sliding window

All models output 3-class logits: [HOLD, BUY, SELL].

Usage (standalone self-test):
    uv run python "Part 3/models.py"
"""

import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Sequence


NUM_CLASSES = 3   # HOLD=0, BUY=1, SELL=2


# ── 1. SimpleDNN ──────────────────────────────────────────────────────────────

class SimpleDNN(nn.Module):
    """2-hidden-layer MLP baseline."""
    hidden_size: int = 128
    dropout_rate: float = 0.2

    @nn.compact
    def __call__(self, x, train: bool = True):
        x = nn.Dense(self.hidden_size)(x)
        x = nn.relu(x)
        x = nn.Dropout(self.dropout_rate)(x, deterministic=not train)
        x = nn.Dense(self.hidden_size)(x)
        x = nn.relu(x)
        x = nn.Dropout(self.dropout_rate)(x, deterministic=not train)
        x = nn.Dense(NUM_CLASSES)(x)
        return x


# ── 2. DeepDNN ────────────────────────────────────────────────────────────────

class DeepDNN(nn.Module):
    """6-hidden-layer MLP with residual-style BatchNorm."""
    hidden_size: int = 128
    num_layers: int = 6
    dropout_rate: float = 0.2

    @nn.compact
    def __call__(self, x, train: bool = True):
        for _ in range(self.num_layers):
            x = nn.Dense(self.hidden_size)(x)
            x = nn.LayerNorm()(x)
            x = nn.relu(x)
            x = nn.Dropout(self.dropout_rate)(x, deterministic=not train)
        x = nn.Dense(NUM_CLASSES)(x)
        return x


# ── 3. WideDNN ────────────────────────────────────────────────────────────────

class WideDNN(nn.Module):
    """2-hidden-layer MLP with wider layers."""
    hidden_size: int = 512
    dropout_rate: float = 0.3

    @nn.compact
    def __call__(self, x, train: bool = True):
        x = nn.Dense(self.hidden_size)(x)
        x = nn.relu(x)
        x = nn.Dropout(self.dropout_rate)(x, deterministic=not train)
        x = nn.Dense(self.hidden_size)(x)
        x = nn.relu(x)
        x = nn.Dropout(self.dropout_rate)(x, deterministic=not train)
        x = nn.Dense(NUM_CLASSES)(x)
        return x


# ── 4. CNN1D ──────────────────────────────────────────────────────────────────

class CNN1D(nn.Module):
    """
    1D CNN over a sliding window of time-steps.
    Input shape: (batch, window, features)
    """
    filters: Sequence[int] = (64, 128, 64)
    kernel_size: int = 3
    dropout_rate: float = 0.2

    @nn.compact
    def __call__(self, x, train: bool = True):
        # x: (B, T, F)
        for f in self.filters:
            x = nn.Conv(features=f, kernel_size=(self.kernel_size,), padding="SAME")(x)
            x = nn.relu(x)
        # Global average pool over time dimension
        x = x.mean(axis=1)                                  # (B, last_filters)
        x = nn.Dense(128)(x)
        x = nn.relu(x)
        x = nn.Dropout(self.dropout_rate)(x, deterministic=not train)
        x = nn.Dense(NUM_CLASSES)(x)
        return x


# ── 5. GRUModel ───────────────────────────────────────────────────────────────

class GRUModel(nn.Module):
    """
    Single GRU layer over a sliding window.
    Input shape: (batch, window, features)
    """
    hidden_size: int = 128
    dropout_rate: float = 0.2

    @nn.compact
    def __call__(self, x, train: bool = True):
        # x: (B, T, F)  → ScanRNN expects (B, T, F)
        batch_size = x.shape[0]
        gru = nn.RNN(nn.GRUCell(self.hidden_size))
        # Flax RNN returns (carry, outputs); we just want last output
        outputs = gru(x)          # (B, T, hidden)
        h = outputs[:, -1, :]    # take last time step: (B, hidden)
        h = nn.Dropout(self.dropout_rate)(h, deterministic=not train)
        h = nn.Dense(64)(h)
        h = nn.relu(h)
        h = nn.Dense(NUM_CLASSES)(h)
        return h


# ── Registry ──────────────────────────────────────────────────────────────────

MODEL_REGISTRY = {
    "SimpleDNN": SimpleDNN,
    "DeepDNN":   DeepDNN,
    "WideDNN":   WideDNN,
    "CNN1D":     CNN1D,
    "GRU":       GRUModel,
}

# Which models require windowed input (B, T, F) vs flat (B, F)
WINDOWED_MODELS = {"CNN1D", "GRU"}


# ── Self-test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    rng = jax.random.PRNGKey(0)
    B, T, F = 8, 10, 29   # batch, window, features

    flat_x    = jnp.ones((B, F))
    windowed_x = jnp.ones((B, T, F))

    for name, ModelClass in MODEL_REGISTRY.items():
        model = ModelClass()
        x = windowed_x if name in WINDOWED_MODELS else flat_x
        init_rng, dropout_rng = jax.random.split(rng)
        params = model.init({"params": init_rng, "dropout": dropout_rng}, x, train=True)
        out = model.apply(params, x, train=False)
        print(f"  {name:12s} input={x.shape} → output={out.shape}")
    print("All models OK.")
