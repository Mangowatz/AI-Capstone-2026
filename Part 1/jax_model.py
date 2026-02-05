# python
import jax
import jax.numpy as jnp
import numpy as np
from typing import List, Tuple

Params = List[Tuple[jnp.ndarray, jnp.ndarray]]

def init_params(sizes: List[int], key: jax.random.PRNGKey) -> Params:
    """Simple Gaussian init: weights small, biases zero."""
    keys = jax.random.split(key, len(sizes) - 1)
    params = []
    for k, (n_in, n_out) in zip(keys, zip(sizes[:-1], sizes[1:])):
        w = jax.random.normal(k, (n_in, n_out)) * 0.01
        b = jnp.zeros((n_out,))
        params.append((w, b))
    return params

def forward(params: Params, x: jnp.ndarray) -> jnp.ndarray:
    """MLP forward: ReLU for hidden layers, final logits returned."""
    out = x
    for i, (w, b) in enumerate(params):
        out = jnp.dot(out, w) + b
        if i < len(params) - 1:
            out = jax.nn.relu(out)
    return out

def loss_fn(params: Params, x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    logits = forward(params, x)
    logp = jax.nn.log_softmax(logits)
    one_hot = jax.nn.one_hot(y, logits.shape[-1])
    return -jnp.mean(jnp.sum(one_hot * logp, axis=-1))

def accuracy(params: Params, x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    preds = jnp.argmax(forward(params, x), axis=-1)
    return jnp.mean(preds == y)

@jax.jit
def sgd_step(params: Params, x: jnp.ndarray, y: jnp.ndarray, lr: float):
    """Return (updated_params, loss)."""
    loss_val, grads = jax.value_and_grad(loss_fn)(params, x, y)
    new_params = jax.tree_util.tree_map(lambda p, g: p - lr * g, params, grads)
    return new_params, loss_val

if __name__ == "__main__":
    key = jax.random.PRNGKey(0)
    sizes = [8, 32, 3]  # input, hidden, output
    key, sub = jax.random.split(key)
    params = init_params(sizes, sub)

    N = 128
    rng = np.random.default_rng(0)
    X_np = rng.standard_normal((N, sizes[0])).astype(np.float32)
    y_np = rng.integers(0, sizes[-1], size=(N,))
    X, y = jnp.array(X_np), jnp.array(y_np)

    lr = 1e-2
    batch = 32
    for step in range(100):
        idx = rng.choice(N, batch, replace=False)
        xb, yb = X[idx], y[idx]
        params, loss = sgd_step(params, xb, yb, lr)
        if (step + 1) % 25 == 0:
            acc = accuracy(params, X, y)
            print(f"step {step+1}, loss {float(loss):.4f}, acc {float(acc):.4f}")
