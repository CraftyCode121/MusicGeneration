"""Sliding-window dataset construction, train/val split, and batching."""
import numpy as np
import jax
import jax.numpy as jnp

from config import SEQUENCE_LENGTH, BATCH_SIZE, VAL_FRAC


def make_windows(events: list, seq_len: int = SEQUENCE_LENGTH):
    arr = np.array(events, dtype=np.float32)
    p_arr, v_arr, d_arr = arr[:, 0], arr[:, 1], arr[:, 2]

    total = len(arr) - seq_len
    idx = np.arange(seq_len + 1)[None, :] + np.arange(total)[:, None]

    pw = p_arr[idx]
    vw = v_arr[idx]
    dw = d_arr[idx]

    X_p, y_p = pw[:, :-1], pw[:, -1]
    X_v, y_v = vw[:, :-1], vw[:, -1]
    X_d, y_d = dw[:, :-1], dw[:, -1]

    return (X_p, X_v, X_d), (y_p, y_v, y_d)


def train_test_split(inputs, targets, val_frac: float = VAL_FRAC):
    X_p, X_v, X_d = inputs
    y_p, y_v, y_d = targets
    n = len(X_p)
    split = int(n * (1 - val_frac))

    train = (X_p[:split], X_v[:split], X_d[:split]), \
            (y_p[:split], y_v[:split], y_d[:split])
    val = (X_p[split:], X_v[split:], X_d[split:]), \
          (y_p[split:], y_v[split:], y_d[split:])
    return train, val


def make_batches(inputs, targets, batch_size: int = BATCH_SIZE, rng=None, shuffle=True):
    X_p, X_v, X_d = inputs
    y_p, y_v, y_d = targets
    n = len(X_p)

    indices = np.arange(n)
    if shuffle and rng is not None:
        rng, sub = jax.random.split(rng)
        indices = jax.random.permutation(sub, n)
        indices = np.array(indices)

    for start in range(0, n - batch_size + 1, batch_size):
        idx = indices[start: start + batch_size]
        yield (
            (jnp.array(X_p[idx]), jnp.array(X_v[idx]), jnp.array(X_d[idx])),
            (jnp.array(y_p[idx]), jnp.array(y_v[idx]), jnp.array(y_d[idx])),
        )
