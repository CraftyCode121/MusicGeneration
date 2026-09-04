"""Loss functions, Adam optimizer factory, and a validation-plateau LR
scheduler.

Note on the LR scheduler: `train_step` is rebuilt (re-jitted) via
`make_train_step` every time the optimizer changes. Baking a fresh
`jax.jit` around the *current* optimizer is what makes the LR reduction
actually take effect — closing a jitted function over a python variable
that gets reassigned later would leave the old learning rate compiled in.
"""
import jax
import jax.numpy as jnp
import optax

from config import LR_INIT, LR_PLATEAU_FACTOR, LR_PLATEAU_PATIENCE, LR_MIN
from src.model.forward import forward


def mse(pred, target):
    return jnp.mean((pred.squeeze(-1) - target) ** 2)


def huber(pred, target, delta=0.1):
    r = jnp.abs(pred.squeeze(-1) - target)
    return jnp.mean(jnp.where(r <= delta, 0.5 * r ** 2, delta * (r - 0.5 * delta)))


def total_loss(params, pitch, vel, dur, y_pitch, y_vel, y_dur, training, key):
    p_pred, v_pred, d_pred = forward(params, pitch, vel, dur, training, key)
    return (
        1.0 * mse(p_pred, y_pitch) +
        0.5 * mse(v_pred, y_vel) +
        0.5 * huber(d_pred, y_dur)
    )


def make_optimizer(lr: float = LR_INIT):
    return optax.adam(lr)


class PlateauScheduler:
    def __init__(self, factor=LR_PLATEAU_FACTOR, patience=LR_PLATEAU_PATIENCE, min_lr=LR_MIN):
        self.factor = factor
        self.patience = patience
        self.min_lr = min_lr
        self._wait = 0
        self._best = float('inf')

    def step(self, val_loss, current_lr):
        if val_loss < self._best - 1e-4:
            self._best = val_loss
            self._wait = 0
            return current_lr, False
        self._wait += 1
        if self._wait >= self.patience:
            self._wait = 0
            new_lr = max(current_lr * self.factor, self.min_lr)
            return new_lr, True
        return current_lr, False


def make_train_step(optimizer):
    @jax.jit
    def train_step(params, opt_state, pitch, vel, dur, y_pitch, y_vel, y_dur, key):
        loss, grads = jax.value_and_grad(total_loss)(
            params, pitch, vel, dur, y_pitch, y_vel, y_dur, training=True, key=key
        )
        updates, opt_state_new = optimizer.update(grads, opt_state)
        params_new = optax.apply_updates(params, updates)
        return params_new, opt_state_new, loss
    return train_step


@jax.jit
def eval_step(params, pitch, vel, dur, y_pitch, y_vel, y_dur, key):
    return total_loss(params, pitch, vel, dur, y_pitch, y_vel, y_dur, training=False, key=key)
