"""Full training loop with early stopping and plateau LR scheduling."""
import numpy as np
import jax

from config import EPOCHS, PATIENCE, MIN_DELTA, BATCH_SIZE, LR_INIT, RANDOM_SEED
from src.training.dataset import make_batches
from src.training.loss import make_optimizer, make_train_step, eval_step, PlateauScheduler


def train(params, train_data, val_data):
    current_lr = LR_INIT
    optimizer = make_optimizer(current_lr)
    opt_state = optimizer.init(params)
    train_step = make_train_step(optimizer)
    plateau = PlateauScheduler()

    best_val_loss = float('inf')
    best_params = params
    epochs_no_improve = 0
    key = jax.random.PRNGKey(RANDOM_SEED)

    train_loss_history = []
    val_loss_history = []

    for epoch in range(1, EPOCHS + 1):
        key, data_key = jax.random.split(key)
        train_losses = []

        for (xp, xv, xd), (yp, yv, yd) in make_batches(
                *train_data, batch_size=BATCH_SIZE, rng=data_key, shuffle=True):
            key, step_key = jax.random.split(key)
            params, opt_state, loss = train_step(
                params, opt_state, xp, xv, xd, yp, yv, yd, step_key
            )
            train_losses.append(float(loss))

        val_losses = []
        for (xp, xv, xd), (yp, yv, yd) in make_batches(
                *val_data, batch_size=BATCH_SIZE, rng=None, shuffle=False):
            key, step_key = jax.random.split(key)
            val_loss = eval_step(params, xp, xv, xd, yp, yv, yd, step_key)
            val_losses.append(float(val_loss))

        train_loss_mean = np.mean(train_losses)
        val_loss_mean = np.mean(val_losses)
        train_loss_history.append(train_loss_mean)
        val_loss_history.append(val_loss_mean)

        print(f"Epoch {epoch:3d} | train={train_loss_mean:.5f} | val={val_loss_mean:.5f}")

        new_lr, changed = plateau.step(val_loss_mean, current_lr)
        if changed:
            current_lr = new_lr
            optimizer = make_optimizer(current_lr)
            opt_state = optimizer.init(params)
            train_step = make_train_step(optimizer)
            print(f"           LR reduced to {current_lr:.2e}")

        if val_loss_mean < best_val_loss - MIN_DELTA:
            best_val_loss = val_loss_mean
            best_params = params
            epochs_no_improve = 0
            print(f"           New best val loss: {best_val_loss:.5f}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"\nEarly stopping at epoch {epoch}.")
                break

    return best_params, {
        'best_val_loss': best_val_loss,
        'train_loss_history': train_loss_history,
        'val_loss_history': val_loss_history,
    }
