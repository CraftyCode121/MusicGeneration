"""Autoregressive generation from a trained model."""
import jax
import jax.numpy as jnp

from config import SEQUENCE_LENGTH, GENERATION_STEPS, GENERATION_TEMPERATURE, RANDOM_SEED
from src.model.forward import forward
from src.data.binning import denormalize_duration


@jax.jit
def predict_step(params, pitch, vel, dur, key):
    return forward(params, pitch, vel, dur, training=False, key=key)


def generate(params, seed_events: list, n_steps: int = GENERATION_STEPS,
             temperature: float = GENERATION_TEMPERATURE, key=None):
    if key is None:
        key = jax.random.PRNGKey(RANDOM_SEED)

    seq = list(seed_events[-SEQUENCE_LENGTH:])
    generated = []

    for _ in range(n_steps):
        pad_len = SEQUENCE_LENGTH - len(seq)
        window = [(0., 0., 0.)] * pad_len + seq[-SEQUENCE_LENGTH:]

        p_in = jnp.array([[e[0] for e in window]])
        v_in = jnp.array([[e[1] for e in window]])
        d_in = jnp.array([[e[2] for e in window]])

        key, pred_key, noise_key = jax.random.split(key, 3)
        p_pred, v_pred, d_pred = predict_step(params, p_in, v_in, d_in, pred_key)

        noise = jax.random.normal(noise_key, (3,)) * jnp.array(
            [0.05 * temperature, 0.05 * temperature, 0.02 * temperature]
        )
        p_s = float(jnp.clip(p_pred[0, 0] + noise[0], 0., 1.))
        v_s = float(jnp.clip(v_pred[0, 0] + noise[1], 0., 1.))
        d_s = float(jnp.maximum(d_pred[0, 0] + noise[2], 0.01))

        seq.append((p_s, v_s, d_s))
        generated.append((
            int(round(p_s * 127)),
            int(round(v_s * 127)),
            denormalize_duration(d_s),
        ))

    return generated
