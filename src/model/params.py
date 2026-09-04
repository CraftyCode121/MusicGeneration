"""Parameter initialization for the transformer + CfC hybrid model."""
import jax
import jax.numpy as jnp

from config import D_MODEL, NUM_HEADS, KEY_DIM, FF_DIM, NUM_BLOCKS, PROJ_DIM


def glorot(key, shape):
    fan = shape[0] + shape[1] if len(shape) == 2 else shape[-2] + shape[-1]
    limit = jnp.sqrt(6.0 / fan)
    return jax.random.uniform(key, shape, minval=-limit, maxval=limit)


def zeros(shape):
    return jnp.zeros(shape)


def ones(shape):
    return jnp.ones(shape)


def init_params(key):
    keys = jax.random.split(key, 64)
    k = iter(keys)

    params = {}

    for name in ('pitch', 'vel', 'dur'):
        params[f'{name}_proj'] = {
            'W': glorot(next(k), (1, PROJ_DIM)),
            'b': zeros((PROJ_DIM,)),
        }

    for i in range(NUM_BLOCKS):
        blk = {}
        blk['W_q'] = glorot(next(k), (D_MODEL, NUM_HEADS, KEY_DIM))
        blk['W_k'] = glorot(next(k), (D_MODEL, NUM_HEADS, KEY_DIM))
        blk['W_v'] = glorot(next(k), (D_MODEL, NUM_HEADS, KEY_DIM))
        blk['W_o'] = glorot(next(k), (NUM_HEADS * KEY_DIM, D_MODEL))
        blk['b_o'] = zeros((D_MODEL,))

        blk['ln1_scale'] = ones((D_MODEL,))
        blk['ln1_bias'] = zeros((D_MODEL,))
        blk['ln2_scale'] = ones((D_MODEL,))
        blk['ln2_bias'] = zeros((D_MODEL,))

        blk['ff1_W'] = glorot(next(k), (D_MODEL, FF_DIM))
        blk['ff1_b'] = zeros((FF_DIM,))
        blk['ff2_W'] = glorot(next(k), (FF_DIM, D_MODEL))
        blk['ff2_b'] = zeros((D_MODEL,))

        params[f'block_{i}'] = blk

    params['cfc'] = {
        'W_x': glorot(next(k), (D_MODEL, D_MODEL)),
        'W_h': glorot(next(k), (D_MODEL, D_MODEL)),
        'b': zeros((D_MODEL,)),
        'W_tau': glorot(next(k), (D_MODEL, D_MODEL)),
        'b_tau': ones((D_MODEL,)),
    }

    params['shared'] = {
        'W': glorot(next(k), (D_MODEL, 128)),
        'b': zeros((128,)),
    }

    for name in ('pitch_out', 'vel_out', 'dur_out'):
        params[name] = {
            'W': glorot(next(k), (128, 1)),
            'b': zeros((1,)),
        }

    return params
