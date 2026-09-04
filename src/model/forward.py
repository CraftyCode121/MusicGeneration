"""Forward pass: positional encoding, causal transformer blocks, a CfC
(closed-form continuous-time) recurrent head, and multi-task output layers
for pitch / velocity / duration."""
import jax
import jax.numpy as jnp

from config import D_MODEL, NUM_HEADS, KEY_DIM, DROPOUT, NUM_BLOCKS, SEQUENCE_LENGTH


def make_positional_encoding(seq_len: int, d_model: int) -> jnp.ndarray:
    positions = jnp.arange(seq_len)[:, None]
    dims = jnp.arange(d_model)[None, :]
    angles = positions / jnp.power(10000.0, (2 * (dims // 2)) / d_model)
    pe = jnp.where(dims % 2 == 0, jnp.sin(angles), jnp.cos(angles))
    return pe[None]


def make_causal_mask(seq_len: int) -> jnp.ndarray:
    mask = jnp.tril(jnp.ones((seq_len, seq_len)))
    return jnp.where(mask == 0, -1e9, 0.0)


PE = make_positional_encoding(SEQUENCE_LENGTH, D_MODEL)
CAUSAL_MASK = make_causal_mask(SEQUENCE_LENGTH)


def layer_norm(x, scale, bias, eps=1e-6):
    mean = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return scale * (x - mean) / jnp.sqrt(var + eps) + bias


def multihead_attention(x, blk, mask, training, dropout_key):
    B, S, _ = x.shape

    Q = jnp.einsum('bsd,dhk->bshk', x, blk['W_q'])
    K = jnp.einsum('bsd,dhk->bshk', x, blk['W_k'])
    V = jnp.einsum('bsd,dhk->bshk', x, blk['W_v'])

    scale = jnp.sqrt(jnp.float32(KEY_DIM))
    scores = jnp.einsum('bshk,bthk->bhst', Q, K) / scale
    scores = scores + mask[None, None, :, :]
    attn = jax.nn.softmax(scores, axis=-1)

    if training:
        drop_key, dropout_key = jax.random.split(dropout_key)
        keep = jax.random.bernoulli(drop_key, 1.0 - DROPOUT, attn.shape)
        attn = jnp.where(keep, attn / (1.0 - DROPOUT), 0.0)

    out = jnp.einsum('bhst,bthk->bshk', attn, V)
    out = out.reshape(B, S, NUM_HEADS * KEY_DIM)
    out = out @ blk['W_o'] + blk['b_o']
    return out


def transformer_block(x, blk, mask, training, key):
    key, k1, k2 = jax.random.split(key, 3)

    attn = multihead_attention(x, blk, mask, training, k1)
    x = layer_norm(x + attn, blk['ln1_scale'], blk['ln1_bias'])

    ff = jax.nn.relu(x @ blk['ff1_W'] + blk['ff1_b'])
    if training:
        k2, kd = jax.random.split(k2)
        ff = jnp.where(jax.random.bernoulli(kd, 1.0 - DROPOUT, ff.shape),
                       ff / (1.0 - DROPOUT), 0.0)
    ff = ff @ blk['ff2_W'] + blk['ff2_b']
    x = layer_norm(x + ff, blk['ln2_scale'], blk['ln2_bias'])
    return x


def cfc_step(h_prev, x_t, cfc_params):
    p = cfc_params
    z = jnp.tanh(x_t @ p['W_x'] + h_prev @ p['W_h'] + p['b'])
    tau = jax.nn.sigmoid(x_t @ p['W_tau'] + p['b_tau'])
    h_new = h_prev + tau * (z - h_prev)
    return h_new


def cfc_scan(x_seq, cfc_params):
    B = x_seq.shape[0]
    h0 = jnp.zeros((B, D_MODEL))

    x_T = jnp.transpose(x_seq, (1, 0, 2))

    def step(h, x_t):
        h_new = cfc_step(h, x_t, cfc_params)
        return h_new, None

    h_final, _ = jax.lax.scan(step, h0, x_T)
    return h_final


def forward(params, pitch, vel, dur, training: bool, key):
    B, S = pitch.shape

    p = pitch[:, :, None] @ params['pitch_proj']['W'] + params['pitch_proj']['b']
    v = vel[:, :, None] @ params['vel_proj']['W'] + params['vel_proj']['b']
    d = dur[:, :, None] @ params['dur_proj']['W'] + params['dur_proj']['b']

    x = jnp.concatenate([p, v, d], axis=-1) + PE

    for i in range(NUM_BLOCKS):
        key, subkey = jax.random.split(key)
        x = transformer_block(x, params[f'block_{i}'], CAUSAL_MASK, training, subkey)

    x = cfc_scan(x, params['cfc'])

    x = jax.nn.relu(x @ params['shared']['W'] + params['shared']['b'])
    if training:
        key, kd = jax.random.split(key)
        x = jnp.where(jax.random.bernoulli(kd, 1.0 - DROPOUT, x.shape),
                       x / (1.0 - DROPOUT), 0.0)

    pitch_out = jax.nn.sigmoid(x @ params['pitch_out']['W'] + params['pitch_out']['b'])
    vel_out = jax.nn.sigmoid(x @ params['vel_out']['W'] + params['vel_out']['b'])
    dur_out = jax.nn.softplus(x @ params['dur_out']['W'] + params['dur_out']['b'])

    return pitch_out, vel_out, dur_out
