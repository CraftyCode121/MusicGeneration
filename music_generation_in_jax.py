# %% [code]
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# %% [code] {"execution":{"iopub.status.busy":"2026-03-26T22:51:47.883400Z","iopub.execute_input":"2026-03-26T22:51:47.883546Z","iopub.status.idle":"2026-03-26T22:51:49.414537Z","shell.execute_reply.started":"2026-03-26T22:51:47.883530Z","shell.execute_reply":"2026-03-26T22:51:49.413343Z"}}
# Cell 1 — Download & Discover MIDI Files
import os

# Download MAESTRO MIDI-only dataset (~57MB)
!wget -q 'https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip' \
     -O 'maestro.zip'
!unzip -q maestro.zip -d /kaggle/working/maestro/

# Discover all MIDI files
midi_files = [
    os.path.join(root, f)
    for root, _, files in os.walk('/kaggle/working/maestro/')
    for f in files
    if f.endswith('.midi') or f.endswith('.mid')
]

print(f"Done! Found {len(midi_files)} MIDI files")
print(f"Example: {midi_files[0]}")

# %% [code] {"execution":{"iopub.status.busy":"2026-03-26T22:53:12.011065Z","iopub.execute_input":"2026-03-26T22:53:12.011484Z","iopub.status.idle":"2026-03-26T22:53:12.019204Z","shell.execute_reply.started":"2026-03-26T22:53:12.011457Z","shell.execute_reply":"2026-03-26T22:53:12.018214Z"}}
# Cell 2 — Binning & Normalization Utilities
import math

# ── Constants ──────────────────────────────────────────────────────────────
MAX_DURATION_QL = 4.0       # cap at 1 whole note in quarter lengths
DURATION_BINS   = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]

# ── Velocity: 5 buckets (0=rest, 1=pp, 2=p, 3=mp, 4=f) ───────────────────
def bin_velocity(velocity: int) -> int:
    if velocity == 0:   return 0
    if velocity <= 31:  return 1
    if velocity <= 63:  return 2
    if velocity <= 95:  return 3
    return 4

# ── Duration: nearest standard note length ────────────────────────────────
def bin_duration(duration: float) -> int:
    return min(range(len(DURATION_BINS)),
               key=lambda i: abs(DURATION_BINS[i] - duration))

def unbin_duration(bin_index: int) -> float:
    return DURATION_BINS[bin_index]

# ── Continuous normalization (used for model I/O) ─────────────────────────
def normalize_pitch(midi_int: int) -> float:
    return midi_int / 127.0

def normalize_velocity(vel_int: int) -> float:
    return (vel_int or 64) / 127.0

def normalize_duration(quarter_len: float) -> float:
    ql = min(float(quarter_len), MAX_DURATION_QL)
    return math.log1p(ql) / math.log1p(MAX_DURATION_QL)

def denormalize_duration(norm: float) -> float:
    """Inverse of normalize_duration."""
    return math.expm1(norm * math.log1p(MAX_DURATION_QL))

print("Utility functions ready.")
print(f"  bin_velocity(64)  → {bin_velocity(64)}")
print(f"  bin_duration(0.5) → {bin_duration(0.5)}")
print(f"  normalize_pitch(60) → {normalize_pitch(60):.4f}")

# %% [code] {"execution":{"iopub.status.busy":"2026-03-26T22:53:49.069211Z","iopub.execute_input":"2026-03-26T22:53:49.069575Z","iopub.status.idle":"2026-03-26T23:04:57.973035Z","shell.execute_reply.started":"2026-03-26T22:53:49.069552Z","shell.execute_reply":"2026-03-26T23:04:57.972024Z"}}
# Cell 3 — Parse MIDI Files → Normalized Event Sequences
from music21 import converter

def load_maestro(midi_files: list, max_files: int = 100) -> list:
    """
    Returns a flat list of (pitch_norm, vel_norm, dur_norm) float tuples.
    All values in [0, 1] — ready to feed into the model.
    """
    sequences = []
    print(f"Loading {max_files} files...")

    for i, path in enumerate(midi_files[:max_files]):
        try:
            score = converter.parse(path)
            part  = score.parts[0] if score.parts else score
            events = []

            for el in part.flatten().notesAndRests:
                if el.isNote:
                    events.append((
                        normalize_pitch(el.pitch.midi),
                        normalize_velocity(el.volume.velocity or 64),
                        normalize_duration(el.duration.quarterLength),
                    ))
                elif el.isRest:
                    events.append((
                        0.0,
                        0.0,
                        normalize_duration(el.duration.quarterLength),
                    ))
                elif el.isChord:
                    # Take the highest pitch (melody note)
                    top = max(el.pitches, key=lambda p: p.midi)
                    events.append((
                        normalize_pitch(top.midi),
                        normalize_velocity(el.volume.velocity or 64),
                        normalize_duration(el.duration.quarterLength),
                    ))

            if len(events) > 10:
                sequences.extend(events)

        except Exception:
            continue  # skip corrupt files silently

        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{max_files} files — {len(sequences)} events")

    return sequences


melody = load_maestro(midi_files, max_files=100)

print(f"\nTotal events: {len(melody)}")
print("First 5 events (pitch_norm, vel_norm, dur_norm):")
for i, (p, v, d) in enumerate(melody[:5]):
    print(f"  [{i}] pitch={p:.4f}  vel={v:.4f}  dur={d:.4f}")

# %% [code] {"execution":{"iopub.status.busy":"2026-03-26T23:10:28.914228Z","iopub.execute_input":"2026-03-26T23:10:28.914666Z","iopub.status.idle":"2026-03-26T23:10:46.211513Z","shell.execute_reply.started":"2026-03-26T23:10:28.914643Z","shell.execute_reply":"2026-03-26T23:10:46.210563Z"}}
# Cell 4 — Sliding Window Sequences (JAX-native)
import numpy as np
import jax
import jax.numpy as jnp

SEQUENCE_LENGTH = 100
BATCH_SIZE      = 64        # per device — total = BATCH_SIZE * num_devices
NUM_DEVICES     = jax.device_count()

print(f"JAX devices: {jax.devices()}")
print(f"Device count: {NUM_DEVICES}")

def make_windows(events: list, seq_len: int):
    """
    Converts flat event list → strided windows via advanced indexing.
    Returns three arrays of shape (N, seq_len) and three targets of shape (N,).
    All values are float32.
    """
    arr = np.array(events, dtype=np.float32)   # (total_events, 3)
    p_arr, v_arr, d_arr = arr[:, 0], arr[:, 1], arr[:, 2]

    total = len(arr) - seq_len
    idx   = np.arange(seq_len + 1)[None, :] + np.arange(total)[:, None]

    pw = p_arr[idx]   # (N, seq_len+1)
    vw = v_arr[idx]
    dw = d_arr[idx]

    # inputs = first seq_len steps, target = next token
    X_p, y_p = pw[:, :-1], pw[:, -1]
    X_v, y_v = vw[:, :-1], vw[:, -1]
    X_d, y_d = dw[:, :-1], dw[:, -1]

    return (X_p, X_v, X_d), (y_p, y_v, y_d)


def train_test_split(inputs, targets, val_frac=0.1):
    """80/10 split — no shuffling yet (done per-batch at train time)."""
    X_p, X_v, X_d = inputs
    y_p, y_v, y_d = targets
    n     = len(X_p)
    split = int(n * (1 - val_frac))

    train = (X_p[:split], X_v[:split], X_d[:split]), \
            (y_p[:split], y_v[:split], y_d[:split])
    val   = (X_p[split:], X_v[split:], X_d[split:]), \
            (y_p[split:], y_v[split:], y_d[split:])
    return train, val


def make_batches(inputs, targets, batch_size, rng=None, shuffle=True):
    """
    Yields (X_p, X_v, X_d), (y_p, y_v, y_d) batches as jnp arrays.
    Drops the last incomplete batch.
    Pads batch dim to be divisible by NUM_DEVICES for pmap.
    """
    X_p, X_v, X_d = inputs
    y_p, y_v, y_d = targets
    n = len(X_p)

    indices = np.arange(n)
    if shuffle and rng is not None:
        rng, sub = jax.random.split(rng)
        indices  = jax.random.permutation(sub, n)
        indices  = np.array(indices)

    for start in range(0, n - batch_size + 1, batch_size):
        idx = indices[start : start + batch_size]
        yield (
            (jnp.array(X_p[idx]), jnp.array(X_v[idx]), jnp.array(X_d[idx])),
            (jnp.array(y_p[idx]), jnp.array(y_v[idx]), jnp.array(y_d[idx])),
        )


# ── Build ──────────────────────────────────────────────────────────────────
inputs, targets   = make_windows(melody, SEQUENCE_LENGTH)
train_data, val_data = train_test_split(inputs, targets, val_frac=0.1)

(X_p_tr, X_v_tr, X_d_tr), (y_p_tr, y_v_tr, y_d_tr) = train_data
print(f"Train windows : {X_p_tr.shape}")   # (N_train, 100)
print(f"Val   windows : {val_data[0][0].shape}")

# %% [code] {"execution":{"iopub.status.busy":"2026-03-26T23:18:40.831023Z","iopub.execute_input":"2026-03-26T23:18:40.831323Z","iopub.status.idle":"2026-03-26T23:18:42.233773Z","shell.execute_reply.started":"2026-03-26T23:18:40.831301Z","shell.execute_reply":"2026-03-26T23:18:42.232441Z"}}
# Cell 5 — Model Parameter Initialization (Pure JAX)
import jax
import jax.numpy as jnp

# ── Architecture hyperparameters ───────────────────────────────────────────
D_MODEL    = 48
NUM_HEADS  = 4
KEY_DIM    = D_MODEL // NUM_HEADS   # 12
FF_DIM     = D_MODEL * 4            # 192
NUM_BLOCKS = 4
DROPOUT    = 0.1
PROJ_DIM   = 16    # each of pitch/vel/dur projects to 16 → concat = 48

def glorot(key, shape):
    """Glorot uniform initializer."""
    fan = shape[0] + shape[1] if len(shape) == 2 else shape[-2] + shape[-1]
    limit = jnp.sqrt(6.0 / fan)
    return jax.random.uniform(key, shape, minval=-limit, maxval=limit)

def zeros(shape):
    return jnp.zeros(shape)

def ones(shape):
    return jnp.ones(shape)

def init_params(key):
    """
    Returns a nested dict of all trainable parameters.
    Structure mirrors the forward pass exactly — easy to debug.
    """
    keys = jax.random.split(key, 64)   # generous split pool
    k    = iter(keys)

    params = {}

    # ── Input projections: 3 × (1 → PROJ_DIM) ────────────────────────────
    for name in ('pitch', 'vel', 'dur'):
        params[f'{name}_proj'] = {
            'W': glorot(next(k), (1, PROJ_DIM)),
            'b': zeros((PROJ_DIM,)),
        }

    # ── Transformer blocks ────────────────────────────────────────────────
    for i in range(NUM_BLOCKS):
        blk = {}

        # Multi-head attention: Q, K, V projections + output projection
        # Each head: (D_MODEL → KEY_DIM), stacked for all heads
        blk['W_q'] = glorot(next(k), (D_MODEL, NUM_HEADS, KEY_DIM))
        blk['W_k'] = glorot(next(k), (D_MODEL, NUM_HEADS, KEY_DIM))
        blk['W_v'] = glorot(next(k), (D_MODEL, NUM_HEADS, KEY_DIM))
        blk['W_o'] = glorot(next(k), (NUM_HEADS * KEY_DIM, D_MODEL))
        blk['b_o'] = zeros((D_MODEL,))

        # LayerNorm 1 & 2
        blk['ln1_scale'] = ones((D_MODEL,))
        blk['ln1_bias']  = zeros((D_MODEL,))
        blk['ln2_scale'] = ones((D_MODEL,))
        blk['ln2_bias']  = zeros((D_MODEL,))

        # Feed-forward: D_MODEL → FF_DIM → D_MODEL
        blk['ff1_W'] = glorot(next(k), (D_MODEL, FF_DIM))
        blk['ff1_b'] = zeros((FF_DIM,))
        blk['ff2_W'] = glorot(next(k), (FF_DIM, D_MODEL))
        blk['ff2_b'] = zeros((D_MODEL,))

        params[f'block_{i}'] = blk

    # ── CfC cell ──────────────────────────────────────────────────────────
    params['cfc'] = {
        'W_x':   glorot(next(k), (D_MODEL, D_MODEL)),
        'W_h':   glorot(next(k), (D_MODEL, D_MODEL)),   # orthogonal approx
        'b':     zeros((D_MODEL,)),
        'W_tau': glorot(next(k), (D_MODEL, D_MODEL)),
        'b_tau': ones((D_MODEL,)),                       # init tau bias to 1
    }

    # ── Shared dense: D_MODEL → 128 ──────────────────────────────────────
    params['shared'] = {
        'W': glorot(next(k), (D_MODEL, 128)),
        'b': zeros((128,)),
    }

    # ── Output heads (sigmoid for pitch/vel, softplus for dur) ────────────
    for name in ('pitch_out', 'vel_out', 'dur_out'):
        params[name] = {
            'W': glorot(next(k), (128, 1)),
            'b': zeros((1,)),
        }

    return params


# ── Initialize ─────────────────────────────────────────────────────────────
key    = jax.random.PRNGKey(42)
params = init_params(key)

# Quick structure check
print("Parameter keys:", list(params.keys()))
print(f"CfC W_x shape: {params['cfc']['W_x'].shape}")
print(f"Block 0 W_q shape: {params['block_0']['W_q'].shape}")

# %% [code] {"execution":{"iopub.status.busy":"2026-03-26T23:18:46.488795Z","iopub.execute_input":"2026-03-26T23:18:46.489103Z","iopub.status.idle":"2026-03-26T23:18:48.625844Z","shell.execute_reply.started":"2026-03-26T23:18:46.489083Z","shell.execute_reply":"2026-03-26T23:18:48.624639Z"}}
# Cell 6 — Forward Pass (Pure JAX, functional)
import jax
import jax.numpy as jnp

# ── Positional encoding (precomputed, not learned) ─────────────────────────
def make_positional_encoding(seq_len: int, d_model: int) -> jnp.ndarray:
    positions = jnp.arange(seq_len)[:, None]               # (seq_len, 1)
    dims      = jnp.arange(d_model)[None, :]               # (1, d_model)
    angles    = positions / jnp.power(10000.0, (2 * (dims // 2)) / d_model)
    pe        = jnp.where(dims % 2 == 0, jnp.sin(angles), jnp.cos(angles))
    return pe[None]   # (1, seq_len, d_model)

PE = make_positional_encoding(SEQUENCE_LENGTH, D_MODEL)   # precompute once

# ── Causal mask ────────────────────────────────────────────────────────────
def make_causal_mask(seq_len: int) -> jnp.ndarray:
    """Upper-triangular -inf mask for autoregressive attention."""
    mask = jnp.tril(jnp.ones((seq_len, seq_len)))
    return jnp.where(mask == 0, -1e9, 0.0)   # (seq_len, seq_len)

CAUSAL_MASK = make_causal_mask(SEQUENCE_LENGTH)            # precompute once

# ── Layer Norm ─────────────────────────────────────────────────────────────
def layer_norm(x, scale, bias, eps=1e-6):
    mean = x.mean(-1, keepdims=True)
    var  = x.var(-1, keepdims=True)
    return scale * (x - mean) / jnp.sqrt(var + eps) + bias

# ── Multi-Head Attention ───────────────────────────────────────────────────
def multihead_attention(x, blk, mask, training, dropout_key):
    """
    x:    (batch, seq, D_MODEL)
    Returns (batch, seq, D_MODEL)
    """
    B, S, _ = x.shape

    # Project to Q, K, V for all heads simultaneously
    Q = jnp.einsum('bsd,dhk->bshk', x, blk['W_q'])   # (B, S, H, K)
    K = jnp.einsum('bsd,dhk->bshk', x, blk['W_k'])
    V = jnp.einsum('bsd,dhk->bshk', x, blk['W_v'])

    # Scaled dot-product attention
    scale  = jnp.sqrt(jnp.float32(KEY_DIM))
    scores = jnp.einsum('bshk,bthk->bhst', Q, K) / scale   # (B, H, S, S)
    scores = scores + mask[None, None, :, :]                 # causal mask
    attn   = jax.nn.softmax(scores, axis=-1)                 # (B, H, S, S)

    # Attention dropout (only during training)
    if training:
        drop_key, dropout_key = jax.random.split(dropout_key)
        keep = jax.random.bernoulli(drop_key, 1.0 - DROPOUT, attn.shape)
        attn = jnp.where(keep, attn / (1.0 - DROPOUT), 0.0)

    # Weighted sum over values
    out = jnp.einsum('bhst,bthk->bshk', attn, V)            # (B, S, H, K)
    out = out.reshape(B, S, NUM_HEADS * KEY_DIM)             # (B, S, D_MODEL)
    out = out @ blk['W_o'] + blk['b_o']
    return out
    
# ── Transformer Block ──────────────────────────────────────────────────────
def transformer_block(x, blk, mask, training, key):
    key, k1, k2 = jax.random.split(key, 3)

    # Self-attention + residual
    attn = multihead_attention(x, blk, mask, training, k1)
    x    = layer_norm(x + attn, blk['ln1_scale'], blk['ln1_bias'])

    # Feed-forward + residual
    ff = jax.nn.relu(x @ blk['ff1_W'] + blk['ff1_b'])
    if training:
        k2, kd = jax.random.split(k2)
        ff = jnp.where(jax.random.bernoulli(kd, 1.0-DROPOUT, ff.shape),
                       ff / (1.0-DROPOUT), 0.0)
    ff = ff @ blk['ff2_W'] + blk['ff2_b']
    x  = layer_norm(x + ff, blk['ln2_scale'], blk['ln2_bias'])
    return x

# ── CfC Cell (single step) ────────────────────────────────────────────────
def cfc_step(h_prev, x_t, cfc_params):
    """
    h_prev: (batch, D_MODEL)
    x_t:    (batch, D_MODEL)   ← one time step from transformer output
    Returns h_new: (batch, D_MODEL)
    """
    p = cfc_params
    z     = jnp.tanh(x_t @ p['W_x'] + h_prev @ p['W_h'] + p['b'])
    tau   = jax.nn.sigmoid(x_t @ p['W_tau'] + p['b_tau'])
    h_new = h_prev + tau * (z - h_prev)
    return h_new

def cfc_scan(x_seq, cfc_params):
    """
    Runs CfC over full sequence using jax.lax.scan (efficient, no Python loop).
    x_seq: (batch, seq, D_MODEL)
    Returns last hidden state: (batch, D_MODEL)
    """
    B = x_seq.shape[0]
    h0 = jnp.zeros((B, D_MODEL))

    # lax.scan expects (carry, input) → (carry, output)
    # We transpose to (seq, batch, D_MODEL) for scan over time axis
    x_T = jnp.transpose(x_seq, (1, 0, 2))   # (seq, batch, D_MODEL)

    def step(h, x_t):
        h_new = cfc_step(h, x_t, cfc_params)
        return h_new, None   # None = we don't need intermediate states

    h_final, _ = jax.lax.scan(step, h0, x_T)
    return h_final   # (batch, D_MODEL)

# ── Full Forward Pass ──────────────────────────────────────────────────────
def forward(params, pitch, vel, dur, training: bool, key):
    """
    pitch, vel, dur: (batch, seq_len) float32
    Returns: pitch_pred, vel_pred, dur_pred — each (batch, 1)
    """
    B, S = pitch.shape

    # 1. Project each feature: (B, S, 1) → (B, S, PROJ_DIM)
    p = (pitch[:, :, None] @ params['pitch_proj']['W']
         + params['pitch_proj']['b'])                     # (B, S, 16)
    v = (vel[:, :, None]   @ params['vel_proj']['W']
         + params['vel_proj']['b'])
    d = (dur[:, :, None]   @ params['dur_proj']['W']
         + params['dur_proj']['b'])

    # 2. Concatenate → (B, S, 48) + positional encoding
    x = jnp.concatenate([p, v, d], axis=-1) + PE         # (B, S, D_MODEL)

    # 3. Transformer stack
    for i in range(NUM_BLOCKS):
        key, subkey = jax.random.split(key)
        x = transformer_block(x, params[f'block_{i}'],
                               CAUSAL_MASK, training, subkey)

    # 4. CfC: sequence → single hidden state
    x = cfc_scan(x, params['cfc'])                        # (B, D_MODEL)

    # 5. Shared dense + dropout
    x = jax.nn.relu(x @ params['shared']['W'] + params['shared']['b'])
    if training:
        key, kd = jax.random.split(key)
        x = jnp.where(jax.random.bernoulli(kd, 1.0-DROPOUT, x.shape),
                       x / (1.0-DROPOUT), 0.0)

    # 6. Output heads
    pitch_out = jax.nn.sigmoid(x @ params['pitch_out']['W']
                                + params['pitch_out']['b'])
    vel_out   = jax.nn.sigmoid(x @ params['vel_out']['W']
                                + params['vel_out']['b'])
    dur_out   = jax.nn.softplus(x @ params['dur_out']['W']
                                 + params['dur_out']['b'])

    return pitch_out, vel_out, dur_out   # each (B, 1)


print("Forward pass defined.")

# ── Smoke test ─────────────────────────────────────────────────────────────
_key  = jax.random.PRNGKey(0)
_p    = jnp.ones((2, SEQUENCE_LENGTH))
_v    = jnp.ones((2, SEQUENCE_LENGTH))
_d    = jnp.ones((2, SEQUENCE_LENGTH))
_po, _vo, _do = forward(params, _p, _v, _d, training=False, key=_key)
print(f"Output shapes — pitch: {_po.shape}, vel: {_vo.shape}, dur: {_do.shape}")

# %% [code] {"execution":{"iopub.status.busy":"2026-03-26T23:18:52.924649Z","iopub.execute_input":"2026-03-26T23:18:52.924912Z","iopub.status.idle":"2026-03-26T23:18:53.568535Z","shell.execute_reply.started":"2026-03-26T23:18:52.924895Z","shell.execute_reply":"2026-03-26T23:18:53.567601Z"}}
# Cell 7 — Loss, Optimizer State & JIT-compiled Train/Eval Steps
import jax
import jax.numpy as jnp
import optax

# ── Loss functions ─────────────────────────────────────────────────────────
def mse(pred, target):
    return jnp.mean((pred.squeeze(-1) - target) ** 2)

def huber(pred, target, delta=0.1):
    r = jnp.abs(pred.squeeze(-1) - target)
    return jnp.mean(
        jnp.where(r <= delta, 0.5 * r**2, delta * (r - 0.5 * delta))
    )

def total_loss(params, pitch, vel, dur, y_pitch, y_vel, y_dur, training, key):
    p_pred, v_pred, d_pred = forward(params, pitch, vel, dur, training, key)
    return (
        1.0 * mse(p_pred, y_pitch) +
        0.5 * mse(v_pred, y_vel)   +
        0.5 * huber(d_pred, y_dur)
    )

# ── Optimizer: plain Adam (LR managed manually in the training loop) ───────
LR_INIT = 1e-3

def make_optimizer(lr: float):
    return optax.adam(lr)

current_lr = LR_INIT
optimizer  = make_optimizer(current_lr)
opt_state  = optimizer.init(params)

# ── Plateau tracker (pure Python — lives outside jit) ─────────────────────
class PlateauScheduler:
    """Halves LR when val_loss stops improving for `patience` epochs."""
    def __init__(self, factor=0.5, patience=5, min_lr=1e-6):
        self.factor   = factor
        self.patience = patience
        self.min_lr   = min_lr
        self._wait    = 0
        self._best    = float('inf')

    def step(self, val_loss, current_lr):
        """Call once per epoch. Returns (new_lr, lr_was_changed)."""
        if val_loss < self._best - 1e-4:
            self._best = val_loss
            self._wait = 0
            return current_lr, False
        self._wait += 1
        if self._wait >= self.patience:
            self._wait  = 0
            new_lr = max(current_lr * self.factor, self.min_lr)
            return new_lr, True
        return current_lr, False

plateau = PlateauScheduler(factor=0.5, patience=5, min_lr=1e-6)

# ── JIT-compiled train step ────────────────────────────────────────────────
@jax.jit
def train_step(params, opt_state, pitch, vel, dur,
               y_pitch, y_vel, y_dur, key):
    loss, grads = jax.value_and_grad(total_loss)(
        params, pitch, vel, dur, y_pitch, y_vel, y_dur,
        training=True, key=key
    )
    updates, opt_state_new = optimizer.update(grads, opt_state)
    params_new = optax.apply_updates(params, updates)
    return params_new, opt_state_new, loss

@jax.jit
def eval_step(params, pitch, vel, dur, y_pitch, y_vel, y_dur, key):
    return total_loss(params, pitch, vel, dur, y_pitch, y_vel, y_dur,
                      training=False, key=key)

print("Optimizer ready.")
print(f"optax version: {optax.__version__}")

# %% [code] {"execution":{"iopub.status.busy":"2026-03-26T23:18:56.918459Z","iopub.execute_input":"2026-03-26T23:18:56.918757Z","iopub.status.idle":"2026-03-26T23:27:35.738208Z","shell.execute_reply.started":"2026-03-26T23:18:56.918739Z","shell.execute_reply":"2026-03-26T23:27:35.736758Z"}}
# Cell 8 — Training Loop (explicit, debuggable)
import numpy as np

EPOCHS    = 200
PATIENCE  = 10        # early stopping
MIN_DELTA = 1e-2

best_val_loss    = float('inf')
best_params      = params
epochs_no_improve = 0
key               = jax.random.PRNGKey(0)

for epoch in range(1, EPOCHS + 1):
    # ── Training ───────────────────────────────────────────────────────────
    key, data_key = jax.random.split(key)
    train_losses  = []

    for (xp, xv, xd), (yp, yv, yd) in make_batches(
            *train_data, batch_size=BATCH_SIZE, rng=data_key, shuffle=True):
        key, step_key = jax.random.split(key)
        params, opt_state, loss = train_step(
            params, opt_state, xp, xv, xd, yp, yv, yd, step_key
        )
        train_losses.append(float(loss))

    # ── Validation ─────────────────────────────────────────────────────────
    val_losses = []
    for (xp, xv, xd), (yp, yv, yd) in make_batches(
            *val_data, batch_size=BATCH_SIZE, rng=None, shuffle=False):
        key, step_key = jax.random.split(key)
        val_loss = eval_step(params, xp, xv, xd, yp, yv, yd, step_key)
        val_losses.append(float(val_loss))

    train_loss_mean = np.mean(train_losses)
    val_loss_mean   = np.mean(val_losses)

    print(f"Epoch {epoch:3d} | "
          f"train={train_loss_mean:.5f} | "
          f"val={val_loss_mean:.5f}")

    # ── LR plateau check ───────────────────────────────────────────────────
    new_lr, changed = plateau.step(val_loss_mean, current_lr)
    if changed:
        current_lr = new_lr
        optimizer  = make_optimizer(current_lr)
        opt_state  = optimizer.init(params)   # resets Adam moments — same as Keras
        print(f"           ↓ LR reduced to {current_lr:.2e}")

    # ── Early stopping + checkpoint ────────────────────────────────────────
    if val_loss_mean < best_val_loss - MIN_DELTA:
        best_val_loss     = val_loss_mean
        best_params       = params           # plain dict — just reassign
        epochs_no_improve = 0
        print(f"           ✓ New best val loss: {best_val_loss:.5f}")
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}.")
            break
    

params = best_params   # restore best
print(f"\nTraining complete. Best val loss: {best_val_loss:.5f}")

# %% [code] {"execution":{"iopub.status.busy":"2026-03-26T23:57:37.428537Z","iopub.execute_input":"2026-03-26T23:57:37.428693Z","iopub.status.idle":"2026-03-26T23:57:38.322856Z","shell.execute_reply.started":"2026-03-26T23:57:37.428674Z","shell.execute_reply":"2026-03-26T23:57:38.321883Z"}}
# Cell 9 — Generation (JAX)
import numpy as np

@jax.jit
def predict_step(params, pitch, vel, dur, key):
    """Single inference step — no dropout."""
    return forward(params, pitch, vel, dur, training=False, key=key)


def generate(params, seed_events: list, n_steps: int = 200,
             temperature: float = 1.0, key=None):
    """
    seed_events: list of (pitch_norm, vel_norm, dur_norm)
    Returns: list of (pitch_midi, velocity_midi, duration_ql)
    """
    if key is None:
        key = jax.random.PRNGKey(0)

    # Build initial window
    seq = list(seed_events[-SEQUENCE_LENGTH:])
    generated = []

    for _ in range(n_steps):
        # Pad if needed
        pad_len = SEQUENCE_LENGTH - len(seq)
        window  = [(0., 0., 0.)] * pad_len + seq[-SEQUENCE_LENGTH:]

        p_in = jnp.array([[e[0] for e in window]])   # (1, 100)
        v_in = jnp.array([[e[1] for e in window]])
        d_in = jnp.array([[e[2] for e in window]])

        key, pred_key, noise_key = jax.random.split(key, 3)
        p_pred, v_pred, d_pred = predict_step(params, p_in, v_in, d_in, pred_key)

        # Add Gaussian noise scaled by temperature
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

    return generated   # list of (pitch_midi, velocity_midi, duration_ql)


# ── Smoke test ─────────────────────────────────────────────────────────────
seed  = melody[:SEQUENCE_LENGTH]
out   = generate(params, seed, n_steps=10, temperature=0.8)
print(f"Generated {len(out)} events")
print("Sample:", out[:3])

# %% [code]
# Cell 10 — MIDI Export & Playback (unchanged from original)
import subprocess, os, math
import numpy as np
import pretty_midi
from IPython.display import Audio, display

def events_to_midi(events, tempo_bpm=100, program=0):
    pm         = pretty_midi.PrettyMIDI(initial_tempo=tempo_bpm)
    instrument = pretty_midi.Instrument(program=program, name='Piano')
    spb        = 60.0 / tempo_bpm
    t          = 0.0

    for pitch, vel, dur_ql in events:
        if pitch == 0:
            t += dur_ql * spb
            continue
        vel   = int(np.clip(vel, 1, 127))
        pitch = int(np.clip(pitch, 0, 127))
        dur_s = max(0.05, dur_ql * spb)
        instrument.notes.append(
            pretty_midi.Note(velocity=vel, pitch=pitch,
                             start=t, end=t + dur_s)
        )
        t += dur_s * 0.95   # slight legato overlap

    pm.instruments.append(instrument)
    return pm


# ── Generate & save ────────────────────────────────────────────────────────
key       = jax.random.PRNGKey(99)
generated = generate(params, melody[:SEQUENCE_LENGTH],
                     n_steps=300, temperature=0.8, key=key)

pm        = events_to_midi(generated, tempo_bpm=100)
midi_path = 'generated_sample.mid'
pm.write(midi_path)
print(f"MIDI saved → {midi_path}  ({pm.get_end_time():.1f}s)")

# ── Render to WAV via fluidsynth ───────────────────────────────────────────
SF2_CANDIDATES = [
    '/usr/share/sounds/sf2/FluidR3_GM.sf2',
    '/usr/share/sounds/sf2/TimGM6mb.sf2',
]
sf2_path = next((p for p in SF2_CANDIDATES if os.path.exists(p)), None)

if sf2_path is None:
    subprocess.run(['apt-get', 'install', '-y', '-q',
                    'fluidsynth', 'fluid-soundfont-gm'], check=True)
    sf2_path = '/usr/share/sounds/sf2/FluidR3_GM.sf2'

wav_path = 'generated_sample.wav'
subprocess.run(['fluidsynth', '-ni', sf2_path, midi_path,
                '-F', wav_path, '-r', '44100', '-q'], check=True)
print(f"WAV saved → {wav_path}")
display(Audio(wav_path, autoplay=True))