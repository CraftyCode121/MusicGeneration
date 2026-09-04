"""Save / load model parameters and a small metadata config as flax msgpack
+ json."""
import json
from flax import serialization

from config import PARAMS_PATH, MODEL_CONFIG_PATH, D_MODEL, NUM_BLOCKS, SEQUENCE_LENGTH


def save_params(params):
    with open(PARAMS_PATH, 'wb') as f:
        f.write(serialization.to_bytes(params))

    meta = {
        'd_model': D_MODEL,
        'n_layers': NUM_BLOCKS,
        'sequence_length': SEQUENCE_LENGTH,
    }
    with open(MODEL_CONFIG_PATH, 'w') as f:
        json.dump(meta, f)

    print(f"Params saved -> {PARAMS_PATH}")
    print(f"Config saved -> {MODEL_CONFIG_PATH}")


def load_params(template_params):
    """`template_params`: a freshly-initialized params pytree with the
    correct shapes/dtypes, used as the structure to deserialize into."""
    with open(PARAMS_PATH, 'rb') as f:
        bytes_in = f.read()
    return serialization.from_bytes(template_params, bytes_in)
