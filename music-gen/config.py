"""
Central configuration for the MIDI music generation project.

Everything tunable lives here — paths, data settings, model architecture,
training hyperparameters, and generation/export settings. Nothing else in
the codebase should hardcode these values; import from this module instead.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
MAESTRO_DIR = DATA_DIR / "maestro"
MAESTRO_ZIP = DATA_DIR / "maestro.zip"
MAESTRO_URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
PARAMS_PATH = CHECKPOINT_DIR / "model_params.msgpack"
MODEL_CONFIG_PATH = CHECKPOINT_DIR / "model_config.json"
GENERATED_MIDI_PATH = OUTPUT_DIR / "generated_sample.mid"
GENERATED_WAV_PATH = OUTPUT_DIR / "generated_sample.wav"
LOSS_CURVE_PLOT_PATH = OUTPUT_DIR / "loss_curve_metrics.png"
AUDIO_ANALYSIS_PLOT_PATH = OUTPUT_DIR / "audio_analysis.png"

for _d in (DATA_DIR, OUTPUT_DIR, CHECKPOINT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Data / parsing
# ---------------------------------------------------------------------------
MAX_FILES = 100          # how many MIDI files to parse into training events
MAX_DURATION_QL = 4.0
DURATION_BINS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]

# ---------------------------------------------------------------------------
# Sequence windows
# ---------------------------------------------------------------------------
SEQUENCE_LENGTH = 100
BATCH_SIZE = 64
VAL_FRAC = 0.1

# ---------------------------------------------------------------------------
# Model architecture
# ---------------------------------------------------------------------------
D_MODEL = 48
NUM_HEADS = 4
KEY_DIM = D_MODEL // NUM_HEADS
FF_DIM = D_MODEL * 4
NUM_BLOCKS = 4
DROPOUT = 0.1
PROJ_DIM = 16

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
EPOCHS = 200
PATIENCE = 10
MIN_DELTA = 1e-2
LR_INIT = 1e-3
LR_PLATEAU_FACTOR = 0.5
LR_PLATEAU_PATIENCE = 5
LR_MIN = 1e-6
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
GENERATION_STEPS = 300
GENERATION_TEMPERATURE = 0.8
TEMPO_BPM = 100
MIDI_PROGRAM = 0  # General MIDI program 0 = Acoustic Grand Piano

# ---------------------------------------------------------------------------
# Local audio rendering (fluidsynth soundfont)
# Install with: sudo apt install fluidsynth fluid-soundfont-gm
# ---------------------------------------------------------------------------
SF2_CANDIDATES = [
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
    "/usr/share/sounds/sf2/TimGM6mb.sf2",
]
