# MIDI Generator (Transformer + CfC)

A small autoregressive music model: a causal transformer stack feeds a
CfC (closed-form continuous-time) recurrent head, trained on the MAESTRO
piano MIDI dataset to predict the next (pitch, velocity, duration) event.
Migrated from a Kaggle notebook to a normal local project.

## Project layout

```
music-gen/
├── config.py                 # ALL settings live here: paths, hyperparams, generation
├── main.py                   # CLI entry point (download / train / generate / analyze / all)
├── requirements.txt
├── data/                     # downloaded MAESTRO midi files (created on first run)
├── outputs/
│   ├── checkpoints/          # model_params.msgpack + model_config.json
│   ├── generated_sample.mid
│   ├── generated_sample.wav
│   ├── loss_curve_metrics.png
│   └── audio_analysis.png
└── src/
    ├── data/
    │   ├── download.py       # fetch + unzip MAESTRO
    │   ├── binning.py        # pitch/velocity/duration normalization
    │   └── parse_midi.py     # music21 -> flat event list
    ├── model/
    │   ├── params.py         # weight initialization
    │   └── forward.py        # transformer blocks + CfC + output heads
    ├── training/
    │   ├── dataset.py        # sliding windows, train/val split, batching
    │   ├── loss.py           # losses, optimizer, plateau LR scheduler
    │   └── train.py          # training loop w/ early stopping
    ├── generate.py           # autoregressive sampling
    ├── export.py             # events -> MIDI -> WAV (fluidsynth)
    ├── checkpoint.py         # save/load params (flax msgpack)
    └── analysis/
        ├── loss_curves.py    # training curve plots
        └── audio_analysis.py # waveform/spectrogram/chroma plots
```

## Setup

```bash
cd music-gen
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you have an NVIDIA GPU and want to use it, install JAX's CUDA wheels
instead of the plain `jax`/`jaxlib` in requirements.txt -- see
https://github.com/google/jax#installation. CPU works fine for the
default `MAX_FILES = 100` / small model size in `config.py`.

For local audio rendering (optional -- only needed for the WAV export
and `analyze` step):

```bash
sudo apt install fluidsynth fluid-soundfont-gm
```

## Usage

Everything runs through `main.py` from the project root:

```bash
python main.py download        # fetch + unpack MAESTRO into data/
python main.py train           # parse MIDI, train, checkpoint to outputs/checkpoints/
python main.py generate --play # load the checkpoint, generate audio, play it
python main.py analyze         # plot waveform/spectrogram of outputs/generated_sample.wav
python main.py all --play      # run the whole pipeline end to end
```

`train` and `generate` both call `download`/`parse` first -- if
`data/maestro` and the zip already exist, download is skipped, but MIDI
parsing (music21) still has to re-run each time since events aren't
cached to disk. If you want that cached too, easiest option is to pickle
the `melody` list from `step_parse()` in `main.py` and load it back at
the top of `step_generate`.

## Config

Every hyperparameter (model size, sequence length, learning rate,
epochs, generation temperature, dataset size, file paths, etc.) is a
single constant in `config.py`. Change values there rather than editing
the pipeline code.

## Notes on changes from the notebook version

- Removed all `!pip install` and Kaggle-specific paths (`/kaggle/input`,
  `/kaggle/working`) -- dependencies now go in `requirements.txt`, and
  data/output paths are resolved relative to the project root via
  `config.py`.
- `render_wav()` no longer auto-runs `apt-get install` (that needs sudo
  and shouldn't run silently from a script) -- it checks for fluidsynth
  and a soundfont, and prints the install command if either is missing,
  rather than blocking the rest of the pipeline.
- The training loop rebuilds (re-jits) `train_step` via
  `make_train_step(optimizer)` whenever the plateau scheduler changes
  the learning rate. In the original notebook, `train_step` was jitted
  once at the top referencing the optimizer as a global; JAX's jit cache
  bakes in the traced computation at first call, so a later reassignment
  of that global doesn't actually change the compiled update rule. This
  version fixes that so LR reduction takes effect.
- IPython-specific playback (`IPython.display.Audio`) is replaced with
  an optional `aplay`/`paplay`/`ffplay` call via `--play`.
