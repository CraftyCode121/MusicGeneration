#!/usr/bin/env python3
"""
Entry point for the MIDI generation pipeline.

Usage:
    python main.py download           # fetch + unpack the MAESTRO dataset
    python main.py train               # parse data, train the model, checkpoint it
    python main.py generate [--play]   # load checkpoint, generate + export MIDI/WAV
    python main.py analyze             # plot waveform/spectrogram analysis of last WAV
    python main.py all [--play]        # run the full pipeline end-to-end

All tunables (paths, hyperparameters, generation settings) live in
config.py -- edit that file, not this one.
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import jax

import config
from src.data.download import download_maestro
from src.data.parse_midi import load_maestro
from src.model.params import init_params
from src.training.dataset import make_windows, train_test_split
from src.training.train import train
from src.generate import generate
from src.export import save_midi, render_wav
from src.analysis.loss_curves import plot_loss_curves
from src.analysis.audio_analysis import analyze_audio
from src.checkpoint import save_params, load_params


def step_download():
    return download_maestro()


def step_parse(midi_files):
    print("Parsing MIDI files into events (this can take a while)...")
    melody = load_maestro(midi_files, max_files=config.MAX_FILES)
    print(f"Total events: {len(melody)}")
    return melody


def step_train(melody):
    inputs, targets = make_windows(melody, config.SEQUENCE_LENGTH)
    train_data, val_data = train_test_split(inputs, targets, config.VAL_FRAC)

    key = jax.random.PRNGKey(config.RANDOM_SEED)
    params = init_params(key)

    best_params, history = train(params, train_data, val_data)
    save_params(best_params)
    plot_loss_curves(history['train_loss_history'], history['val_loss_history'],
                      history['best_val_loss'])
    return best_params


def step_generate(params, melody, play_audio=False):
    seed = melody[:config.SEQUENCE_LENGTH]
    key = jax.random.PRNGKey(99)
    events = generate(params, seed, n_steps=config.GENERATION_STEPS,
                       temperature=config.GENERATION_TEMPERATURE, key=key)
    save_midi(events)
    render_wav(play=play_audio)


def main():
    parser = argparse.ArgumentParser(description="MIDI generation pipeline")
    parser.add_argument(
        'stage',
        choices=['download', 'train', 'generate', 'analyze', 'all'],
        help='Which pipeline stage to run',
    )
    parser.add_argument('--play', action='store_true',
                         help='Auto-play generated audio (generate/all stage)')
    args = parser.parse_args()

    if args.stage == 'download':
        step_download()

    elif args.stage == 'train':
        midi_files = step_download()
        melody = step_parse(midi_files)
        step_train(melody)

    elif args.stage == 'generate':
        midi_files = step_download()
        melody = step_parse(midi_files)
        key = jax.random.PRNGKey(config.RANDOM_SEED)
        template_params = init_params(key)
        params = load_params(template_params)
        step_generate(params, melody, play_audio=args.play)

    elif args.stage == 'analyze':
        analyze_audio()

    elif args.stage == 'all':
        midi_files = step_download()
        melody = step_parse(midi_files)
        best_params = step_train(melody)
        step_generate(best_params, melody, play_audio=args.play)
        analyze_audio()


if __name__ == '__main__':
    main()
