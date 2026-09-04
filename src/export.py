"""Export generated events to MIDI, then render to WAV with fluidsynth for
local playback."""
import os
import shutil
import subprocess

import numpy as np
import pretty_midi

from config import (
    TEMPO_BPM, MIDI_PROGRAM, GENERATED_MIDI_PATH, GENERATED_WAV_PATH,
    SF2_CANDIDATES,
)


def events_to_midi(events, tempo_bpm: int = TEMPO_BPM, program: int = MIDI_PROGRAM):
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo_bpm)
    instrument = pretty_midi.Instrument(program=program, name='Piano')
    spb = 60.0 / tempo_bpm
    t = 0.0
    for pitch, vel, dur_ql in events:
        if pitch == 0:
            t += dur_ql * spb
            continue
        vel = int(np.clip(vel, 1, 127))
        pitch = int(np.clip(pitch, 0, 127))
        dur_s = max(0.05, dur_ql * spb)
        instrument.notes.append(
            pretty_midi.Note(velocity=vel, pitch=pitch, start=t, end=t + dur_s)
        )
        t += dur_s * 0.95
    pm.instruments.append(instrument)
    return pm


def save_midi(events, path=GENERATED_MIDI_PATH, tempo_bpm: int = TEMPO_BPM):
    pm = events_to_midi(events, tempo_bpm=tempo_bpm)
    pm.write(str(path))
    print(f"MIDI saved -> {path}  ({pm.get_end_time():.1f}s)")
    return pm


def find_soundfont():
    return next((p for p in SF2_CANDIDATES if os.path.exists(p)), None)


def render_wav(midi_path=GENERATED_MIDI_PATH, wav_path=GENERATED_WAV_PATH, play=False):
    """Render a MIDI file to WAV via fluidsynth.

    Requires (one-time, needs sudo):
        sudo apt install fluidsynth fluid-soundfont-gm

    This step is optional -- training and generation don't need it, so it
    skips gracefully with install instructions if fluidsynth or a soundfont
    isn't available, rather than crashing the pipeline.
    """
    if shutil.which('fluidsynth') is None:
        print("fluidsynth not found. Install it to enable audio rendering:")
        print("  sudo apt install fluidsynth fluid-soundfont-gm")
        return None

    sf2_path = find_soundfont()
    if sf2_path is None:
        print("No soundfont found. Install one, e.g.:")
        print("  sudo apt install fluid-soundfont-gm")
        return None

    subprocess.run(
        ['fluidsynth', '-ni', sf2_path, str(midi_path),
         '-F', str(wav_path), '-r', '44100', '-q'],
        check=True,
    )
    print(f"WAV saved -> {wav_path}")

    if play:
        player = shutil.which('aplay') or shutil.which('paplay') or shutil.which('ffplay')
        if player:
            subprocess.run([player, str(wav_path)])
        else:
            print("No local audio player (aplay/paplay/ffplay) found to auto-play.")

    return wav_path
