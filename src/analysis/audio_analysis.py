"""Waveform / spectrogram / mel / chroma / RMS / onset analysis of a
rendered WAV file."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy import signal

from config import GENERATED_WAV_PATH, AUDIO_ANALYSIS_PLOT_PATH


def hz_to_mel(hz):
    return 2595 * np.log10(1 + hz / 700)


def mel_to_hz(mel):
    return 700 * (10 ** (mel / 2595) - 1)


def freq_to_pitch_class(freq):
    if freq <= 0:
        return -1
    midi = 69 + 12 * np.log2(freq / 440.0)
    return int(round(midi)) % 12


def analyze_audio(wav_path=GENERATED_WAV_PATH, save_path=AUDIO_ANALYSIS_PLOT_PATH):
    sr, y = wavfile.read(wav_path)

    if y.dtype.kind == 'i':
        y = y.astype(np.float32) / np.iinfo(y.dtype).max
    if y.ndim > 1:
        y = y.mean(axis=1)

    duration = len(y) / sr
    t = np.linspace(0, duration, len(y))

    fig, axes = plt.subplots(3, 2, figsize=(16, 14))

    axes[0, 0].plot(t, y, color='#3b82f6', linewidth=0.5)
    axes[0, 0].set_title('Waveform')
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('Amplitude')

    f, tt, Sxx = signal.spectrogram(y, fs=sr, nperseg=2048, noverlap=1536)
    Sxx_db = 10 * np.log10(Sxx + 1e-10)
    img = axes[0, 1].pcolormesh(tt, f, Sxx_db, shading='gouraud', cmap='magma')
    axes[0, 1].set_yscale('log')
    axes[0, 1].set_ylim(20, sr / 2)
    axes[0, 1].set_title('Spectrogram (log freq)')
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('Frequency (Hz)')
    fig.colorbar(img, ax=axes[0, 1], format='%+2.0f dB')

    n_mels = 64
    mel_min, mel_max = hz_to_mel(0), hz_to_mel(sr / 2)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    bin_pts = np.floor((len(f) - 1) * hz_pts / (sr / 2)).astype(int)

    fbank = np.zeros((n_mels, len(f)))
    for m in range(1, n_mels + 1):
        left, center, right = bin_pts[m - 1], bin_pts[m], bin_pts[m + 1]
        for k in range(left, center):
            if center > left:
                fbank[m - 1, k] = (k - left) / (center - left)
        for k in range(center, right):
            if right > center:
                fbank[m - 1, k] = (right - k) / (right - center)

    mel_spec = fbank @ Sxx
    mel_spec_db = 10 * np.log10(mel_spec + 1e-10)
    img2 = axes[1, 0].imshow(mel_spec_db, aspect='auto', origin='lower',
                              extent=[tt[0], tt[-1], 0, n_mels], cmap='viridis')
    axes[1, 0].set_title('Mel-scale Spectrogram (manual filterbank)')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('Mel bin')
    fig.colorbar(img2, ax=axes[1, 0], format='%+2.0f dB')

    pitch_classes = np.array([freq_to_pitch_class(freq) for freq in f])
    chroma = np.zeros((12, Sxx.shape[1]))
    for pc in range(12):
        mask = pitch_classes == pc
        if mask.any():
            chroma[pc] = Sxx[mask].sum(axis=0)
    chroma = chroma / (chroma.sum(axis=0, keepdims=True) + 1e-10)

    note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    img3 = axes[1, 1].imshow(chroma, aspect='auto', origin='lower',
                              extent=[tt[0], tt[-1], 0, 12], cmap='coolwarm')
    axes[1, 1].set_yticks(np.arange(12) + 0.5)
    axes[1, 1].set_yticklabels(note_names)
    axes[1, 1].set_title('Chromagram (manual pitch-class energy)')
    axes[1, 1].set_xlabel('Time (s)')
    fig.colorbar(img3, ax=axes[1, 1])

    frame_len = 2048
    hop = 512
    rms = np.array([
        np.sqrt(np.mean(y[i:i + frame_len] ** 2))
        for i in range(0, len(y) - frame_len, hop)
    ])
    rms_times = np.arange(len(rms)) * hop / sr
    axes[2, 0].plot(rms_times, rms, color='#10b981')
    axes[2, 0].set_title('RMS Energy (Loudness over Time)')
    axes[2, 0].set_xlabel('Time (s)')
    axes[2, 0].set_ylabel('RMS')
    axes[2, 0].grid(alpha=0.3)

    flux = np.sum(np.maximum(0, np.diff(Sxx, axis=1)), axis=0)
    flux_times = tt[1:]
    axes[2, 1].plot(flux_times, flux, color='#ef4444')
    axes[2, 1].set_title('Onset Strength (Spectral Flux)')
    axes[2, 1].set_xlabel('Time (s)')
    axes[2, 1].set_ylabel('Flux')
    axes[2, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()

    print(f"Duration        : {duration:.2f}s")
    print(f"Sample rate     : {sr} Hz")
    print(f"Mean RMS energy : {np.mean(rms):.5f}")
    print(f"Dominant pitch class overall: {note_names[np.argmax(chroma.sum(axis=1))]}")
