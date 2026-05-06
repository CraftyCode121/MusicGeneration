# 🎵 MusicGen (JAX-based)

A minimal end-to-end **music generation model** built from scratch using **JAX**.
It trains on MIDI data and generates new musical sequences (pitch, velocity, duration).

---

## 🚀 What this project does

* Downloads and processes the **MAESTRO MIDI dataset**
* Converts MIDI into normalized event sequences
* Trains a **Transformer + CfC hybrid model**
* Generates new music sequences
* Exports generated output to **MIDI + WAV**

---

## 🧠 Model Overview

* Input: `(pitch, velocity, duration)` sequences
* Architecture:

  * Feature projection (3 streams → combined embedding)
  * Transformer blocks (multi-head attention)
  * CfC (Closed-form Continuous-time RNN)
  * Dense layers → output predictions
* Output:

  * Next pitch (0–127)
  * Next velocity (0–127)
  * Next duration (continuous)

---

## 📦 Tech Stack

* Python
* JAX
* NumPy / Pandas
* Optax (optimizer)
* music21 (MIDI parsing)
* pretty_midi (export)
* fluidsynth (audio rendering)

---

## ⚙️ How to run

### 1. Install dependencies

```bash
pip install jax jaxlib optax numpy pandas music21 pretty_midi
```

For audio rendering:

```bash
sudo apt install fluidsynth fluid-soundfont-gm
```

---

### 2. Run the notebook/script

The pipeline includes:

1. Dataset download (MAESTRO MIDI)
2. Preprocessing → normalized sequences
3. Training loop
4. Music generation
5. MIDI + WAV export

---

## 🎧 Output

After training, the model generates:

* `generated_sample.mid` → MIDI file
* `generated_sample.wav` → playable audio

---

## 📊 Notes

* Sequence length: `100`
* Model size: lightweight (D_MODEL = 48)
* Training uses:

  * MSE (pitch, velocity)
  * Huber loss (duration)
* Includes:

  * Learning rate scheduler
  * Early stopping

---

## ⚠️ Limitations

* Trained on a small subset (default: 100 files)
* Monophonic approximation (chords simplified)
* Not production-ready (research/learning project)

---

## 🧩 Future Improvements

* Proper multi-track / polyphonic modeling
* Larger dataset training
* Better sampling strategies
* Web demo / API (FastAPI 👀)

---

## 👤 Author

Hassan

---

## IN this project >

* sequence modeling
* attention mechanisms
* JAX-based training pipelines

---
