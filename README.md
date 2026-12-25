<div align="center">

# 🧠 HandMind

### Imagine a movement. Watch an avatar perform it.

**A real-time Brain–Computer Interface that decodes *imagined* hand and foot movements from EEG and drives a 3D avatar | end to end, from raw brain signal to animation in under 50 ms of compute.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![MNE](https://img.shields.io/badge/MNE-EEG-1f6feb)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![pyRiemann](https://img.shields.io/badge/pyRiemann-Riemannian%20geometry-6f42c1)
![PyTorch](https://img.shields.io/badge/PyTorch-EEGNet-EE4C2C?logo=pytorch&logoColor=white)
![Godot](https://img.shields.io/badge/Godot-4.7-478CBF?logo=godotengine&logoColor=white)
![LSL](https://img.shields.io/badge/Lab%20Streaming%20Layer-real--time-2ea44f)
![WebSocket](https://img.shields.io/badge/WebSocket-JSON%20protocol-555)
![Tests](https://img.shields.io/badge/tests-160%20pytest-brightgreen)

<br>

<img src="docs/screenshots/live_left_hand.png" alt="HandMind live: the avatar raises its left hand after the classifier decodes left-hand motor imagery from real EEG" width="100%">

<sub>Real capture, real data. PhysioNet subject S072 is replayed live; the classifier decodes <b>left-hand imagery</b> and the avatar raises its left hand. The ground truth agrees ✓.</sub>

</div>

---

## ✨ Why it's interesting

When you *imagine* moving your right hand, the 8–30 Hz rhythms over your **left** motor cortex weaken. This is called event-related desynchronization. HandMind picks up that tiny, noisy, person-specific signature in a stream of 64-channel EEG, classifies it in real time and turns it into a movement on screen.

That means solving real problems along the way:

| Challenge | How HandMind tackles it |
|---|---|
| EEG is **tiny and noisy** (µV scale, blinks, muscle, line noise) | Causal 8–30 Hz band-pass + 60 Hz notch, motor-cortex channel selection, robustness tests against noise, blinks and dead electrodes |
| Every brain is **different** | Riemannian geometry on covariance matrices, plus **~2-minute calibration** with *Riemannian re-centering* to adapt to a new user |
| It has to be **live**, not offline | Sliding 2 s window every 250 ms, a stateful causal filter, confidence threshold + majority vote, and a streaming LSL → WebSocket bridge |
| Results must be **honest** | Strict train/demo subject split, leave-one-subject-out evaluation, balanced accuracy and Cohen's κ, significance thresholds |

---

## 🎬 Demo

<table>
<tr>
<td width="50%"><img src="docs/screenshots/live_right_hand.png" alt="Right-hand imagery decoded at 87% confidence"></td>
<td width="50%"><img src="docs/screenshots/idle_rest.png" alt="Avatar at rest, backend connected"></td>
</tr>
<tr>
<td align="center"><b>Right hand</b> decoded at 87 % confidence ✓ · 35 ms latency</td>
<td align="center"><b>Rest</b>: idle state, Python backend connected</td>
</tr>
</table>

Five movements are supported: **rest · left hand · right hand · both hands · both feet (squat)**. The 3-class model (rest / left / right) is the one used for the live demo.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[(PhysioNet EEGMMIDB<br/>109 subjects · 64 ch · 160 Hz)] -->|EDF replay| B[LSL Reader<br/>EEG + marker streams]
    B -->|Lab Streaming Layer| C[Online Classifier Bridge]
    subgraph C [Online Classifier Bridge · Python]
        direction TB
        C1[Causal band-pass 8–30 Hz<br/>+ 60 Hz notch] --> C2[2 s sliding window<br/>every 250 ms]
        C2 --> C3[Covariance → Tangent space<br/>Riemannian classifier]
        C3 --> C4[Confidence threshold<br/>+ majority vote]
    end
    C -->|WebSocket · versioned JSON| D[Godot 4 App]
    subgraph D [Godot 4 App]
        direction TB
        D1[3D avatar · 5 animations<br/>0.3 s cross-fades] --- D2[Live dashboard<br/>prediction · truth · confidence · latency]
    end
```

The Python backend and the Godot front end only meet through a **versioned JSON contract** ([`docs/protocole_json.md`](docs/protocole_json.md)), so each side can change without breaking the other:

```json
{ "numero": 412, "classe": "main_droite", "confiance": 0.87,
  "vraie_classe": "main_droite", "t": 1794865443.14 }
```

---

## 📊 Results

All numbers are reproducible from the scripts in `backend/scripts/`. Demo subjects are **never** seen during training or tuning.

### Benchmark sanity check: BCI Competition IV 2a (4 classes)

| Model | Accuracy | Cohen's κ |
|---|---|---|
| CSP + LDA | 61.9 % | 0.49 |
| Filter-Bank CSP + SVM | 61.5 % | 0.49 |
| **Riemannian (tangent space)** | **67.4 %** | **0.565** |

> Within reach of the **competition winner (FBCSP, κ ≈ 0.57)**. This confirms the pipeline is implemented correctly before moving on to the harder dataset.

### PhysioNet EEGMMIDB: 3 classes (rest / left / right), within-subject

| Model | 64 ch (A) | 17 ch motor cortex (B) | 3 ch (C3·Cz·C4) |
|---|---|---|---|
| CSP + LDA | 57.9 % | 52.4 % | 46.4 % |
| FBCSP + SVM | 51.1 % | 52.8 % | 47.2 % |
| **Riemannian** | **60.7 %** | 55.9 % | 48.2 % |

Chance is 33 %. **Riemannian + 64 channels beats chance significantly for 18 of 20 subjects.** Going down to a 3-electrode "cheap headset" still stays well above chance.

### Real-time performance

| Test | Metric | Result | Target |
|---|---|---|---|
| **T12**: processing latency (29 646 decisions, 10 subjects) | median / p95 | **15.9 ms / 23.4 ms** | < 200 / < 300 ms ✅ |
| **T13**: backend → avatar latency | median / p95 | **17.6 ms / 29.6 ms** | ✅ |
| **T14**: protocol consistency | 100 messages → 100 correct animations | **100 / 100** | ✅ |
| **T15**: online vs. offline accuracy gap | mean over 10 unseen subjects | **4.0 pts** (5 subjects above 5, max 7.3) | ≤ 5 pts ❌ |
| **Live 3-class balanced accuracy**, adaptive model, no calibration | mean over 10 unseen subjects (chance 33 %) | **52.4 %** (S5 model: 42.1 %) | best subject 77 %, worst 34 % |
| **Live 3-class balanced accuracy**, after a 2-minute calibration | same subjects, runs after the calibration | **54.3 %** (50.5 % without) | best subject 82 %, worst 33 % |

<p align="center">
  <img src="docs/figures/s4_3classes.png" width="49%" alt="3-class accuracy per model and configuration">
  <img src="docs/figures/s4_3classes_confusion.png" width="49%" alt="3-class confusion matrix">
</p>

> **Honest note:** decoding works across subjects *without* calibration (LOSO ≈ 61 % for 2 classes over 95 subjects, ≈ 66 % with calibration), but it varies a lot from person to person. That is the well-known **BCI inter-subject variability problem**, and the reason HandMind adds a short calibration step (below).

---

## 🔬 What's under the hood

<details>
<summary><b>Signal processing</b></summary>

- MNE-based loading of the EDF files, channel standardization, and mapping of PhysioNet annotations (`T0/T1/T2`) to the 5 movement classes depending on run type
- 8–30 Hz band-pass (μ + β rhythms) and 60 Hz notch; epochs 0.5–4.0 s after the cue
- A **causal, stateful** online filter that resets on every run boundary (`NOUVEAU_RUN`), so the live output matches the offline output
- Automatic **µV ↔ V unit detection** from the LSL stream metadata. Riemannian/CSP models are not scale-invariant, so getting this wrong silently breaks predictions.
</details>

<details>
<summary><b>Machine learning</b></summary>

- **CSP + LDA** (Common Spatial Patterns): the classic baseline
- **Filter-Bank CSP + SVM**: the BCI Competition IV winner's approach
- **Riemannian geometry**: covariance matrices projected to the tangent space, then a linear classifier. This is the production model.
- **EEGNet** (PyTorch): compact CNN for EEG, used for comparison
- Evaluation protocols: within-subject 5-fold CV, **leave-one-subject-out**, and **calibrated** (20 pooled training subjects + 20 trials from the new user)
</details>

<details>
<summary><b>Calibration: adapting to a new brain in ~2 minutes</b></summary>

Five strategies are compared (`backend/handmind/calibration.py`):

| Method | Idea |
|---|---|
| `sans_calibration` | Other subjects' model as is |
| `calibration_seule` | Train only on the new user's 20 trials |
| `pooled` | Other subjects + the 20 trials (weighted) |
| `recentrage` | **Riemannian re-centering**: every subject's covariances are re-centered on their own mean, and the new user's mean comes from the 20 trials, *without labels* |
| **`recentrage_pooled`** | Re-centering + the 20 labeled trials. **This is the main method.** |
</details>

<details>
<summary><b>Robustness testing</b></summary>

The classifier is stress-tested against realistic headset failures (`backend/handmind/robustness.py`):

- White noise at SNR 20 → 0 dB
- Eye blinks (15/min, 100–200 µV on Fp1/Fp2)
- **Dead electrodes** (C3 / Cz / C4 flat-lined), including a "repaired" variant interpolated from neighbouring electrodes
</details>

<details>
<summary><b>Explainability: "from signal to movement"</b></summary>

With `--etapes`, the bridge streams every intermediate stage for each decision: the raw and filtered signal on C3/Cz/C4, μ/β band power, the **% desynchronization** relative to a rolling baseline, per-class probabilities, the threshold, and the votes. The front end can therefore *show* why the avatar moved. See [`docs/S8_ETAPES.md`](docs/S8_ETAPES.md).
</details>

<details>
<summary><b>Engineering & testing</b></summary>

- **164 pytest tests** across data loading, preprocessing, models, the online pipeline, calibration, robustness and the decision logic
- A formal **test plan (T1–T15)** with an auto-generated test report (`scripts/test_report.py`)
- All parameters (bands, windows, channel sets, subjects) live in one place: [`backend/handmind/config.py`](backend/handmind/config.py)
- A reproducible subject split (`data/splits.json`, seed 42). The scripts refuse to run if a demo subject leaks into training.
</details>

---

## 🚀 Run it yourself

**Requirements:** Python 3.10–3.12 and [Godot 4.7](https://godotengine.org/download).

```bash
cd backend
pip install -r requirements.txt
```

Then use three terminals, all from `backend/`:

```bash
# 1. Real-time classifier bridge (WebSocket on ws://localhost:8765)
python -m handmind.server.pont_classifieur --modele ../models/online_riemann_B_3c.joblib

# 2. Replay demo subject S072 as a live LSL stream (its EDF files, ~15 MB, download on first run)
python reader/lecteur.py --sujet 72 --runs 4 8 12 --boucle

# 3. Open frontend/ in Godot 4.7 and press ▶ (or run it from the command line)
godot --path ../frontend
```

<details>
<summary>Reproduce the experiments</summary>

```bash
python -m scripts.train --online --classes 3     # train the online model
python -m scripts.benchmark_bci2a                # BCI IV 2a benchmark (T8)
python -m scripts.evaluate_loso                  # leave-one-subject-out
python -m scripts.eval_online --all              # online vs offline (T15) + latency (T12)
python -m scripts.calibrate --all                # 2-minute calibration (T9)
python -m scripts.train_adaptive                 # live model (95 training subjects)
python -m scripts.calibrate_adaptive --all       # its 2-minute calibration, 10 demo subjects
python -m scripts.robustness                     # noise / blinks / dead electrodes (T10)
python -m scripts.final_eval                     # final evaluation, all protocols
pytest                                           # test suite
```
</details>

---

## 📁 Project structure

```
HandMind/
├── backend/
│   ├── handmind/
│   │   ├── config.py           # single source of truth for all parameters
│   │   ├── data.py             # PhysioNet / BCI IV 2a loading
│   │   ├── preprocessing.py    # filtering, epoching, channel selection
│   │   ├── models.py           # CSP-LDA, FBCSP-SVM, Riemannian
│   │   ├── eegnet.py           # EEGNet (PyTorch)
│   │   ├── calibration.py      # Riemannian re-centering & co.
│   │   ├── robustness.py       # noise / blink / electrode-loss injection
│   │   ├── evaluation.py
│   │   ├── online/             # causal filters, sliding classifier, vote, LSL sources
│   │   └── server/             # LSL → WebSocket bridges
│   ├── reader/                 # dataset → LSL real-time replayer
│   ├── scripts/                # training, benchmarks, evaluation, reports
│   └── tests/                  # 107 pytest tests
├── frontend/                   # Godot 4 app: 3D avatar, animations, dashboard
├── models/                     # trained online models (.joblib)
└── docs/                       # protocol spec, weekly reports, figures, results
```

---

## 👥 Team

HandMind is a two-person project built over 10 weeks.

| | Role | Owned |
|---|---|---|
| **[Wijdane](https://github.com/wijdane1129)** | **Signal processing & AI** | Project setup, data pipeline, preprocessing, all classifiers (CSP/FBCSP/Riemann/EEGNet), BCI IV 2a benchmark, online real-time classifier & bridge, calibration, robustness study, final evaluation, test plan |
| **[Meryem](https://github.com/meryem2nnajjari)** | Avatar & interface | Godot app, 3D avatar & animations, LSL dataset reader, WebSocket server/client, JSON protocol |

---

## 📚 References

- Schalk et al., *BCI2000: a general-purpose brain-computer interface system*, IEEE TBME 2004 (PhysioNet EEGMMIDB dataset)
- Tangermann et al., *Review of the BCI Competition IV*, Frontiers in Neuroscience 2012
- Barachant et al., *Multiclass brain–computer interface classification by Riemannian geometry*, IEEE TBME 2012
- Zanini et al., *Transfer learning: a Riemannian geometry framework with applications to BCIs*, IEEE TBME 2018
- Lawhern et al., *EEGNet: a compact convolutional neural network for EEG-based BCIs*, J. Neural Eng. 2018

<div align="center">
<br>
<sub>Built with 🧠 + ☕ · Data: PhysioNet EEG Motor Movement/Imagery Dataset (ODC-By)</sub>
</div>
