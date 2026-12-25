"""Central configuration for HandMind.

Every constant used by more than one file lives here, so that changing a
parameter (filter band, epoch window, channel list...) is done in one place.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths  (backend/handmind/config.py -> project root is 2 levels up)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"            # downloaded EDF files (gitignored)
PROCESSED_DIR = DATA_DIR / "processed"  # preprocessed epochs (.npz, gitignored)
SPLITS_FILE = DATA_DIR / "splits.json"  # train / demo subjects (committed)
FIGURES_DIR = ROOT_DIR / "docs" / "figures"
RESULTS_DIR = ROOT_DIR / "docs" / "results"  # CSV / Markdown result tables
MODELS_DIR = ROOT_DIR / "models"

# ---------------------------------------------------------------------------
# PhysioNet EEG Motor Movement/Imagery (EEGMMIDB)
# ---------------------------------------------------------------------------
N_SUBJECTS = 109
SFREQ = 160.0 #Sampling frequency

# Imagery runs only (we never use the real-movement runs 3, 5, 7, 9, 11, 13)
RUNS_HANDS = [4, 8, 12]   # T1 = left hand,  T2 = right hand
RUNS_FEET = [6, 10, 14]   # T1 = both hands, T2 = both feet
ALL_RUNS = sorted(RUNS_HANDS + RUNS_FEET)

# Subjects with a known recording problem (wrong sampling rate or
# incomplete runs). Excluded from training AND from the demo draw.
# -> confirm during the S1 exploration and note it in the report.
EXCLUDED_SUBJECTS = [88, 92, 100, 104]

# Class names = the 5 avatar movements (section 2 of the cahier des charges)
# S6: "pieds" renamed "deux_pieds" to match the JSON contract of Etudiant B
# (docs/protocole_json.md). Codes are unchanged (deux_pieds = 4), so the
# epochs and models saved before S6 still work.
CLASSES = ["repos", "main_gauche", "main_droite", "deux_mains", "deux_pieds"]
EVENT_ID = {name: i for i, name in enumerate(CLASSES)}  # repos=0 ... deux_pieds=4
CLASS_ALIASES = {"pieds": "deux_pieds"}  # old name -> contract name

# PhysioNet code -> our class name, depending on the run type
ANNOTATION_MAP_HANDS = {"T0": "repos", "T1": "main_gauche", "T2": "main_droite"} #run 4/8/12
ANNOTATION_MAP_FEET = {"T0": "repos", "T1": "deux_mains", "T2": "deux_pieds"} #run 6/10/14

# ---------------------------------------------------------------------------
# Electrode configurations (section 4)
# Names are those produced by mne.datasets.eegbci.standardize()
# ---------------------------------------------------------------------------
CHANNELS_ALL = [
    "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    "Fp1", "Fpz", "Fp2",
    "AF7", "AF3", "AFz", "AF4", "AF8",
    "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "FT7", "FT8", "T7", "T8", "T9", "T10", "TP7", "TP8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "PO7", "PO3", "POz", "PO4", "PO8",
    "O1", "Oz", "O2", "Iz",
]

CHANNEL_CONFIGS = {
    "A": CHANNELS_ALL,  # 64 channels - reference
    "B": [               # 17 channels - motor cortex
        "FC3", "FC1", "FCz", "FC2", "FC4",
        "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
        "CP3", "CP1", "CPz", "CP2", "CP4",
    ],
    "C": ["C3", "Cz", "C4"],  # 3 channels - cheap headset
}

# ---------------------------------------------------------------------------
# Preprocessing (section 4)
# ---------------------------------------------------------------------------
L_FREQ = 8.0     # band-pass low edge (Hz)
H_FREQ = 30.0    # band-pass high edge (Hz)
NOTCH_FREQ = 60.0  # US mains (PhysioNet recorded in the USA)
TMIN = 0.5       # epoch start after cue (s)
TMAX = 4.0       # epoch end after cue (s)

# ---------------------------------------------------------------------------
# Demo subjects (section 4): drawn once in S1, never used for training
# ---------------------------------------------------------------------------
N_DEMO_SUBJECTS = 10
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# S3 - Offline baselines (2 classes, intra-subject)
# ---------------------------------------------------------------------------
BASELINE_CLASSES = ["main_gauche", "main_droite"]  # left vs right hand
N_BASELINE_SUBJECTS = 20   # first 20 TRAIN subjects of splits.json
N_FOLDS = 5                # stratified k-fold, shuffled with RANDOM_SEED
CSP_N_COMPONENTS = 6       # clipped to n_channels for config C (3 channels)  #C'est une méthode de traitement du signal EEG qui cherche à trouver des combinaisons spatiales d'électrodes permettant de mieux distinguer deux classes.

# ---------------------------------------------------------------------------
# S4 - 3 / 5 classes, FBCSP, model choice
# ---------------------------------------------------------------------------
CLASS_SETS = {
    2: ["main_gauche", "main_droite"],
    3: ["repos", "main_gauche", "main_droite"],
    5: CLASSES,
}
# "repos" has ~2x more trials than each movement: with 3 or 5 classes the
# classes are balanced (random under-sampling, RANDOM_SEED) before the CV.

# FBCSP filter bank. The saved epochs are already band-passed 8-30 Hz, so the
# bands stay inside 8-30 Hz (no need to rebuild data/processed/).
FBCSP_BANDS = [(8, 12), (12, 16), (16, 20), (20, 24), (24, 30)] #Au lieu d'utiliser une seule bande de fréquences, on divise le signal en plusieurs sous-bandes.Chaque sous-bande est traitée séparément avec CSP.Parce que les informations discriminantes entre deux mouvements peuvent se trouver dans différentes fréquences.
FBCSP_N_COMPONENTS = 4   # CSP filters per band (clipped to n_channels)
FBCSP_K_BEST = 10        # features kept by mutual information

# Filled at the end of S4 (see docs/S4_RESULTS.md), read by the online
# classifier in S5.
# S4 choice: Riemann is the best model in every table (S3 2 classes, S4 3
# classes, LOSO, BCI IV 2a). Config B (17 ch) instead of A (64 ch): ~5
# points lower but 4x fewer channels, faster online, and the cahier's focus.
CHOSEN_MODEL = "riemann"#les méthodes riemanniennes exploitent la structure géométrique des matrices de covariance EEG pour effectuer la classification. Elles sont particulièrement adaptées aux signaux EEG, qui sont souvent bruités et non stationnaires. En utilisant des distances riemanniennes, ces méthodes peuvent capturer les variations subtiles dans les signaux EEG associées à différentes tâches ou états cognitifs.
CHOSEN_CONFIG = "B"

# BCI Competition IV 2a benchmark (test T8)
BCI2A_SUBJECTS = list(range(1, 10))
BCI2A_EVENT_ID = {"left_hand": 1, "right_hand": 2, "feet": 3, "tongue": 4}
# In MOABB, each BCI IV 2a event marks the START of the trial (fixation
# cross); the cue appears 2 s later (MOABB: interval=[2, 6]). Windows are
# therefore given relative to the CUE and shifted by this offset.
BCI2A_CUE_OFFSET = 2.0   # s from the event to the cue
BCI2A_TMIN = 0.5         # s after the cue (standard window 0.5-2.5 s)
BCI2A_TMAX = 2.5
BCI2A_NOTCH = 50.0       # recorded in Austria (50 Hz mains)

# ---------------------------------------------------------------------------
# S5 - Online (real-time) classifier
# ---------------------------------------------------------------------------
ONLINE_WINDOW_S = 1.0    # sliding window length (s)
ONLINE_STEP_S = 0.25     # one decision every 250 ms (4 per second)
ONLINE_CLASSES = 3       # number of classes of the online model (2, 3 or 5)
                         # S7 decision (scripts.choose_classes): 5 classes are
                         # too weak online (decisions: balanced acc. 0.23 = 1.2 x chance)
                         # -> priority rule of the cahier: repos + left + right
ONLINE_THRESHOLD = 0.40  # below this probability the window counts as "repos"
                         # (chance = 0.20 with 5 classes) - tune in S6
ONLINE_N_VOTE = 3        # majority vote over the last 3 windows
# Training windows cut inside each trial, relative to the cue (s):
# 0.5-1.5, 1.0-2.0, ... 3.0-4.0  ->  6 windows per trial
ONLINE_TRAIN_STARTS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
# Causal filter (the zero-phase filter of S2 needs future samples)
ONLINE_FILTER_ORDER = 4  # Butterworth band-pass 8-30 Hz + notch 60 Hz

# Adaptive online model (handmind/adaptive.py), the live default. Chosen on 72
# train subjects, confirmed on the 23 others; the demo subjects are never used.
ADAPTIVE_CONFIG = "A"            # 64 electrodes
ADAPTIVE_WINDOW_S = 2.0          # the cahier's 1 s window loses ~9 points (per window)
ADAPTIVE_TRAIN_STARTS = [0.5, 1.0, 1.5, 2.0]
ADAPTIVE_BANDS = [(8.0, 13.0), (13.0, 30.0)]   # mu + beta: +1.7 points vs 8-30 Hz
ADAPTIVE_CALIB_RUNS = [4]        # labelled runs used to calibrate a person (~2 min)
ADAPTIVE_CALIB_PENALTY = 1.2     # pull towards the other people's weights
ADAPTIVE_C = 3e-5                # strong regularisation: 2080 features
ADAPTIVE_SMOOTH = 3              # log-probabilities averaged over 3 decisions
ADAPTIVE_THRESHOLD = 0.35        # 0.40 cost ~1.5 points (too many "repos")

# LSL streams sent by the dataset player (Etudiant B, S3) - resolved by type
LSL_EEG_TYPE = "EEG"
LSL_MARKER_TYPE = "Markers"

# Stream names of the player (backend/reader/lecteur.py)
LSL_EEG_NAME = "HandMind_EEG"
LSL_MARKER_NAME = "HandMind_Markers"
# Unit of the EEG stream: the player sends microvolts by default (desc/unit),
# the models are trained in volts (MNE). Factor applied to the stream:
LSL_UNIT_SCALE = {"volts": 1.0, "v": 1.0, "microvolts": 1e-6, "uv": 1e-6,
                  "µv": 1e-6, "millivolts": 1e-3, "mv": 1e-3}
# Technical markers of the player: start of a new run (signal jump) and end
LSL_NEW_RUN_PREFIX = "NOUVEAU_RUN"
LSL_END_PREFIX = "FIN"

# WebSocket contract with the Godot front (docs/protocole_json.md, v1.2)
WS_HOST = "localhost"
WS_PORT = 8765
WS_STATE_PERIOD_S = 0.5    # {"type": "etat"} message every 0.5 s
WS_STREAM_LOST_S = 1.5     # no EEG sample for 1.5 s -> "flux perdu"

# ---------------------------------------------------------------------------
# S6 - Integration, T12 / T15
# ---------------------------------------------------------------------------
T12_MEDIAN_MS = 200.0      # le temps entre la réception d'une fenêtre EEG et la production de la décision soit évalué.
T12_P95_MS = 300.0         # 95 % des décisions doivent être produites en 300 ms ou moins.
T15_MAX_GAP = 0.05         # L'écart maximal toléré entre les performances offline et online.
N_T15_SUBJECTS = 3         # S6: 3 demo subjects (S9: all 10)


def online_model_name():
    """Model used online: the S4 choice, or Riemann until it is filled."""
    return CHOSEN_MODEL or "riemann"


def online_config_name():
    return CHOSEN_CONFIG or "B"


# ---------------------------------------------------------------------------
# S7 - Robustness (test T10)
# ---------------------------------------------------------------------------
# Artefacts are added to the signal BEFORE the 8-30 Hz filter, like in a real
# recording. The saved epochs are already filtered; because the filter is
# linear, filter(clean + artefact) = clean_filtered + filter(artefact), so
# only the artefact is filtered (handmind/robustness.py).
T10_MAX_DROP = 0.10           # accuracy loss allowed (10 points)
T10_NOISE_SNR_DB = [20, 10, 5, 0]     # white noise levels tested (signal/noise, dB)
T10_NOISE_NOMINAL_DB = 5      # level used for the T10 verdict
T10_BLINK_UV = [100, 200]     # blink amplitude at Fp1/Fp2 (µV, typical 100-200)
T10_BLINK_NOMINAL_UV = 150
T10_BLINK_RATE_HZ = 0.25      # one blink every 4 s (adult at rest: 0.2-0.3 Hz)
T10_BLINK_DURATION_S = 0.3
T10_DROP_CHANNELS = ["C3", "Cz", "C4"]   # the most important electrodes
T10_SUBJECTS = None           # all 95 train subjects (the first 20 are not representative)

# Blink attenuation from the eyes to the back of the head, by electrode row
# (the blink is a frontal dipole, it fades with the distance to the eyes).
BLINK_ROW_GAIN = {"Fp": 1.0, "AF": 0.6, "F": 0.3, "FT": 0.15, "FC": 0.15,
                  "T": 0.08, "C": 0.08, "TP": 0.04, "CP": 0.04, "P": 0.02,
                  "PO": 0.01, "O": 0.01, "I": 0.01}

# ---------------------------------------------------------------------------
# S7 - Short calibration of a new subject (test T9, part 2)
# ---------------------------------------------------------------------------
T9_SUBJECTS = None            # leave-one-out over all 95 train subjects (never the demo)
N_CALIB_TRIALS = 20           # trials of the new subject used for calibration
N_CALIB_REPEATS = 5           # random draws of the 20 trials (variance)
T9_MIN_LOSO = 0.60            # 2 classes without calibration
T9_MIN_GAIN = 0.05            # calibration gain >= +5 points
# Weight of the calibration trials when they are pooled with the other
# subjects: the 20 trials together weigh `share` x all the other subjects
# together. 1.0 (first S7 choice) overfits the 20 trials. 0.03 was chosen on
# the first 20 train subjects and confirmed on the 75 others; the demo
# subjects were not used.
CALIB_SOURCE_SHARE = 0.03
T9_PRIMARY_METHOD = "recentrage_pooled"   # method used for the T9 verdict

# ---------------------------------------------------------------------------
# S7 - 3 or 5 classes? (cahier, section 5 "règle de priorité")
# ---------------------------------------------------------------------------
# 5 classes are kept only if T7 passes (intra-subject, config B >= 40 %) AND
# the online model is clearly above chance (balanced accuracy >= 1.5 x chance).
T7_MIN_ACC = 0.40
ONLINE_MIN_RATIO_TO_CHANCE = 1.5

# ---------------------------------------------------------------------------
# S8 - "Du signal au mouvement" view (steps of one window)
# ---------------------------------------------------------------------------
STEPS_CHANNELS = ["C3", "Cz", "C4"]       # electrodes shown in the view
STEPS_BANDS = {"mu": (8.0, 12.0), "beta": (13.0, 30.0)}
STEPS_BASELINE_S = 10.0       # moving average used as the "reference" power
STEPS_EVERY = 1               # one "etapes" message every N decisions

# ---------------------------------------------------------------------------
# S8 - EEGNet (optional, needs PyTorch)
# ---------------------------------------------------------------------------
EEGNET_EPOCHS = 150
EEGNET_BATCH = 16
EEGNET_LR = 1e-3

# ---------------------------------------------------------------------------
# S9 - Final evaluation on the 10 demo subjects
# ---------------------------------------------------------------------------
N_FINAL_TRAIN_SUBJECTS = 20   # train subjects pooled for the inter-subject model
