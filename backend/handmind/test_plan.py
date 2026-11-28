"""S8 - The test plan of the cahier (section 6), T1 to T16, in one table.

Each test reads the result file that produced its number (docs/results/,
docs/resultats_T*.txt for Etudiant B) and returns (value, verdict, source).
Nothing is recomputed here: the report is only as good as the result files,
and every line says which file it comes from.

Verdicts:  OK  |  ÉCHEC  |  À FAIRE (the result file does not exist yet)

T1-T4 are unit tests: their verdict comes from pytest (scripts.test_report
runs it), the other ones from the files.
"""

import re

import pandas as pd

from . import config

OK, FAIL, TODO = "OK", "ÉCHEC", "À FAIRE"
R = config.RESULTS_DIR
DOCS = config.ROOT_DIR / "docs"

# id, name, method, criterion, owner
PLAN = [
    ("T1", "Chargement des datasets", "Charger PhysioNet et BCI IV 2a",
     "Nombre de sujets, d'essais et de labels conforme", "A"),
    ("T2", "Configurations d'électrodes", "Canaux de A, B et C après sélection",
     "64, 17 et 3 canaux, noms et ordre corrects", "A"),
    ("T3", "Filtrage", "Spectre avant/après sur un signal synthétique",
     "Atténuation ≥ 20 dB hors 8–30 Hz et à 60 Hz", "A"),
    ("T4", "Découpage en époques", "Labels des époques vs annotations",
     "100 % des labels corrects, aucune fuite", "A"),
    ("T5", "2 classes, config B", "Validation croisée 5 plis, intra-sujet",
     "Précision ≥ 70 % (objectif 75 %)", "A"),
    ("T6", "2 classes, config C", "Même protocole, 3 canaux",
     "Précision ≥ 62 %, kappa ≥ 0,25", "A"),
    ("T7", "5 classes, config B", "Même protocole", "Précision ≥ 40 %", "A"),
    ("T8", "Benchmark BCI IV 2a", "4 classes, session 1 → session 2",
     "Précision ≥ 65 %", "A"),
    ("T9", "Généralisation inter-sujets", "LOSO, puis + 20 essais de calibration",
     "≥ 60 % sans calibration ; gain ≥ +5 points", "A"),
    ("T10", "Robustesse", "Bruit, clignements, perte d'un canal",
     "Perte ≤ 10 points", "A"),
    ("T11", "Lecteur de dataset", "10 min de données, horodatages",
     "Dérive < 1 %, aucun échantillon perdu", "B"),
    ("T12", "Latence du traitement", "Fenêtre reçue → décision",
     "< 200 ms (médiane), < 300 ms (95e centile)", "A"),
    ("T13", "Latence de bout en bout", "Échantillon → début de l'animation",
     "< 500 ms hors durée de fenêtre", "B"),
    ("T14", "Cohérence avatar", "100 messages connus",
     "100 % des animations correctes", "B"),
    ("T15", "Précision en ligne", "Rejouer les 10 sujets de démo",
     "Écart ≤ 5 points avec le hors ligne", "A + B"),
    ("T16", "Stabilité", "30 min de lecture continue",
     "0 crash, ≥ 30 FPS, mémoire stable", "B"),
]


def _first(*names):
    for n in names:
        p = n if hasattr(n, "exists") else R / n
        if p.exists():
            return p
    return None


def _todo(cmd):
    return f"— (lancer `{cmd}`)", TODO, ""


def _best(df, cfg, acc="acc_mean", kappa="kappa_mean"):
    g = df[df.config == cfg].groupby("model")[[acc, kappa]].mean()
    if g.empty:
        return None
    m = g[acc].idxmax()
    return m, float(g.loc[m, acc]), float(g.loc[m, kappa])


# ---------------------------------------------------------------------------
# One function per test (A); B's tests read B's text files
# ---------------------------------------------------------------------------
def t5():
    f = _first("s3_baselines.csv")
    if f is None:
        return _todo("python -m scripts.evaluate")
    b = _best(pd.read_csv(f), "B")
    m, acc, _ = b
    return f"{acc:.1%} ({m})", OK if acc >= 0.70 else FAIL, f.name


def t6():
    f = _first("s3_baselines.csv")
    if f is None:
        return _todo("python -m scripts.evaluate")
    m, acc, kap = _best(pd.read_csv(f), "C")
    ok = acc >= 0.62 and kap >= 0.25
    return f"{acc:.1%}, kappa {kap:.2f} ({m})", OK if ok else FAIL, f.name


def t7():
    f = _first("s4_5classes.csv")
    if f is None:
        return _todo("python -m scripts.evaluate --classes 5")
    m, acc, _ = _best(pd.read_csv(f), "B")
    return f"{acc:.1%} ({m})", OK if acc >= config.T7_MIN_ACC else FAIL, f.name


def t8():
    f = _first("s4_bci2a.csv")
    if f is None:
        return _todo("python -m scripts.benchmark_bci2a")
    g = pd.read_csv(f).groupby("model")[["acc", "kappa"]].mean()
    m = g.acc.idxmax()
    acc = float(g.loc[m, "acc"])
    return (f"{acc:.1%}, kappa {g.loc[m, 'kappa']:.2f} ({m})",
            OK if acc >= 0.65 else FAIL, f.name)


def t9():
    f1 = _first("s4_loso_2classes.csv")
    f2 = _first("s7_t9_2classes.csv")
    if f1 is None and f2 is None:
        return _todo("python -m scripts.evaluate_loso ; python -m scripts.evaluate_calibration")
    parts, oks, src = [], [], []
    if f2 is not None:   # the S7 file recomputes LOSO on the same test trials
        df = pd.read_csv(f2)
        df = df[df.n_calib == df.n_calib.max() if config.N_CALIB_TRIALS not in
                set(df.n_calib) else df.n_calib == config.N_CALIB_TRIALS]
        ps = df.groupby(["subject", "method"]).acc.mean().unstack()
        base = float(ps["sans_calibration"].mean())
        gain = float((ps[config.T9_PRIMARY_METHOD] - ps["sans_calibration"]).mean())
        parts += [f"sans calibration {base:.1%}", f"gain {100 * gain:+.1f} pts"]
        oks += [base >= config.T9_MIN_LOSO, gain >= config.T9_MIN_GAIN]
        src.append(f2.name)
    else:
        df = pd.read_csv(f1)
        g = df[(df.model == config.online_model_name()) &
               (df.config == config.online_config_name())]
        base = float(g.acc.mean())
        parts += [f"sans calibration {base:.1%}", "gain non mesuré"]
        oks += [base >= config.T9_MIN_LOSO]
        src.append(f1.name)
    verdict = OK if all(oks) and len(oks) == 2 else (FAIL if not all(oks) else TODO)
    return ", ".join(parts), verdict, ", ".join(src)


def t10():
    f = _first("s7_t10.csv")
    if f is None:
        return _todo("python -m scripts.robustness")
    from .robustness import nominal_labels
    df = pd.read_csv(f)
    cfg = df.config.iloc[0]
    df = df[(df.model == df.model.iloc[0]) & (df.config == cfg)]
    nom = nominal_labels(config.CHANNEL_CONFIGS[cfg])
    loss = df[df.perturbation.isin(nom)].groupby("perturbation").perte.mean()
    worst = loss.idxmax()
    return (f"pire : {worst} ({100 * loss.max():+.1f} pts)",
            OK if loss.max() <= config.T10_MAX_DROP else FAIL, f.name)


def t12():
    f = _first("s9_t12.md", "s6_t12.md")
    if f is None:
        return _todo("python -m scripts.eval_online")
    text = read_text_any(f)
    m = re.search(r"\|\s*([\d.]+) ms\s*\|\s*([\d.]+) ms\s*\|", text)
    if not m:
        return "illisible", TODO, f.name
    med, p95 = float(m.group(1)), float(m.group(2))
    ok = med < config.T12_MEDIAN_MS and p95 < config.T12_P95_MS
    return f"médiane {med:.1f} ms, p95 {p95:.1f} ms", OK if ok else FAIL, f.name


def t15():
    f = _first("s9_t15.csv", "s6_t15.csv", "s6_t15_3c.csv", "s6_t15_5c.csv")
    if f is None:
        return _todo("python -m scripts.eval_online --all --name s9")
    df = pd.read_csv(f)
    n = df.subject.nunique()
    ok = bool(df.t15_ok.all())
    value = f"écart moyen {100 * df.gap.mean():.1f} pts, max {100 * df.gap.max():.1f} pts, {n} sujets"
    if n < config.N_DEMO_SUBJECTS:
        return value + " (10 attendus)", TODO if ok else FAIL, f.name
    return value, OK if ok else FAIL, f.name


def read_text_any(p):
    """Text of a file written on Windows (cp1252) or in UTF-8."""
    raw = p.read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def from_b_file(test_id, fname):
    """B's text files: the line '... -> RÉUSSI' or 'VERDICT : REUSSI'."""
    p = DOCS / fname
    if not p.exists():
        return f"— ({fname} absent, Étudiant B)", TODO, ""
    lines = read_text_any(p).splitlines()
    verdict_line = next((ln for ln in lines if re.search(
        r"(VERDICT|->)\s*:?\s*(R[ÉE]USSI|[ÉE]CHEC)", ln, re.I)), None)
    if verdict_line is None:
        return "verdict introuvable", TODO, fname
    ok = re.search(r"R[ÉE]USSI", verdict_line, re.I) is not None
    summary = verdict_line.split("->")[0].strip() if "->" in verdict_line else ""
    if test_id == "T11":
        drift = next((re.search(r":\s*([+-]?[\d.]+ %)", ln) for ln in lines
                      if re.match(r"\s*D[ée]rive\s*:", ln, re.I)), None)
        lost = next((re.search(r":\s*(\d+)", ln) for ln in lines
                     if re.match(r"\s*[ÉE]chantillons perdus\s*:", ln, re.I)), None)
        if drift and lost:
            summary = f"dérive {drift.group(1)}, {lost.group(1)} échantillon(s) perdu(s)"
    summary = re.sub(r"^T\d+\s*:\s*", "", summary)
    return summary or "voir fichier", OK if ok else FAIL, fname


FROM_FILES = {
    "T5": t5, "T6": t6, "T7": t7, "T8": t8, "T9": t9, "T10": t10,
    "T11": lambda: from_b_file("T11", "resultats_T11.txt"),
    "T12": t12,
    "T13": lambda: from_b_file("T13", "resultats_T13.txt"),
    "T14": lambda: from_b_file("T14", "resultats_T14.txt"),
    "T15": t15,
    "T16": lambda: from_b_file("T16", "resultats_T16.txt"),
}


def collect(pytest_results=None):
    """All 16 lines. pytest_results: {"T1": (n_passed, n_failed, n_skipped), ...}."""
    rows = []
    for tid, name, method, crit, who in PLAN:
        if tid in FROM_FILES:
            try:
                value, verdict, src = FROM_FILES[tid]()
            except Exception as err:   # a malformed file must not kill the report
                value, verdict, src = f"erreur : {err}", TODO, ""
        else:
            res = (pytest_results or {}).get(tid)
            if res is None:
                value, verdict, src = "pytest non lancé", TODO, ""
            else:
                p, f, s = res
                value = f"{p} réussi(s), {f} échec(s)" + (f", {s} ignoré(s)" if s else "")
                verdict = FAIL if f else (OK if p else TODO)
                if not p and s:
                    value += " — données réelles absentes (scripts.download_data)"
                src = "pytest"
        rows.append({"id": tid, "test": name, "methode": method, "critere": crit,
                     "resp": who, "mesure": value, "verdict": verdict, "source": src})
    return rows
