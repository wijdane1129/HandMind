"""S8 - Run the test plan T1-T16 and write the test report.

1. runs pytest (whole suite) and counts the tests named test_T1_ ... test_T4_
   (T1 needs the real PhysioNet data: skipped if it is not downloaded)
2. reads every result file of the other tests (docs/results, B's files)
3. writes docs/results/s8_rapport_tests.md: one line per test, the
   measured value, the verdict and the source file

Usage (from backend/):
    python -m scripts.test_report             # pytest + files
    python -m scripts.test_report --no-pytest # files only (fast)
    python -m scripts.test_report --slow      # also the slow tests (BCI IV 2a download)

Order to get every number (S8), see docs/S8_TESTS.md.
"""

import argparse
import datetime as dt
import re
import subprocess
import sys

from handmind import config
from handmind.test_plan import FAIL, OK, TODO, collect


def run_pytest(slow=False):
    """Run pytest, return ({"T1": (passed, failed, skipped)}, summary line, rc).

    The per-test results are read from a JUnit XML report (robust, gives the
    name of skipped tests too).
    """
    import tempfile
    import xml.etree.ElementTree as ET

    with tempfile.TemporaryDirectory() as tmp:
        xml = f"{tmp}/pytest.xml"
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
               f"--junitxml={xml}"]
        if slow:
            cmd += ["-m", ""]          # cancel the default -m "not slow"
        out = subprocess.run(cmd, capture_output=True, text=True,
                             cwd=config.ROOT_DIR / "backend")
        counts = {}
        try:
            cases = ET.parse(xml).getroot().iter("testcase")
        except (OSError, ET.ParseError):
            cases = []
        for case in cases:
            m = re.search(r"test_(T\d+)_", case.get("name", ""))
            if not m:
                continue
            p, f, s = counts.get(m.group(1), (0, 0, 0))
            tags = {child.tag for child in case}
            if "skipped" in tags:
                s += 1
            elif tags & {"failure", "error"}:
                f += 1
            else:
                p += 1
            counts[m.group(1)] = (p, f, s)
    text = out.stdout + out.stderr
    summary = next((ln.strip("= ") for ln in reversed(text.splitlines())
                    if re.search(r"\d+ (passed|failed)", ln)), "pytest : pas de résumé")
    return counts, summary, out.returncode


def to_markdown(rows, pytest_summary):
    n_ok = sum(r["verdict"] == OK for r in rows)
    n_fail = sum(r["verdict"] == FAIL for r in rows)
    n_todo = sum(r["verdict"] == TODO for r in rows)
    lines = ["# S8 - Rapport de tests (T1 à T16)", "",
             f"Généré le {dt.date.today():%d/%m/%Y} par `python -m scripts.test_report`. "
             "Chaque valeur vient du fichier indiqué : relancer le script après chaque "
             "nouvelle mesure.", "",
             f"**Bilan : {n_ok} OK, {n_fail} en échec, {n_todo} à faire** sur {len(rows)} tests.",
             f"Suite pytest complète : {pytest_summary}.", "",
             "| ID | Test | Critère | Resp. | Mesure | Verdict | Source |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        v = {"OK": "✅ OK", "ÉCHEC": "❌ ÉCHEC", "À FAIRE": "⏳ À FAIRE"}[r["verdict"]]
        lines.append(f"| {r['id']} | {r['test']} | {r['critere']} | {r['resp']} | "
                     f"{r['mesure']} | {v} | {r['source']} |")
    fails = [r for r in rows if r["verdict"] == FAIL]
    if fails:
        lines += ["", "## Tests en échec", "",
                  "Les seuils de précision sont des propositions du cahier « à valider "
                  "avec l'encadrant » (section 6). Analyse et piste de correction de "
                  "chaque échec : `docs/S8_TESTS.md`.", ""]
        lines += [f"- **{r['id']}** ({r['test']}) : {r['mesure']} — critère : "
                  f"{r['critere']}" for r in fails]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-pytest", action="store_true")
    p.add_argument("--slow", action="store_true")
    args = p.parse_args()
    counts, summary = None, "non lancée (--no-pytest)"
    if not args.no_pytest:
        print("pytest ...")
        counts, summary, _ = run_pytest(args.slow)
        print(summary)
    rows = collect(counts)
    md = to_markdown(rows, summary)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.RESULTS_DIR / "s8_rapport_tests.md"
    out.write_text(md, encoding="utf-8")
    for r in rows:
        print(f"{r['id']:4s} {r['verdict']:8s} {r['mesure']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
