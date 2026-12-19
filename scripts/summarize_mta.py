"""Résumé versionnable de l'évaluation sur trafic réel (PCAP malware-traffic-analysis.net).

Les PCAP (vrais malwares) restent dans data/raw/mta_pcaps_<année>/ (git-ignoré). Ce script ne lit que les
sorties agrégées de l'évaluation (_eval/results.csv, _eval/all_models.csv) et écrit
reports/metrics/mta_generalisation.csv (aucun paquet, aucune adresse), lu par scripts/build_report.py.

Usage : python scripts/summarize_mta.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "metrics" / "mta_generalisation.csv"


def main() -> int:
    rows = []
    for d in sorted((ROOT / "data" / "raw").glob("mta_pcaps_*")):
        m = re.fullmatch(r"mta_pcaps_(\d{4})", d.name)
        ev = d / "_eval"
        if not m or not (ev / "all_models.csv").exists() or not (ev / "results.csv").exists():
            continue
        res = pd.read_csv(ev / "results.csv")
        ok = res[(res["status"] == "ok") & (res["n_flows"] > 0)]
        am = pd.read_csv(ev / "all_models.csv")
        am = am[~am["modele"].str.startswith("Zero-R")]
        for _, r in am.iterrows():
            name = str(r["modele"])
            rows.append({
                "year": int(m.group(1)),
                "profile": r["profil"],
                "model": name.replace(" ★", ""),
                "deployed": name.endswith("★"),
                "n_files": len(ok),
                "n_flows": int(ok["n_flows"].sum()),
                "flagged_flows": round(float(r["% flux"]), 4),
                "files_with_alert": round(float(r["% fichiers alertés"]), 4),
            })
    if not rows:
        print("aucune évaluation trouvée dans data/raw/mta_pcaps_*/_eval/")
        return 1
    df = pd.DataFrame(rows).sort_values(["year", "profile", "flagged_flows"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"{OUT.relative_to(ROOT)} : {len(df)} lignes, années {sorted(df['year'].unique())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
