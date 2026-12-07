"""Point d'entrée de prédiction (CLI) : PCAP/PCAPNG ou CSV de flux -> prédictions.

    python -m src.predict capture.pcap [-o sortie.csv] [--profile portable] [--threshold 0.5]

Toute la logique est dans ``src.models.predict_flows`` (modèles déployés) et
``src.pcap.pcap_to_flows`` (génération des 47 features).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.models import predict_flows
from src.pcap import pcap_to_flows


def predict_file(path: str | Path, profile: str = "full", threshold: float = 0.5,
                 model_key: str | None = None) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        flows = pd.read_csv(path, low_memory=False)
    else:
        flows = pcap_to_flows(path)
    if flows.empty:
        raise ValueError("Aucun flux IP exploitable dans ce fichier.")
    return predict_flows(flows, model_key=model_key, profile=profile, threshold=threshold)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="fichier .pcap/.pcapng/.cap ou .csv au schéma UNSW-NB15")
    ap.add_argument("-o", "--output", help="CSV de sortie (47 features + prédictions)")
    ap.add_argument("--profile", choices=("full", "portable"), default="full")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--model", default=None, help="clé d'un modèle de models/all (défaut : déployé)")
    a = ap.parse_args(argv)
    out = predict_file(a.input, a.profile, a.threshold, a.model)
    n_att = int(out["prediction"].sum())
    print(f"{len(out)} flux, {n_att} alertes ({n_att / len(out):.1%})")
    print(out.loc[out.prediction == 1, "categorie_predite"].value_counts().to_string())
    if a.output:
        out.to_csv(a.output, index=False)
        print("Écrit :", a.output)
    return out


if __name__ == "__main__":
    main()
