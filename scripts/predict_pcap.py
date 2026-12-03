"""Prédiction en ligne de commande sur une capture réseau.

    python scripts/predict_pcap.py data/pcaps/demo_unsw_testbed.pcap -o predictions.csv
    python scripts/predict_pcap.py capture.pcapng --profile portable --threshold 0.4
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.predict import main  # noqa: E402

if __name__ == "__main__":
    main()
