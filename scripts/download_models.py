"""Télécharge depuis Google Drive les modèles volumineux absents (liste : models/external_models.json).

Usage : python scripts/download_models.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import model_store as M  # noqa: E402


def main() -> int:
    todo = [e for e in M.catalog() if e.get("gdrive_id") and not M.target(e).exists()]
    if not todo:
        print("Aucun modèle à télécharger (déjà présents, ou aucun lien Google Drive configuré).")
        return 0
    for e in todo:
        print(f"{e['name']} ({e['size_bytes'] / 1e6:.0f} Mo) -> {M.target(e)}")
        M.download(e, lambda d, t: print(f"\r  {d / 1e6:6.1f} / {t / 1e6:.1f} Mo", end="", flush=True))
        print("\n  OK (taille et empreinte SHA-256 vérifiées)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
