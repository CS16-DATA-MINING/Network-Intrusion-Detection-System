"""Captures d'écran de chaque page de l'application (pour le rapport et la documentation).

Démarre l'application sur un port libre de la machine locale, ouvre chaque page dans Edge / Chrome
en mode headless (attente du chargement des graphiques) et enregistre une image PNG par page dans
reports/figures/app/app_<page>.png.

Usage : python scripts/capture_screenshots.py [--width 1440] [--height 1800] [--pages index models ...]
Prérequis : modèles entraînés (sinon les pages de résultats sont vides) et Edge ou Chrome installé.
"""
from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402

OUT_DIR = C.FIGURES_DIR / "app"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def find_browser() -> str | None:
    sys.path.insert(0, str(ROOT / "scripts"))
    from build_report import find_browser as fb
    return fb()


def main(width: int = 1440, height: int = 1800, pages: list[str] | None = None, wait_ms: int = 25000) -> list[Path]:
    from werkzeug.serving import make_server

    from src.app import PAGES, create_app
    browser = find_browser()
    if not browser:
        raise SystemExit("Edge ou Chrome introuvable : impossible de faire les captures.")
    port = free_port()
    server = make_server("127.0.0.1", port, create_app(), threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = []
    try:
        for ep, url, label, _ in PAGES:
            if pages and ep not in pages:
                continue
            out = OUT_DIR / f"app_{ep}.png"
            t0 = time.time()
            subprocess.run([browser, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                            f"--window-size={width},{height}", f"--virtual-time-budget={wait_ms}",
                            f"--screenshot={out}", f"http://127.0.0.1:{port}{url}?notour"],
                           check=True, timeout=180, capture_output=True)
            print(f"  {label:<26} -> {out.relative_to(ROOT)}  ({time.time() - t0:.0f}s)")
            done.append(out)
    finally:
        server.shutdown()
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--width", type=int, default=1440)
    ap.add_argument("--height", type=int, default=1800)
    ap.add_argument("--wait", type=int, default=25000, help="temps de chargement accordé à chaque page (ms)")
    ap.add_argument("--pages", nargs="*", help="pages à capturer (par défaut : toutes)")
    a = ap.parse_args()
    main(a.width, a.height, a.pages, a.wait)
