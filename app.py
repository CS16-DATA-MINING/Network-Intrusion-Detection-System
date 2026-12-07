
"""Lanceur de l'application web (équivalent à `python -m src.app`).

    python app.py            -> http://127.0.0.1:5000
"""
from src.app import app

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Application web NIDS UNSW-NB15")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    print(f"NIDS : ouvrez http://{a.host}:{a.port}")
    app.run(host=a.host, port=a.port, debug=a.debug)
