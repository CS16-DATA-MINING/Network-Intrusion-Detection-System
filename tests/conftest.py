"""Configuration commune des tests.

* L'historique SQLite va dans un fichier temporaire (jamais dans la base réelle de l'application).
* Si les vrais modèles sont absents (dépôt fraîchement cloné, intégration continue) ou si
  ``NIDS_TOY_MODELS=1``, des modèles « jouets » sont construits en quelques secondes dans un dossier
  temporaire (``NIDS_MODELS_DIR``) : les tests s'exécutent au lieu d'être ignorés.
  Ce bloc doit s'exécuter AVANT tout import de ``src`` (les chemins sont lus à l'import de src.config).
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("NIDS_DB", os.path.join(tempfile.mkdtemp(prefix="nids_test_"), "history.sqlite"))

os.environ.setdefault("NIDS_RATE_LIMIT", "0")       # la limite de débit a son propre test

ROOT = Path(__file__).resolve().parents[1]
_REAL_REGISTRY = ROOT / "models" / "all" / "registry.json"
_TRAIN = ROOT / "data" / "processed" / "train.csv"
TOY_MODELS = False
if "NIDS_MODELS_DIR" not in os.environ and _TRAIN.exists() and (
        os.environ.get("NIDS_TOY_MODELS") == "1" or not _REAL_REGISTRY.exists()):
    os.environ["NIDS_MODELS_DIR"] = tempfile.mkdtemp(prefix="nids_toy_models_")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import toy_models  # noqa: E402

    toy_models.build(Path(os.environ["NIDS_MODELS_DIR"]))
    TOY_MODELS = True


def pytest_report_header(config):
    return f"modèles : {'JOUETS (tests/toy_models.py) dans ' + os.environ['NIDS_MODELS_DIR'] if TOY_MODELS else 'réels (models/)'}"
