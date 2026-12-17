"""Vérifie la cohérence des artefacts avant un déploiement : registre, fichiers, métriques, features, données.

Usage : python scripts/verify_artifacts.py      (code de sortie 1 si une incohérence est trouvée)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402
from src.integrity import file_hash, schema_error, schema_hash  # noqa: E402


def _json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def verify() -> tuple[list[str], list[str]]:
    """Retourne (erreurs, avertissements)."""
    errors, warnings = [], []
    if not C.REGISTRY_FILE.exists():
        return ["models/all/registry.json absent"], []
    reg = _json(C.REGISTRY_FILE)
    if err := schema_error(reg):
        errors.append(f"registre : {err}")
    if reg.get("schema_hash") is None:
        warnings.append("registre sans schema_hash")
    # fichiers et métriques de chaque modèle
    external = C.MODELS_DIR / "external_models.json"
    optional = {m["file"] for m in _json(external)["models"]} if external.exists() else set()
    for profile, tasks in reg["models"].items():
        for task, models in tasks.items():
            rows = {r["key"]: r for r in reg["metrics"][profile][task]}
            for key, m in models.items():
                if not (C.ALL_MODELS_DIR / m["file"]).exists():
                    (warnings if m["file"] in optional else errors).append(f"fichier absent : {m['file']}")
                if key not in rows:
                    errors.append(f"métriques absentes du registre : {profile}/{task}/{key}")
            if reg["best"][profile][task] not in models:
                errors.append(f"meilleur modèle inconnu : {profile}/{task}")
            csv = C.METRICS_DIR / f"model_comparison_{task}_{profile}.csv"
            if reg.get("toy") or not csv.exists():
                continue
            col = "f1" if task == "binary" else "f1_macro"
            for key, v in pd.read_csv(csv).set_index("key")[col].items():
                if key in rows and abs(rows[key][col] - v) > 1e-6:
                    errors.append(f"{csv.name} : {col} de {key} diffère du registre")
    # modèles déployés = meilleurs du registre, à l'octet près
    for task, d in (("binary", C.BINARY_MODEL_DIR), ("multiclass", C.MULTI_MODEL_DIR)):
        if not (d / "pipeline.joblib").exists() or not (d / "metadata.json").exists():
            errors.append(f"modèle déployé absent : {d.name}")
            continue
        meta, best = _json(d / "metadata.json"), reg["best"]["full"][task]
        if err := schema_error(meta):
            errors.append(f"{d.name} : {err}")
        if meta["model_key"] != best:
            errors.append(f"{d.name} : {meta['model_key']} déployé, mais le meilleur en CV est {best}")
        src = C.ALL_MODELS_DIR / reg["models"]["full"][task][best]["file"]
        if src.exists() and file_hash(src, text=False) != file_hash(d / "pipeline.joblib", text=False):
            errors.append(f"{d.name}/pipeline.joblib diffère de {src.name}")
    # découpage train / test inchangé
    if C.SPLIT_META_FILE.exists():
        meta = _json(C.SPLIT_META_FILE)
        for p in (C.TRAIN_FILE, C.TEST_FILE):
            want = meta.get("sha256", {}).get(p.name)
            if want is None:
                warnings.append(f"empreinte de {p.name} absente de split_metadata.json")
            elif not p.exists():
                errors.append(f"{p.name} absent")
            elif file_hash(p) != want:
                errors.append(f"{p.name} a changé depuis le découpage : les métriques ne sont plus valables")
    return errors, warnings


if __name__ == "__main__":
    errs, warns = verify()
    for w in warns:
        print("  avertissement :", w)
    for e in errs:
        print("  ERREUR :", e)
    print(f"Schéma {schema_hash()} ; {len(errs)} erreur(s), {len(warns)} avertissement(s)")
    sys.exit(1 if errs else 0)
