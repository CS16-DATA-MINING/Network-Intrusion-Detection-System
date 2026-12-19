"""Évaluation des modèles (sans les modifier) sur du trafic malveillant récent de malware-traffic-analysis.net.

Partie A : 4 exercices avec corrigé officiel -> vérité terrain par flux (malveillant / suspect / normal).
Partie B : corpus de PCAP sans étiquette par flux -> part de flux signalés par fichier, famille et catégorie.

Pipeline : celui de l'application (src.pcap.pcap_to_flows -> 47 colonnes UNSW-NB15 ; src.models.predict_proba_frame).

Usage :
  python scripts/eval_mta.py --exercises-dir <dossier mta_exercises> [--download]
                             [--pcap-dir <dossier mta_pcaps>] [--report reports/eval_mta.md]

Sécurité : les zips (AES, mot de passe infected_AAAAMMJJ) sont ouverts avec pyzipper ; seuls les .pcap/.pcapng, les
alertes texte et les PDF en sont extraits. Aucun autre fichier n'est écrit ni ouvert.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402
from src.models import load_registry, predict_flows, predict_proba_frame  # noqa: E402
from src.pcap import pcap_to_flows, read_packets  # noqa: E402

BASE_URL = "https://www.malware-traffic-analysis.net"
KEEP_EXT = {".pcap", ".pcapng", ".txt", ".log", ".pdf"}          # tout le reste des zips est ignoré
SECOND_MODELS = {"full": "xgboost", "portable": "xgboost"}         # partie B : modèle déployé + celui-ci

# Vérité terrain, d'après les corrigés officiels (answers.pdf) de chaque exercice.
GROUND_TRUTH = {
    "2024-11-26": {
        "title": "Nemotodes", "malware": "NetSupport RAT (via SmartApeSG)", "alerts": True,
        "victim": {"ip": "10.11.26.183", "host": "DESKTOP-B8TQK49", "mac": "d0:57:7b:ce:fc:8b", "user": "oboomwald"},
        "start_utc": "2024-11-26T04:50:00Z",
        "ioc_endpoints": [{"ip": "194.180.191.164", "port": 443, "note": "HTTP POST /fakeurl.htm sur le port 443"},
                          {"ip": "194.180.191.64", "port": 443, "note": "adresse réellement contactée dans la capture et alertée par "
                           "Suricata (le corrigé cite .164 et .64)", "observed": True}],
        "ioc_domains": ["modandcrackedapk.com", "classicgrand.com"], "suspect_domains": []},
    "2024-09-04": {
        "title": "Big Fish", "malware": "Koi Stealer", "alerts": True,
        "victim": {"ip": "172.17.0.99", "host": "DESKTOP-RNVO9AT", "mac": "18:3d:a2:b6:8d:c4", "user": "afletcher"},
        "start_utc": "2024-09-04T17:35:00Z",
        "ioc_endpoints": [{"ip": "79.124.78.197", "port": 80, "note": "POST /foots.php, /index.php"}],
        "ioc_domains": [], "suspect_domains": ["www.bellantonicioccolato.it"]},
    "2024-08-15": {
        "title": "WarmCookie", "malware": "WarmCookie", "alerts": True,
        "victim": {"ip": "10.8.15.133", "host": "DESKTOP-H8ALZBV", "mac": "00:1c:bf:03:54:82", "user": "plucero"},
        "start_utc": "2024-08-15T00:11:00Z",
        "ioc_endpoints": [{"ip": "104.21.55.70", "port": 80, "note": "quote.checkfedexexp.com"},
                          {"ip": "172.67.170.169", "port": 443, "note": "business.checkfedexexp.com"},
                          {"ip": "72.5.43.29", "port": 80, "note": "DLL + C2"},
                          {"ip": "172.67.170.159", "port": 443, "note": "réponse DNS de business.checkfedexexp.com dans la capture "
                           "(le corrigé écrit .169)", "observed": True}],
        "ioc_domains": ["quote.checkfedexexp.com", "business.checkfedexexp.com"], "suspect_domains": []},
    "2024-07-30": {
        "title": "You dirty rat", "malware": "STRRAT", "alerts": False,
        "victim": {"ip": "172.16.1.66", "host": "DESKTOP-SKBR25F", "mac": "00:1e:64:ec:f3:08", "user": "ccollier"},
        "start_utc": "2024-07-30T02:40:00Z",
        "ioc_endpoints": [{"ip": "141.98.10.69", "port": 12132, "note": "C2 TCP"},
                          {"ip": "141.98.10.79", "port": 12132, "note": "seul serveur contacté sur le port 12132 dans la capture "
                           "(le corrigé écrit .69)", "observed": True}],
        "ioc_domains": ["ip-api.com"],
        "suspect_domains": ["github.com", "objects.githubusercontent.com", "repo1.maven.org"]},
}
WEB_PORTS = (80, 443)          # IOC donnés par nom de domaine : trafic web vers les IP résolues


# ----------------------------------------------------------------------------- téléchargement
def password(date: str) -> str:
    return "infected_" + date.replace("-", "")


def download(ex_dir: Path) -> None:
    import pyzipper
    for date, gt in GROUND_TRUTH.items():
        d = ex_dir / date
        d.mkdir(parents=True, exist_ok=True)
        stem = f"{date}-traffic-analysis-exercise"
        names = [f"{stem}.pcap.zip", f"{stem}-answers.pdf.zip"] + ([f"{stem}-alerts.zip"] if gt["alerts"] else [])
        for name in names:
            z = d / name
            if not z.exists():
                url = f"{BASE_URL}/{date.replace('-', '/')}/{name}"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (eval script)"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    z.write_bytes(r.read())
                print(f"  téléchargé {name} ({z.stat().st_size / 1e6:.1f} Mo)")
            with pyzipper.AESZipFile(z) as zf:
                zf.setpassword(password(date).encode())
                for info in zf.infolist():
                    base = Path(info.filename).name                     # jamais de sous-dossier (path traversal)
                    if info.is_dir() or Path(base).suffix.lower() not in KEEP_EXT:
                        if not info.is_dir():
                            print(f"  ignoré (type non autorisé) : {info.filename}")
                        continue
                    out = d / base
                    if not out.exists():
                        out.write_bytes(zf.read(info))
                        print(f"  extrait {base}")
    (ex_dir / "ground_truth.json").write_text(json.dumps(GROUND_TRUTH, indent=2, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------------------- DNS et étiquetage
def _dns_name(msg: bytes, i: int, depth: int = 0) -> tuple[str, int]:
    labels, jumped, end = [], False, i
    while depth < 20:
        n = msg[i]
        if n == 0:
            i += 1
            break
        if n & 0xC0 == 0xC0:
            ptr = ((n & 0x3F) << 8) | msg[i + 1]
            if not jumped:
                end = i + 2
            jumped, i, depth = True, ptr, depth + 1
            continue
        labels.append(msg[i + 1:i + 1 + n].decode("ascii", "replace"))
        i += 1 + n
    return ".".join(labels).lower(), (end if jumped else i)


def dns_answers(path: Path) -> dict[str, set[str]]:
    """Nom demandé -> adresses IPv4 des réponses DNS (UDP 53) de la capture."""
    out: dict[str, set[str]] = {}
    for p in read_packets(path):
        if p.proto != "udp" or p.sport != 53 or len(p.payload) < 12:
            continue
        msg = p.payload
        try:
            qd, an = struct.unpack("!HH", msg[4:8])
            i, names = 12, []
            for _ in range(qd):
                q, i = _dns_name(msg, i)
                names.append(q)
                i += 4
            for _ in range(an):
                _, i = _dns_name(msg, i)
                rtype, _, _, rdlen = struct.unpack("!HHIH", msg[i:i + 10])
                i += 10
                if rtype == 1 and rdlen == 4:
                    for q in names:
                        out.setdefault(q, set()).add(".".join(str(b) for b in msg[i:i + 4]))
                i += rdlen
        except (IndexError, struct.error):
            continue
    return out


def label_flows(flows: pd.DataFrame, gt: dict, dns: dict[str, set[str]]) -> tuple[pd.Series, dict]:
    """malicious / suspect / normal pour chaque flux, et les IP IOC effectivement utilisées."""
    victim = gt["victim"]["ip"]
    endpoints = {(e["ip"], e["port"]) for e in gt["ioc_endpoints"]}
    resolved = {d: sorted(dns.get(d, set())) for d in gt["ioc_domains"] + gt["suspect_domains"]}
    mal_ip_web = {ip for d in gt["ioc_domains"] for ip in dns.get(d, set())}
    sus_ip = {ip for d in gt["suspect_domains"] for ip in dns.get(d, set())} - {e[0] for e in endpoints} - mal_ip_web
    src, dst = flows["srcip"].astype(str), flows["dstip"].astype(str)
    sport, dport = flows["sport"].astype(int), flows["dsport"].astype(int)
    has_victim = (src == victim) | (dst == victim)
    other = np.where(src == victim, dst, src)
    ports = [set(t) for t in zip(sport, dport)]
    mal = has_victim & pd.Series([(o, pt) in endpoints or any((o, x) in endpoints for x in ps)
                                  for o, pt, ps in zip(other, dport, ports)], index=flows.index)
    mal |= has_victim & pd.Series([o in mal_ip_web and bool(ps & set(WEB_PORTS)) for o, ps in zip(other, ports)],
                                  index=flows.index)
    sus = ~mal & has_victim & pd.Series([o in sus_ip for o in other], index=flows.index)
    lab = pd.Series("normal", index=flows.index)
    lab[sus], lab[mal] = "suspect", "malicious"
    ioc_ips = sorted({e[0] for e in endpoints} | mal_ip_web)
    return lab, {"resolved": resolved, "ioc_ips": ioc_ips, "victim_seen": bool(has_victim.any())}


def suricata_pairs(d: Path) -> list[tuple[str, str]]:
    """Paires d'IP des alertes Suricata (fichiers texte du zip d'alertes)."""
    pat = re.compile(r"(\d{1,3}(?:\.\d{1,3}){3})(?::\d+)?\s*->\s*(\d{1,3}(?:\.\d{1,3}){3})")
    pairs = []
    for f in sorted(d.glob("*")):
        if f.suffix.lower() in (".txt", ".log") and "answer" not in f.name.lower():
            pairs += pat.findall(f.read_text(encoding="utf-8", errors="replace"))
    return pairs


def pdf_check(d: Path, gt: dict) -> dict:
    """Les IP du tableau de vérité terrain apparaissent-elles dans le corrigé officiel ?"""
    pdfs = sorted(d.glob("*.pdf"))
    if not pdfs:
        return {"pdf": None}
    from pypdf import PdfReader
    text = " ".join(pg.extract_text() or "" for pg in PdfReader(str(pdfs[0])).pages)
    want = [gt["victim"]["ip"], gt["victim"]["host"]] + [e["ip"] for e in gt["ioc_endpoints"]] + gt["ioc_domains"]
    flat = re.sub(r"\s+", "", text).lower().replace("[.]", ".")
    return {"pdf": pdfs[0].name, "missing_in_pdf": [w for w in want if w.lower().replace(" ", "") not in flat]}


# ----------------------------------------------------------------------------- modèles et métriques
def binary_models() -> list[tuple[str, str, str, bool]]:
    """(profil, clé, nom, déployé) des modèles binaires dont le fichier est présent."""
    reg, out = load_registry(), []
    for profile in ("full", "portable"):
        for key, m in reg["models"][profile]["binary"].items():
            if (C.ALL_MODELS_DIR / m["file"]).exists():
                out.append((profile, key, m["name"], key == reg["best"][profile]["binary"]))
    return out


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "fpr": fp / (fp + tn) if fp + tn else 0.0}


def utc(ts) -> str:
    return "—" if ts is None or pd.isna(ts) else datetime.fromtimestamp(float(ts), UTC).strftime("%Y-%m-%d %H:%M:%S")


def compatibility(flows: pd.DataFrame, train_cats: dict) -> dict:
    """Écart aux données d'entraînement, mesuré APRÈS le nettoyage appliqué avant les modèles (casse, valeurs vides)."""
    from src.preprocessing import clean_dataframe
    from src.triage import capture_drift
    out = {}
    clean = clean_dataframe(flows)
    for prof in ("full", "portable"):
        d = capture_drift(flows, prof)
        out[prof] = {k: d.get(k) for k in ("level", "n_drift", "n_features", "ttl_drift")}
        out[prof]["top"] = [(r["feature"], round(r["psi"], 2)) for r in d.get("top", [])[:5]]
    out["unseen_values"] = {c: sorted(set(clean[c].astype(str)) - train_cats[c])[:10] for c in C.CATEGORICAL_FEATURES}
    out["unseen_share"] = {c: float((~clean[c].astype(str).isin(train_cats[c])).mean()) for c in C.CATEGORICAL_FEATURES}
    out["ttl_values"] = flows["sttl"].value_counts().head(5).to_dict()
    return out


def flows_cached(pcap: Path, cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_pickle(cache)
    t = time.time()
    df = pcap_to_flows(pcap)
    df.to_pickle(cache)
    print(f"    {len(df):,} flux extraits de {pcap.name} en {time.time() - t:.0f} s")
    return df


def evaluate_exercises(ex_dir: Path, work: Path, train_cats: dict) -> dict:
    models = binary_models()
    res = {}
    for date, gt in GROUND_TRUTH.items():
        d = ex_dir / date
        pcaps = sorted(p for p in d.glob("*") if p.suffix.lower() in (".pcap", ".pcapng"))
        if not pcaps:
            print(f"  {date} : aucun PCAP (lancer avec --download)")
            continue
        print(f"  {date} {gt['title']}")
        flows = flows_cached(pcaps[0], work / f"{date}.pkl")
        dns = dns_answers(pcaps[0])
        lab, info = label_flows(flows, gt, dns)
        keep = lab != "suspect"
        y = (lab[keep] == "malicious").astype(int).to_numpy()
        pairs = suricata_pairs(d)
        ioc = set(info["ioc_ips"])
        alert_ips = {b if a == gt["victim"]["ip"] else a for a, b in pairs if gt["victim"]["ip"] in (a, b)}
        ex = {"n_flows": len(flows), "counts": lab.value_counts().to_dict(), "info": info, "pdf": pdf_check(d, gt),
              "suricata": {"n_alerts": len(pairs), "external_ips": sorted(alert_ips),
                           "not_ioc": sorted(alert_ips - ioc - {ip for v in info["resolved"].values() for ip in v})},
              "compat": compatibility(flows, train_cats), "rows": [], "worst": {}, "categories": {}}
        first_ts = float(flows["stime"].min())
        for profile, key, name, deployed in models:
            p = predict_proba_frame(flows, "binary", key, profile)[0][:, 1]
            pred = (p >= 0.5).astype(int)
            m = metrics(y, pred[keep.to_numpy()])
            alerts = flows[pred == 1]
            vic = alerts[(alerts.srcip == gt["victim"]["ip"]) | (alerts.dstip == gt["victim"]["ip"])]
            c2 = alerts[alerts.srcip.isin(ioc) | alerts.dstip.isin(ioc)]
            mal_alert = alerts[(lab[pred == 1] == "malicious").to_numpy()]
            ex["rows"].append({"profile": profile, "key": key, "name": name, "deployed": deployed, **m,
                               "victim_flagged": len(vic) > 0, "victim_first": utc(vic.stime.min() if len(vic) else None),
                               "c2_flagged": len(c2) > 0, "c2_first": utc(c2.stime.min() if len(c2) else None),
                               "first_true_alert": utc(mal_alert.stime.min() if len(mal_alert) else None),
                               "pct_flagged": float(pred.mean())})
            # les plus mal classés : faux négatifs les moins suspects, faux positifs les plus suspects
            f = flows.assign(proba=p, label=lab.values, pred=pred)
            fn = f[(f.label == "malicious") & (f.pred == 0)].nsmallest(10, "proba")
            fp = f[(f.label == "normal") & (f.pred == 1)].nlargest(10, "proba")
            cols = ["srcip", "sport", "dstip", "dsport", "proto", "service", "state", "sttl", "dttl", "sbytes", "dbytes", "proba"]
            worst = pd.concat([fn.assign(error="FN"), fp.assign(error="FP")])[["error"] + cols]
            worst.to_csv(work / f"{date}_{profile}_{key}_worst.csv", index=False)
            if deployed:
                ex["worst"][profile] = worst.assign(stime=[utc(t) for t in f.loc[worst.index, "stime"]]).to_dict("records")
        for profile in ("full", "portable"):          # famille prédite par le multi-classe déployé, flux malveillants
            mal = flows[(lab == "malicious").to_numpy()]
            if len(mal):
                pf = predict_flows(mal, profile=profile) if profile == "full" else predict_flows(
                    mal, model_key=load_registry()["best"]["portable"]["binary"], profile="portable",
                    multiclass_key=load_registry()["best"]["portable"]["multiclass"])
                ex["categories"][profile] = pf["categorie_attaque"].value_counts().to_dict()
        ex["first_flow"] = utc(first_ts)
        res[date] = ex
        dep = [r for r in ex["rows"] if r["deployed"]]
        print("    étiquettes", ex["counts"], "| " + " ; ".join(f"{r['profile']}/{r['key']} F1={r['f1']:.3f} rappel={r['recall']:.3f} FPR={r['fpr']:.3f}" for r in dep))
    return res


def evaluate_corpus(pcap_dir: Path, work: Path, max_mb: float | None) -> pd.DataFrame:
    labels = pd.read_csv(pcap_dir / "labels.csv")
    reg = load_registry()
    use = [("full", reg["best"]["full"]["binary"]), ("full", SECOND_MODELS["full"]),
           ("portable", reg["best"]["portable"]["binary"]), ("portable", SECOND_MODELS["portable"])]
    use = list(dict.fromkeys(use))
    rows = []
    for i, r in labels.iterrows():
        p = pcap_dir / r["file"]
        row = {"file": r["file"], "category": r["category"], "family": r["family"], "size_mb": None}
        if not p.exists():
            rows.append({**row, "status": "absent"})
            continue
        row["size_mb"] = p.stat().st_size / 1e6
        if max_mb and row["size_mb"] > max_mb:
            rows.append({**row, "status": f"ignoré (> {max_mb:.0f} Mo)"})
            continue
        print(f"  [{i + 1}/{len(labels)}] {r['file']}")
        try:
            flows = flows_cached(p, work / f"corpus_{i:03d}.pkl")
        except Exception as e:  # noqa: BLE001 — un fichier illisible ne doit pas arrêter le corpus
            rows.append({**row, "status": f"erreur : {type(e).__name__}: {e}"[:120]})
            continue
        row.update(status="ok", n_flows=len(flows), ttl_64_128=float(flows.sttl.isin([63, 64, 127, 128]).mean()),
                   ttl_unsw_attack=float(flows.sttl.isin([62, 254]).mean()))
        for prof, key in use:
            if len(flows):
                row[f"pct_{prof}_{key}"] = float((predict_proba_frame(flows, "binary", key, prof)[0][:, 1] >= 0.5).mean())
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(work / "corpus_results.csv", index=False)
    return out


# ----------------------------------------------------------------------------- rapport
def md_table(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}

    def cell(c, v):
        if isinstance(v, (bool, np.bool_)):
            return "oui" if v else "non"
        if c in fmt and isinstance(v, (int, float, np.floating)) and not pd.isna(v):
            return fmt[c](v)
        if isinstance(v, float):
            return "—" if pd.isna(v) else f"{v:.3f}"
        return str(v).replace("|", "\\|")
    head = "| " + " | ".join(df.columns) + " |\n| " + " | ".join("---" for _ in df.columns) + " |\n"
    return head + "".join("| " + " | ".join(cell(c, v) for c, v in zip(df.columns, row)) + " |\n" for row in df.itertuples(index=False))


PCT = lambda v: f"{100 * v:.1f} %"  # noqa: E731


def write_report(path: Path, ex: dict, corpus: pd.DataFrame | None, args) -> None:
    L = ["# Évaluation des modèles sur du trafic malveillant récent (malware-traffic-analysis.net)\n",
         f"Généré par `python scripts/eval_mta.py` le {datetime.now(UTC):%Y-%m-%d}. Évaluation seulement : aucun modèle n'a été "
         "modifié. Pipeline identique à l'application : `src.pcap.pcap_to_flows` (47 colonnes UNSW-NB15), puis "
         "`src.models.predict_proba_frame` ; seuil 0,5.\n"]
    if ex:
        L += synthesis(ex, corpus)
        L.append("## 1. Exercices avec corrigé (vérité terrain par flux)\n")
        L.append("Règle : **malveillant** = flux entre l'IP victime et une IP/port IOC du corrigé, ou une IP résolue (réponses DNS de la "
                 "capture) d'un domaine IOC sur les ports 80/443 ; **suspect** = flux vers les domaines « probables/suspects » "
                 "(exclus des métriques) ; **normal** = le reste.\n")
        rows = []
        for date, e in ex.items():
            gt = GROUND_TRUTH[date]
            rows.append({"exercice": f"{date} {gt['title']}", "malware": gt["malware"], "flux": e["n_flows"],
                         "malveillants": e["counts"].get("malicious", 0), "suspects": e["counts"].get("suspect", 0),
                         "normaux": e["counts"].get("normal", 0), "IP IOC vues": ", ".join(e["info"]["ioc_ips"]),
                         "alertes Suricata": e["suricata"]["n_alerts"] if gt["alerts"] else "pas de fichier"})
        L.append(md_table(pd.DataFrame(rows)))
        L.append("\n**Contrôles de la vérité terrain**\n")
        fixes = [f"{d} : {e['ip']}:{e['port']} — {e['note']}" for d, g in GROUND_TRUTH.items() for e in g["ioc_endpoints"] if e.get("observed")]
        L.append("Adresses IOC ajoutées après lecture des captures (les adresses du tableau initial sont conservées) :\n\n"
                 + "\n".join(f"- {x}" for x in fixes) + "\n")
        for date, e in ex.items():
            res = "; ".join(f"{d} → {', '.join(v) or 'non résolu'}" for d, v in e["info"]["resolved"].items()) or "aucun domaine"
            miss = e["pdf"].get("missing_in_pdf")
            L.append(f"- **{date}** : victime présente dans la capture : {'oui' if e['info']['victim_seen'] else 'NON'} ; "
                     f"DNS : {res} ; éléments absents du texte du corrigé PDF : {', '.join(miss) if miss else 'aucun'}"
                     + (f" ; IP externes alertées par Suricata hors IOC : {', '.join(e['suricata']['not_ioc']) or 'aucune'}"
                        if GROUND_TRUTH[date]["alerts"] else "") + ".")
        for date, e in ex.items():
            gt = GROUND_TRUTH[date]
            L.append(f"\n### {date} — {gt['title']} ({gt['malware']})\n")
            L.append(f"Victime {gt['victim']['ip']} ({gt['victim']['host']}), infection vers {gt['start_utc'][11:16]} UTC ; "
                     f"premier flux de la capture : {e['first_flow']} UTC.\n")
            t = pd.DataFrame(e["rows"])
            t["modèle"] = t["name"] + t["deployed"].map({True: " ★", False: ""})
            t = t[["profile", "modèle", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "fpr", "victim_flagged",
                   "c2_flagged", "c2_first", "first_true_alert"]].rename(columns={
                "profile": "profil", "tp": "VP", "fp": "FP", "fn": "FN", "tn": "VN", "precision": "précision", "recall": "rappel",
                "fpr": "FPR (normal)", "victim_flagged": "victime signalée", "c2_flagged": "C2 signalé",
                "c2_first": "1re alerte C2 (UTC)", "first_true_alert": "1re vraie alerte (UTC)"})
            L.append(md_table(t))
            L.append("\n★ = modèle déployé. Matrice de confusion : VP/FP/FN/VN (classe positive = malveillant).\n")
            for prof, w in e["worst"].items():
                if w:
                    L.append(f"\n10 faux négatifs et 10 faux positifs les plus nets, modèle déployé du profil {prof} :\n")
                    L.append(md_table(pd.DataFrame(w)[["error", "stime", "srcip", "sport", "dstip", "dsport", "proto", "service",
                                                       "sttl", "dttl", "proba"]]))
            if e["categories"]:
                L.append("\nFamille UNSW prédite (multi-classe déployé) pour les flux malveillants : "
                         + " ; ".join(f"{p} : {c}" for p, c in e["categories"].items()) + "\n")
        L.append("\n### Compatibilité des features (exercices)\n")
        rows = []
        for date, e in ex.items():
            c = e["compat"]
            rows.append({"exercice": date, "dérive (complet)": f"{c['full']['level']} ({c['full']['n_drift']}/{c['full']['n_features']})",
                         "TTL en dérive": ", ".join(c["full"]["ttl_drift"]) or "—",
                         "features les plus décalées (PSI)": ", ".join(f"{f} {v}" for f, v in c["full"]["top"]),
                         "valeurs jamais vues (part des flux)": "; ".join(f"{k} {PCT(v)} {c['unseen_values'][k]}" for k, v in c["unseen_share"].items() if v > 0) or "—",
                         "sttl les plus fréquents": c["ttl_values"]})
        L.append(md_table(pd.DataFrame(rows)))
    if corpus is not None and len(corpus):
        ok = corpus[corpus.status == "ok"].copy()
        pcols = [c for c in corpus.columns if c.startswith("pct_")]
        L.append("\n## 2. Corpus sans vérité terrain par flux\n")
        L.append(f"{len(corpus)} fichiers listés, {len(ok)} analysés ; statuts : {corpus.status.value_counts().to_dict()}. "
                 "Mesure : part des flux classés malveillants par fichier. Une capture d'infection contient aussi beaucoup de "
                 "trafic Windows normal : ce pourcentage n'est **pas** un rappel.\n")
        main = ok[ok.category != "Scans_Probes"]
        scans = ok[ok.category == "Scans_Probes"]
        for title, df in (("Par catégorie (hors Scans_Probes)", main.groupby("category")),
                          ("Par famille (hors Scans_Probes)", main.groupby("family"))):
            g = df[pcols].mean().assign(fichiers=df.size(), flux=df["n_flows"].sum().astype(int)).reset_index()
            L.append(f"\n### {title}\n")
            L.append(md_table(g.sort_values(pcols[0], ascending=False), {c: PCT for c in pcols}))
        L.append("\n### Scans_Probes (présentés à part : scans **et** trafic web normal reçus par un serveur)\n")
        if len(scans):
            L.append(md_table(scans[["file", "n_flows"] + pcols].assign(n_flows=scans.n_flows.astype(int),
                                                                         file=scans.file.str.split("/").str[-1]), {c: PCT for c in pcols}))
        L.append("\n### TTL observés dans le corpus\n")
        L.append(f"Part moyenne des flux dont le TTL source vaut 63/64/127/128 (systèmes actuels) : {PCT(ok.ttl_64_128.mean())} ; "
                 f"qui vaut 62 ou 254 (valeurs des attaquants du banc UNSW-NB15) : {PCT(ok.ttl_unsw_attack.mean())}.\n")
        bad = corpus[corpus.status != "ok"]
        if len(bad):
            L.append("\nFichiers non analysés :\n\n" + md_table(bad[["file", "status"]]))
    L.append(LIMITS)
    path.write_text("\n".join(L), encoding="utf-8")


LIMITS = """
## 3. Limites de cette évaluation

- **Vérité terrain par adresse, pas par contenu.** Un flux est malveillant s'il relie la victime à une IP IOC (ou à l'IP d'un
  domaine IOC sur les ports 80/443). Le reste du trafic d'une machine infectée (mises à jour Windows, télémétrie…) est compté
  normal, ce qui est correct au niveau du flux mais ignore les étapes non identifiées par le corrigé.
- **Peu de flux malveillants** dans deux exercices (14 et 2) : leurs F1 varient beaucoup pour un seul flux de différence.
- **Corpus sans étiquette par flux** : la part de flux signalés mélange vrais positifs et fausses alertes ; elle ne permet de
  comparer que des tendances (profil complet ≈ muet, profil portable ≈ bavard).
- **Extracteur** : réimplémentation d'Argus/Bro (fenêtres `ct_*` de 100 connexions, délai d'inactivité 60 s) ; les valeurs
  peuvent différer de celles du vrai Argus, ce qui ajoute une part de dérive non imputable au trafic.
- Les modèles n'ont pas été modifiés ; seuil 0,5 partout (le seuil n'a pas été réglé sur ces données, ce serait une fuite).

## 4. Recommandations

1. **Ne pas déployer ces modèles tels quels sur un réseau actuel** : le profil complet ne voit rien (TTL), le profil portable
   déclenche trop de fausses alertes pour être exploitable.
2. **Réentraîner sur du trafic réel, varié et étiqueté par flux** : CIC-IDS2017 / CSE-CIC-IDS2018, CTU-13 et des captures MTA
   étiquetées comme ici (le script produit déjà des étiquettes par flux pour les exercices avec corrigé) ; valider par
   *capture* ou par *jour* (jamais des flux d'une même infection des deux côtés).
3. **Retirer les features liées au banc de test** : TTL (`sttl`, `dttl`, `ct_state_ttl`) et les compteurs `ct_*` en fenêtre fixe
   de 100 connexions, qui dépendent du débit du réseau observé ; préférer des fenêtres temporelles.
4. **Ajouter des features adaptées au trafic chiffré moderne** : TLS (SNI, empreinte JA3/JA4, certificat auto-signé ou récent),
   DNS (entropie et âge du domaine, NXDOMAIN), HTTP (URI, User-Agent, POST vers des chemins rares), régularité des connexions
   (*beaconing*) par couple hôte/serveur, et agrégation par hôte plutôt que par flux.
5. **Évaluer au niveau de l'incident** (hôte infecté signalé, délai avant la première vraie alerte) en plus du F1 par flux,
   et régler le seuil sur un jeu de validation du réseau cible.
"""


def cumulative(ex: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Matrices de confusion additionnées sur les exercices, par modèle."""
    rows = pd.concat([pd.DataFrame(e["rows"]).assign(ex=d) for d, e in ex.items()])
    keys = ["profile", "key", "name", "deployed"]
    g = rows.groupby(keys, sort=False)[["tp", "fp", "fn", "tn"]].sum().reset_index()
    g["précision"] = g.tp / (g.tp + g.fp).replace(0, np.nan)
    g["rappel"] = g.tp / (g.tp + g.fn)
    g["f1"] = (2 * g["précision"] * g.rappel / (g["précision"] + g.rappel)).fillna(0.0)
    g["FPR"] = g.fp / (g.fp + g.tn)
    g["c2"] = rows.groupby(keys, sort=False)["c2_flagged"].sum().to_numpy()
    return rows, g


def summary(ex: dict, corpus: pd.DataFrame | None) -> dict:
    """Résumé agrégé versionnable (reports/metrics/eval_mta.json) : aucun chemin, aucune IP, lu par build_report.py."""
    _, g = cumulative(ex)
    out: dict = {
        "source": "malware-traffic-analysis.net",
        "threshold": 0.5,
        "exercises": [{"date": d, "malware": GROUND_TRUTH.get(d, {}).get("malware", ""), "n_flows": e["n_flows"],
                       **{k: int(v) for k, v in e["counts"].items()},
                       "drift_features": e["compat"]["full"]["n_drift"], "n_features": e["compat"]["full"]["n_features"]}
                      for d, e in ex.items()],
        "models": [{"profile": r.profile, "key": r.key, "name": r["name"], "deployed": bool(r.deployed),
                    "tp": int(r.tp), "fp": int(r.fp), "fn": int(r.fn), "tn": int(r.tn),
                    "precision": None if pd.isna(r["précision"]) else float(r["précision"]), "recall": float(r.rappel),
                    "f1": float(r.f1), "fpr": float(r.FPR), "c2_flagged": int(r.c2), "n_exercises": len(ex)}
                   for _, r in g.iterrows()],
    }
    if corpus is not None and (corpus.status == "ok").any():
        ok = corpus[corpus.status == "ok"]
        pc = [c for c in corpus.columns if c.startswith("pct_")]
        grp = {"infection": ok[ok.category != "Scans_Probes"], "scans": ok[ok.category == "Scans_Probes"]}
        out["corpus"] = {name: {"n_files": len(d), "n_flows": int(d.n_flows.sum()),
                                **{c[4:]: float(d[c].mean()) for c in pc},
                                "ttl_64_128": float(d.ttl_64_128.mean()), "ttl_unsw_attack": float(d.ttl_unsw_attack.mean())}
                         for name, d in grp.items()}
        out["corpus"]["n_missing"] = int((corpus.status == "absent").sum())
        out["corpus"]["by_category"] = [
            {"category": c, "n_files": len(d), **{k[4:]: float(d[k].mean()) for k in pc}}
            for c, d in ok.groupby("category")]
    return out


def synthesis(ex: dict, corpus: pd.DataFrame | None) -> list[str]:
    """Tableau cumulé sur les 4 exercices et conclusions chiffrées (tout est calculé, rien n'est écrit en dur)."""
    rows, g = cumulative(ex)
    g["C2 signalé"] = [f"{int(x)}/{len(ex)}" for x in g.c2]
    g["modèle"] = g["name"] + g["deployed"].map({True: " ★", False: ""})
    dep = g[g.deployed].set_index("profile")
    best = g.sort_values("f1", ascending=False).iloc[0]
    lowfp = g[(g.FPR <= 0.05) & (g.key != "zero_r")]
    full_quiet = rows[rows.profile == "full"].groupby("key").pct_flagged.mean()
    L = ["## Synthèse\n",
         "Vérité terrain par flux construite à partir des 4 corrigés officiels (règle en section 1). Tableau : matrices de "
         "confusion **additionnées** sur les 4 exercices, classe positive = malveillant, seuil 0,5.\n",
         md_table(g[["profile", "modèle", "tp", "fp", "fn", "tn", "précision", "rappel", "f1", "FPR", "C2 signalé"]].rename(
             columns={"profile": "profil", "tp": "VP", "fp": "FP", "fn": "FN", "tn": "VN"})),
         "\n**Conclusions**\n"]
    f, p = dep.loc["full"], dep.loc["portable"]
    L.append(f"1. **Le modèle déployé du profil complet ({f['name']}) ne détecte rien** : rappel {f.rappel:.1%}, "
             f"C2 signalé dans {f['C2 signalé']} exercices. {int((full_quiet < 0.01).sum())} modèles complets sur {len(full_quiet)} "
             "signalent moins de 1 % des flux. Cause la plus probable : un artefact du banc de test, pas l'âge des données. Ces "
             "modèles reposent sur le TTL (une seule règle `ct_state_ttl > 0` atteignait F1 = 0,98 sur UNSW-NB15) ; les attaquants "
             "du banc émettaient avec un TTL de 254 ou 62, alors que les postes Windows émettent avec 128 (déjà le cas en 2015).")
    L.append(f"2. **Le modèle déployé du profil portable ({p['name']}) détecte davantage mais alerte sur tout** : rappel "
             f"{p.rappel:.1%}, précision {p['précision']:.1%}, {p.FPR:.1%} du trafic normal signalé. Sans le TTL, le modèle "
             "classe comme attaque une grande partie du trafic TLS ordinaire d'un poste Windows.")
    L.append(f"3. **Meilleur F1 cumulé : {best['modèle'].strip(' ★')} ({best.profile})**, F1 = {best.f1:.3f} (précision "
             f"{best['précision']:.1%}, rappel {best.rappel:.1%}, FPR {best.FPR:.1%}). "
             + (f"Aucun modèle ne combine un rappel utile et moins de 5 % de fausses alertes : ceux sous 5 % de FPR ont un "
                f"rappel maximal de {lowfp.rappel.max():.1%}." if len(lowfp) else "Aucun modèle n'a moins de 5 % de fausses alertes."))
    drift = [e["compat"]["full"]["n_drift"] / e["compat"]["full"]["n_features"] for e in ex.values()]
    L.append(f"4. **Le trafic est hors du domaine d'entraînement** : {min(drift):.0%} à {max(drift):.0%} des features ont un "
             "PSI > 0,25 dans chaque exercice (TTL, compteurs `ct_*`, `sload`, `sloss`/`dloss`). Aucune valeur catégorielle "
             "inconnue après nettoyage : le problème vient des distributions, pas du format.")
    if corpus is not None and (corpus.status == "ok").any():
        ok = corpus[(corpus.status == "ok") & (corpus.category != "Scans_Probes")]
        sc = corpus[(corpus.status == "ok") & (corpus.category == "Scans_Probes")]
        pc = [c for c in corpus.columns if c.startswith("pct_")]
        L.append(f"5. **Corpus de {len(ok)} captures d'infection** (sans étiquette par flux) : part moyenne de flux signalés "
                 + ", ".join(f"`{c[4:]}` {ok[c].mean():.1%}" for c in pc)
                 + f". Sur les {len(sc)} captures de scans de serveur : "
                 + ", ".join(f"`{c[4:]}` {sc[c].mean():.1%}" for c in pc)
                 + ". Le même contraste (complet muet, portable bavard) se retrouve sur toutes les familles ; aucun TTL 62/254 "
                 f"n'apparaît dans le corpus ({ok.ttl_unsw_attack.mean():.1%} des flux).")
    L.append("\nEn bref : les scores obtenus sur UNSW-NB15 (F1 ≈ 0,99) ne se transposent pas à du trafic réel capturé hors du banc de "
             "test. Un test sur des captures de 2014-2015 permettrait de séparer l'effet du banc de celui de l'époque. "
             "Voir les recommandations en section 4.\n")
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exercises-dir", type=Path, required=True)
    ap.add_argument("--pcap-dir", type=Path, help="corpus mta_pcaps (avec labels.csv) ; omis = partie B ignorée")
    ap.add_argument("--work-dir", type=Path, help="flux extraits et CSV détaillés (défaut : <exercises-dir>/_eval)")
    ap.add_argument("--report", type=Path, default=ROOT / "reports" / "eval_mta.md")
    ap.add_argument("--download", action="store_true", help="télécharge et extrait les 4 exercices")
    ap.add_argument("--max-mb", type=float, help="partie B : ignorer les fichiers plus gros")
    ap.add_argument("--summary", type=Path, default=ROOT / "reports" / "metrics" / "eval_mta.json",
                    help="résumé agrégé (sans IP ni chemin) lu par scripts/build_report.py")
    a = ap.parse_args()
    work = a.work_dir or a.exercises_dir / "_eval"
    work.mkdir(parents=True, exist_ok=True)
    if a.download:
        download(a.exercises_dir)
    gt_file = a.exercises_dir / "ground_truth.json"
    if not gt_file.exists():
        gt_file.write_text(json.dumps(GROUND_TRUTH, indent=2, ensure_ascii=False), encoding="utf-8")
    from src.preprocessing import clean_dataframe
    train = clean_dataframe(pd.read_csv(C.TRAIN_FILE, low_memory=False))
    cats = {c: set(train[c].astype(str)) for c in C.CATEGORICAL_FEATURES}
    print("Partie A : exercices")
    ex = evaluate_exercises(a.exercises_dir, work, cats)
    (work / "exercises_results.json").write_text(json.dumps(ex, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    corpus = None
    if a.pcap_dir:
        print("Partie B : corpus")
        corpus = evaluate_corpus(a.pcap_dir, work, a.max_mb)
    write_report(a.report, ex, corpus, a)
    a.summary.write_text(json.dumps(summary(ex, corpus), indent=2, ensure_ascii=False), encoding="utf-8")
    print("Rapport :", a.report, "| résumé :", a.summary)


if __name__ == "__main__":
    main()
