"""Rejeu d'enregistrements UNSW-NB15 réels sous forme de PCAP (test aller-retour).

Pour chaque enregistrement (une ligne du CSV officiel, avec sa vraie étiquette),
on synthétise les paquets qui le produisent : mêmes adresses, ports, protocole,
TTL, nombre de paquets et d'octets par direction, durée, délais de poignée de
main, état de connexion et signature applicative du service (HTTP avec
``trans_depth`` requêtes et un corps de ``res_bdy_len`` octets, FTP avec
authentification, DNS, SMTP, SSH…).

En ré-extrayant les 47 features avec ``pcap_to_flows`` on obtient :
  1. une mesure de **fidélité de l'extracteur** colonne par colonne
     (enregistrement d'origine vs feature ré-extraite) ;
  2. une **évaluation de bout en bout** PCAP → modèle sur du trafic ayant le
     comportement réel des attaques du banc de test, avec la vérité terrain.

On rejoue une tranche *contiguë* du CSV (ordre chronologique) : les compteurs
``ct_*`` (fenêtres de 100 connexions) sont ainsi calculés sur un voisinage
proche de celui d'origine. Les paquets eux-mêmes sont synthétiques (charges
utiles de remplissage) : seules les grandeurs mesurées par Argus/Bro sont
reproduites.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src.pcap.reader import PROTO_NAMES
from src.pcap.writer import (ACK, FIN, PSH, RST, SYN, icmp_frame, raw_ip_frame,
                             tcp_frame, udp_frame, write_pcap)
from src.preprocessing import clean_dataframe, read_raw_file

HDR = {"tcp": 54, "udp": 42}                    # Ethernet + IPv4 + TCP/UDP
PROTO_NUM = {v: k for k, v in PROTO_NAMES.items()}


def _filler(n: int) -> bytes:
    return b"\x00" * max(int(n), 0)


def _split(total: int, k: int) -> list[int]:
    if k <= 0:
        return []
    base, rest = divmod(max(int(total), 0), k)
    return [base + (1 if i < rest else 0) for i in range(k)]


def _app_payloads(r, n_c: int, n_s: int, pay_c: int, pay_s: int) -> tuple[list[bytes], list[bytes]]:
    """Charges utiles client / serveur portant la signature du service."""
    svc = r.service
    cs, ss = _split(pay_c, n_c), _split(pay_s, n_s)
    c = [_filler(x) for x in cs]
    s = [_filler(x) for x in ss]

    def put(lst, i, head: bytes):
        if i < len(lst):
            lst[i] = head + lst[i][len(head):] if len(lst[i]) >= len(head) else head
    if svc == "http":
        depth = max(int(r.trans_depth), 1)
        for i in range(min(depth, len(c))):
            put(c, i, b"GET /index.html HTTP/1.1\r\nHost: s\r\n\r\n")
        body = int(r.res_bdy_len)
        if s:
            put(s, 0, f"HTTP/1.1 200 OK\r\nContent-Length: {body}\r\n\r\n".encode())
    elif svc == "ftp":
        put(s, 0, b"220 FTP server ready\r\n")
        cmds = max(int(r.ct_ftp_cmd), 0)
        lines = (["USER u\r\n", "PASS p\r\n"] if r.is_ftp_login else []) + ["NOOP\r\n"] * max(cmds - 2 * int(r.is_ftp_login), 0)
        for i, ln in enumerate(lines[:len(c)]):
            put(c, i, ln.encode())
    elif svc == "smtp":
        put(s, 0, b"220 mail ESMTP\r\n")
        put(c, 0, b"EHLO c\r\n")
    elif svc == "ssh":
        put(s, 0, b"SSH-2.0-OpenSSH\r\n")
        put(c, 0, b"SSH-2.0-OpenSSH\r\n")
    elif svc == "pop3":
        put(s, 0, b"+OK POP3\r\n")
    elif svc == "ssl":
        put(c, 0, b"\x16\x03\x01\x00\x10")
    elif svc == "irc":
        put(c, 0, b"NICK n\r\n")
    return c, s


def _tcp_packets(r, t0: float):
    """Paquets d'un flux TCP respectant spkts, dpkts, sbytes, dbytes, état et timing."""
    ns, nd = int(r.spkts), int(r.dpkts)
    state = str(r.state).upper()
    dur = max(float(r.dur), 0.0)
    sp, dp = int(r.sport), int(r.dsport)
    a, b, ts, td = r.srcip, r.dstip, int(r.sttl), int(r.dttl)
    win_s = 65535 if int(r.swin) else 0
    win_d = 65535 if int(r.dwin) else 0
    handshake = state in ("FIN", "CON", "ACC", "CLO", "RST") and ns >= 2 and nd >= 1
    fin = state in ("FIN", "CLO")
    # contrôle : SYN, ACK (et FIN) côté source ; SYN/ACK (et FIN) côté destination
    s_ctrl = (["SYN", "ACK"] if handshake else (["SYN"] if state == "REQ" else [])) + (["FIN"] if fin and ns >= 3 else [])
    d_ctrl = (["SYNACK"] if handshake else []) + (["FIN"] if fin and nd >= 2 else [])
    if state == "RST" and nd >= 2:
        d_ctrl.append("RST")
    s_data, d_data = max(ns - len(s_ctrl), 0), max(nd - len(d_ctrl), 0)
    pay_s = int(r.sbytes) - ns * HDR["tcp"]
    pay_d = int(r.dbytes) - nd * HDR["tcp"]
    cpl, spl = _app_payloads(r, s_data, d_data, pay_s, pay_d)
    if s_data == 0 and pay_s > 0 and "ACK" in s_ctrl:
        cpl = []                           # charge portée par l'ACK final de la poignée de main
    # ordonnancement temporel
    synack = float(r.synack) if handshake else 0.0
    ackdat = float(r.ackdat) if handshake else 0.0
    events = []
    t = t0
    cseq, sseq = 1000, 5000
    if "SYN" in s_ctrl:
        events.append((t, "s", SYN, b""))
    if handshake:
        events.append((t + synack, "d", SYN | ACK, b""))
        ack_payload = _filler(pay_s) if (s_data == 0 and pay_s > 0) else b""
        events.append((t + synack + ackdat, "s", ACK, ack_payload))
    t_data0 = t + synack + ackdat
    remaining = max(dur - (t_data0 - t0), 0.0)
    data = [("s", p) for p in cpl] + [("d", p) for p in spl]
    # alterne client / serveur
    order = []
    ci, si = [p for d, p in data if d == "s"], [p for d, p in data if d == "d"]
    while ci or si:
        if ci:
            order.append(("s", ci.pop(0)))
        if si:
            order.append(("d", si.pop(0)))
    n_tail = len([x for x in s_ctrl if x == "FIN"]) + len([x for x in d_ctrl if x in ("FIN", "RST")])
    slots = len(order) + n_tail
    step = remaining / slots if slots else 0.0
    tt = t_data0
    for d, p in order:
        tt += step
        events.append((tt, d, PSH | ACK if p else ACK, p))
    if "FIN" in d_ctrl:
        tt += step / 2 if step else 0
        events.append((tt, "d", FIN | ACK, b""))
    if "FIN" in s_ctrl:
        tt += step / 2 if step else 0
        events.append((tt, "s", FIN | ACK, b""))
    if "RST" in d_ctrl:
        tt += step / 2 if step else 0
        events.append((tt, "d", RST | ACK, b""))
    if events:   # dernier paquet exactement à stime + dur
        last = max(e[0] for e in events)
        if last > t0 and dur > 0:
            k = dur / (last - t0)
            events = [(t0 + (e[0] - t0) * k, e[1], e[2], e[3]) for e in events]
    frames = []
    for tt, d, flags, p in events:
        if d == "s":
            frames.append((tt, tcp_frame(a, b, sp, dp, cseq, sseq, flags, p, ts, win_s)))
            cseq += len(p) + (1 if flags & (SYN | FIN) else 0)
        else:
            frames.append((tt, tcp_frame(b, a, dp, sp, sseq, cseq, flags, p, td, win_d)))
            sseq += len(p) + (1 if flags & (SYN | FIN) else 0)
    return frames


def _simple_packets(r, t0: float, idx: int = 0):
    """UDP / ICMP / autres protocoles IP : n paquets par direction répartis sur dur.

    « unas » regroupe dans Argus tous les numéros de protocole IP non assignés : le
    balayage de protocoles du banc de test est rejoué en faisant défiler les numéros
    non assignés 143–252 (un flux distinct par numéro).
    """
    pnum = 143 + idx % 110 if str(r.proto) == "unas" else None
    ns, nd = int(r.spkts), int(r.dpkts)
    proto = str(r.proto)
    dur = max(float(r.dur), 0.0)
    hdr = HDR.get(proto, 34)
    ps = _split(int(r.sbytes) - ns * hdr, ns)
    pd_ = _split(int(r.dbytes) - nd * hdr, nd)
    times_s = np.linspace(t0, t0 + dur, ns) if ns > 1 else [t0]
    times_d = np.linspace(t0 + dur * 0.01, t0 + dur, nd) if nd > 1 else [t0 + dur * 0.5]
    a, b, ts, td = r.srcip, r.dstip, int(r.sttl), int(r.dttl)
    sp, dp = int(r.sport), int(r.dsport)
    dns = proto == "udp" and 53 in (sp, dp)
    out = []
    for i in range(ns):
        pl = _filler(ps[i])
        if dns and len(pl) >= 4:           # en-tête DNS : identifiant de transaction + requête
            pl = (idx & 0xFFFF).to_bytes(2, "big") + b"\x01\x00" + pl[4:]
        out.append((float(times_s[i]), _frame(proto, a, b, sp, dp, pl, ts, True, pnum)))
    for i in range(nd):
        pl = _filler(pd_[i])
        if dns and len(pl) >= 4:
            pl = (idx & 0xFFFF).to_bytes(2, "big") + b"\x81\x80" + pl[4:]
        out.append((float(times_d[i]), _frame(proto, b, a, dp, sp, pl, td, False, pnum)))
    return out


def _frame(proto, a, b, sp, dp, payload, ttl, forward, pnum=None):
    if proto == "udp":
        return udp_frame(a, b, sp & 0xFFFF, dp & 0xFFFF, payload, ttl)
    if proto == "icmp":
        return icmp_frame(a, b, 8 if forward else 0, 0, payload[8:] if len(payload) > 8 else b"", ttl)
    return raw_ip_frame(a, b, pnum if pnum is not None else PROTO_NUM.get(proto, 143), payload, ttl)


def load_segment(file_index: int = 3, start: int = 0, n: int = 3000) -> pd.DataFrame:
    """Tranche contiguë du CSV brut (ordre chronologique), nettoyée."""
    df = read_raw_file(C.RAW_FILES[file_index - 1], nrows=start + n).iloc[start:]
    df = clean_dataframe(df)
    df = df[df.proto.isin(["tcp", "udp", "unas", "ospf", "sctp", "icmp"]) & df.sport.notna() & df.dsport.notna()]
    return df.reset_index(drop=True)


def find_attack_rich_segment(file_index: int = 3, n: int = 3000, step: int = 20000,
                             max_rows: int = 700000) -> int:
    """Cherche une tranche contiguë contenant beaucoup de catégories d'attaque différentes."""
    best, best_start = (-1, -1), 0
    cols = ["attack_cat", "label"]
    df = read_raw_file(C.RAW_FILES[file_index - 1], nrows=max_rows)[cols]
    df["attack_cat"] = df["attack_cat"].astype(str).str.strip()
    for s in range(0, len(df) - n, step):
        seg = df.iloc[s:s + n]
        att = seg[seg.label == 1]
        score = (att.attack_cat.nunique(), min(len(att), n // 3))
        if score > best:
            best, best_start = score, s
    return best_start


def seen_in_training(records: pd.DataFrame) -> np.ndarray:
    """True si le vecteur de features de l'enregistrement figure dans le jeu d'entraînement."""
    train = pd.read_csv(C.TRAIN_FILE, low_memory=False)
    seen = set(map(tuple, train[C.FEATURES].astype(str).to_numpy()))
    return np.array([tuple(x) in seen for x in records[C.FEATURES].astype(str).to_numpy()])


def replay_records(records: pd.DataFrame, path: str | Path, ttl_override: tuple | None = None,
                   snaplen: int | None = 160, in_train: np.ndarray | None = None) -> tuple[Path, Path]:
    """Écrit le PCAP rejoué et la vérité terrain (une ligne par enregistrement).

    ``snaplen`` tronque les trames comme ``tcpdump -s`` (fichier léger) ; l'extracteur
    utilise les longueurs des en-têtes, donc les features ne changent pas.
    """
    frames, truth = [], []
    recs = records.copy()
    if ttl_override:                          # TTL d'hôtes modernes (étude de portabilité)
        recs["sttl"], recs["dttl"] = ttl_override[0], np.where(recs["dpkts"] > 0, ttl_override[1], 0)
    flags = in_train if in_train is not None else np.zeros(len(recs), dtype=bool)
    for i, r in enumerate(recs.itertuples(index=False)):
        # stime est entier (s) : petit décalage déterministe pour respecter l'ordre du CSV
        t0 = float(r.stime) + (i % 1000) / 1000.0
        if r.proto == "tcp":
            fr = _tcp_packets(r, t0)
        else:
            fr = _simple_packets(r, t0, i)
        if not fr:
            continue
        frames += fr
        truth.append({"srcip": r.srcip, "sport": int(r.sport), "dstip": r.dstip, "dsport": int(r.dsport),
                      "proto": r.proto, "stime": t0, "attack_cat": r.attack_cat, "label": int(r.label),
                      "in_train": bool(flags[i])})
    path = write_pcap(path, frames, snaplen=snaplen)
    labels = path.with_name(path.stem + "_labels.csv")
    pd.DataFrame(truth).to_csv(labels, index=False)
    recs.to_csv(path.with_name(path.stem + "_records.csv"), index=False)
    return path, labels


FIDELITY_COLS = ["state", "service", "sbytes", "dbytes", "spkts", "dpkts", "sttl", "dttl", "dur",
                 "smeansz", "dmeansz", "sload", "dload", "synack", "ackdat", "tcprtt", "trans_depth",
                 "res_bdy_len", "ct_flw_http_mthd", "is_ftp_login", "ct_state_ttl", "is_sm_ips_ports"]


def roundtrip_fidelity(records: pd.DataFrame, flows: pd.DataFrame) -> pd.DataFrame:
    """Compare chaque colonne de l'enregistrement d'origine à la feature ré-extraite."""
    key = ["srcip", "sport", "dstip", "dsport", "proto"]
    r = records.copy()
    f = clean_dataframe(flows.copy())
    for d in (r, f):
        d["sport"] = d["sport"].astype(int)
        d["dsport"] = d["dsport"].astype(int)
    r = r.drop_duplicates(key, keep=False)
    m = r.merge(f.drop_duplicates(key, keep=False), on=key, suffixes=("_orig", "_pcap"))
    rows = []
    for c in FIDELITY_COLS:
        a, b = m[f"{c}_orig"], m[f"{c}_pcap"]
        if not (pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)):
            ok = a.astype(str).str.lower() == b.astype(str).str.lower()
            crit = "identique"
        else:
            a, b = a.astype(float), b.astype(float)
            ok = np.isclose(a, b, rtol=0.02, atol=1e-3 if c in ("dur", "synack", "ackdat", "tcprtt") else 1.0)
            crit = "±2 %"
        rows.append({"feature": c, "critere": crit, "concordance_pct": round(100 * float(ok.mean()), 2), "n": int(len(m))})
    return pd.DataFrame(rows)


def build_replay_demos(file_index: int = 4, start: int = 300000, n: int = 2500) -> list[Path]:
    """Crée data/pcaps/demo_unsw_replay*.pcap (+ vérité terrain) à partir d'enregistrements réels."""
    seg = load_segment(file_index, start, n)
    seen = seen_in_training(seg)
    out = []
    for name, ttl in (("demo_unsw_replay", None), ("demo_unsw_replay_ttl64", (64, 64))):
        p, _ = replay_records(seg, C.SAMPLE_PCAP_DIR / f"{name}.pcap", ttl_override=ttl, in_train=seen)
        out.append(p)
    return out


if __name__ == "__main__":
    for p in build_replay_demos():
        print(p.name, f"{p.stat().st_size / 1e6:.1f} Mo")
