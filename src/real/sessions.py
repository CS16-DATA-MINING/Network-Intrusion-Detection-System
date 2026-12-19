"""Extracteur « conversations » : PCAP -> une ligne par (client interne, serveur externe, port), par tranche de 30 min.

Indépendant du schéma UNSW-NB15. Ce qui distingue un malware sur un vrai réseau n'est pas la forme d'un flux isolé mais le
comportement d'une conversation : régularité des connexions (balise C2), serveur contacté sans requête DNS, protocole sur un
port inhabituel, poignée de main TLS qui n'est pas celle d'un navigateur, certificat auto-signé, requêtes HTTP sans
User-Agent… Les charges utiles chiffrées ne sont pas lues ; adresses, ports et horodatages ne sont jamais des features.
"""
from __future__ import annotations

import io
import math
import re
import struct
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src.pcap.reader import ACK, FIN, RST, SYN, read_packets
from src.real.corpus import is_external

WINDOW_S = 1800.0
HEAD = 12_000                     # octets conservés par direction en tête de connexion (poignée TLS, en-têtes HTTP)
RANK_FILE = C.DATA_DIR / "reference" / "popular_domains.txt.gz"
RANK_MAX = 100_000
IDS = ["srcip", "dstip", "dsport", "proto", "start", "end", "domain"]
LOCAL_PORTS = {53, 67, 68, 123, 137, 138, 1900, 5353, 5355, 3702}

FEATURE_GROUPS = {
    "comportement": ["n_conn", "fail_ratio", "rst_ratio", "span", "conn_dur", "out_bytes", "in_bytes", "out_in_ratio",
                     "out_per_conn", "in_per_conn", "out_cv", "in_cv", "out_pkt_mean", "in_pkt_mean", "gap_median", "gap_cv", "gap_mad",
                     "beat_median", "beat_cv", "first_out", "first_in", "second_out", "second_in", "client_first"],
    "protocole": ["is_udp", "is_tls", "is_http", "is_other", "port_high", "port_mismatch"],
    "dns": ["dns_resolved", "dom_len", "dom_entropy", "dom_digits", "dom_labels", "dom_hyphens", "dom_common_tld", "dom_rank"],
    "tls": ["tls_sni", "tls_ciphers", "tls_ext", "tls_alpn", "tls_grease", "cert_seen", "cert_selfsigned", "cert_days", "cert_len"],
    "http": ["http_req", "http_post", "http_host_ip", "http_ua", "http_browser", "http_uri_len", "http_uri_entropy",
             "http_referer", "http_exe", "http_error"],
}
FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]
DESCRIPTIONS = {
    "n_conn": "Nombre de connexions", "fail_ratio": "Part de connexions sans réponse", "rst_ratio": "Part de connexions coupées (RST)",
    "span": "Durée totale (s)", "conn_dur": "Durée médiane d'une connexion (s)", "out_bytes": "Octets envoyés", "in_bytes": "Octets reçus",
    "out_in_ratio": "Rapport envoyé / reçu (log)", "out_per_conn": "Octets envoyés par connexion", "in_per_conn": "Octets reçus par connexion",
    "out_cv": "Variation des volumes envoyés", "in_cv": "Variation des volumes reçus", "out_pkt_mean": "Taille moyenne des segments envoyés",
    "in_pkt_mean": "Taille moyenne des segments reçus", "gap_median": "Délai médian entre connexions (s)",
    "gap_mad": "Irrégularité des connexions, robuste aux valeurs extrêmes",
    "gap_cv": "Irrégularité des connexions (0 = balise parfaite)", "beat_median": "Délai médian entre envois dans une connexion (s)",
    "beat_cv": "Irrégularité des envois (0 = battement régulier)", "first_out": "Taille du 1er message envoyé", "first_in": "Taille de la 1re réponse",
    "second_out": "Taille du 2e message envoyé", "second_in": "Taille de la 2e réponse", "client_first": "Le client parle en premier",
    "is_udp": "UDP", "is_tls": "TLS", "is_http": "HTTP en clair", "is_other": "Protocole applicatif non reconnu", "port_high": "Port serveur > 1023",
    "port_mismatch": "Protocole inattendu sur ce port", "dns_resolved": "Serveur trouvé par DNS", "dom_len": "Longueur du domaine",
    "dom_entropy": "Entropie du domaine", "dom_digits": "Part de chiffres dans le domaine", "dom_labels": "Niveaux du domaine",
    "dom_hyphens": "Tirets dans le domaine", "dom_common_tld": "Extension courante (com, net, org)", "dom_rank": "Rang de popularité du domaine (log)",
    "tls_sni": "Nom de serveur annoncé (SNI)", "tls_ciphers": "Nombre de suites de chiffrement proposées", "tls_ext": "Nombre d'extensions TLS",
    "tls_alpn": "ALPN annoncé", "tls_grease": "Valeurs GREASE (navigateurs Chromium)", "cert_seen": "Certificat visible",
    "cert_selfsigned": "Certificat auto-signé", "cert_days": "Durée de validité du certificat (jours)", "cert_len": "Taille du certificat",
    "http_req": "Requêtes HTTP", "http_post": "Part de POST", "http_host_ip": "En-tête Host = adresse IP", "http_ua": "User-Agent présent",
    "http_browser": "User-Agent de navigateur", "http_uri_len": "Longueur moyenne des URI", "http_uri_entropy": "Entropie des URI",
    "http_referer": "Part avec Referer", "http_exe": "Exécutable Windows reçu", "http_error": "Part de réponses en erreur",
}


# ------------------------------------------------------------------------------------------- outils
def entropy(s: str) -> float:
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values()) if n else 0.0


@lru_cache(maxsize=1)
def _ranks() -> dict[str, int]:
    """Domaines les plus visités (liste Tranco) ; absent -> rang maximal."""
    import gzip
    if not RANK_FILE.exists():
        raise FileNotFoundError(f"{RANK_FILE.relative_to(C.ROOT)} introuvable (liste de domaines populaires)")
    with gzip.open(RANK_FILE, "rt", encoding="utf-8") as f:
        return {d.strip(): i for i, d in enumerate(f, 1)}


def domain_rank(name: str) -> int:
    parts = name.strip(".").lower().split(".")
    r = _ranks()
    return min((r.get(".".join(parts[i:]), RANK_MAX) for i in range(max(len(parts) - 1, 0))), default=RANK_MAX)


def _cv(v) -> float:
    v = np.asarray(v, float)
    return float(v.std() / v.mean()) if len(v) > 1 and v.mean() > 0 else np.nan


def _dns(m: bytes) -> list[tuple[str, str]]:
    """(nom demandé, adresse IPv4/IPv6) d'une réponse DNS."""
    from src.real.corpus import _dns_name
    out = []
    try:
        qd, an = struct.unpack("!HH", m[4:8])
        i, name = 12, ""
        for _ in range(qd):
            name, i = _dns_name(m, i)
            i += 4
        for _ in range(an):
            _, i = _dns_name(m, i)
            rtype, _, _, n = struct.unpack("!HHIH", m[i:i + 10])
            i += 10
            if rtype == 1 and n == 4:
                out.append((name, ".".join(map(str, m[i:i + 4]))))
            i += n
    except (IndexError, struct.error):
        pass
    return out


# ------------------------------------------------------------------------------------------- TLS
def _grease(v: int) -> bool:
    return v & 0x0F0F == 0x0A0A and v >> 8 == v & 0xFF


def client_hello(b: bytes) -> dict | None:
    try:
        if b[0] != 22 or b[1] != 3 or b[5] != 1:
            return None
        i = 43
        i += 1 + b[i]
        n = struct.unpack("!H", b[i:i + 2])[0]
        ciph = [struct.unpack("!H", b[k:k + 2])[0] for k in range(i + 2, i + 2 + n, 2)]
        i += 2 + n
        i += 1 + b[i]
        out = {"sni": "", "ciphers": sum(not _grease(c) for c in ciph), "ext": 0, "alpn": 0, "grease": int(any(map(_grease, ciph)))}
    except (IndexError, struct.error):
        return None
    try:
        end = i + 2 + struct.unpack("!H", b[i:i + 2])[0]
        i += 2
        while i + 4 <= min(end, len(b)):
            t, n = struct.unpack("!HH", b[i:i + 4])
            d = b[i + 4:i + 4 + n]
            out["ext"] += not _grease(t)
            if t == 0 and len(d) > 5:
                out["sni"] = d[5:5 + struct.unpack("!H", d[3:5])[0]].decode("ascii", "replace").lower()
            elif t == 16:
                out["alpn"] = 1
            i += 4 + n
    except (IndexError, struct.error):
        pass
    return out


def _der(b: bytes, i: int) -> tuple[int, int, int]:
    """(étiquette, début du contenu, fin) d'un élément DER."""
    tag, n = b[i], b[i + 1]
    i += 2
    if n & 0x80:
        k = n & 0x7F
        n = int.from_bytes(b[i:i + k], "big")
        i += k
    return tag, i, i + n


def _der_time(b: bytes) -> pd.Timestamp:
    s = b.decode("ascii").rstrip("Z")
    if len(s) == 12:
        s = ("19" if int(s[:2]) >= 50 else "20") + s
    return pd.Timestamp(year=min(int(s[:4]), 2200), month=int(s[4:6]), day=int(s[6:8]))


def certificate(b: bytes) -> dict | None:
    """Premier certificat envoyé par le serveur (visible jusqu'à TLS 1.2)."""
    hs, i = bytearray(), 0
    while i + 5 <= len(b) and b[i] == 22:
        n = struct.unpack("!H", b[i + 3:i + 5])[0]
        hs += b[i + 5:i + 5 + n]
        i += 5 + n
    i = 0
    try:
        while i + 4 <= len(hs):
            t, n = hs[i], int.from_bytes(hs[i + 1:i + 4], "big")
            if t == 11:
                ln = int.from_bytes(hs[i + 7:i + 10], "big")
                c = bytes(hs[i + 10:i + 10 + ln])
                if len(c) < ln:
                    return None
                _, j, _ = _der(c, 0)
                _, j, _ = _der(c, j)
                if c[j] == 0xA0:
                    j = _der(c, j)[2]
                j = _der(c, j)[2]                     # numéro de série
                j = _der(c, j)[2]                     # algorithme
                e = _der(c, j)[2]
                issuer, j = c[j:e], e
                _, k, e = _der(c, j)
                _, a, a2 = _der(c, k)
                _, z, z2 = _der(c, a2)
                j = e
                subject = c[j:_der(c, j)[2]]
                return {"self": int(issuer == subject), "days": (_der_time(c[z:z2]) - _der_time(c[a:a2])).days, "len": ln}
            i += 4 + n
    except (IndexError, ValueError, struct.error):
        pass
    return None


# ------------------------------------------------------------------------------------------- HTTP
_REQ = re.compile(rb"(GET|POST|HEAD|PUT|OPTIONS) (\S{1,4000}) HTTP/1\.[01]\r\n(.*?)\r\n\r\n", re.S)


def http(c: bytes, s: bytes) -> dict | None:
    reqs = _REQ.findall(c)
    if not reqs:
        return None
    h = [{k.strip().lower(): v.strip() for k, _, v in (ln.partition(b":") for ln in r[2].split(b"\r\n"))} for r in reqs]
    ua = [x.get(b"user-agent", b"") for x in h]
    uri = [r[1].decode("latin1") for r in reqs]
    codes = re.findall(rb"HTTP/1\.[01] (\d{3})", s)
    return {"n": len(reqs), "post": sum(r[0] == b"POST" for r in reqs), "host": h[0].get(b"host", b"").decode("latin1").lower().split(":")[0],
            "ua": sum(bool(u) for u in ua), "browser": sum(u.startswith(b"Mozilla") for u in ua), "uri_len": sum(map(len, uri)),
            "uri_ent": sum(map(entropy, uri)), "ref": sum(b"referer" in x for x in h),
            "exe": int(b"\r\n\r\nMZ" in s or b"This program cannot be run" in s), "codes": len(codes), "err": sum(x[0] in b"45" for x in codes)}


# ------------------------------------------------------------------------------------------- connexions
@dataclass(slots=True)
class Conn:
    start: float
    last: float
    out_b: int = 0
    in_b: int = 0
    out_p: int = 0
    in_p: int = 0
    replied: bool = False
    rst: bool = False
    fin: int = 0
    first: list = field(default_factory=list)         # tailles des premiers messages (+ envoyé, - reçu)
    sends: list = field(default_factory=list)         # instants des envois applicatifs
    seg_c: dict = field(default_factory=dict)
    seg_s: dict = field(default_factory=dict)
    n_c: int = 0
    n_s: int = 0

    def head(self, client: bool) -> bytes:
        """Début du flux applicatif, segments remis dans l'ordre des numéros de séquence."""
        seg = self.seg_c if client else self.seg_s
        if not seg:
            return b""
        base = min(seg, key=lambda q: (q - next(iter(seg)) + 0x80000000) & 0xFFFFFFFF)
        out, nxt = bytearray(), 0
        for q in sorted(seg, key=lambda q: (q - base) & 0xFFFFFFFF):
            off = (q - base) & 0xFFFFFFFF
            if off > nxt:
                break                                  # trou : segment perdu
            out += seg[q][nxt - off:]
            nxt = max(nxt, off + len(seg[q]))
        return bytes(out)


def connections(packets) -> tuple[dict, dict]:
    """(connexions par (client, serveur, port, proto), noms DNS par adresse)."""
    conv: dict[tuple, list[Conn]] = {}
    live: dict[tuple, Conn] = {}
    names: dict[str, str] = {}
    inbound: set[tuple] = set()
    for p in packets:
        if p.proto == "udp" and p.sport == 53 and len(p.payload) > 12:
            for name, ip in _dns(p.payload):
                names[ip] = name
            continue
        if p.proto not in ("tcp", "udp") or p.sport in LOCAL_PORTS or p.dport in LOCAL_PORTS:
            continue
        syn = p.proto == "tcp" and p.flags & SYN and not p.flags & ACK
        fwd, rev = (p.src, p.sport, p.dst, p.dport, p.proto), (p.dst, p.dport, p.src, p.sport, p.proto)
        es, ed = is_external(p.src), is_external(p.dst)
        if not es and not ed:
            continue                                   # trafic interne : hors périmètre
        if es != ed:
            out = ed
        elif fwd in live or rev in live:               # deux adresses publiques (réseau universitaire, serveur loué…)
            out = fwd in live
        else:
            out = bool(syn) or (not (p.proto == "tcp" and p.flags & SYN) and p.dport <= p.sport)
        k = fwd if out else rev
        if syn and not out:
            inbound.add(k)                             # connexion ouverte depuis Internet : hors périmètre
        elif syn:
            inbound.discard(k)
        if k in inbound:
            continue
        c = live.get(k)
        if c is None or p.ts - c.last > 600 or (syn and (c.rst or c.fin)) or p.ts - c.start > WINDOW_S:
            if c is None and p.proto == "tcp" and p.flags & SYN and p.flags & ACK and out:
                inbound.add(k)                         # notre machine répond SYN/ACK : elle est le serveur
                continue
            c = live[k] = Conn(p.ts, p.ts)
            conv.setdefault((k[0], k[2], k[3], k[4]), []).append(c)
        c.last = max(c.last, p.ts)
        n = p.plen if p.plen >= 0 else len(p.payload)
        if p.proto == "tcp":
            c.rst |= bool(p.flags & RST)
            c.fin += bool(p.flags & FIN)
            if n == 1 and p.payload in (b"\x00", b""):  # TCP keep-alive
                n = 0
        if out:
            c.out_b += n
            c.out_p += n > 0
        else:
            c.in_b += n
            c.in_p += n > 0
            c.replied |= not p.flags & RST
        if n:
            if len(c.first) < 24 and (not c.first or (c.first[-1] > 0) != out):
                c.first.append(n if out else -n)
            elif c.first and len(c.first) < 24:
                c.first[-1] += n if out else -n
            if out and len(c.sends) < 400:
                c.sends.append(p.ts)
            if p.payload and (c.n_c if out else c.n_s) < HEAD:
                seg = c.seg_c if out else c.seg_s
                q = p.seq if p.proto == "tcp" else (len(seg) << 16)
                if q not in seg:
                    seg[q] = p.payload
                    if out:
                        c.n_c += len(p.payload)
                    else:
                        c.n_s += len(p.payload)
    return conv, names


def _row(cs: list[Conn], port: int, proto: str, name: str) -> dict:
    f: dict = dict.fromkeys(FEATURES, np.nan)
    ok = [c for c in cs if c.replied]
    starts = np.array(sorted(c.start for c in cs))
    out, inn = np.array([c.out_b for c in cs], float), np.array([c.in_b for c in cs], float)
    gaps = np.diff(starts)
    beats = np.concatenate([np.diff(c.sends) for c in cs if len(c.sends) > 2] or [np.array([])])
    beats = beats[beats > 0.5]                         # battements, pas les segments d'un même message
    hello = [h for c in cs[:12] if (h := client_hello(c.head(True)))]
    cert = next((x for c in cs[:12] if (x := certificate(c.head(False)))), None) if hello else None
    web = [h for c in cs[:40] if (h := http(c.head(True), c.head(False)))] if not hello else []
    f.update(n_conn=len(cs), fail_ratio=1 - len(ok) / len(cs), rst_ratio=np.mean([c.rst for c in cs]),
             span=max(c.last for c in cs) - starts[0], conn_dur=np.median([c.last - c.start for c in cs]),
             out_bytes=out.sum(), in_bytes=inn.sum(), out_in_ratio=math.log((out.sum() + 1) / (inn.sum() + 1)),
             out_per_conn=np.median(out), in_per_conn=np.median(inn), out_cv=_cv(out), in_cv=_cv(inn),
             out_pkt_mean=out.sum() / max(sum(c.out_p for c in cs), 1), in_pkt_mean=inn.sum() / max(sum(c.in_p for c in cs), 1),
             is_udp=int(proto == "udp"), is_tls=int(bool(hello)), is_http=int(bool(web)), port_high=int(port > 1023))
    if len(gaps):
        f["gap_median"] = float(np.median(gaps))
    if len(gaps) > 2:
        f["gap_cv"] = _cv(gaps)
        med = float(np.median(gaps))
        f["gap_mad"] = float(np.median(np.abs(gaps - med)) / med) if med > 0 else np.nan
    if len(beats):
        f["beat_median"] = float(np.median(beats))
    if len(beats) > 2:
        f["beat_cv"] = _cv(beats)
    first = next((c.first for c in cs if c.first), [])
    if first:
        o, i = [x for x in first if x > 0], [-x for x in first if x < 0]
        f.update(client_first=int(first[0] > 0), first_out=o[0] if o else 0, first_in=i[0] if i else 0,
                 second_out=o[1] if len(o) > 1 else 0, second_in=i[1] if len(i) > 1 else 0)
    data = bool(out.sum() + inn.sum())
    f["is_other"] = int(data and not hello and not web)
    f["port_mismatch"] = int(data and proto == "tcp" and ((bool(hello) and port not in (443, 8443, 993, 995, 465)) or
                             (bool(web) and port not in (80, 8080)) or (port in (80, 443) and not hello and not web)))
    host = web[0]["host"] if web else ""
    sni = next((h["sni"] for h in hello if h["sni"]), "")
    is_ip = bool(re.fullmatch(r"[\d.]+", host))
    dom = sni or ("" if is_ip else host) or name
    f["dns_resolved"] = int(bool(name))
    if dom:
        base = dom.split(".")
        f.update(dom_len=len(dom), dom_entropy=entropy(dom), dom_digits=sum(ch.isdigit() for ch in dom) / len(dom), dom_labels=len(base),
                 dom_hyphens=dom.count("-"), dom_common_tld=int(base[-1] in ("com", "net", "org")))
    f["dom_rank"] = math.log10(domain_rank(dom) if dom else RANK_MAX)
    if hello:
        f.update(tls_sni=int(bool(sni)), tls_ciphers=hello[0]["ciphers"], tls_ext=hello[0]["ext"], tls_alpn=hello[0]["alpn"],
                 tls_grease=hello[0]["grease"], cert_seen=int(cert is not None))
        if cert:
            f.update(cert_selfsigned=cert["self"], cert_days=min(max(cert["days"], 0), 40000), cert_len=cert["len"])
    if web:
        n = sum(w["n"] for w in web)
        f.update(http_req=n, http_post=sum(w["post"] for w in web) / n, http_host_ip=int(is_ip), http_ua=sum(w["ua"] for w in web) / n,
                 http_browser=sum(w["browser"] for w in web) / n, http_uri_len=sum(w["uri_len"] for w in web) / n,
                 http_uri_entropy=sum(w["uri_ent"] for w in web) / n, http_referer=sum(w["ref"] for w in web) / n,
                 http_exe=int(any(w["exe"] for w in web)), http_error=sum(w["err"] for w in web) / max(sum(w["codes"] for w in web), 1))
    return f | {"domain": dom}


def pcap_to_sessions(src: str | Path | bytes, max_packets: int | None = None) -> pd.DataFrame:
    """Capture (chemin ou octets) -> conversations avec des serveurs externes : IDS + FEATURES."""
    conv, names = connections(read_packets(io.BytesIO(src) if isinstance(src, bytes) else src, max_packets=max_packets))
    rows = []
    for (cli, srv, port, proto), cs in conv.items():
        cs.sort(key=lambda c: c.start)
        win, t0 = [], cs[0].start
        for c in [*cs, None]:
            if c is None or c.start - t0 > WINDOW_S:
                rows.append({"srcip": cli, "dstip": srv, "dsport": port, "proto": proto, "start": win[0].start,
                             "end": max(x.last for x in win), **_row(win, port, proto, names.get(srv, ""))})
                if c is None:
                    break
                win, t0 = [], c.start
            win.append(c)
    return pd.DataFrame(rows, columns=IDS + FEATURES).sort_values("start", ignore_index=True)
