"""Génération des tuples UNSW-NB15 (47 features) à partir d'un fichier PCAP.

Reproduit le cadre de la thèse (Figure 3.4 « Framework for creating features ») :

    PCAP ──► Argus (flux bidirectionnels : features de base, contenu, temps)
         ──► Bro-IDS (journaux CONN/HTTP/FTP : service, trans_depth, ...)
         ──► appariement sur (srcip, sport, dstip, dsport, proto)
         ──► features additionnelles (Algorithmes 3.2 à 3.9, fenêtres de 100
             connexions ordonnées selon ``ltime``)

Formules vérifiées empiriquement sur les CSV officiels (voir notebook 07) :
  * ``sload = (sbytes - sbytes/spkts) * 8 / dur``  (99,7 % d'égalité à 1 %)
  * ``smeansz = round(sbytes / spkts)``           (97 %)
  * ``tcprtt = synack + ackdat``                  (100 %)
  * ``ct_state_ttl`` : règles de l'Algorithme 3.3  (99,985 %)
  * ``is_sm_ips_ports`` : Algorithme 3.2           (100 %)
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src.pcap import app_layer
from src.pcap.reader import ACK, FIN, RST, SYN, Packet, read_packets

PAYLOAD_CAP = 65536          # octets conservés par direction pour l'analyse L7
OUTPUT_COLUMNS = [c for c in C.RAW_COLUMNS if c not in ("attack_cat", "label")]


@dataclass(slots=True)
class _Dir:
    pkts: int = 0
    bytes: int = 0
    ttl: int | None = None
    win: int | None = None
    isn: int | None = None
    last_ts: float | None = None
    n_iat: int = 0
    s_iat: float = 0.0
    ss_iat: float = 0.0
    loss: int = 0
    max_end: int | None = None
    flags: int = 0
    payload: bytearray = field(default_factory=bytearray)

    def add(self, p: Packet) -> None:
        self.pkts += 1
        self.bytes += p.wirelen
        if self.ttl is None:
            self.ttl = p.ttl
        if self.last_ts is not None:
            d = max(p.ts - self.last_ts, 0.0)
            self.n_iat += 1
            self.s_iat += d
            self.ss_iat += d * d
        self.last_ts = p.ts
        if p.proto == "tcp":
            self.flags |= p.flags
            if self.win is None:
                self.win = p.window
            if self.isn is None:
                self.isn = p.seq
            n = p.plen if p.plen >= 0 else len(p.payload)   # taille réelle (capture tronquée)
            if n:
                end = (p.seq + n) & 0xFFFFFFFF
                if self.max_end is not None and _seq_le(end, self.max_end):
                    self.loss += 1              # segment déjà vu : retransmission
                    return
                self.max_end = end
        if p.payload and len(self.payload) < PAYLOAD_CAP:
            self.payload += p.payload[: PAYLOAD_CAP - len(self.payload)]

    # statistiques inter-paquets (ms)
    def intpkt_ms(self) -> float:
        return 1000.0 * self.s_iat / self.n_iat if self.n_iat else 0.0

    def jitter_ms(self) -> float:
        if self.n_iat < 2:
            return 0.0
        m = self.s_iat / self.n_iat
        var = max(self.ss_iat / self.n_iat - m * m, 0.0)
        return 1000.0 * math.sqrt(var)


def _seq_le(a: int, b: int) -> bool:
    """a <= b en arithmétique de séquence TCP (modulo 2^32)."""
    return ((b - a) & 0xFFFFFFFF) < 0x80000000


@dataclass(slots=True)
class Flow:
    src: str
    sport: int
    dst: str
    dport: int
    proto: str
    start: float
    last: float
    s: _Dir = field(default_factory=_Dir)
    d: _Dir = field(default_factory=_Dir)
    syn_ts: float | None = None
    synack_ts: float | None = None
    ack_ts: float | None = None
    fin_s: bool = False
    fin_d: bool = False
    rst: bool = False
    closed: bool = False
    icmp_types: set = field(default_factory=set)
    dns_id: int | None = None          # identifiant de la transaction DNS en cours

    def add(self, p: Packet, forward: bool) -> None:
        (self.s if forward else self.d).add(p)
        self.last = max(self.last, p.ts)
        if p.proto == "tcp":
            f = p.flags
            if f & SYN and not f & ACK and forward and self.syn_ts is None:
                self.syn_ts = p.ts
            elif f & SYN and f & ACK and not forward and self.synack_ts is None:
                self.synack_ts = p.ts
            elif (f & ACK and not f & SYN and forward and self.synack_ts is not None
                  and self.ack_ts is None):
                self.ack_ts = p.ts
            if f & FIN:
                if forward:
                    self.fin_s = True
                else:
                    self.fin_d = True
            if f & RST:
                self.rst = True
                self.closed = True
            elif self.fin_s and self.fin_d and f & ACK and not f & FIN:
                self.closed = True
        elif p.icmp_type >= 0:
            self.icmp_types.add((p.icmp_type, p.icmp_code))
        elif p.proto == "arp" and not forward:
            self.closed = True

    # ------------------------------------------------------------------
    def state(self) -> str:
        """État de transaction au format Argus (FIN, CON, INT, REQ, RST, ...)."""
        bidir = self.d.pkts > 0
        if self.proto == "tcp":
            if self.rst:
                return "RST"
            if self.fin_s or self.fin_d:
                return "FIN"
            if self.syn_ts is not None and self.synack_ts is None:
                return "REQ" if not bidir else "INT"
            if self.synack_ts is not None and self.ack_ts is None:
                return "ACC"
            if bidir:
                return "CON"
            return "INT"
        if self.proto in ("icmp", "ipv6-icmp"):
            types = {t for t, _ in self.icmp_types}
            if (3, 1) in self.icmp_types:
                return "URH"
            if (3, 0) in self.icmp_types:
                return "URN"
            if 0 in types or 129 in types:
                return "ECR"
            if 8 in types or 128 in types:
                return "ECO"
            if 11 in types:
                return "TXD"
            return "INT"
        if self.proto == "arp":
            return "CON" if bidir else "INT"
        return "CON" if bidir else "INT"

    def to_record(self) -> dict:
        s, d = self.s, self.d
        dur = max(self.last - self.start, 0.0)
        info = app_layer.detect(self.proto, self.sport, self.dport,
                                bytes(s.payload), bytes(d.payload))
        synack = (self.synack_ts - self.syn_ts) if (self.syn_ts is not None and self.synack_ts is not None) else 0.0
        ackdat = (self.ack_ts - self.synack_ts) if (self.ack_ts is not None and self.synack_ts is not None) else 0.0

        def load(nbytes: int, npkts: int) -> float:
            if dur <= 0 or npkts == 0:
                return 0.0
            return (nbytes - nbytes / npkts) * 8.0 / dur

        rec = {
            "srcip": self.src, "sport": self.sport, "dstip": self.dst,
            "dsport": self.dport, "proto": self.proto, "state": self.state(),
            "dur": dur, "sbytes": s.bytes, "dbytes": d.bytes,
            "sttl": s.ttl or 0, "dttl": d.ttl or 0,
            "sloss": s.loss, "dloss": d.loss, "service": info.service,
            "sload": load(s.bytes, s.pkts), "dload": load(d.bytes, d.pkts),
            "spkts": s.pkts, "dpkts": d.pkts,
            # fenêtre TCP du premier segment, saturée à 255 comme dans Argus/UNSW
            "swin": min(s.win, 255) if s.win is not None else 0,
            "dwin": min(d.win, 255) if d.win is not None else 0,
            "stcpb": s.isn or 0, "dtcpb": d.isn or 0,
            "smeansz": int(round(s.bytes / s.pkts)) if s.pkts else 0,
            "dmeansz": int(round(d.bytes / d.pkts)) if d.pkts else 0,
            "trans_depth": info.trans_depth, "res_bdy_len": info.res_bdy_len,
            "sjit": s.jitter_ms(), "djit": d.jitter_ms(),
            "stime": int(self.start), "ltime": int(self.last),
            "sintpkt": s.intpkt_ms(), "dintpkt": d.intpkt_ms(),
            "tcprtt": synack + ackdat, "synack": synack, "ackdat": ackdat,
            "ct_flw_http_mthd": info.http_methods,
            "is_ftp_login": info.is_ftp_login, "ct_ftp_cmd": info.ftp_cmds,
            "_ftp_channels": info.data_channels, "_start": self.start,
            "_last": self.last,
        }
        return rec


def _dns_query_id(p: Packet) -> int | None:
    """Identifiant d'une requête DNS (UDP/53, bit QR = 0), sinon None."""
    if p.proto != "udp" or 53 not in (p.sport, p.dport) or len(p.payload) < 4:
        return None
    if p.payload[2] & 0x80:            # réponse
        return None
    return (p.payload[0] << 8) | p.payload[1]


class FlowTable:
    """Table de flux bidirectionnels avec expiration (timeout d'inactivité)."""

    def __init__(self, idle_timeout: float = 60.0):
        self.idle_timeout = idle_timeout
        self.active: dict[tuple, Flow] = {}
        self.done: list[Flow] = []
        self.n_packets = 0

    @staticmethod
    def _key(p: Packet) -> tuple:
        a, b = (p.src, p.sport), (p.dst, p.dport)
        return (p.proto, p.pnum) + ((a, b) if a <= b else (b, a))

    def add(self, p: Packet) -> None:
        self.n_packets += 1
        k = self._key(p)
        fl = self.active.get(k)
        if fl is not None:
            expired = p.ts - fl.last > self.idle_timeout
            restart = fl.closed and p.proto == "tcp" and p.flags & SYN and not p.flags & ACK
            # DNS : chaque transaction (nouvelle requête, nouvel identifiant) est un flux distinct
            q = _dns_query_id(p)
            new_dns = q is not None and fl.dns_id is not None and q != fl.dns_id
            if expired or restart or new_dns or (fl.closed and p.proto == "arp"):
                self.done.append(self.active.pop(k))
                fl = None
        if fl is None:
            src, sport, dst, dport = p.src, p.sport, p.dst, p.dport
            # un SYN/ACK isolé : l'initiateur est en face
            if p.proto == "tcp" and p.flags & SYN and p.flags & ACK:
                src, sport, dst, dport = dst, dport, src, sport
            fl = Flow(src, sport, dst, dport, p.proto, p.ts, p.ts)
            self.active[k] = fl
        forward = (p.src, p.sport) == (fl.src, fl.sport)
        if fl.dns_id is None:
            fl.dns_id = _dns_query_id(p)
        fl.add(p, forward)
        if self.n_packets % 50000 == 0:
            self._expire(p.ts)

    def _expire(self, now: float) -> None:
        old = [k for k, f in self.active.items() if now - f.last > self.idle_timeout]
        for k in old:
            self.done.append(self.active.pop(k))

    def flows(self) -> list[Flow]:
        return self.done + list(self.active.values())


# ---------------------------------------------------------------------------
# Features additionnelles (thèse, section 3.5.4)
# ---------------------------------------------------------------------------
def ct_state_ttl(sttl: int, dttl: int, state: str) -> int:
    """Algorithme 3.3 (règles reproduites à 99,985 % sur le CSV officiel)."""
    state = str(state).upper()
    if sttl in (62, 63, 254, 255) and dttl in (252, 253) and state == "FIN":
        return 1
    if sttl in (0, 62, 254) and dttl == 0 and state == "INT":
        return 2
    if sttl in (62, 254) and dttl in (60, 252, 253) and state == "CON":
        return 3
    if sttl == 254 and dttl == 252 and state == "ACC":
        return 4
    if sttl == 254 and dttl == 252 and state == "CLO":
        return 5
    if sttl == 254 and dttl == 0 and state == "REQ":
        return 6
    return 0


CT_KEYS = {
    "ct_srv_src": ["srcip", "service"],
    "ct_srv_dst": ["dstip", "service"],
    "ct_dst_ltm": ["dstip"],
    "ct_src_ltm": ["srcip"],
    "ct_src_dport_ltm": ["srcip", "dsport"],
    "ct_dst_sport_ltm": ["dstip", "sport"],
    "ct_dst_src_ltm": ["srcip", "dstip"],
}


def connection_counts(df: pd.DataFrame, window: int = 100, mode: str = "block") -> pd.DataFrame:
    """Algorithmes 3.7 à 3.9 : comptages sur des groupes de ``window`` connexions.

    Les enregistrements sont ordonnés selon ``ltime`` (feature 30). Deux lectures :
      * ``block``  (défaut) : blocs consécutifs de 100 enregistrements, comme la
        double boucle « for each 100 record in dr » de la thèse ; c'est la
        lecture la plus proche des valeurs publiées.
      * ``sliding`` : les 100 dernières connexions (fenêtre glissante, utile en
        détection temps réel).
    Le compte inclut la connexion courante (valeur minimale = 1).
    """
    out = pd.DataFrame(index=df.index)
    if df.empty:
        for f in CT_KEYS:
            out[f] = pd.Series(dtype=int)
        return out
    order = df.sort_values(["_last", "_start"], kind="stable").index
    for feat, cols in CT_KEYS.items():
        keys = list(map(tuple, df.loc[order, cols].astype(str).to_numpy()))
        vals = np.zeros(len(keys), dtype=int)
        if mode == "block":
            for s in range(0, len(keys), window):
                blk = keys[s:s + window]
                cnt = Counter(blk)
                vals[s:s + window] = [cnt[k] for k in blk]
        else:
            from collections import deque
            dq, cnt = deque(), Counter()
            for i, k in enumerate(keys):
                dq.append(k)
                cnt[k] += 1
                if len(dq) > window:
                    cnt[dq.popleft()] -= 1
                vals[i] = cnt[k]
        out.loc[order, feat] = vals
    return out.astype(int)


def add_additional_features(df: pd.DataFrame, window: int = 100,
                            mode: str = "block") -> pd.DataFrame:
    df = df.copy()
    # Algorithme 3.2
    df["is_sm_ips_ports"] = ((df["srcip"] == df["dstip"]) &
                             (df["sport"] == df["dsport"])).astype(int)
    # Algorithme 3.3
    df["ct_state_ttl"] = [ct_state_ttl(a, b, s) for a, b, s in
                          zip(df["sttl"], df["dttl"], df["state"])]
    cc = connection_counts(df, window=window, mode=mode)
    for c in cc.columns:
        df[c] = cc[c]
    return df


def _mark_ftp_data(df: pd.DataFrame) -> None:
    """Flux annoncés via PORT/PASV dans une session FTP -> service 'ftp-data'."""
    endpoints = set()
    for ch in df.loc[df["service"] == "ftp", "_ftp_channels"]:
        endpoints.update(ch)
    if not endpoints:
        return
    ports = {p for _, p in endpoints}
    hit = (df["proto"] == "tcp") & (df["service"] == "-") & (
        df["dsport"].isin(ports) | df["sport"].isin(ports))
    df.loc[hit, "service"] = "ftp-data"


# ---------------------------------------------------------------------------
# API publique
# ---------------------------------------------------------------------------
def packets_to_flows(packets, idle_timeout: float = 60.0, window: int = 100,
                     ct_mode: str = "block") -> pd.DataFrame:
    table = FlowTable(idle_timeout=idle_timeout)
    for p in packets:
        table.add(p)
    recs = [f.to_record() for f in table.flows()]
    if not recs:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    df = pd.DataFrame.from_records(recs)
    df = df.sort_values("_start", kind="stable").reset_index(drop=True)
    _mark_ftp_data(df)
    df = add_additional_features(df, window=window, mode=ct_mode)
    df.attrs["n_packets"] = table.n_packets
    out = df[OUTPUT_COLUMNS].copy()
    out.attrs["n_packets"] = table.n_packets
    return out


def pcap_to_flows(path: str | Path, idle_timeout: float = 60.0, window: int = 100,
                  ct_mode: str = "block", max_packets: int | None = None) -> pd.DataFrame:
    """PCAP/PCAPNG -> DataFrame de tuples au schéma UNSW-NB15 (47 colonnes).

    Les 47 colonnes sont celles des Tables 3.10 à 3.14 de la thèse (sans
    ``attack_cat`` ni ``label``), dans l'ordre officiel du jeu de données.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Fichier de capture introuvable : {path}")
    return packets_to_flows(read_packets(path, max_packets=max_packets),
                            idle_timeout=idle_timeout, window=window, ct_mode=ct_mode)
