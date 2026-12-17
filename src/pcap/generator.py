"""Générateur de captures de démonstration (trafic normal + 9 familles d'attaques).

Le trafic reproduit la topologie du banc de test UNSW-NB15 (IXIA PerfectStorm,
thèse §3.3) : clients légitimes 59.166.0.0/24 (TTL 31) vers serveurs
149.171.126.0/24 (TTL de réponse 29), attaquants 175.45.176.0/24 (TTL 254/62)
et réponses des victimes en TTL 252. Une vérité terrain par flux est écrite à
côté du PCAP (``*_labels.csv``) pour mesurer la chaîne complète
PCAP → tuples → modèle.

Avec ``testbed_ttl=False`` les TTL sont ceux d'hôtes modernes (64/128) : utile
pour illustrer l'intérêt du profil de modèle « portable » (sans TTL).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.pcap.writer import (ACK, FIN, PSH, RST, SYN, icmp_frame, raw_ip_frame,
                             tcp_frame, udp_frame, write_pcap)

MSS = 1448


@dataclass
class _Ctx:
    rng: random.Random
    frames: list = field(default_factory=list)
    truth: list = field(default_factory=list)
    ident: int = 1

    def emit(self, ts, frame):
        self.frames.append((ts, frame))
        self.ident += 1

    def label(self, src, sport, dst, dport, proto, ts, cat):
        self.truth.append({"srcip": src, "sport": sport, "dstip": dst, "dsport": dport,
                           "proto": proto, "stime": ts, "attack_cat": cat,
                           "label": int(cat != "Normal")})


def _tcp_session(cx: _Ctx, t, cli, cport, srv, sport, cttl, sttl, exchanges,
                 cat, close="fin", handshake=True, rtt=0.002, gap=0.01):
    """Session TCP complète : poignée de main, échanges (sens, données), fermeture."""
    rng = cx.rng
    cseq, sseq = rng.randrange(1, 2**31), rng.randrange(1, 2**31)
    cx.label(cli, cport, srv, sport, "tcp", t, cat)
    E = cx.emit
    if handshake:
        E(t, tcp_frame(cli, srv, cport, sport, cseq, 0, SYN, ttl=cttl, ident=cx.ident))
        t += rtt / 2
        E(t, tcp_frame(srv, cli, sport, cport, sseq, cseq + 1, SYN | ACK, ttl=sttl, ident=cx.ident))
        t += rtt / 2
        cseq += 1
        sseq += 1
        E(t, tcp_frame(cli, srv, cport, sport, cseq, sseq, ACK, ttl=cttl, ident=cx.ident))
    for direction, data in exchanges:
        t += gap * rng.uniform(0.3, 1.7)
        if direction == "c":
            for i in range(0, max(len(data), 1), MSS):
                chunk = data[i:i + MSS]
                E(t, tcp_frame(cli, srv, cport, sport, cseq, sseq, PSH | ACK, chunk, cttl, ident=cx.ident))
                cseq += len(chunk)
                t += 0.0004
            t += rtt / 2
            E(t, tcp_frame(srv, cli, sport, cport, sseq, cseq, ACK, ttl=sttl, ident=cx.ident))
        else:
            for i in range(0, max(len(data), 1), MSS):
                chunk = data[i:i + MSS]
                E(t, tcp_frame(srv, cli, sport, cport, sseq, cseq, PSH | ACK, chunk, sttl, ident=cx.ident))
                sseq += len(chunk)
                t += 0.0004
            t += rtt / 2
            E(t, tcp_frame(cli, srv, cport, sport, cseq, sseq, ACK, ttl=cttl, ident=cx.ident))
    t += gap
    if close == "fin":
        E(t, tcp_frame(cli, srv, cport, sport, cseq, sseq, FIN | ACK, ttl=cttl, ident=cx.ident))
        t += rtt / 2
        E(t, tcp_frame(srv, cli, sport, cport, sseq, cseq + 1, FIN | ACK, ttl=sttl, ident=cx.ident))
        t += rtt / 2
        E(t, tcp_frame(cli, srv, cport, sport, cseq + 1, sseq + 1, ACK, ttl=cttl, ident=cx.ident))
    elif close == "rst":
        E(t, tcp_frame(cli, srv, cport, sport, cseq, sseq, RST | ACK, ttl=cttl, ident=cx.ident))
    return t


def _http_page(rng, n):
    body = bytes(rng.choice(b"abcdefghijklmnopqrstuvwxyz <>/=\n") for _ in range(n))
    hdr = (f"HTTP/1.1 200 OK\r\nServer: Apache/2.2\r\nContent-Type: text/html\r\n"
           f"Content-Length: {len(body)}\r\n\r\n").encode()
    return hdr + body


def _dns_query(rng, name: str) -> bytes:
    qid = rng.randrange(65536)
    q = b"".join(bytes([len(p)]) + p.encode() for p in name.split(".")) + b"\x00\x00\x01\x00\x01"
    return qid.to_bytes(2, "big") + b"\x01\x00\x00\x01\x00\x00\x00\x00\x00\x00" + q


# ---------------------------------------------------------------------------
def generate_demo_pcap(path: str | Path, n_normal: int = 140, n_attack_each: int = 12,
                       seed: int = 42, testbed_ttl: bool = True,
                       duration: float = 300.0) -> tuple[Path, Path]:
    """Génère ``path`` (pcap) et ``path_labels.csv`` (vérité terrain par flux)."""
    rng = random.Random(seed)
    cx = _Ctx(rng)
    t0 = 1_421_927_414.0                          # 22/01/2015, période UNSW-NB15
    clients = [f"59.166.0.{i}" for i in range(0, 10)]
    servers = [f"149.171.126.{i}" for i in range(10, 20)]
    attackers = [f"175.45.176.{i}" for i in range(0, 4)]
    if testbed_ttl:
        c_ttl, s_ttl, a_ttl, a_ttl2, v_ttl = 31, 29, 254, 62, 252
    else:
        c_ttl, s_ttl, a_ttl, a_ttl2, v_ttl = 64, 64, 64, 128, 64

    def ts():
        return t0 + rng.uniform(0, duration)

    def eport():
        return rng.randrange(1024, 65535)

    # ----------------------------- trafic normal ---------------------------
    for _ in range(n_normal):
        kind = rng.choices(["http", "dns", "ftp", "ssh", "smtp"], [40, 30, 10, 10, 10])[0]
        cli, srv, t = rng.choice(clients), rng.choice(servers), ts()
        if kind == "http":
            ex = []
            for _ in range(rng.randint(1, 3)):
                ex.append(("c", f"GET /page{rng.randrange(99)}.html HTTP/1.1\r\nHost: {srv}\r\n"
                                f"User-Agent: Mozilla/5.0\r\nConnection: keep-alive\r\n\r\n".encode()))
                ex.append(("s", _http_page(rng, rng.randint(400, 9000))))
            _tcp_session(cx, t, cli, eport(), srv, 80, c_ttl, s_ttl, ex, "Normal")
        elif kind == "dns":
            sp = eport()
            q = _dns_query(rng, f"host{rng.randrange(500)}.example.com")
            cx.label(cli, sp, srv, 53, "udp", t, "Normal")
            cx.emit(t, udp_frame(cli, srv, sp, 53, q, c_ttl, cx.ident))
            cx.emit(t + 0.001, udp_frame(srv, cli, 53, sp, q + b"\xc0\x0c\x00\x01\x00\x01\x00\x00\x0e\x10\x00\x04\x95\xab\x7e\x0a", s_ttl, cx.ident))
        elif kind == "ftp":
            dp = rng.randrange(30000, 40000)
            h = ",".join(srv.split("."))
            ex = [("s", b"220 ProFTPD Server ready\r\n"), ("c", b"USER alice\r\n"),
                  ("s", b"331 Password required\r\n"), ("c", b"PASS secret\r\n"),
                  ("s", b"230 User logged in\r\n"), ("c", b"PASV\r\n"),
                  ("s", f"227 Entering Passive Mode ({h},{dp // 256},{dp % 256})\r\n".encode()),
                  ("c", b"RETR report.pdf\r\n"), ("s", b"150 Opening data connection\r\n"),
                  ("s", b"226 Transfer complete\r\n"), ("c", b"QUIT\r\n"), ("s", b"221 Bye\r\n")]
            cport = eport()
            _tcp_session(cx, t, cli, cport, srv, 21, c_ttl, s_ttl, ex, "Normal")
            data = bytes(rng.randrange(256) for _ in range(rng.randint(3000, 20000)))
            _tcp_session(cx, t + 0.05, cli, eport(), srv, dp, c_ttl, s_ttl, [("s", data)], "Normal")
        elif kind == "ssh":
            ex = [("s", b"SSH-2.0-OpenSSH_6.6\r\n"), ("c", b"SSH-2.0-OpenSSH_6.6\r\n")]
            ex += [(rng.choice("cs"), bytes(rng.randrange(256) for _ in range(rng.randint(40, 600))))
                   for _ in range(rng.randint(4, 12))]
            _tcp_session(cx, t, cli, eport(), srv, 22, c_ttl, s_ttl, ex, "Normal")
        else:
            ex = [("s", b"220 mail.example.com ESMTP\r\n"), ("c", b"EHLO client\r\n"),
                  ("s", b"250 OK\r\n"), ("c", b"MAIL FROM:<a@example.com>\r\n"),
                  ("s", b"250 OK\r\n"), ("c", b"RCPT TO:<b@example.com>\r\n"),
                  ("s", b"250 OK\r\n"), ("c", b"DATA\r\n"), ("s", b"354 Go\r\n"),
                  ("c", b"Subject: rapport\r\n\r\n" + b"x" * rng.randint(200, 3000) + b"\r\n.\r\n"),
                  ("s", b"250 Queued\r\n"), ("c", b"QUIT\r\n"), ("s", b"221 Bye\r\n")]
            _tcp_session(cx, t, cli, eport(), srv, 25, c_ttl, s_ttl, ex, "Normal")

    # ------------------------------- attaques ------------------------------
    victims = servers[:4]
    for _ in range(n_attack_each):
        a, v = rng.choice(attackers), rng.choice(victims)
        # Reconnaissance : balayage de ports (SYN -> RST) + quelques sessions courtes
        t = ts()
        for port in rng.sample(range(1, 1024), 6):
            sp = eport()
            cx.label(a, sp, v, port, "tcp", t, "Reconnaissance")
            seq = rng.randrange(2**31)
            cx.emit(t, tcp_frame(a, v, sp, port, seq, 0, SYN, ttl=a_ttl, ident=cx.ident))
            cx.emit(t + 0.0003, tcp_frame(v, a, port, sp, 0, seq + 1, RST | ACK, ttl=v_ttl, ident=cx.ident))
            t += 0.002
        _tcp_session(cx, ts(), a, eport(), v, rng.choice([80, 111, 445]), a_ttl, v_ttl,
                     [("c", b"OPTIONS / HTTP/1.0\r\n\r\n"), ("s", b"HTTP/1.1 200 OK\r\nAllow: GET\r\nContent-Length: 0\r\n\r\n")],
                     "Reconnaissance")
        # DoS : rafale de connexions HTTP courtes + flood UDP unidirectionnel
        t = ts()
        for _ in range(4):
            _tcp_session(cx, t, a, eport(), v, 80, a_ttl, v_ttl,
                         [("c", b"GET / HTTP/1.1\r\nHost: x\r\n\r\n" + b"A" * rng.randint(200, 600))],
                         "DoS", gap=0.02)
            t += 0.01
        sp = eport()
        cx.label(a, sp, v, 0x50, "udp", t, "DoS")
        for k in range(rng.randint(8, 14)):
            cx.emit(t + k * 0.02, udp_frame(a, v, sp, 80, b"\x00" * rng.randint(40, 80), a_ttl, cx.ident))
        # Exploits : requêtes HTTP / FTP malveillantes (débordement, traversée)
        payload = rng.choice([
            b"GET /scripts/..%c0%af../winnt/system32/cmd.exe?/c+dir HTTP/1.0\r\n\r\n",
            b"GET /" + b"A" * 1200 + b" HTTP/1.1\r\nHost: v\r\n\r\n",
            b"POST /cgi-bin/php?-d+allow_url_include=on HTTP/1.1\r\nContent-Length: 40\r\n\r\n<?php system('id'); ?>",
        ])
        _tcp_session(cx, ts(), a, eport(), v, 80, a_ttl2, v_ttl,
                     [("c", payload), ("s", b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 20\r\n\r\n" + b"e" * 20)],
                     "Exploits")
        # Fuzzers : données aléatoires vers un service
        _tcp_session(cx, ts(), a, eport(), v, rng.choice([21, 25, 80, 139, 445]), a_ttl, v_ttl,
                     [("c", bytes(rng.randrange(256) for _ in range(rng.randint(300, 1200)))),
                      ("s", b"500 Syntax error\r\n")], "Fuzzers")
        # Generic : rafales DNS unidirectionnelles (état INT, dttl = 0)
        t = ts()
        for _ in range(5):
            sp = eport()
            q = _dns_query(rng, "a.b")
            cx.label(a, sp, v, 53, "udp", t, "Generic")
            cx.emit(t, udp_frame(a, v, sp, 53, q, a_ttl, cx.ident))
            cx.emit(t + 0.000008, udp_frame(a, v, sp, 53, q, a_ttl, cx.ident))
            t += 0.001
        # Shellcode : NOP sled + charge sur port non standard
        sc = b"\x90" * rng.randint(200, 500) + b"\x31\xc0\x50\x68//sh\x68/bin\x89\xe3\x50\x53\x89\xe1\xb0\x0b\xcd\x80"
        _tcp_session(cx, ts(), a, eport(), v, rng.choice([4444, 8080, 3306]), a_ttl, v_ttl,
                     [("c", sc), ("s", b"\x00" * 24)], "Shellcode")
        # Backdoor / Analysis : protocoles non assignés, 2 paquets unidirectionnels
        for cat, proto in (("Backdoor", 143), ("Analysis", 200)):
            t = ts()
            cx.label(a, 0, v, 0, "unas", t, cat)
            cx.emit(t, raw_ip_frame(a, v, proto, b"\x00" * 166, a_ttl, cx.ident))
            cx.emit(t + 0.000009, raw_ip_frame(a, v, proto, b"\x00" * 166, a_ttl, cx.ident))
        # Worms (plus rares) : propagation HTTP avec charge volumineuse
        if rng.random() < 0.4:
            _tcp_session(cx, ts(), a, eport(), v, 80, a_ttl, v_ttl,
                         [("c", b"GET /default.ida?" + b"N" * 1100 + b"%u9090%u6858%ucbd3 HTTP/1.0\r\n\r\n"),
                          ("s", b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n")], "Worms")
    # ping ICMP de reconnaissance
    for _ in range(n_attack_each // 2):
        a, v, t = rng.choice(attackers), rng.choice(servers), ts()
        cx.label(a, 0, v, 0, "icmp", t, "Reconnaissance")
        cx.emit(t, icmp_frame(a, v, 8, 0, b"\x00" * 32, a_ttl, cx.ident, 1))

    path = write_pcap(path, cx.frames)
    labels_path = path.with_name(path.stem + "_labels.csv")
    pd.DataFrame(cx.truth).to_csv(labels_path, index=False)
    return path, labels_path


def match_ground_truth(flows: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Associe chaque flux extrait à sa vérité terrain (5-tuple + début du flux)."""
    lab = labels.copy()
    lab["k"] = list(zip(lab.srcip, lab.sport.astype(int), lab.dstip, lab.dsport.astype(int), lab.proto))
    lab["stime_i"] = lab["stime"].astype(float).astype(int)
    if "in_train" not in lab:
        lab["in_train"] = False
    lookup = {}
    for k, st, cat, seen in zip(lab.k, lab.stime_i, lab.attack_cat, lab.in_train):
        lookup.setdefault(k, []).append((st, cat, bool(seen)))
    cats, seens = [], []
    for r in flows.itertuples(index=False):
        k = (r.srcip, int(r.sport), r.dstip, int(r.dsport), r.proto)
        cand = lookup.get(k) or lookup.get((r.dstip, int(r.dsport), r.srcip, int(r.sport), r.proto))
        if not cand:
            cats.append(None)
            seens.append(None)
            continue
        best = min(cand, key=lambda x: abs(x[0] - int(r.stime)))
        cats.append(best[1])
        seens.append(best[2])
    out = flows.copy()
    out["true_attack_cat"] = cats
    out["true_label"] = [None if c is None else int(c != "Normal") for c in cats]
    out["true_in_train"] = seens
    return out


if __name__ == "__main__":
    from src import config as C
    C.ensure_dirs()
    p, lab = generate_demo_pcap(C.SAMPLE_PCAP_DIR / "demo_unsw_testbed.pcap")
    print("PCAP :", p, "| vérité terrain :", lab)
    p, lab = generate_demo_pcap(C.SAMPLE_PCAP_DIR / "demo_modern_ttl.pcap", seed=7,
                              testbed_ttl=False, n_normal=120, n_attack_each=8)
    print("PCAP :", p, "| vérité terrain :", lab)
