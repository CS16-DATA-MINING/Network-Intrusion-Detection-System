"""Corpus de trafic réel : lecture des captures (en mémoire) et étiquetage des conversations.

``label`` : 0 normal, 1 malveillant ; une conversation ambiguë est écartée, jamais devinée.

* ``ctu_normal``  : utilisateurs sans infection -> normal ;
* ``ctu_malware``, ``mta_2014``, ``mta_2015`` : machines infectées. Une conversation avec un serveur vu aussi chez des
  utilisateurs sains, ou avec un domaine du top 1 000 mondial, est ambiguë -> écartée ; le reste -> malveillant ;
* ``exercises``   : réseaux d'entreprise corrigés. Malveillant = serveur (IP ou domaine) cité par le corrigé ; normal = le
  reste de la capture. Un exercice dont aucun indicateur n'est retrouvé est écarté.

Les quatre exercices de 2024 (``EXTERNAL``) ont une vérité terrain établie à la main (scripts/eval_mta.py) : test externe.
"""
from __future__ import annotations

import io
import ipaddress
import re
import struct
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src import config as C
from src.pcap import read_packets

REAL_DIR = C.RAW_DIR / "real_traffic"
CACHE_DIR = REAL_DIR / "_sessions"
EXTERNAL = ("2024-11-26", "2024-09-04", "2024-08-15", "2024-07-30")
PASSWORDS = ("infected_{d}", "infected")

# Domaines légitimes cités dans des corrigés (tutoriels, moteurs, éditeurs) : jamais des indicateurs de compromission
LEGIT = ("malware-traffic-analysis.net", "wireshark.org", "microsoft.com", "windows.com", "windowsupdate.com", "google.com",
         "googleapis.com", "gstatic.com", "virustotal.com", "any.run", "hybrid-analysis.com", "app.any.run", "github.com",
         "githubusercontent.com", "twitter.com", "x.com", "linkedin.com", "youtube.com", "facebook.com", "bing.com", "msn.com",
         "live.com", "office.com", "office365.com", "outlook.com", "paloaltonetworks.com", "unit42.com", "sans.edu", "sans.org",
         "proofpoint.com", "emergingthreats.net", "snort.org", "suricata-ids.org", "fraunhofer.de", "abuse.ch", "mozilla.org",
         "firefox.com", "adobe.com", "apple.com", "yahoo.com", "wikipedia.org", "akamai.net", "digicert.com", "msftncsi.com",
         "msftconnecttest.com", "dropbox.com", "reverse.it", "joesandbox.com", "tria.ge", "pastebin.com", "reddit.com",
         "cisco.com", "talosintelligence.com", "fireeye.com", "trendmicro.com", "symantec.com", "securityonion.net",
         "medium.com", "bleepingcomputer.com", "wordpress.com", "amazonaws.com", "cloudflare.com", "archive.org")
NOT_TLD = {"pcap", "pdf", "zip", "exe", "dll", "html", "htm", "php", "txt", "doc", "docx", "xls", "xlsm", "xlsx", "js", "jpg",
           "png", "gif", "vbs", "ps1", "bat", "hta", "jar", "bin", "dat", "log", "local", "lan", "msi", "iso", "rar", "cnamestring",
           "type", "request", "response", "host", "port", "addr", "src", "dst", "name", "flags", "handshake", "cab", "tmp", "asp",
           "aspx", "eq", "lnk", "img", "css", "ico", "xml", "json", "rtf", "ppt", "csv", "swf"}


# ---------------------------------------------------------------------------------------------- lecture
def unzip_pcaps(path: Path | bytes, date: str = "", max_mb: int = 1500) -> list[tuple[str, bytes]]:
    """Captures d'un zip chiffré, déchiffrées en mémoire (jamais écrites : l'antivirus bloque ces fichiers)."""
    return [(n, b) for n, b in unzip(path, date, max_mb) if n.lower().endswith((".pcap", ".pcapng", ".cap"))]


def unzip(path: Path | bytes, date: str = "", max_mb: int = 1500) -> list[tuple[str, bytes]]:
    import pyzipper
    out = []
    with pyzipper.AESZipFile(io.BytesIO(path) if isinstance(path, bytes) else path) as z:
        if sum(i.file_size for i in z.infolist()) > max_mb * 1_000_000:
            raise ValueError(f"Archive trop volumineuse une fois décompressée (max {max_mb} Mo).")
        for i in z.infolist():
            if i.is_dir() or not i.filename.lower().endswith((".pcap", ".pcapng", ".cap", ".txt", ".pdf", ".log", ".csv")):
                continue
            for pw in PASSWORDS:
                try:
                    out.append((i.filename.rsplit("/", 1)[-1], z.read(i, pwd=pw.format(d=date.replace("-", "")).encode())))
                    break
                except RuntimeError:          # mauvais mot de passe : essai suivant
                    continue
    return out


# ---------------------------------------------------------------------------------------------- DNS
def _dns_name(m: bytes, i: int) -> tuple[str, int]:
    labels, end, hops = [], None, 0
    while hops < 20:
        n = m[i]
        if n == 0:
            i += 1
            break
        if n & 0xC0 == 0xC0:
            end = i + 2 if end is None else end
            i, hops = ((n & 0x3F) << 8) | m[i + 1], hops + 1
            continue
        labels.append(m[i + 1:i + 1 + n].decode("ascii", "replace"))
        i += 1 + n
    return ".".join(labels).lower(), (i if end is None else end)


def dns_answers(data: bytes) -> dict[str, set[str]]:
    """Nom demandé -> adresses IPv4 obtenues (réponses DNS de la capture)."""
    out: dict[str, set[str]] = {}
    for p in read_packets(io.BytesIO(data)):
        if p.proto != "udp" or p.sport != 53 or len(p.payload) < 12:
            continue
        m = p.payload
        try:
            qd, an = struct.unpack("!HH", m[4:8])
            i, names = 12, []
            for _ in range(qd):
                q, i = _dns_name(m, i)
                names.append(q)
                i += 4
            for _ in range(an):
                _, i = _dns_name(m, i)
                rtype, _, _, n = struct.unpack("!HHIH", m[i:i + 10])
                i += 10
                if rtype == 1 and n == 4:
                    for q in names:
                        out.setdefault(q, set()).add(".".join(map(str, m[i:i + 4])))
                i += n
        except (IndexError, struct.error):
            continue
    return out


# ---------------------------------------------------------------------------------------------- étiquettes
@lru_cache(maxsize=200_000)
def is_external(ip: str) -> bool:
    try:
        return ipaddress.ip_address(ip).is_global and not ipaddress.ip_address(ip).is_multicast
    except ValueError:
        return False


def indicators(text: str) -> tuple[set[str], set[str]]:
    """(adresses IP externes, domaines) cités dans un corrigé ; les notations neutralisées 1.2.3[.]4 sont rétablies."""
    t = re.sub(r"\[\.\]|\(\.\)|\[dot\]", ".", text.lower())
    ips = {i for i in re.findall(r"(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3})(?![\d.]*\d)", t) if is_external(i)}
    dom = set(re.findall(r"(?<![\w@.-])((?:[a-z0-9-]{1,63}\.)+[a-z]{2,15})(?![\w-])", t))
    dom = {d for d in dom if d.rsplit(".", 1)[1] not in NOT_TLD and not any(d == x or d.endswith("." + x) for x in LEGIT)}
    return ips, dom


def label_exercise(flows: pd.DataFrame, text: str, dns: dict[str, set[str]]) -> tuple[pd.Series, dict]:
    ips, dom = indicators(text)
    internal_names = {d for d in dom if any(not is_external(i) for i in dns.get(d, ()))}     # domaine Windows du réseau
    dom -= internal_names
    hit = {d: sorted(i for i in dns[d] if is_external(i)) for d in dom if d in dns}
    legit = {i for q, v in dns.items() if any(q == x or q.endswith("." + x) for x in LEGIT) for i in v}
    bad = (ips - legit) | {i for v in hit.values() for i in v}
    s, d = flows["srcip"].astype(str), flows["dstip"].astype(str)
    mal = (s.isin(bad) & ~d.map(is_external)) | (d.isin(bad) & ~s.map(is_external))
    seen = sorted(bad & (set(s) | set(d)))
    return mal.astype(int), {"ips": sorted(ips), "domains": hit, "seen": seen, "n_mal": int(mal.sum())}
