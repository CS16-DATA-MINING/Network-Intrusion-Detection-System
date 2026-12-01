"""Analyse applicative « à la Bro-IDS » : détection de service, HTTP et FTP.

Dans la thèse (section 3.5.2), Bro-IDS produit les journaux CONN, HTTP et FTP
d'où sont tirés ``service``, ``trans_depth``, ``res_bdy_len``,
``ct_flw_http_mthd``, ``is_ftp_login`` et ``ct_ftp_cmd``. Ce module reproduit
ces informations à partir des charges utiles TCP/UDP réassemblées (premiers
Ko de chaque direction), avec une détection par signature (DPD) comme Bro :
un simple port bien connu sans charge utile ne suffit pas pour TCP.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

HTTP_METHODS = (b"GET", b"POST", b"HEAD", b"PUT", b"DELETE", b"OPTIONS",
                b"CONNECT", b"TRACE", b"PATCH")
_HTTP_REQ = re.compile(rb"(?:^|\r?\n)(GET|POST|HEAD|PUT|DELETE|OPTIONS|CONNECT|TRACE|PATCH) "
                       rb"\S+ HTTP/[0-9.]+")
_HTTP_RESP = re.compile(rb"(?:^|\r?\n)HTTP/[0-9.]+ (\d{3})")
_CONTENT_LEN = re.compile(rb"\r?\ncontent-length:\s*(\d+)", re.IGNORECASE)
FTP_COMMANDS = {
    "USER", "PASS", "ACCT", "CWD", "CDUP", "SMNT", "QUIT", "REIN", "PORT", "PASV",
    "TYPE", "STRU", "MODE", "RETR", "STOR", "STOU", "APPE", "ALLO", "REST", "RNFR",
    "RNTO", "ABOR", "DELE", "RMD", "MKD", "PWD", "LIST", "NLST", "SITE", "SYST",
    "STAT", "HELP", "NOOP", "FEAT", "EPRT", "EPSV", "SIZE", "MDTM", "AUTH", "OPTS",
}
_FTP_PORT = re.compile(rb"PORT (\d+),(\d+),(\d+),(\d+),(\d+),(\d+)", re.IGNORECASE)
_FTP_PASV = re.compile(rb"227 [^(]*\((\d+),(\d+),(\d+),(\d+),(\d+),(\d+)\)")
_FTP_EPSV = re.compile(rb"229 [^(]*\(\|\|\|(\d+)\|\)")

UDP_SERVICES = {53: "dns", 67: "dhcp", 68: "dhcp", 161: "snmp", 162: "snmp",
                1812: "radius", 1813: "radius", 1645: "radius", 1646: "radius"}


@dataclass
class AppInfo:
    service: str = "-"
    trans_depth: int = 0
    res_bdy_len: int = 0
    http_methods: int = 0
    is_ftp_login: int = 0
    ftp_cmds: int = 0
    data_channels: tuple = ()   # (ip, port) annoncés en FTP (PORT/PASV)


def _http(client: bytes, server: bytes) -> tuple[int, int, int]:
    reqs = _HTTP_REQ.findall(client)
    methods = sum(1 for m in reqs if m in (b"GET", b"POST"))
    # corps des réponses : somme des Content-Length, sinon octets après en-tête
    body = 0
    for part in re.split(rb"(?=HTTP/[0-9.]+ \d{3})", server):
        if not part.startswith(b"HTTP/"):
            continue
        m = _CONTENT_LEN.search(part.split(b"\r\n\r\n", 1)[0])
        if m:
            body += int(m.group(1))
        elif b"\r\n\r\n" in part:
            body += len(part.split(b"\r\n\r\n", 1)[1])
    return len(reqs), body, methods


def _ftp(client: bytes) -> tuple[int, int]:
    lines = client.replace(b"\r", b"").split(b"\n")
    cmds = [ln.split(b" ", 1)[0].upper().decode("latin1", "ignore") for ln in lines if ln.strip()]
    cmds = [c for c in cmds if c in FTP_COMMANDS]
    login = int("USER" in cmds and "PASS" in cmds)
    return login, len(cmds)


def _ftp_channels(client: bytes, server: bytes) -> tuple:
    ch = []
    for m in list(_FTP_PORT.finditer(client)) + list(_FTP_PASV.finditer(server)):
        a, b, c, d, p1, p2 = (int(x) for x in m.groups())
        ch.append((f"{a}.{b}.{c}.{d}", p1 * 256 + p2))
    for m in _FTP_EPSV.finditer(server):
        ch.append((None, int(m.group(1))))
    return tuple(ch)


def detect(proto: str, sport: int, dport: int, client: bytes, server: bytes) -> AppInfo:
    """Détermine le service et les attributs applicatifs d'un flux."""
    info = AppInfo()
    if proto == "udp":
        for p in (dport, sport):
            if p in UDP_SERVICES:
                info.service = UDP_SERVICES[p]
                break
        return info
    if proto != "tcp":
        return info
    c, s = client[:65536], server[:65536]
    if _HTTP_REQ.search(c) or _HTTP_RESP.search(s):
        info.service = "http"
        info.trans_depth, info.res_bdy_len, info.http_methods = _http(c, s)
        return info
    if s.startswith(b"SSH-") or c.startswith(b"SSH-"):
        info.service = "ssh"
        return info
    if c[:3] in (b"\x16\x03\x00", b"\x16\x03\x01", b"\x16\x03\x02", b"\x16\x03\x03"):
        info.service = "ssl"
        return info
    head_c = c[:512].upper()
    if s.startswith(b"+OK") or (dport == 110 and c):
        info.service = "pop3"
        return info
    if head_c.startswith(b"NICK ") or b"\nNICK " in head_c or dport in (6667, 6666, 6697):
        info.service = "irc"
        return info
    if s.startswith(b"220") or b"USER " in head_c:
        if b"EHLO" in head_c or b"HELO" in head_c or b"MAIL FROM" in head_c or b"SMTP" in s[:200].upper():
            info.service = "smtp"
            return info
        if b"USER " in head_c or b"FTP" in s[:200].upper() or dport == 21:
            info.service = "ftp"
            info.is_ftp_login, info.ftp_cmds = _ftp(c)
            info.data_channels = _ftp_channels(c, s)
            return info
    if (dport == 20 or sport == 20) and (c or s):
        info.service = "ftp-data"
    return info
