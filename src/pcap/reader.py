"""Lecture de fichiers PCAP / PCAPNG et décodage des en-têtes (Ethernet → L4).

Implémentation en Python pur (module ``struct``) : pas de dépendance externe,
lecture en flux (fichiers volumineux), formats pcap (µs/ns, little/big endian)
et pcapng (blocs SHB/IDB/EPB/SPB). Types de liens supportés : Ethernet (avec
VLAN 802.1Q/QinQ), Linux SLL/SLL2, BSD loopback, IP brut.
"""
from __future__ import annotations

import socket
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from collections.abc import Iterator
from contextlib import nullcontext

# Noms de protocoles au format Argus / UNSW-NB15
PROTO_NAMES = {
    0: "hopopt", 1: "icmp", 2: "igmp", 3: "ggp", 4: "ip", 5: "st2", 6: "tcp",
    8: "egp", 9: "igp", 17: "udp", 27: "rdp", 41: "ipv6", 43: "ipv6-route",
    44: "ipv6-frag", 46: "rsvp", 47: "gre", 50: "esp", 51: "ah", 58: "ipv6-icmp",
    59: "ipv6-no", 60: "ipv6-opts", 88: "eigrp", 89: "ospf", 94: "ipip",
    103: "pim", 112: "vrrp", 115: "l2tp", 132: "sctp", 136: "udplite",
}


class PcapFormatError(ValueError):
    """Fichier illisible ou format non reconnu."""


@dataclass(slots=True)
class Packet:
    ts: float              # horodatage (s, epoch)
    wirelen: int           # longueur sur le fil (octets, en-tête Ethernet inclus)
    src: str
    dst: str
    proto: str             # nom Argus : tcp, udp, icmp, arp, ...
    sport: int = 0
    dport: int = 0
    ttl: int = 0
    flags: int = 0         # drapeaux TCP
    seq: int = 0
    ack: int = 0
    window: int = 0
    payload: bytes = b""
    icmp_type: int = -1
    icmp_code: int = -1
    pnum: int = -1          # numéro de protocole IP
    plen: int = -1          # longueur réelle de la charge utile L4 (d'après les en-têtes)
    frag_id: int = -1       # identifiant IPv4 si le paquet est un fragment (-1 sinon)
    frag_offset: int = 0    # position du fragment (0 = premier, seul à porter les ports)


# Drapeaux TCP
FIN, SYN, RST, PSH, ACK, URG = 0x01, 0x02, 0x04, 0x08, 0x10, 0x20


# ---------------------------------------------------------------------------
# Lecture des trames brutes
# ---------------------------------------------------------------------------
def _iter_pcap(f: BinaryIO, head: bytes) -> Iterator[tuple[float, int, int, bytes]]:
    magic = head[:4]
    if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1"):
        endian = "<"
    elif magic in (b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d"):
        endian = ">"
    else:
        raise PcapFormatError("En-tête pcap invalide")
    nano = magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
    rest = f.read(20)
    if len(rest) < 20:
        raise PcapFormatError("En-tête pcap tronqué")
    linktype = struct.unpack(endian + "I", rest[16:20])[0] & 0x0FFFFFFF
    div = 1e9 if nano else 1e6
    rec = struct.Struct(endian + "IIII")
    while True:
        h = f.read(16)
        if len(h) < 16:
            return
        sec, frac, incl, orig = rec.unpack(h)
        data = f.read(incl)
        if len(data) < incl:
            return
        yield sec + frac / div, orig, linktype, data


def _iter_pcapng(f: BinaryIO, head: bytes) -> Iterator[tuple[float, int, int, bytes]]:
    endian = "<"
    interfaces: list[tuple[int, float]] = []   # (linktype, résolution)
    buf = head
    while True:
        if len(buf) < 8:
            buf += f.read(8 - len(buf))
            if len(buf) < 8:
                return
        btype = struct.unpack(endian + "I", buf[:4])[0]
        if btype == 0x0A0D0D0A:  # Section Header Block : détermine l'endianness
            blen_raw = buf[4:8]
            bom = f.read(4)
            endian = "<" if bom == b"\x4d\x3c\x2b\x1a" else ">"
            blen = struct.unpack(endian + "I", blen_raw)[0]
            f.read(blen - 12)
            interfaces = []
            buf = b""
            continue
        blen = struct.unpack(endian + "I", buf[4:8])[0]
        if blen < 12:
            raise PcapFormatError("Bloc pcapng corrompu")
        body = f.read(blen - 8)
        buf = b""
        if len(body) < blen - 8:
            return
        if btype == 1:  # Interface Description Block
            linktype = struct.unpack(endian + "H", body[:2])[0]
            res = 1e-6
            opts = body[8:-4]
            i = 0
            while i + 4 <= len(opts):
                code, ln = struct.unpack(endian + "HH", opts[i:i + 4])
                if code == 0:
                    break
                if code == 9 and ln >= 1:  # if_tsresol
                    v = opts[i + 4]
                    res = 2.0 ** -(v & 0x7F) if v & 0x80 else 10.0 ** -v
                i += 4 + ((ln + 3) & ~3)
            interfaces.append((linktype, res))
        elif btype == 6:  # Enhanced Packet Block
            if_id, th, tl, cap, orig = struct.unpack(endian + "IIIII", body[:20])
            if if_id >= len(interfaces):
                continue
            lt, res = interfaces[if_id]
            yield ((th << 32) | tl) * res, orig, lt, body[20:20 + cap]
        elif btype == 3:  # Simple Packet Block
            if not interfaces:
                continue
            orig = struct.unpack(endian + "I", body[:4])[0]
            lt, _ = interfaces[0]
            yield 0.0, orig, lt, body[4:4 + orig]
        elif btype == 2:  # Packet Block (obsolète)
            if_id, _, th, tl, cap, orig = struct.unpack(endian + "HHIIII", body[:20])
            if if_id < len(interfaces):
                lt, res = interfaces[if_id]
                yield ((th << 32) | tl) * res, orig, lt, body[20:20 + cap]


def iter_frames(path: str | Path | BinaryIO) -> Iterator[tuple[float, int, int, bytes]]:
    """Itère (timestamp, wirelen, linktype, trame) sur un fichier pcap/pcapng (chemin ou flux binaire déjà ouvert)."""
    with (nullcontext(path) if hasattr(path, "read") else open(path, "rb")) as f:
        head = f.read(4)
        if len(head) < 4:
            raise PcapFormatError("Fichier vide ou trop court pour être un PCAP")
        if head == b"\x0a\x0d\x0d\x0a":
            try:
                yield from _iter_pcapng(f, head)
            except PcapFormatError:
                raise
            except (struct.error, IndexError, OverflowError, ValueError) as e:      # bloc trop court ou incohérent
                raise PcapFormatError("Bloc pcapng corrompu") from e
        else:
            yield from _iter_pcap(f, head)


# ---------------------------------------------------------------------------
# Décodage
# ---------------------------------------------------------------------------
def _ip4(b: bytes) -> str:
    return socket.inet_ntoa(b)


def _ip6(b: bytes) -> str:
    return socket.inet_ntop(socket.AF_INET6, b)


def _decode_l3(ethertype: int, data: bytes, ts: float, wirelen: int) -> Packet | None:
    if ethertype == 0x0800:
        if len(data) < 20:
            return None
        ihl = (data[0] & 0x0F) * 4
        total_len = struct.unpack("!H", data[2:4])[0]
        frag = struct.unpack("!H", data[6:8])[0]
        ttl, pnum = data[8], data[9]
        src, dst = _ip4(data[12:16]), _ip4(data[16:20])
        l4 = data[ihl:total_len if total_len >= ihl else len(data)]
        first_fragment = (frag & 0x1FFF) == 0
        l4len = max(total_len - ihl, 0) if total_len >= ihl else len(l4)
        p = _decode_l4(pnum, l4 if first_fragment else b"", ts, wirelen, src, dst, ttl,
                       l4len if first_fragment else 0)
        if frag & 0x3FFF:                     # bit « More Fragments » ou position non nulle
            p.frag_id = struct.unpack("!H", data[4:6])[0]
            p.frag_offset = frag & 0x1FFF
        return p
    if ethertype == 0x86DD:
        if len(data) < 40:
            return None
        nxt, hop = data[6], data[7]
        plen6 = struct.unpack("!H", data[4:6])[0]
        src, dst = _ip6(data[8:24]), _ip6(data[24:40])
        off = 40
        while nxt in (0, 43, 60) and off + 8 <= len(data):   # en-têtes d'extension
            nxt, ln = data[off], (data[off + 1] + 1) * 8
            off += ln
        if nxt == 44 and off + 8 <= len(data):                # fragment
            nxt = data[off]
            off += 8
        return _decode_l4(nxt, data[off:], ts, wirelen, src, dst, hop, max(plen6 - (off - 40), 0))
    if ethertype == 0x0806 and len(data) >= 28:
        op = struct.unpack("!H", data[6:8])[0]
        return Packet(ts, wirelen, _ip4(data[14:18]), _ip4(data[24:28]), "arp",
                      flags=op)
    return None


def _decode_l4(pnum: int, l4: bytes, ts: float, wirelen: int, src: str, dst: str,
               ttl: int, l4len: int | None = None) -> Packet:
    """``l4len`` = longueur L4 annoncée par l'en-tête IP : permet de connaître la taille
    réelle des charges utiles même si la capture est tronquée (snaplen, ex. tcpdump -s 128)."""
    name = PROTO_NAMES.get(pnum, "unas")
    if l4len is None:
        l4len = len(l4)
    if pnum == 6 and len(l4) >= 20:
        sp, dp, seq, ack, off_flags, win = struct.unpack("!HHIIHH", l4[:16])
        doff = ((off_flags >> 12) & 0xF) * 4
        return Packet(ts, wirelen, src, dst, "tcp", sp, dp, ttl, off_flags & 0x3F,
                      seq, ack, win, bytes(l4[doff:]), plen=max(l4len - doff, 0))
    if pnum == 17 and len(l4) >= 8:
        sp, dp = struct.unpack("!HH", l4[:4])
        return Packet(ts, wirelen, src, dst, "udp", sp, dp, ttl, payload=bytes(l4[8:]),
                      plen=max(l4len - 8, 0))
    if pnum in (1, 58) and len(l4) >= 4:
        p = Packet(ts, wirelen, src, dst, name, ttl=ttl, payload=bytes(l4[8:]))
        p.icmp_type, p.icmp_code = l4[0], l4[1]
        return p
    if pnum == 132 and len(l4) >= 12:
        sp, dp = struct.unpack("!HH", l4[:4])
        return Packet(ts, wirelen, src, dst, "sctp", sp, dp, ttl)
    return Packet(ts, wirelen, src, dst, name, ttl=ttl, payload=bytes(l4[:64]), pnum=pnum)


def decode_frame(ts: float, wirelen: int, linktype: int, frame: bytes) -> Packet | None:
    """Décode une trame en ``Packet`` (None si non IP/ARP ou tronquée)."""
    try:
        if linktype == 1:                       # Ethernet
            if len(frame) < 14:
                return None
            et = struct.unpack("!H", frame[12:14])[0]
            off = 14
            while et in (0x8100, 0x88A8, 0x9100) and len(frame) >= off + 4:
                et = struct.unpack("!H", frame[off + 2:off + 4])[0]
                off += 4
            return _decode_l3(et, frame[off:], ts, wirelen)
        if linktype == 113:                     # Linux cooked (SLL)
            et = struct.unpack("!H", frame[14:16])[0]
            return _decode_l3(et, frame[16:], ts, wirelen)
        if linktype == 276:                     # Linux cooked v2 (SLL2)
            et = struct.unpack("!H", frame[0:2])[0]
            return _decode_l3(et, frame[20:], ts, wirelen)
        if linktype in (0, 108):                # BSD loopback / OpenBSD
            fam = struct.unpack("<I", frame[:4])[0]
            if fam > 0xFFFF:
                fam = struct.unpack(">I", frame[:4])[0]
            et = 0x0800 if fam == 2 else 0x86DD
            return _decode_l3(et, frame[4:], ts, wirelen)
        if linktype in (101, 12, 14, 228, 229):  # IP brut
            v = frame[0] >> 4 if frame else 0
            et = 0x0800 if v == 4 else 0x86DD
            if linktype == 228:
                et = 0x0800
            elif linktype == 229:
                et = 0x86DD
            return _decode_l3(et, frame, ts, wirelen)
    except (struct.error, IndexError, OSError, ValueError):
        return None
    return None


def read_packets(path: str | Path | BinaryIO, max_packets: int | None = None) -> Iterator[Packet]:
    """Itère sur les paquets décodés d'un fichier de capture."""
    n = 0
    ports: dict[tuple, tuple[int, int]] = {}
    for ts, wirelen, lt, frame in iter_frames(path):
        pkt = decode_frame(ts, wirelen, lt, frame)
        if pkt is None:
            continue
        if pkt.frag_id >= 0:
            # seul le premier fragment porte les ports : on les reporte sur les suivants, sinon ceux-ci
            # formeraient un faux flux de port 0 (la charge utile n'est pas réassemblée)
            k = (pkt.src, pkt.dst, pkt.proto, pkt.frag_id)
            if pkt.frag_offset == 0:
                if len(ports) > 10_000:
                    ports.clear()
                ports[k] = (pkt.sport, pkt.dport)
            else:
                pkt.sport, pkt.dport = ports.get(k, (0, 0))
        yield pkt
        n += 1
        if max_packets is not None and n >= max_packets:
            return
