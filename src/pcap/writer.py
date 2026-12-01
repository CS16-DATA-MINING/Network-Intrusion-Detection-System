"""Construction de trames Ethernet/IPv4/TCP/UDP/ICMP et écriture de fichiers PCAP.

Les sommes de contrôle IP/TCP/UDP/ICMP sont calculées : les fichiers produits
s'ouvrent sans erreur dans Wireshark/tcpdump.
"""
from __future__ import annotations

import socket
import struct
from pathlib import Path

from src.pcap.reader import ACK, FIN, PSH, RST, SYN  # noqa: F401 (ré-export)


def _csum(data: bytes) -> int:
    if len(data) % 2:
        data += b"\x00"
    s = sum(struct.unpack(f"!{len(data) // 2}H", data))
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    return ~s & 0xFFFF


def _mac(ip: str) -> bytes:
    return b"\x02\x00" + socket.inet_aton(ip)


def _ipv4(src: str, dst: str, proto: int, payload: bytes, ttl: int, ident: int) -> bytes:
    total = 20 + len(payload)
    hdr = struct.pack("!BBHHHBBH4s4s", 0x45, 0, total, ident & 0xFFFF, 0x4000, ttl,
                      proto, 0, socket.inet_aton(src), socket.inet_aton(dst))
    hdr = hdr[:10] + struct.pack("!H", _csum(hdr)) + hdr[12:]
    return hdr + payload


def _pseudo(src: str, dst: str, proto: int, length: int) -> bytes:
    return socket.inet_aton(src) + socket.inet_aton(dst) + struct.pack("!BBH", 0, proto, length)


def tcp_frame(src, dst, sport, dport, seq, ack, flags, payload=b"", ttl=64,
              window=65535, ident=0) -> bytes:
    hdr = struct.pack("!HHIIHHHH", sport, dport, seq & 0xFFFFFFFF, ack & 0xFFFFFFFF,
                      (5 << 12) | flags, window, 0, 0)
    seg = hdr + payload
    cs = _csum(_pseudo(src, dst, 6, len(seg)) + seg)
    seg = seg[:16] + struct.pack("!H", cs) + seg[18:]
    return _eth(src, dst, 0x0800, _ipv4(src, dst, 6, seg, ttl, ident))


def udp_frame(src, dst, sport, dport, payload=b"", ttl=64, ident=0) -> bytes:
    ln = 8 + len(payload)
    seg = struct.pack("!HHHH", sport, dport, ln, 0) + payload
    cs = _csum(_pseudo(src, dst, 17, ln) + seg) or 0xFFFF
    seg = seg[:6] + struct.pack("!H", cs) + seg[8:]
    return _eth(src, dst, 0x0800, _ipv4(src, dst, 17, seg, ttl, ident))


def icmp_frame(src, dst, itype, code=0, payload=b"", ttl=64, ident=0, seq=0) -> bytes:
    msg = struct.pack("!BBHHH", itype, code, 0, ident & 0xFFFF, seq & 0xFFFF) + payload
    msg = msg[:2] + struct.pack("!H", _csum(msg)) + msg[4:]
    return _eth(src, dst, 0x0800, _ipv4(src, dst, 1, msg, ttl, ident))


def raw_ip_frame(src, dst, proto, payload=b"", ttl=64, ident=0) -> bytes:
    return _eth(src, dst, 0x0800, _ipv4(src, dst, proto, payload, ttl, ident))


def _eth(src_ip: str, dst_ip: str, ethertype: int, payload: bytes) -> bytes:
    return _mac(dst_ip) + _mac(src_ip) + struct.pack("!H", ethertype) + payload


def write_pcap(path: str | Path, frames: list[tuple[float, bytes]], snaplen: int | None = None) -> Path:
    """Écrit une liste (timestamp, trame) au format pcap (µs, Ethernet).

    ``snaplen`` : longueur de capture (comme ``tcpdump -s``) ; la longueur réelle de
    chaque trame reste enregistrée (champ orig_len), seuls les octets sont tronqués.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, snaplen or 65535, 1))
        for ts, fr in sorted(frames, key=lambda x: x[0]):
            sec = int(ts)
            usec = int(round((ts - sec) * 1e6))
            if usec >= 1_000_000:
                sec, usec = sec + 1, usec - 1_000_000
            cap = fr[:snaplen] if snaplen else fr
            f.write(struct.pack("<IIII", sec, usec, len(cap), len(fr)))
            f.write(cap)
    return path
