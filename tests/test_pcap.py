"""Tests de l'extracteur PCAP -> tuples UNSW-NB15 (47 features)."""
import struct

import pandas as pd
import pytest

from src import config as C
from src.pcap import OUTPUT_COLUMNS, PcapFormatError, pcap_to_flows, read_packets
from src.pcap.flows import connection_counts, ct_state_ttl
from src.pcap.generator import generate_demo_pcap, match_ground_truth
from src.pcap.writer import (ACK, FIN, PSH, RST, SYN, raw_ip_frame, tcp_frame,
                             udp_frame, write_pcap)

A, B = "10.0.0.1", "10.0.0.2"


def _handshake_http(t=100.0):
    req = b"GET /index.html HTTP/1.1\r\nHost: x\r\n\r\n"
    body = b"<html>hello</html>"
    resp = b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body) + body
    return [
        (t, tcp_frame(A, B, 40000, 80, 100, 0, SYN, ttl=31)),
        (t + 0.010, tcp_frame(B, A, 80, 40000, 500, 101, SYN | ACK, ttl=29)),
        (t + 0.015, tcp_frame(A, B, 40000, 80, 101, 501, ACK, ttl=31)),
        (t + 0.020, tcp_frame(A, B, 40000, 80, 101, 501, PSH | ACK, req, ttl=31)),
        (t + 0.030, tcp_frame(B, A, 80, 40000, 501, 101 + len(req), PSH | ACK, resp, ttl=29)),
        (t + 0.031, tcp_frame(A, B, 40000, 80, 101 + len(req), 501 + len(resp), FIN | ACK, ttl=31)),
        (t + 0.032, tcp_frame(B, A, 80, 40000, 501 + len(resp), 102 + len(req), FIN | ACK, ttl=29)),
        (t + 0.033, tcp_frame(A, B, 40000, 80, 102 + len(req), 502 + len(resp), ACK, ttl=31)),
    ]


@pytest.fixture
def http_pcap(tmp_path):
    return write_pcap(tmp_path / "http.pcap", _handshake_http())


def test_roundtrip_reader(http_pcap):
    pkts = list(read_packets(http_pcap))
    assert len(pkts) == 8
    assert pkts[0].flags == SYN and pkts[0].ttl == 31 and pkts[0].dport == 80


def test_empty_and_invalid_files(tmp_path):
    empty = tmp_path / "e.pcap"
    empty.write_bytes(b"")
    with pytest.raises(PcapFormatError):
        list(read_packets(empty))
    bad = tmp_path / "b.pcap"
    bad.write_bytes(b"not a capture file at all")
    with pytest.raises(PcapFormatError):
        list(read_packets(bad))


def test_http_flow_features(http_pcap):
    df = pcap_to_flows(http_pcap)
    assert list(df.columns) == OUTPUT_COLUMNS and len(OUTPUT_COLUMNS) == 47
    assert len(df) == 1
    r = df.iloc[0]
    assert (r.srcip, r.sport, r.dstip, r.dsport, r.proto) == (A, 40000, B, 80, "tcp")
    assert r.state == "FIN" and r.service == "http"
    assert r.spkts == 5 and r.dpkts == 3
    assert r.sttl == 31 and r.dttl == 29
    assert r.synack == pytest.approx(0.010) and r.ackdat == pytest.approx(0.005)
    assert r.tcprtt == pytest.approx(r.synack + r.ackdat)
    assert r.trans_depth == 1 and r.res_bdy_len == 18 and r.ct_flw_http_mthd == 1
    assert r.smeansz == round(r.sbytes / r.spkts)
    assert r.sload == pytest.approx((r.sbytes - r.sbytes / r.spkts) * 8 / r.dur)
    assert r.dur == pytest.approx(0.033)
    assert r.swin == 255 and r.is_sm_ips_ports == 0 and r.ct_state_ttl == 0


def test_retransmission_counted(tmp_path):
    fr = _handshake_http()
    fr.insert(4, (100.021, fr[3][1]))   # même segment de données renvoyé
    df = pcap_to_flows(write_pcap(tmp_path / "r.pcap", fr))
    assert df.iloc[0].sloss == 1


def test_states_udp_and_rst(tmp_path):
    fr = [(1.0, udp_frame(A, B, 5000, 53, b"\x00" * 20, ttl=254)),
          (1.0001, udp_frame(A, B, 5000, 53, b"\x00" * 20, ttl=254)),
          (2.0, tcp_frame(A, B, 6000, 22, 1, 0, SYN, ttl=254)),
          (2.001, tcp_frame(B, A, 22, 6000, 0, 2, RST | ACK, ttl=252)),
          (3.0, tcp_frame(A, B, 6001, 23, 1, 0, SYN, ttl=254))]
    df = pcap_to_flows(write_pcap(tmp_path / "s.pcap", fr)).set_index("dsport")
    assert df.loc[53, "state"] == "INT" and df.loc[53, "service"] == "dns"
    assert df.loc[53, "ct_state_ttl"] == 2            # sttl 254, dttl 0, INT
    assert df.loc[22, "state"] == "RST"
    assert df.loc[23, "state"] == "REQ"


def test_unassigned_protocols_are_separate_flows(tmp_path):
    fr = [(1.0, raw_ip_frame(A, B, 143, b"x" * 40)), (1.1, raw_ip_frame(A, B, 200, b"y" * 40))]
    df = pcap_to_flows(write_pcap(tmp_path / "u.pcap", fr))
    assert len(df) == 2 and set(df.proto) == {"unas"}


def test_ct_state_ttl_rules():
    assert ct_state_ttl(254, 252, "FIN") == 1
    assert ct_state_ttl(0, 0, "INT") == 2
    assert ct_state_ttl(62, 252, "CON") == 3
    assert ct_state_ttl(254, 252, "ACC") == 4
    assert ct_state_ttl(254, 252, "CLO") == 5
    assert ct_state_ttl(254, 0, "REQ") == 6
    assert ct_state_ttl(31, 29, "FIN") == 0


def test_connection_counts_block_and_sliding():
    df = pd.DataFrame({"srcip": ["a"] * 3 + ["b"], "dstip": ["x"] * 4, "service": ["http"] * 4,
                       "sport": [1, 2, 3, 4], "dsport": [80] * 4,
                       "_last": [1, 2, 3, 4], "_start": [1, 2, 3, 4]})
    cc = connection_counts(df, window=100, mode="block")
    assert cc["ct_src_ltm"].tolist() == [3, 3, 3, 1]
    assert cc["ct_dst_ltm"].tolist() == [4, 4, 4, 4]
    sl = connection_counts(df, window=2, mode="sliding")
    assert sl["ct_dst_ltm"].tolist() == [1, 2, 2, 2]


def test_pcapng_reader(tmp_path):
    frame = udp_frame(A, B, 1234, 53, b"abc")

    def block(btype, body):
        body += b"\x00" * ((4 - len(body) % 4) % 4)
        ln = 12 + len(body)
        return struct.pack("<II", btype, ln) + body + struct.pack("<I", ln)
    shb = block(0x0A0D0D0A, struct.pack("<IHHq", 0x1A2B3C4D, 1, 0, -1))
    idb = block(1, struct.pack("<HHI", 1, 0, 65535))
    ts = int(10.5 * 1e6)
    epb = block(6, struct.pack("<IIIII", 0, ts >> 32, ts & 0xFFFFFFFF, len(frame), len(frame)) + frame)
    p = tmp_path / "x.pcapng"
    p.write_bytes(shb + idb + epb)
    pk = list(read_packets(p))
    assert len(pk) == 1 and pk[0].dport == 53 and pk[0].ts == pytest.approx(10.5)


def test_demo_pcap_ground_truth(tmp_path):
    pcap, labels = generate_demo_pcap(tmp_path / "demo.pcap", n_normal=30, n_attack_each=3)
    flows = pcap_to_flows(pcap)
    m = match_ground_truth(flows, pd.read_csv(labels))
    assert len(flows) > 50
    assert m["true_attack_cat"].notna().mean() == 1.0
    assert set(m["true_attack_cat"]) >= {"Normal", "Generic", "Exploits", "Reconnaissance"}
    ftp = flows[flows.service == "ftp"]
    assert (ftp.is_ftp_login == 1).all() and (ftp.ct_ftp_cmd >= 5).all()
    assert (flows.service == "ftp-data").sum() == len(ftp)
    # le schéma produit est accepté par le prétraitement
    from src.preprocessing import clean_dataframe, validate_features
    assert validate_features(clean_dataframe(flows)) == []
    assert set(C.FEATURES) <= set(flows.columns)


def test_replay_roundtrip_reproduces_real_records(tmp_path):
    """Enregistrements réels -> PCAP rejoué -> features ré-extraites : grandeurs identiques."""
    from src.pcap.replay import load_segment, replay_records, roundtrip_fidelity
    if not C.RAW_FILES[3].exists():
        pytest.skip("CSV brut absent")
    seg = load_segment(4, 300000, 300)
    pcap, labels = replay_records(seg, tmp_path / "r.pcap", snaplen=96)
    flows = pcap_to_flows(pcap)
    fid = roundtrip_fidelity(seg, flows).set_index("feature")["concordance_pct"]
    for col in ("spkts", "dpkts", "sttl", "dttl", "state", "trans_depth", "ct_state_ttl"):
        assert fid[col] >= 95, (col, fid[col])
    assert fid["sbytes"] >= 90 and fid["dur"] >= 95
    # capture tronquée (snaplen 96) : les tailles viennent des en-têtes IP
    assert flows["sbytes"].sum() > 0 and pcap.stat().st_size < 3_000_000


# ------------------------------------------------------------------ fichiers abîmés et fragments
def _pcapng(frame, n=4):
    def block(btype, body):
        ln = 12 + len(body)
        return struct.pack("<II", btype, ln) + body + struct.pack("<I", ln)
    body = frame + b"\0" * (-len(frame) % 4)
    epb = block(6, struct.pack("<IIIII", 0, 0, 1000, len(frame), len(frame)) + body)
    return (block(0x0A0D0D0A, struct.pack("<IHHq", 0x1A2B3C4D, 1, 0, -1)) + block(1, struct.pack("<HHI", 1, 0, 65535)) + epb * n)


@pytest.mark.parametrize("fmt", ["pcap", "pcapng"])
def test_corrupt_files_never_crash(tmp_path, http_pcap, fmt):
    """Octets modifiés ou fichier coupé (graine fixe) : des paquets ou PcapFormatError, jamais une autre exception."""
    import random

    from src.pcap.reader import PcapFormatError, read_packets
    data = http_pcap.read_bytes() if fmt == "pcap" else _pcapng(tcp_frame(A, B, 1000, 80, 1, 0, SYN))
    rng, path = random.Random(0), tmp_path / f"x.{fmt}"
    for i in range(1500):
        b = bytearray(data)
        for _ in range(rng.randint(1, 6)):
            b[rng.randrange(len(b))] = rng.randrange(256)
        path.write_bytes(bytes(b[:rng.randrange(1, len(b))] if i % 2 else b))
        try:
            list(read_packets(path, max_packets=1000))
        except PcapFormatError:
            pass


def test_fragments_keep_ports_of_first(tmp_path):
    from src.pcap.reader import read_packets
    from src.pcap.writer import write_pcap
    full = udp_frame(A, B, 5000, 53, b"z" * 64)
    eth, ip, l4 = full[:14], bytearray(full[14:34]), full[34:]

    def frag(offset, more, payload):
        h = bytearray(ip)
        h[2:4] = struct.pack("!H", 20 + len(payload))
        h[4:6] = struct.pack("!H", 77)
        h[6:8] = struct.pack("!H", (0x2000 if more else 0) | offset // 8)
        return eth + bytes(h) + payload
    path = tmp_path / "frag.pcap"
    write_pcap(path, [(1.0, frag(0, True, l4[:40])), (1.1, frag(40, False, l4[40:]))])
    assert [(p.sport, p.dport) for p in read_packets(path)] == [(5000, 53)] * 2
