"""Partie « trafic réel » : extracteur de conversations, étiquetage, partition, page et API."""
from __future__ import annotations

import io
import struct

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.pcap.writer import tcp_frame, udp_frame, write_pcap
from src.real import corpus as R
from src.real import models as M
from src.real import sessions as S

PC, WEB, C2 = "10.0.0.5", "93.184.216.34", "45.9.148.10"
SYN, ACK, PSH, FIN = 2, 16, 8, 1


@pytest.fixture()
def client():
    from src.app import app
    return app.test_client()


def _talk(t, cli, cport, srv, sport, req, resp):
    """Une connexion TCP complète avec une requête et une réponse."""
    f = [(t, tcp_frame(cli, srv, cport, sport, 100, 0, SYN)), (t + .02, tcp_frame(srv, cli, sport, cport, 900, 101, SYN | ACK)),
         (t + .04, tcp_frame(cli, srv, cport, sport, 101, 901, ACK)), (t + .05, tcp_frame(cli, srv, cport, sport, 101, 901, PSH | ACK, req)),
         (t + .09, tcp_frame(srv, cli, sport, cport, 901, 101 + len(req), PSH | ACK, resp)),
         (t + .1, tcp_frame(cli, srv, cport, sport, 101 + len(req), 901 + len(resp), FIN | ACK))]
    return f


def _dns(name, ip):
    q = b"".join(bytes([len(p)]) + p.encode() for p in name.split(".")) + b"\0"
    return struct.pack("!HHHHHH", 1, 0x8180, 1, 1, 0, 0) + q + struct.pack("!HH", 1, 1) + b"\xc0\x0c" + struct.pack(
        "!HHIH", 1, 1, 60, 4) + bytes(map(int, ip.split(".")))


@pytest.fixture()
def capture(tmp_path):
    f = [(0.0, udp_frame("10.0.0.1", PC, 53, 5000, _dns("www.example.com", WEB)))]
    f += _talk(1, PC, 40000, WEB, 80, b"GET / HTTP/1.1\r\nHost: www.example.com\r\nUser-Agent: Mozilla/5.0\r\n\r\n", b"HTTP/1.1 200 OK\r\n\r\nok")
    for i in range(8):                                    # balise : toutes les 60 s, sans DNS ni User-Agent
        f += _talk(10 + 60 * i, PC, 41000 + i, C2, 8081, b"POST /a HTTP/1.1\r\nHost: 45.9.148.10\r\n\r\n", b"HTTP/1.1 200 OK\r\n\r\nMZ")
    f += _talk(20, "8.8.4.4", 50000, PC, 445, b"x", b"y")   # connexion entrante : hors périmètre
    f += _talk(30, PC, 42000, "10.0.0.9", 445, b"x", b"y")  # trafic interne : hors périmètre
    return write_pcap(tmp_path / "c.pcap", sorted(f, key=lambda x: x[0]))


def test_conversations(capture):
    df = S.pcap_to_sessions(capture).set_index("dstip")
    assert set(df.index) == {WEB, C2} and (df["srcip"] == PC).all()
    b, w = df.loc[C2], df.loc[WEB]
    assert b["n_conn"] == 8 and b["gap_median"] == pytest.approx(60, abs=.1) and b["gap_mad"] < .01
    assert b["http_post"] == 1 and b["http_ua"] == 0 and b["http_exe"] == 1 and b["http_host_ip"] == 1
    assert b["port_mismatch"] == 1 and b["dns_resolved"] == 0
    assert w["dns_resolved"] == 1 and w["domain"] == "www.example.com" and w["http_browser"] == 1
    assert w["dom_rank"] < b["dom_rank"]
    assert S.pcap_to_sessions(capture.read_bytes()).equals(S.pcap_to_sessions(capture))   # chemin ou octets


def test_window_splits_long_conversations(tmp_path):
    f = [x for i in range(5) for x in _talk(900 * i, PC, 40000 + i, C2, 80, b"a", b"b")]
    df = S.pcap_to_sessions(write_pcap(tmp_path / "l.pcap", f))
    assert len(df) == 2 and df["n_conn"].sum() == 5


def test_client_hello_fields():
    sni = b"evil.test"
    ext = struct.pack("!HH", 0, len(sni) + 5) + struct.pack("!HBH", len(sni) + 3, 0, len(sni)) + sni + struct.pack("!HH", 16, 0)
    body = b"\x03\x03" + b"\0" * 32 + b"\0" + struct.pack("!HHHH", 6, 0x1301, 0x1302, 0x0A0A) + b"\x01\0" + struct.pack("!H", len(ext)) + ext
    hs = b"\x01" + len(body).to_bytes(3, "big") + body
    h = S.client_hello(b"\x16\x03\x01" + struct.pack("!H", len(hs)) + hs)
    assert h == {"sni": "evil.test", "ciphers": 2, "ext": 2, "alpn": 1, "grease": 1}
    assert S.client_hello(b"GET / HTTP/1.1") is None and S.client_hello(b"\x16\x03") is None


def test_indicators_and_labels():
    text = "Victim 10.1.2[.]3 ; C2 45.9.148[.]10:443 and bad-site[.]top ; see www.virustotal.com, capture.pcap"
    ips, dom = R.indicators(text)
    assert ips == {"45.9.148.10"} and dom == {"bad-site.top"}
    f = pd.DataFrame({"srcip": ["10.1.2.3"] * 3, "dstip": ["45.9.148.10", "5.6.7.8", "93.184.216.34"]})
    lab, note = R.label_exercise(f, text, {"bad-site.top": {"5.6.7.8"}})
    assert lab.tolist() == [1, 1, 0] and note["n_mal"] == 2


def _toy(n=240):
    rng = np.random.default_rng(0)
    d = pd.DataFrame(rng.random((n, len(S.FEATURES))), columns=S.FEATURES)
    d["label"] = np.arange(n) % 4 == 0
    d["label"] = d["label"].astype(int)
    d["capture"] = [f"c{i // 8}" for i in range(n)]
    d["source"] = ["exercises" if i // 8 % 2 else "ctu_normal" for i in range(n)]
    return d


def test_folds_never_split_a_capture():
    d = _toy()
    for tr, va in M.folds(d):
        assert not set(d["capture"].iloc[tr]) & set(d["capture"].iloc[va])


def test_thresholds_and_metrics():
    d = _toy()
    p = d["label"].to_numpy() * .5 + .2
    t = M.thresholds(d, p)
    m = M.evaluate(d, p, t["strict"], n_boot=20)
    assert m["recall"] == 1 and m["fpr"] == 0 and m["infected_found"] == m["infected"]


@pytest.mark.skipif(not (C.PROCESSED_DIR / "real" / "train.csv").exists(), reason="jeu « trafic réel » absent")
def test_split_has_no_leak():
    d = {k: pd.read_csv(C.PROCESSED_DIR / "real" / f"{k}.csv", low_memory=False) for k in ("train", "test", "external")}
    bad = set(d["train"].loc[d["train"]["label"] == 1, "dstip"])
    for k in ("test", "external"):
        assert not set(d["train"]["capture"]) & set(d[k]["capture"])
        assert not bad & set(d[k].loc[d[k]["label"] == 1, "dstip"])


def test_page_and_errors(client):
    assert client.get("/real").status_code == 200
    assert client.get("/api/real/results").status_code == 200
    assert client.post("/api/real/analyze").status_code == 400
    r = client.post("/api/real/analyze", data={"file": (io.BytesIO(b"x"), "a.csv")}, content_type="multipart/form-data")
    assert r.status_code == 400


def test_analyze(client, capture):
    if not M.registry():
        pytest.skip("modèles « trafic réel » absents")
    r = client.post("/api/real/analyze", data={"file": (io.BytesIO(capture.read_bytes()), "c.pcap")}, content_type="multipart/form-data")
    j = r.get_json()
    assert r.status_code == 200 and j["n"] == 2 and j["n_clients"] == 1
    c2 = next(x for x in j["rows"] if x["server"] == C2)
    assert any("60 s" in c for c in c2["clues"])


def _zip(data: bytes, password: bytes) -> bytes:
    pyzipper = pytest.importorskip("pyzipper")
    b = io.BytesIO()
    with pyzipper.AESZipFile(b, "w", encryption=pyzipper.WZ_AES) as z:
        z.setpassword(password)
        z.writestr("capture.pcap", data)
    return b.getvalue()


def test_encrypted_zip_is_read_in_memory(capture):
    from src.real import service
    raw = capture.read_bytes()
    assert service.read_capture(_zip(raw, b"infected_20240904"), "2024-09-04-x.pcap.zip") == raw
    assert service.read_capture(_zip(raw, b"infected"), "x.zip") == raw
    with pytest.raises(ValueError):
        service.read_capture(_zip(raw, b"autre"), "x.zip")
    with pytest.raises(ValueError):
        service.read_capture(b"pas un zip", "x.zip")


def test_exercise_is_compared_with_the_answers(client, capture, monkeypatch):
    if not M.registry():
        pytest.skip("modèles « trafic réel » absents")
    from src.real import service
    ref = S.pcap_to_sessions(capture).assign(source="exercises", capture="2024-09-04")
    ref["label"] = ref["dstip"].eq(C2).astype(int)
    monkeypatch.setattr(service, "labelled", lambda: ref)
    monkeypatch.setattr(service, "official_zip", lambda day: _zip(capture.read_bytes(), b"infected_20240904"))
    assert [e["date"] for e in client.get("/api/real/exercises").get_json()] == ["2024-09-04"]
    j = client.post("/api/real/exercise", json={"date": "2024-09-04"}).get_json()
    assert j["truth"]["tp"] + j["truth"]["fn"] == 1 and j["truth"]["fp"] + j["truth"]["tn"] == 1


def test_only_known_exercises_are_downloaded(client):
    for bad in ("2024-01-01", "../../etc", "http://127.0.0.1/"):
        assert client.post("/api/real/exercise", json={"date": bad}).status_code == 400
