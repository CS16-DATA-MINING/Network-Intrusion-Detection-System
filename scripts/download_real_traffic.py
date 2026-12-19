"""Télécharge le trafic RÉEL de la partie « Trafic réel » dans data/raw/real_traffic/ (git-ignoré).

Quatre sources publiques :
  ctu_normal   Stratosphere / CTU : navigation, mail, Skype… de vrais utilisateurs (captures sans infection)
  ctu_malware  Stratosphere / CTU : machines infectées (Neris, Virut, Conficker, Dridex, WannaCry…)
  infections   malware-traffic-analysis.net : infections de 2018 à 2026, avec la liste des serveurs malveillants (≈ 1 000 pages)
  exercises    malware-traffic-analysis.net : exercices corrigés (réseaux d'entreprise : trafic normal ET infection)

Usage : python scripts/download_real_traffic.py [ctu_normal] [ctu_malware] [exercises] [infections]

Sécurité : ces captures contiennent de vrais malwares. Les captures malveillantes restent dans des zips chiffrés et sont
lues en mémoire (src/real/corpus.py) ; rien n'est exécuté, aucun contenu n'est extrait sur le disque.
Les quatre exercices de 2024 servent de test externe : ils sont téléchargés mais jamais utilisés pour l'entraînement.
"""
from __future__ import annotations

import concurrent.futures as cf
import html
import io
import itertools
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "real_traffic"
CTU = "https://mcfp.felk.cvut.cz/publicDatasets/"
MTA = "https://www.malware-traffic-analysis.net/"
UA = {"User-Agent": "Mozilla/5.0 (student NIDS project)"}
INFECTION_MB = 6              # site lent : beaucoup de petites captures plutôt que quelques grosses
CAP_MB = 150                # les premiers Mo suffisent : on privilégie la diversité des captures
ZIP_PASSWORD = b"infected"

CTU_NORMAL = [
    "CTU-Normal-8-1/2016-09-13_win16.pcap", "CTU-Normal-8-2/2016-09-13_win16.pcap", "CTU-Normal-9/2016-09-13_win16.pcap",
    "CTU-Normal-13/2017-07-03_capture-win2.pcap", "CTU-Normal-18/2017-09-05_capture-win4.pcap",
    "CTU-Mixed-Capture-5/2015-03-19_winnormal.onlynormal.pcap", "CTU-Mixed-Capture-5/2015-03-19_winnormal.onlynormal-2.pcap",
    "CTU-Normal-7/2013-12-17_capture1.pcap", "CTU-Normal-20/2017-04-30_win-normal.pcap",
    "CTU-Mixed-Capture-2/capture1-first-normal-traffic.pcap", "CTU-Normal-33/capture-new-Windows-7-Full.pcap",
    "CTU-Normal-21/2017-05-02_kali-normal.pcap", "CTU-Normal-24/2017-04-19_win-normal.pcap",
    "CTU-Mixed-Capture-1/2015-07-28_mixed.before.infection.pcap", "CTU-Normal-26/2017-04-28_normal.pcap",
    "CTU-Normal-23/2017-04-18_win-normal.pcap", "CTU-Normal-28/2017-05-01_normal.pcap",
    "CTU-Normal-14/2017-07-23_capture-winFull.pcap",
]
B = "CTU-Malware-Capture-Botnet-"
CTU_MALWARE = [
    B + "42/botnet-capture-20110810-neris.pcap", B + "43/botnet-capture-20110811-neris.pcap",
    B + "46/botnet-capture-20110815-fast-flux.pcap", B + "47/botnet-capture-20110816-donbot.pcap",
    B + "48/botnet-capture-20110816-sogou.pcap", B + "49/botnet-capture-20110816-qvod.pcap",
    B + "90/192.168.3.104-unvirus.pcap", B + "91/capture.botnet2.infected.1.pcap",
    B + "156-1/2016-29-4_capture-win4.pcap", B + "170-1/capture-win6.pcap", B + "219-1/capture_win9.pcap",
    B + "224-1/capture_win11.pcap", B + "228-1/2017-2-27_win13.pcap", B + "230-1/2017-3-8_win5.pcap",
    B + "254-1/capture_win13.pcap", B + "285-1/capture_win24.pcap", B + "310-1/capture_win9.pcap",
    B + "312-1/capture_win11.pcap", B + "314-1/capture_win13.pcap", B + "315-1/capture_win14.pcap",
    B + "367-1/2018-10-9_win4.pcap",
]


def fetch(url: str, cap: int | None = None, tries: int = 4) -> bytes:
    """Contenu de ``url`` (au plus ``cap`` octets) ; reprend où la connexion a été coupée."""
    buf, err = bytearray(), None
    for k in range(tries):
        try:
            h = dict(UA, **({"Range": f"bytes={len(buf)}-"} if buf else {}))
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=90) as r:
                if buf and r.status != 206:
                    buf.clear()
                while chunk := r.read(1 << 20):
                    buf += chunk
                    if cap and len(buf) >= cap:
                        return bytes(buf[:cap])
            return bytes(buf)
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                raise
            err = e
        except Exception as e:  # noqa: BLE001 — réseau : nouvelle tentative
            err = e
        time.sleep(3 * (k + 1))
    raise OSError(f"{url} : {err}")


def save(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def encrypt(name: str, data: bytes) -> bytes:
    import pyzipper
    b = io.BytesIO()
    with pyzipper.AESZipFile(b, "w", compression=pyzipper.ZIP_DEFLATED, encryption=pyzipper.WZ_AES) as z:
        z.setpassword(ZIP_PASSWORD)
        z.writestr(name, data)
    return b.getvalue()


def ctu(rel: str, malware: bool) -> str:
    group, name = rel.split("/")
    out = OUT / ("ctu_malware" if malware else "ctu_normal") / (f"{group}__{name}" + (".zip" if malware else ""))
    if out.exists():
        return f"déjà là  {out.name}"
    data = fetch(CTU + rel, (60 if malware else CAP_MB) * 1_000_000)
    save(out, encrypt(name, data) if malware else data)
    return f"ok {len(data) / 1e6:7.1f} Mo  {out.name}"


def exercise_links(page_url: str) -> list[str]:
    """Zips, PDF et pages de réponses d'un exercice (même dossier seulement)."""
    base = page_url.rsplit("/", 1)[0] + "/"
    todo, seen, links = [page_url], set(), []
    while todo and len(seen) < 6:
        u = todo.pop(0)
        if u in seen:
            continue
        seen.add(u)
        try:
            t = fetch(u).decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            continue
        save(OUT / "exercises" / re.sub(r"\D", "-", base[len(MTA):-1]) / Path(urllib.parse.urlparse(u).path).name, t.encode())
        for h in re.findall(r'href="([^"#]+)"', t):
            full = urllib.parse.urljoin(u, html.unescape(h))
            if not full.startswith(base):
                continue
            if re.search(r"\.html?$", full, re.I):
                todo.append(full)
            elif re.search(r"\.(zip|pdf|txt)$", full, re.I) and full not in links:
                links.append(full)
    return links


def exercise(page_url: str) -> str:
    date = re.sub(r"\D", "-", page_url[len(MTA):].rsplit("/", 1)[0])
    d, got = OUT / "exercises" / date, []
    for u in exercise_links(page_url):
        name = urllib.parse.unquote(u.rsplit("/", 1)[1])
        if re.search(r"malware|artifact|files|extracted|email", name, re.I) and "pcap" not in name.lower() \
                and "answer" not in name.lower() and "alert" not in name.lower():
            continue                                        # échantillons de malware : jamais téléchargés
        if not (d / name).exists():
            try:
                data = fetch(u, 260_000_000)
            except Exception as e:  # noqa: BLE001
                got.append(f"! {name} ({e})")
                continue
            save(d / name, data)
        got.append(name)
    return f"{date} : {', '.join(got) or 'aucun fichier'}"


def exercise_pages() -> set[str]:
    idx = fetch(MTA + "training-exercises.html").decode("utf-8", "replace")
    return set(re.findall(r'href="(20\d\d/\d\d/\d\d/index\d*\.html)"', idx))


def infection_pages() -> list[str]:
    """Pages d'infections, sauf les jours d'exercice : ceux-ci servent à comparer les modèles."""
    days, out = {p[:10] for p in exercise_pages()}, []
    for y in range(2026, 2017, -1):
        t = fetch(f"{MTA}{y}/index.html").decode("utf-8", "replace")
        out += sorted({f"{y}/{p}" for p in re.findall(r'href="(\d\d/\d\d/index\d*\.html)"', t) if f"{y}/{p}"[:10] not in days}, reverse=True)
    by_year = [[p for p in out if p[:4] == str(y)] for y in range(2026, 2017, -1)]
    return [p for row in itertools.zip_longest(*by_year) for p in row if p]      # années alternées : un arrêt reste équilibré


def infection(page: str) -> str:
    """Page (souvent la liste des serveurs), notes « IOC » et PCAP zippés d'au plus INFECTION_MB."""
    key = page[:-5].replace("/", "-")
    d, url = OUT / "infections" / key, MTA + page
    if (d / "ok").exists():
        return f"déjà là  {key}"
    t = fetch(url).decode("utf-8", "replace")
    size, got = {}, []
    for h in re.findall(r'href="([^"#]+\.(?:zip|txt))"', t, re.I):
        full = urllib.parse.urljoin(url, urllib.parse.quote(html.unescape(h).strip(), safe="/:%"))
        name = urllib.parse.unquote(full.rsplit("/", 1)[1])
        low = name.lower()
        if full.startswith(url.rsplit("/", 1)[0]) and ("pcap" in low or re.search(r"ioc|notes|info|\.txt", low)):
            size[name] = full
    if not any("pcap" in n.lower() for n in size):
        save(d / "ok", b"")
        return f"{key} : pas de PCAP"
    save(d / "index.html", t.encode())
    for name, full in size.items():
        with urllib.request.urlopen(urllib.request.Request(full, headers=UA, method="HEAD"), timeout=60) as r:
            n = int(r.headers.get("Content-Length") or 0)
        if n > INFECTION_MB * 1_000_000:
            got.append(f"({name} trop gros)")
            continue
        save(d / name, fetch(full))
        got.append(name)
    save(d / "ok", b"")
    return f"{key} : {', '.join(got)}"


def main() -> None:
    want = sys.argv[1:] or ["ctu_normal", "ctu_malware", "exercises", "infections"]
    jobs = []
    with cf.ThreadPoolExecutor(8) as ex:
        if "ctu_normal" in want:
            jobs += [ex.submit(ctu, r, False) for r in CTU_NORMAL]
        if "ctu_malware" in want:
            jobs += [ex.submit(ctu, r, True) for r in CTU_MALWARE]
        if "exercises" in want:
            idx = fetch(MTA + "training-exercises.html").decode("utf-8", "replace")
            pages = sorted({p for p in re.findall(r'href="(20\d\d/\d\d/\d\d/index\d*\.html)"', idx) if p[:4] >= "2018"}, reverse=True)
            jobs += [ex.submit(exercise, MTA + p) for p in pages]
        if "infections" in want:
            jobs += [ex.submit(infection, p) for p in infection_pages()]
        for j in cf.as_completed(jobs):
            try:
                print(j.result(), flush=True)
            except Exception as e:  # noqa: BLE001
                print("ÉCHEC", e, flush=True)
    print("terminé")


if __name__ == "__main__":
    main()
