#!/usr/bin/env python3
"""
Telecharge les PCAP d'attaques de https://www.malware-traffic-analysis.net/
et les range par attaque :  <out>/<Categorie>/<Famille>/<date>_<nom>.pcap

Usage :
    pip install requests beautifulsoup4 pyzipper
    python mta_pcap_scraper.py --years 2024 2025 2026 --out mta_pcaps
    python mta_pcap_scraper.py --years 2015 --out data/raw/mta_pcaps_2015

- Zips retenus : ceux dont le nom contient "pcap", ou "traffic" sans etre un zip
  de malware/artefacts (anciens posts : "...-Rig-EK-traffic.zip").
- Mot de passe des zips : infected_AAAAMMJJ (date du post), sinon "infected".
- Un fichier labels.csv recapitule chaque pcap (date, categorie, famille,
  toutes les familles citees, campagne, titre, URL).
"""
import argparse
import csv
import html
import io
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.parse import urljoin

import pyzipper
import requests
from bs4 import BeautifulSoup

BASE = "https://www.malware-traffic-analysis.net/"
HEADERS = {"User-Agent": "Mozilla/5.0 (pcap-research-downloader)"}

# (regex sur le titre, famille, categorie) -- l'ordre sert en cas d'egalite
FAMILIES = [
    (r"lumma", "LummaStealer", "Infostealer"),
    (r"stealc", "StealC", "Infostealer"),
    (r"redline", "RedlineStealer", "Infostealer"),
    (r"rhadamanthys", "Rhadamanthys", "Infostealer"),
    (r"meduza", "MeduzaStealer", "Infostealer"),
    (r"strela", "StrelaStealer", "Infostealer"),
    (r"purelogs", "PureLogs", "Infostealer"),
    (r"phantomstealer", "PhantomStealer", "Infostealer"),
    (r"acr/amatera|amatera", "AmateraStealer", "Infostealer"),
    (r"downthedrain", "DownTheDrain", "Infostealer"),
    (r"koi ?loader|koi ?stealer", "KoiLoader_KoiStealer", "Infostealer"),
    (r"pony|fareit", "Pony_Fareit", "Infostealer"),
    (r"amos|atomic macos", "AMOS_macOS", "Infostealer_macOS"),
    (r"shub stealer", "SHubStealer_macOS", "Infostealer_macOS"),
    (r"macsync", "MacSync_macOS", "Infostealer_macOS"),
    (r"essential macos", "EssentialStealer_macOS", "Infostealer_macOS"),
    (r"macos malware|for macos", "Unknown_macOS", "Infostealer_macOS"),
    (r"agenttesla|agent tesla|originlogger", "AgentTesla", "Keylogger_Exfil"),
    (r"snake keylogger|vip recovery", "SnakeKeylogger_VIPRecovery", "Keylogger_Exfil"),
    (r"masslogger", "MassLogger", "Keylogger_Exfil"),
    (r"xloader|formbook", "XLoader_Formbook", "Keylogger_Exfil"),
    (r"netsupport", "NetSupportRAT", "RAT"),
    (r"remcos", "RemcosRAT", "RAT"),
    (r"async ?rat", "AsyncRAT", "RAT"),
    (r"xworm", "XWorm", "RAT"),
    (r"njrat", "njRAT", "RAT"),
    (r"sectop|arechclient", "SectopRAT", "RAT"),
    (r"ghostweaver", "GhostWeaverRAT", "RAT"),
    (r"cncmachinerms|rms-based", "RMS_RAT", "RAT"),
    (r"screenconnect", "ScreenConnect", "RAT"),
    (r"meshagent", "MeshAgent", "RAT"),
    (r"ultravnc|keyhole vnc", "VNC", "RAT"),
    (r"adwind|jrat", "Adwind_jRAT", "RAT"),
    (r"unidentified rat|two rats", "UnknownRAT", "RAT"),
    (r"gootloader", "GootLoader", "Loader"),
    (r"guloader", "GuLoader", "Loader"),
    (r"dbatloader", "DBatLoader", "Loader"),
    (r"latrodectus", "Latrodectus", "Loader"),
    (r"pikabot", "Pikabot", "Loader"),
    (r"ssload", "SSLoad", "Loader"),
    (r"darkgate", "DarkGate", "Loader"),
    (r"matanbuchus", "Matanbuchus", "Loader"),
    (r"danabot", "Danabot", "Loader"),
    (r"wikiloader", "WikiLoader", "Loader"),
    (r"smartloader", "SmartLoader", "Loader"),
    (r"mintsloader", "MintsLoader", "Loader"),
    (r"raspberry robin", "RaspberryRobin", "Loader"),
    (r"socgholish", "SocGholish", "Loader"),
    # --- familles des annees 2013-2017 ---
    (r"upatre", "Upatre", "Loader"),
    (r"bedep", "Bedep", "Loader"),
    (r"kovter", "Kovter", "Loader"),
    (r"andromeda|gamarue", "Andromeda", "Loader"),
    (r"smokeloader|smoke loader", "SmokeLoader", "Loader"),
    (r"hancitor|chanitor", "Hancitor_Chanitor", "Loader"),
    (r"boleto", "Boleto", "Banking_Trojan"),
    (r"dyre|dyreza", "Dyre", "Banking_Trojan"),
    (r"dridex", "Dridex", "Banking_Trojan"),
    (r"vawtrak|neverquest", "Vawtrak", "Banking_Trojan"),
    (r"qbot|qakbot", "Qakbot", "Banking_Trojan"),
    (r"zeus|zbot|panda banker|kins", "Zeus_variants", "Banking_Trojan"),
    (r"tinba", "Tinba", "Banking_Trojan"),
    (r"ursnif|gozi|isfb", "Ursnif_Gozi", "Banking_Trojan"),
    (r"emotet", "Emotet", "Banking_Trojan"),
    (r"trickbot", "Trickbot", "Banking_Trojan"),
    (r"cryptowall", "CryptoWall", "Ransomware"),
    (r"teslacrypt|telsacrypt", "TeslaCrypt", "Ransomware"),
    (r"cryptolocker|torrentlocker", "CryptoLocker", "Ransomware"),
    (r"locky", "Locky", "Ransomware"),
    (r"cerber", "Cerber", "Ransomware"),
    (r"cryptxxx", "CryptXXX", "Ransomware"),
    (r"ctb-locker|ctb locker", "CTBLocker", "Ransomware"),
    (r"ransomware", "Ransomware_Unknown", "Ransomware"),
    (r"\bangler\b", "Angler_EK", "Exploit_Kit"),
    (r"\bnuclear\b", "Nuclear_EK", "Exploit_Kit"),
    (r"\brig\b", "Rig_EK", "Exploit_Kit"),
    (r"\bneutrino\b", "Neutrino_EK", "Exploit_Kit"),
    (r"\bmagnitude\b", "Magnitude_EK", "Exploit_Kit"),
    (r"\bfiesta\b", "Fiesta_EK", "Exploit_Kit"),
    (r"sweet orange", "SweetOrange_EK", "Exploit_Kit"),
    (r"\bkaixin\b", "KaiXin_EK", "Exploit_Kit"),
    (r"\bsundown\b", "Sundown_EK", "Exploit_Kit"),
    (r"\bgoon\b|\binfinity ek\b", "Goon_Infinity_EK", "Exploit_Kit"),
    (r"blackhole", "Blackhole_EK", "Exploit_Kit"),
    (r"\bek\b|exploit kit", "Unknown_EK", "Exploit_Kit"),
    (r"cobalt strike", "CobaltStrike", "C2_Framework"),
    (r"rsockstun|ghostsocks|backconnect", "Proxy_Backconnect", "C2_Framework"),
    (r"astaroth|guildma", "Astaroth_Guildma", "Banking_Trojan"),
    (r"mirai", "Mirai", "Botnet_IoT"),
    (r"redtail", "Redtail", "Botnet_IoT"),
    (r"boinc", "BOINC_abuse", "Other_Malware"),
    (r"scans and probes|server scans", "Scans_Probes", "Scans_Probes"),
    (r"cve-\d{4}-\d+", "Exploit", "Exploit"),
    (r"phishing|webmail login", "Phishing", "Phishing"),
    (r"android", "Android", "Mobile"),
]
CAMPAIGNS = ["clickfix", "smartapesg", "kongtuke", "clearfake", "macfinger",
             "parrot tds", "ta578", "contact forms", "malspam", "google ad",
             "malicious ad", "fake browser update", "cracked",
             # anciennes campagnes
             "eitest", "pseudo-darkleech", "darkleech", "bizcn", "windigo",
             "afraidgate", "malvertising"]
CHAIN = re.compile(r"-->|->|leads to|pushes|sends|delivers|drops|for |to ")

# zips "traffic" a ignorer (echantillons de malware, artefacts, alertes)
NOT_PCAP = ("malware", "artifact", "files", "sample", "ioc", "event", "alert",
            "snort", "suricata", "answer", ".txt.")


def classify(title):
    t = title.lower()
    hits = []
    seen = set()
    for rx, fam, cat in FAMILIES:
        m = re.search(rx, t)
        if m and fam not in seen:
            seen.add(fam)
            hits.append((m.start(), fam, cat))
    hits.sort()
    # les familles generiques ne servent que si aucune famille nommee n'a ete trouvee
    for generic, cat in (("Unknown_EK", "Exploit_Kit"), ("Ransomware_Unknown", "Ransomware")):
        if any(h[2] == cat and h[1] != generic for h in hits):
            hits = [h for h in hits if h[1] != generic]
    camps = [c for c in CAMPAIGNS if c in t]
    if not hits:
        fam = "ClickFix_Unknown" if "clickfix" in t else "Unidentified"
        return "Other_Malware", fam, [], camps
    # chaine "A --> B" / "A sends B" : la charge finale est l'attaque principale
    if CHAIN.search(t) and len(hits) > 1:
        # sauf si le titre commence par la famille "X infection with follow-up Y"
        primary = hits[0] if re.search(r"infection with|with follow-up", t) else hits[-1]
    else:
        primary = hits[0]
    return primary[2], primary[1], [h[1] for h in hits], camps


def is_pcap_zip(name):
    n = name.lower()
    if not n.endswith(".zip"):
        return False
    if "pcap" in n:
        return True
    return "traffic" in n and not any(x in n for x in NOT_PCAP)


def get(s, url, delay, retries=6):
    # reessaie en cas de coupure reseau (DNS, connexion reinitialisee...)
    for i in range(retries):
        time.sleep(delay)
        try:
            r = s.get(url, headers=HEADERS, timeout=120)
            r.raise_for_status()
            return r
        except (requests.ConnectionError, requests.Timeout):
            if i == retries - 1:
                raise
            wait = 10 * 2 ** i
            print(f"  ~ reseau indisponible, nouvel essai dans {wait}s : {url}", flush=True)
            time.sleep(wait)


def list_posts(s, year, delay):
    soup = BeautifulSoup(get(s, urljoin(BASE, f"{year}/index.html"), delay).text, "html.parser")
    posts = {}
    for li in soup.find_all("li"):
        a = li.find("a", href=True)
        if not a or not re.match(r"^\d{2}/\d{2}/index\d*\.html$", a["href"]):
            continue
        url = urljoin(BASE, f"{year}/{a['href']}")
        text = html.unescape(li.get_text(" ", strip=True))
        title = re.sub(r"^\d{4}-\d{2}-\d{2}(,[^-:]*)?\s*(--|-|:)\s*", "", text).strip()
        mm, dd = a["href"].split("/")[:2]
        posts[url] = (f"{year}{mm}{dd}", title)
    return [(u, d, t) for u, (d, t) in posts.items()]


def pcap_zips(s, post_url, delay):
    soup = BeautifulSoup(get(s, post_url, delay).text, "html.parser")
    out = set()
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if is_pcap_zip(href.rsplit("/", 1)[-1]):
            out.add(urljoin(post_url, href))
    return sorted(out)


def read_or_skip(p):
    # un antivirus (Windows Defender) peut bloquer un pcap contenant un exploit : on le saute
    try:
        return p.read_bytes()
    except OSError as e:
        print(f"  ! illisible (antivirus ?) : {p.name} ({e.strerror})", flush=True)
        return None


def extract_pcaps(data, date, zname=""):
    # mots de passe : date du post, date du nom du zip, puis "infected"
    pwds = [f"infected_{date}"]
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", zname)
    if m and "".join(m.groups()) != date:
        pwds.append("infected_" + "".join(m.groups()))
    pwds.append("infected")
    # 1) unzip natif (rapide) si disponible
    if shutil.which("unzip"):
        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / "a.zip"
            zp.write_bytes(data)
            for pwd in pwds:
                ex = Path(td) / "x"
                shutil.rmtree(ex, ignore_errors=True)
                r = subprocess.run(["unzip", "-qq", "-o", "-j", "-P", pwd, str(zp), "-d", str(ex)],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
                if r.returncode == 0:
                    return [(p.name, c) for p in ex.iterdir()
                            if p.suffix.lower() in (".pcap", ".pcapng") and (c := read_or_skip(p)) is not None]
    # 2) repli : pyzipper (gere l'AES, mais lent)
    for pwd in pwds:
        try:
            with pyzipper.AESZipFile(io.BytesIO(data)) as zf:
                zf.setpassword(pwd.encode())
                files = []
                for m in zf.namelist():
                    if m.lower().endswith((".pcap", ".pcapng")):
                        files.append((Path(m).name, zf.read(m)))  # Path().name : anti zip-slip
                return files
        except Exception:
            continue
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=[2025])
    ap.add_argument("--out", default="mta_pcaps")
    ap.add_argument("--max", type=int, default=0, help="posts max par annee (0 = tous)")
    ap.add_argument("--delay", type=float, default=1.0)
    ap.add_argument("--max-mb", type=float, default=0, help="arret quand le dossier de sortie depasse N Mo (0 = illimite)")
    ap.add_argument("--skip-scans", action="store_true", help="ignorer les posts 'scans and probes'")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "labels.csv"
    new_csv = not csv_path.exists()
    fcsv = open(csv_path, "a", newline="", encoding="utf-8")
    w = csv.writer(fcsv)
    if new_csv:
        w.writerow(["file", "date", "category", "family", "all_families", "campaigns", "title", "url"])
    # reprise : les posts deja presents dans labels.csv sont ignores
    done = set()
    if not new_csv:
        with open(csv_path, newline="", encoding="utf-8") as f:
            done = {row["url"] for row in csv.DictReader(f)}

    s = requests.Session()
    n = 0
    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    limit = args.max_mb * 1024 * 1024

    def full():
        return limit and total >= limit
    for year in args.years:
        if full():
            break
        posts = list_posts(s, year, args.delay)
        if args.max:
            posts = posts[: args.max]
        print(f"[{year}] {len(posts)} posts", flush=True)
        for url, date, title in posts:
            if full():
                print(f"Limite de {args.max_mb:.0f} Mo atteinte.", flush=True)
                break
            cat, fam, allf, camps = classify(title)
            if args.skip_scans and cat == "Scans_Probes":
                continue
            if url in done:
                continue
            try:
                zips = pcap_zips(s, url, args.delay)
            except requests.RequestException as e:
                print(f"  ! {url}: {e}", flush=True)
                continue
            dest = out / cat / fam
            for zurl in zips:
                try:
                    data = get(s, zurl, args.delay).content
                except requests.RequestException as e:
                    print(f"  ! {zurl}: {e}", flush=True)
                    continue
                files = extract_pcaps(data, date, zurl.rsplit("/", 1)[-1])
                if files is None:
                    print(f"  ! mot de passe inconnu : {zurl}", flush=True)
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                for name, content in files:
                    p = dest / name
                    try:
                        p.write_bytes(content)
                    except OSError as e:
                        print(f"  ! ecriture impossible (antivirus ?) : {name} ({e.strerror})", flush=True)
                        continue
                    rel = p.relative_to(out).as_posix()
                    w.writerow([rel, date, cat, fam, "|".join(allf), "|".join(camps), title, url])
                    fcsv.flush()
                    n += 1
                    total += len(content)
                    print(f"  + {rel} ({len(content)//1024} Ko)", flush=True)
    fcsv.close()
    print(f"\nTermine : {n} pcaps dans {out.resolve()}")


if __name__ == "__main__":
    main()
