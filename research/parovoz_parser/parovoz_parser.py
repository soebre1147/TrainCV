"""Parovoz IS photo parser: saved HTML, permitted page crawling, original files.

Python 3.10+. Requests are sequential, TLS verification remains enabled, robots
rules are checked before every URL. No authentication, cookies from browsers,
CAPTCHA handling, guessed image URLs or thumbnail-to-original substitutions.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlencode, urljoin, urlsplit, urlunsplit

import imagehash
import requests
from bs4 import BeautifulSoup
from PIL import Image, ImageOps

BASE = "https://parovoz.com"
AGENT = "ParovozCV/1.0 (+local educational photo parser)"
DEFAULT_OUT = Path(__file__).resolve().parent / "dataset"
ALIASES = {"ED4M": "ЭД4М", "ED4MK": "ЭД4МК", "ED4MKU": "ЭД4МКУ", "ED4MKM": "ЭД4МКМ",
           "ED4M1": "ЭД4М1", "ED9M": "ЭД9М", "ED2T": "ЭД2Т", "EP2D": "ЭП2Д", "EP2DM": "ЭП2ДМ",
           "CHS8": "ЧС8", "CHS7": "ЧС7", "CHS4T": "ЧС4Т", "CHS2T": "ЧС2Т", "CHS2": "ЧС2",
           "ER2": "ЭР2", "ER2R": "ЭР2Р", "ER2T": "ЭР2Т", "ER2K": "ЭР2К", "ET2M": "ЭТ2М",
           "VL10": "ВЛ10", "VL80S": "ВЛ80С", "TEP70": "ТЭП70", "TEP70BS": "ТЭП70БС"}
LOOKALIKES = str.maketrans("ABEKMHOPCTYX", "АВЕКМНОРСТУХ")
UNIT = re.compile(r"(?<![А-ЯЁA-Z0-9])(?P<series>(?:[IVX]{1,4}-)?\d{0,2}[А-ЯЁA-Z]{1,4}\d{1,3}[А-ЯЁA-Z]{0,6}(?:\d)?)"
                  r"\s*(?:-\s*|\s+)(?P<number>\d{1,7}[А-ЯЁA-Z]?)(?![А-ЯЁA-Z0-9])", re.I)
DETAIL = re.compile(r"пульт|интерьер|салон|кабин[аыуе]|тележк|токопри[её]мник|машинн\w* отделен|крупн\w* план|табличк|углеподат|узел\s+сочлен|туалет|санузел|тамбур|электрооборудован|рабочее\s+место", re.I)
PORTRAIT = re.compile(r"^(?:машинист\b|помощник\s+машиниста|локомотивная\s+бригада|поездная\s+бригада)", re.I)
COMPACT_STEAM = re.compile(r"(?<![А-ЯЁA-Z0-9])(?P<series>СУ|ЭР|ЭМ|ЭУ|ЭШ|ЭГ)(?P<number>\d{2,4}-\d{1,3})(?![А-ЯЁA-Z0-9])", re.I)
STEAM_UNIT = re.compile(r"(?<![А-ЯЁA-Z0-9])(?P<series>ЛВ|Л|СУ|СО|ЭР|ЭМ|ЭУ|ЭШ|ЭГ|Э|ОВ|ОД|ЕА|ЕМ|Е|ФД|ИС|С|ТЭ)"
                        r"\s*-\s*(?P<number>\d{2,4}(?:-\d{1,3})?)(?![А-ЯЁA-Z0-9])", re.I)


class StopParsing(RuntimeError):
    pass


@contextlib.contextmanager
def process_lock(folder):
    """OS lock is released even if the process is interrupted or killed."""
    handle = (Path(folder) / "parser.lock").open("a+b")
    if handle.seek(0, 2) == 0:
        handle.write(b"0")
        handle.flush()
    handle.seek(0)
    acquired = False
    try:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except OSError as error:
            raise StopParsing("В этой папке уже работает другой парсер") from error
        yield
    finally:
        if acquired:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def clean(value):
    return " ".join(str(value or "").split())


def series_name(value):
    token = unicodedata.normalize("NFKC", value).upper().replace("Ё", "Е")
    if re.fullmatch(r"[EЕ][LЛ](?:1|2|21)", token):
        return "EL" + re.search(r"\d+$", token)[0]
    token = re.sub(r"^([IVX]{1,4})-(?=КП)", r"\1", token)
    if token in ALIASES:
        return ALIASES[token]
    return token.translate(LOOKALIKES) if re.search(r"[А-Я]", token) else token


def label_title(title):
    """Conservative caption labels; not a substitute for visual inspection."""
    normalized = unicodedata.normalize("NFKC", title).replace("–", "-").replace("—", "-").replace("−", "-")
    units = set()
    compact = list(COMPACT_STEAM.finditer(normalized.upper())) if re.search(r"паровоз", title, re.I) else []
    regular = [m for m in UNIT.finditer(normalized.upper()) if not any(m.start() < c.end() and c.start() < m.end() for c in compact)]
    for match in compact + regular + list(STEAM_UNIT.finditer(normalized.upper())):
        series, number = series_name(match["series"]), match["number"]
        if series.startswith(("ЭД", "ЭП2Д", "ЭП3Д", "ЭТ2")):
            if len(number) == 6 and number.isdigit():
                number = number[:4]  # Individual wagon -> its train group.
            if number.isdigit() and len(number) < 4:
                number = number.zfill(4)
        elif series.startswith("ЧС") and number.isdigit():
            number = number.zfill(3)
        units.add((series, f"{series}-{number}"))
    if not units:
        return "", "", "interior_or_detail" if DETAIL.search(title) else "no_vehicle_in_caption"
    if len(units) > 1:
        return "", "", "multiple_vehicles"
    series, vehicle = next(iter(units))
    if DETAIL.search(title):
        return series, vehicle, "interior_or_detail"
    if PORTRAIT.search(title):
        return series, vehicle, "needs_review"
    return series, vehicle, "candidate"


def safe_url(value, base=BASE + "/newgallery/index.php", image=False):
    parsed = urlsplit(urljoin(base, value))
    if parsed.scheme not in ("http", "https") or parsed.hostname not in {"parovoz.com", "www.parovoz.com"}:
        raise ValueError("Ожидался публичный URL parovoz.com")
    if parsed.username or parsed.password or parsed.port not in (None, 80, 443):
        raise ValueError("URL с учётными данными или нестандартным портом отклонён")
    path = unquote(parsed.path)
    if "\\" in path or ".." in path.split("/"):
        raise ValueError("Некорректный путь URL")
    if image:
        if not path.startswith("/gallery/") or re.search(r"/(icons|medium)/", path) or not re.search(r"\.(jpe?g|png|webp)$", path, re.I):
            raise ValueError("Не найдена явная ссылка на оригинальное изображение")
    elif path not in {"/robots.txt", "/newgallery/", "/newgallery/index.php", "/newgallery/pg_view.php"}:
        raise ValueError("Разрешены только публичные страницы галереи и фотографии")
    # One canonical HTTPS host; no session/tracking fields are carried into photo URLs.
    return urlunsplit(("https", "parovoz.com", parsed.path, parsed.query, ""))


def original_url(node, base):
    options = [node.get("data-src", "")]
    full = node.select_one("a.full[href]")
    if full:
        options.append(full["href"])
    for option in options:
        if option:
            try:
                return safe_url(option, base, image=True)
            except ValueError:
                continue
    return ""


def parse_html(html, source="local HTML", only_series=()):
    soup = BeautifulSoup(html, "html.parser")
    rows, seen = [], set()
    filters = {series_name(s) for s in only_series}
    for node in soup.select("article.card[data-id], article.photo[data-id]"):
        if not str(node.get("data-id", "")).isdigit():
            continue
        photo_id = int(node["data-id"])
        if photo_id in seen:
            continue
        seen.add(photo_id)
        title = clean(node.get("data-title"))
        if not title:
            heading = node.select_one("h1.phtitle") or node.select_one(".txt a")
            title = clean(heading.get("title") or heading.get_text("", strip=True)) if heading else ""
        series, vehicle, selection = label_title(title)
        if filters and selection == "candidate" and series not in filters:
            selection = "other_series"
        image = original_url(node, BASE + "/newgallery/index.php")
        if not image:
            selection = "missing_original_url"
        author = clean(node.get("data-author"))
        if not author:
            author_link = node.select_one(".phinfo a[href*='AUTHOR_ID='], .txt a[href*='AUTHOR_ID=']")
            author = clean(author_link.get_text()) if author_link else ""
        row = dict(photo_id=photo_id, title=title, series=series, vehicle=vehicle,
                   author=author, author_id=str(node.get("data-aid", "")), region=clean(node.get("data-region")),
                   region_code=str(node.get("data-rc", "")), source_url=f"{BASE}/newgallery/pg_view.php?ID={photo_id}",
                   image_url=image, source_file=str(source), selection=selection,
                   rights_status="not_specified_in_saved_page", license_url="", copyright="",
                   taken_date=clean(node.get("data-taken")), publication_date=clean(node.get("data-pub")))
        rows.append(row)
    # The photo page's ImageObject gives attribution/terms, not necessarily an open licence.
    for script in soup.select("script[type='application/ld+json']"):
        try:
            structured = json.loads(script.string or script.get_text())
        except (ValueError, TypeError):
            continue
        objects = structured if isinstance(structured, list) else [structured]
        for obj in objects:
            if not isinstance(obj, dict) or obj.get("@type") != "ImageObject":
                continue
            for row in rows:
                if obj.get("contentUrl") == row["image_url"]:
                    row.update(license_url=str(obj.get("license", "")), copyright=str(obj.get("copyrightNotice", "")),
                               publication_date=str(obj.get("datePublished", row["publication_date"])),
                               rights_status="terms_link_present" if obj.get("license") else row["rights_status"])
    return rows


class Robots:
    """RFC-style wildcard rules; urllib.robotparser doesn't handle these patterns."""
    def __init__(self, content):
        self.groups = []
        agents, rules, seen_rule = [], [], False
        for raw in content.splitlines():
            line = raw.split("#", 1)[0].strip()
            if ":" not in line:
                continue
            key, value = (p.strip() for p in line.split(":", 1))
            key = key.lower()
            if key == "user-agent":
                if seen_rule:
                    self.groups.append((agents, rules))
                    agents, rules, seen_rule = [], [], False
                agents.append(value.lower())
            elif key in {"allow", "disallow"} and agents:
                seen_rule = True
                if value:
                    rules.append((key == "allow", value))
        if agents:
            self.groups.append((agents, rules))

    def allowed(self, url, agent=AGENT):
        selected, best = [], -1
        for agents, rules in self.groups:
            ranks = [0 if a == "*" else len(a) for a in agents if a == "*" or a in agent.lower()]
            if not ranks:
                continue
            rank = max(ranks)
            if rank > best:
                selected, best = list(rules), rank
            elif rank == best:
                selected.extend(rules)
        parsed = urlsplit(url)
        target = parsed.path + ("?" + parsed.query if parsed.query else "")
        matched = []
        for allow, pattern in selected:
            end = pattern.endswith("$")
            body = pattern[:-1] if end else pattern
            regex = "^" + ".*".join(re.escape(p) for p in body.split("*")) + ("$" if end else "")
            if re.search(regex, target):
                matched.append((len(body.replace("*", "")), allow))
        return max(matched)[1] if matched else True


class Network:
    def __init__(self, out, direct=False, delay=2.0, max_mb=30):
        self.out, self.delay, self.last = Path(out), max(1.5, delay), 0.0
        self.max_bytes = int(max_mb * 1024**2)
        self.session = requests.Session()
        self.session.trust_env = not direct
        self.session.headers["User-Agent"] = AGENT
        self.robots = None
        robots = self._get(BASE + "/robots.txt", robots_request=True).decode("utf-8-sig")
        self.robots = Robots(robots)
        (self.out / "robots_snapshot.txt").write_text(robots, encoding="utf-8")

    def _get(self, url, image=False, robots_request=False):
        url = safe_url(url, image=image)
        for attempt in range(3):
            try:
                for hop in range(4):
                    if (self.out / "STOP").exists():
                        raise StopParsing("Остановка запрошена файлом STOP")
                    if not robots_request and not self.robots.allowed(url):
                        raise StopParsing("robots.txt запрещает этот URL: " + url + ". Используйте сохранённый HTML этой страницы.")
                    time.sleep(max(0.0, self.delay - (time.monotonic() - self.last)))
                    self.last = time.monotonic()
                    with self.session.get(url, timeout=(10, 35), stream=True, allow_redirects=False) as response:
                        if response.status_code in (301, 302, 303, 307, 308):
                            url = safe_url(response.headers.get("Location", ""), url, image=image)
                            continue
                        if response.status_code in (401, 403, 429):
                            raise StopParsing(f"HTTP {response.status_code}. Сбор остановлен: {url}")
                        if response.status_code == 404:
                            raise FileNotFoundError(url)
                        response.raise_for_status()
                        chunks, total = [], 0
                        for chunk in response.iter_content(64 * 1024):
                            total += len(chunk)
                            if total > self.max_bytes:
                                raise ValueError(f"Файл больше лимита {self.max_bytes // 1024**2} МБ")
                            chunks.append(chunk)
                        return b"".join(chunks)
                raise StopParsing("Слишком много перенаправлений")
            except requests.RequestException as error:
                if attempt == 2:
                    raise StopParsing(f"Сеть недоступна после трёх попыток: {error}") from error
                print(f"Сетевая ошибка, повтор {attempt + 2}/3: {error}", flush=True)
                time.sleep(2 * (attempt + 1))

    def get(self, url, image=False):
        return self._get(url, image=image)


class Dataset:
    def __init__(self, out):
        self.out = Path(out).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.out / "photos.sqlite")
        self.db.row_factory = sqlite3.Row
        self.db.execute("""CREATE TABLE IF NOT EXISTS photos (
           photo_id INTEGER PRIMARY KEY, metadata TEXT NOT NULL, selection TEXT NOT NULL,
           status TEXT DEFAULT 'pending', path TEXT DEFAULT '', sha256 TEXT DEFAULT '',
           phash TEXT DEFAULT '', width INTEGER DEFAULT 0, height INTEGER DEFAULT 0,
           duplicate_of INTEGER, error TEXT DEFAULT '', reviewed INTEGER DEFAULT 0)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS quality_review (
           photo_id INTEGER PRIMARY KEY, decision TEXT NOT NULL, reason TEXT NOT NULL,
           review_level TEXT NOT NULL DEFAULT 'content_thumbnail', updated_at TEXT NOT NULL)""")
        self.db.execute('CREATE TABLE IF NOT EXISTS invalid_image_hashes (sha256 TEXT PRIMARY KEY, reason TEXT NOT NULL)')
        known = Path(__file__).with_name('known_invalid_images.json')
        if known.exists():
            self.db.executemany('INSERT OR IGNORE INTO invalid_image_hashes VALUES(?,?)',
                                json.loads(known.read_text(encoding='utf-8')).items())
        self.db.commit()

    def add(self, rows):
        with self.db:
            for row in rows:
                quality = self.db.execute("SELECT decision FROM quality_review WHERE photo_id=?", (row["photo_id"],)).fetchone()
                if quality and quality["decision"] in {"exclude", "needs_review"}:
                    row["selection"] = "manual_excluded" if quality["decision"] == "exclude" else "needs_review"
                previous = self.db.execute("SELECT metadata,status FROM photos WHERE photo_id=?", (row["photo_id"],)).fetchone()
                if previous:
                    old = json.loads(previous["metadata"])
                    for key in ["license_url", "copyright", "taken_date", "publication_date"]:
                        row[key] = row.get(key) or old.get(key, "")
                    if row["license_url"]:
                        row["rights_status"] = "terms_link_present"
                    if previous["status"] in {"saved", "duplicate"} and any(row[k] != old.get(k) for k in ["series", "vehicle", "image_url"]):
                        raise ValueError(f"Для фото {row['photo_id']} изменились метки или ссылка; нужна ручная проверка")
                self.db.execute("""INSERT INTO photos(photo_id,metadata,selection) VALUES(?,?,?)
                    ON CONFLICT(photo_id) DO UPDATE SET metadata=excluded.metadata,selection=excluded.selection""",
                    (row["photo_id"], json.dumps(row, ensure_ascii=False), row["selection"]))

    def export(self):
        records = []
        for row in self.db.execute("SELECT * FROM photos ORDER BY photo_id"):
            item = dict(row)
            metadata = json.loads(item.pop("metadata"))
            records.append(dict(metadata, **item))
        fields = ["photo_id", "series", "vehicle", "title", "author", "author_id", "region", "region_code",
                  "source_url", "image_url", "source_file", "selection", "status", "path", "sha256", "phash",
                  "width", "height", "duplicate_of", "error", "reviewed", "rights_status", "license_url",
                  "copyright", "taken_date", "publication_date"]
        temporary = self.out / "manifest.tmp"
        with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        temporary.replace(self.out / "manifest.csv")
        temporary = self.out / "manifest_json.tmp"
        with temporary.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        temporary.replace(self.out / "manifest.jsonl")
        report = dict(total=len(records), selection=dict(Counter(r["selection"] for r in records)),
                      download=dict(Counter(r["status"] for r in records)),
                      pending_candidates=sum(r["selection"] == "candidate" and r["status"] in {"pending", "error"} for r in records),
                      saved_per_series=dict(Counter(r["series"] for r in records if r["status"] == "saved")))
        temporary = self.out / "summary.tmp"
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.out / "summary.json")
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return report

    def prepare_download(self):
        """Verify originals once per session and reuse the index across batches."""
        saved = [dict(r) for r in self.db.execute("SELECT * FROM photos WHERE status='saved'")]
        state = dict(exact={}, perceptual=[], total_bytes=0, series_counts=Counter(), vehicle_counts=Counter(), attempted_ids=set())
        for row in saved:
            file = self.out / row["path"]
            if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != row["sha256"]:
                with self.db:
                    self.db.execute("UPDATE photos SET status='pending',error='missing_or_changed_file' WHERE photo_id=?", (row["photo_id"],))
                continue
            metadata = json.loads(row["metadata"])
            state["exact"][row["sha256"]] = row["photo_id"]
            state["perceptual"].append((row["photo_id"], int(row["phash"], 16)))
            state["total_bytes"] += file.stat().st_size
            if row['selection'] == 'candidate':
                state["series_counts"][metadata["series"]] += 1
                state["vehicle_counts"][metadata["vehicle"]] += 1
        return state

    def download(self, network, limit=100, min_side=180, budget_gb=5, *, state=None,
                 target_per_series=0, max_per_vehicle=0, only_series=(), region_prefixes=(), photo_ids=None):
        state = self.prepare_download() if state is None else state
        filters = {series_name(s) for s in only_series}
        wanted = set(photo_ids) if photo_ids is not None else None
        rows = self.db.execute("SELECT * FROM photos WHERE selection='candidate' AND status IN ('pending','error') ORDER BY photo_id").fetchall()
        attempted, downloaded, duplicates, too_small, errors, skipped = 0, 0, 0, 0, 0, 0
        for row in rows:
            metadata = json.loads(row["metadata"])
            photo_id = row["photo_id"]
            series, vehicle = metadata["series"], metadata["vehicle"]
            if (wanted is not None and photo_id not in wanted
                    or photo_id in state["attempted_ids"]
                    or filters and series not in filters
                    or region_prefixes and not metadata["region_code"].startswith(tuple(region_prefixes))
                    or target_per_series and state["series_counts"][series] >= target_per_series
                    or max_per_vehicle and state["vehicle_counts"][vehicle] >= max_per_vehicle):
                skipped += 1
                continue
            if attempted >= limit:
                break
            try:
                if state["total_bytes"] >= budget_gb * 1024**3:
                    raise StopParsing("Достигнут лимит объёма набора")
                if shutil.disk_usage(self.out).free < 2 * 1024**3:
                    raise StopParsing("На диске осталось меньше 2 ГБ")
                attempted += 1
                state["attempted_ids"].add(photo_id)
                raw = network.get(metadata["image_url"], image=True)
                if state["total_bytes"] + len(raw) > budget_gb * 1024**3:
                    raise StopParsing("Достигнут лимит объёма набора")
                digest = hashlib.sha256(raw).hexdigest()
                invalid = self.db.execute('SELECT reason FROM invalid_image_hashes WHERE sha256=?', (digest,)).fetchone()
                if invalid:
                    with self.db:
                        self.db.execute("UPDATE photos SET status='invalid_image',error=? WHERE photo_id=?", (invalid['reason'], photo_id))
                    print(f"Пропущено {photo_id}: {invalid['reason']}", flush=True)
                    continue
                with Image.open(io.BytesIO(raw)) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                    width, height = image.size
                    if min(width, height) < min_side:
                        with self.db:
                            self.db.execute("UPDATE photos SET status='too_small',width=?,height=? WHERE photo_id=?", (width, height, photo_id))
                        too_small += 1
                        continue
                    phash = imagehash.phash(image)
                duplicate = state["exact"].get(digest)
                if duplicate is None:
                    hash_number = int(str(phash), 16)
                    duplicate = next((pid for pid, other in state["perceptual"] if (hash_number ^ other).bit_count() <= 4), None)
                if duplicate is not None:
                    with self.db:
                        self.db.execute("UPDATE photos SET status='duplicate',duplicate_of=?,sha256=?,phash=? WHERE photo_id=?", (duplicate, digest, str(phash), photo_id))
                    duplicates += 1
                    continue
                if not re.fullmatch(r"[А-ЯЁA-Z0-9]+", series):
                    raise ValueError("Неподдерживаемое имя серии")
                suffix = Path(urlsplit(metadata["image_url"]).path).suffix.lower()
                relative = f"images/{series}/{photo_id}{suffix}"
                destination = self.out / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                part = destination.with_suffix(destination.suffix + ".part")
                part.write_bytes(raw)
                part.replace(destination)
                with self.db:
                    self.db.execute("UPDATE photos SET status='saved',path=?,sha256=?,phash=?,width=?,height=?,error='' WHERE photo_id=?",
                                    (relative, digest, str(phash), width, height, photo_id))
                state["exact"][digest] = photo_id
                state["perceptual"].append((photo_id, int(str(phash), 16)))
                state["total_bytes"] += len(raw)
                state["series_counts"][series] += 1
                state["vehicle_counts"][vehicle] += 1
                downloaded += 1
                print(f"Сохранено {photo_id}: {series}, {width}x{height}, {metadata['author']}", flush=True)
            except (OSError, ValueError) as error:
                with self.db:
                    self.db.execute("UPDATE photos SET status='error',error=? WHERE photo_id=?", (f"{type(error).__name__}: {error}", photo_id))
                print(f"Фото {photo_id}: {error}", flush=True)
                errors += 1
        return dict(attempted=attempted, saved=downloaded, duplicates=duplicates, too_small=too_small, errors=errors, skipped=skipped)


def next_page(html, current):
    soup = BeautifulSoup(html, "html.parser")
    now = parse_qs(urlsplit(current).query)
    offset = int(now.get("FROM", [0])[0])
    fixed = {k: v for k, v in now.items() if k != "FROM"}
    candidates = []
    for anchor in soup.select("nav.pager a[href]"):
        try:
            url = safe_url(anchor["href"], current)
            parts = urlsplit(url)
            query = parse_qs(parts.query)
            new_offset = int(query.get("FROM", [0])[0])
        except (ValueError, TypeError):
            continue
        if {k: v for k, v in query.items() if k != "FROM"} == fixed and new_offset > offset:
            candidates.append((new_offset, url))
    return min(candidates)[1] if candidates else None


def run(args):
    dataset = Dataset(args.out)
    (dataset.out / "STOP").unlink(missing_ok=True)
    network = None
    try:
        if args.action == "import":
            files = []
            for path in args.pages:
                if path.is_dir():
                    files.extend(sorted(p for p in path.iterdir() if p.suffix.lower() in {".htm", ".html"}))
                elif path.is_file():
                    files.append(path)
                else:
                    raise FileNotFoundError(path)
            files = list(dict.fromkeys(p.resolve() for p in files))
            if not files:
                raise ValueError("В папке нет HTML-страниц")
            for file in files:
                rows = parse_html(file.read_bytes(), source=file.name, only_series=args.series)
                if not rows:
                    print(f"{file.name}: карточки не найдены; требуется HTML, сохранённый с сайта", flush=True)
                dataset.add(rows)
                print(f"{file.name}: найдено {len(rows)} карточек", flush=True)
        if args.action == "crawl":
            network = Network(dataset.out, args.direct, args.delay)
            url, seen = safe_url(args.url), set()
            for _ in range(args.max_pages):
                if not url or url in seen:
                    break
                seen.add(url)
                html = network.get(url)
                rows = parse_html(html, source=url, only_series=args.series)
                if not rows:
                    raise StopParsing("Карточки не найдены: проверьте страницу и структуру HTML")
                dataset.add(rows)
                print(f"Страница: {len(rows)} карточек; {url}", flush=True)
                url = next_page(html, url)
        if args.action == "download" or args.download:
            network = network or Network(dataset.out, args.direct, args.delay)
            dataset.download(network, args.limit, budget_gb=args.budget_gb)
        return 0
    finally:
        dataset.export()
        dataset.db.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Парсер фотографий «Паровоз ИС»")
    parser.add_argument("action", choices=["import", "crawl", "download", "status", "stop"])
    parser.add_argument("--pages", nargs="+", type=Path, help="Сохранённые HTML-файлы или папка")
    parser.add_argument("--url", help="Публичная страница; правила robots.txt проверяются автоматически")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--series", nargs="*", default=[], help="Точные серии: ЭД4М ЧС8; без фильтра — все найденные")
    parser.add_argument("--download", action="store_true", help="После импорта/сбора скачать оригиналы")
    parser.add_argument("--direct", action="store_true", help="Прямое соединение вместо системного прокси; TLS проверяется")
    parser.add_argument("--limit", type=int, default=100, help="Максимум попыток фото за запуск")
    parser.add_argument("--max-pages", type=int, default=5)
    parser.add_argument("--delay", type=float, default=2.0)
    parser.add_argument("--budget-gb", type=float, default=5)
    args = parser.parse_args(argv)
    if min(args.limit, args.max_pages, args.budget_gb) <= 0:
        parser.error("Лимиты должны быть положительными")
    dataset = Dataset(args.out)
    if args.action == "stop":
        (dataset.out / "STOP").touch()
        print("Запрошена остановка после текущего запроса")
        return 0
    if args.action == "status":
        dataset.export()
        return 0
    if args.action == "import" and not args.pages:
        parser.error("Для import укажите --pages FILE или --pages FOLDER")
    if args.action == "crawl" and not args.url:
        parser.error("Для crawl укажите --url")
    dataset.db.close()
    try:
        with process_lock(dataset.out):
            return run(args)
    except (StopParsing, KeyboardInterrupt) as error:
        print("ОСТАНОВЛЕНО:", str(error) or "пользователем", flush=True)
        return 3
    except Exception as error:
        print(f"ОШИБКА: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
