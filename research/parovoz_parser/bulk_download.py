"""Bounded, resumable collection from Parovoz's public category pages."""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from bs4 import BeautifulSoup

from parovoz_parser import Dataset, Network, StopParsing, next_page, parse_html, process_lock, safe_url

HERE = Path(__file__).resolve().parent


def page_link(html, current, direction, last=False):
    """Use explicit pagination links, preserving the current path and filters."""
    if direction == "forward" and not last:
        return next_page(html, current)
    parts = urlsplit(current)
    query = parse_qs(parts.query)
    offset = int(query.get("FROM", [0])[0])
    fixed = {k: v for k, v in query.items() if k != "FROM"}
    choices = []
    for a in BeautifulSoup(html, "html.parser").select("nav.pager a[href]"):
        try:
            url = safe_url(a["href"], current)
            candidate = urlsplit(url)
            other = parse_qs(candidate.query)
            new_offset = int(other.get("FROM", [0])[0])
        except (TypeError, ValueError):
            continue
        if candidate.path != parts.path or {k: v for k, v in other.items() if k != "FROM"} != fixed:
            continue
        if last or new_offset < offset:
            choices.append((new_offset, url))
    if last:
        choices.append((offset, current))
    return max(choices)[1] if choices else None


def settings(path, max_pages=None, max_images=None):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    cfg["out"] = (path.parent / cfg["output"]).resolve()
    if max_pages is not None:
        cfg["max_pages_per_run"] = max_pages
    if max_images is not None:
        cfg["max_downloads_per_run"] = max_images
    for key in ("max_pages_per_run", "max_downloads_per_run", "batch_pages", "target_per_series", "max_per_vehicle", "min_side"):
        if not isinstance(cfg[key], int) or isinstance(cfg[key], bool) or cfg[key] <= 0:
            raise ValueError(f"{key}: требуется положительное целое число")
    for key in ("delay_seconds", "budget_gb"):
        if isinstance(cfg[key], bool) or not isinstance(cfg[key], (int, float)) or cfg[key] <= 0:
            raise ValueError(f"{key}: требуется положительное число")
    if cfg["direction"] not in {"backward", "forward"}:
        raise ValueError("direction: backward или forward")
    for key in ("series", "region_prefixes"):
        if not isinstance(cfg[key], list) or any(not isinstance(x, str) or not x for x in cfg[key]):
            raise ValueError(f"{key}: требуется список непустых строк")
    if not isinstance(cfg["direct"], bool):
        raise ValueError("direct: true или false")
    if not cfg["sources"]:
        raise ValueError("Не заданы sources")
    seen = set()
    for source in cfg["sources"]:
        source["url"] = safe_url(source["url"])
        if source["url"] in seen:
            raise ValueError("В sources повторяются URL")
        seen.add(source["url"])
    return cfg


class Tee:
    def __init__(self, terminal, file):
        self.terminal, self.file = terminal, file

    def write(self, value):
        self.terminal.write(value)
        self.file.write(value)
        self.file.flush()

    def flush(self):
        self.terminal.flush()
        self.file.flush()


class BulkJob:
    def __init__(self, cfg):
        self.cfg = cfg
        self.data = Dataset(cfg["out"])
        self.db = self.data.db
        self.db.execute("""CREATE TABLE IF NOT EXISTS crawl_sources (
            url TEXT PRIMARY KEY, name TEXT NOT NULL, direction TEXT NOT NULL,
            next_url TEXT, initialized INTEGER DEFAULT 0, pages INTEGER DEFAULT 0,
            finished INTEGER DEFAULT 0, total_on_site INTEGER DEFAULT 0)""")
        self.db.execute("CREATE TABLE IF NOT EXISTS bulk_meta (key TEXT PRIMARY KEY, value TEXT)")
        for source in cfg["sources"]:
            old = self.db.execute("SELECT direction FROM crawl_sources WHERE url=?", (source["url"],)).fetchone()
            if old and old["direction"] != cfg["direction"]:
                raise ValueError("Для изменения direction используйте новый output: сохранена позиция прежнего обхода")
            self.db.execute("""INSERT INTO crawl_sources(url,name,direction,next_url) VALUES(?,?,?,?)
                ON CONFLICT(url) DO UPDATE SET name=excluded.name""",
                (source["url"], source["name"], cfg["direction"], source["url"]))
        self.db.commit()

    def active_sources(self):
        urls = {s["url"] for s in self.cfg["sources"]}
        return [dict(r) for r in self.db.execute("SELECT * FROM crawl_sources ORDER BY pages,rowid") if r["url"] in urls]

    def save_run(self, run):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO bulk_meta(key,value) VALUES('last_run',?)",
                            (json.dumps(run, ensure_ascii=False),))

    def report(self):
        rows = self.db.execute("SELECT metadata,selection,status FROM photos").fetchall()
        saved = [json.loads(r["metadata"]) for r in rows if r["status"] == "saved"]
        counts = Counter(r["series"] for r in saved)
        last = self.db.execute("SELECT value FROM bulk_meta WHERE key='last_run'").fetchone()
        return dict(total=len(rows), saved=len(saved), saved_per_series=dict(counts),
                    series_at_target=sum(n >= self.cfg["target_per_series"] for n in counts.values()),
                    pending_candidates=sum(r["selection"] == "candidate" and r["status"] in {"pending", "error"} for r in rows),
                    filters=dict(region_prefixes=self.cfg["region_prefixes"], series=self.cfg["series"]),
                    limits={key: self.cfg[key] for key in ("max_pages_per_run", "max_downloads_per_run", "target_per_series", "max_per_vehicle", "budget_gb")},
                    sources=self.active_sources(), last_run=json.loads(last["value"]) if last else None)

    def fetch_page(self, network):
        source = next((s for s in self.active_sources() if not s["finished"]), None)
        if source is None:
            return False
        url = source["next_url"]
        html = network.get(url)
        soup = BeautifulSoup(html, "html.parser")
        pager = soup.select_one("nav.pager")
        total = int(pager.get("data-total", 0)) if pager else 0
        rows = parse_html(html, source=url)
        if not rows and not (pager and total == 0):
            raise StopParsing("Карточки не найдены; позиция не изменена: " + url)
        # Bootstrap from the explicit final-page link, then follow previous links.
        following = page_link(html, url, self.cfg["direction"], last=True) if not source["initialized"] and self.cfg["direction"] == "backward" else url
        bootstrap = following != url
        if not bootstrap:
            self.data.add(rows)
            following = page_link(html, url, self.cfg["direction"])
        with self.db:
            self.db.execute("""UPDATE crawl_sources SET next_url=?,initialized=1,pages=pages+1,
                finished=?,total_on_site=? WHERE url=?""", (following, int(following is None), total, source["url"]))
        print(f"{source['name']}: {'переход к последней странице' if bootstrap else str(len(rows)) + ' карточек'}; {url}", flush=True)
        return True

    def run(self, network_factory=Network):
        cfg = self.cfg
        (self.data.out / "STOP").unlink(missing_ok=True)
        run = dict(started_at=datetime.now(timezone.utc).isoformat(), pages=0, attempted=0, saved=0, reason="running",
                   limits=dict(pages=cfg["max_pages_per_run"], downloads=cfg["max_downloads_per_run"]))
        started_saved = self.db.execute("SELECT COUNT(*) FROM photos WHERE status='saved'").fetchone()[0]
        self.save_run(run)
        try:
            state = self.data.prepare_download()
            if state["total_bytes"] >= cfg["budget_gb"] * 1024**3:
                raise StopParsing("Достигнут лимит объёма набора")
            network = network_factory(self.data.out, cfg["direct"], cfg["delay_seconds"])
            while True:
                if (self.data.out / "STOP").exists():
                    raise StopParsing("Остановка запрошена файлом STOP")
                # Export and update the run summary at least every 50 attempts.
                batch_limit = min(50, cfg["max_downloads_per_run"] - run["attempted"])
                result = self.data.download(network, limit=batch_limit,
                    min_side=cfg["min_side"], budget_gb=cfg["budget_gb"], state=state,
                    target_per_series=cfg["target_per_series"], max_per_vehicle=cfg["max_per_vehicle"],
                    only_series=cfg["series"], region_prefixes=cfg["region_prefixes"])
                run["attempted"] += result["attempted"]
                run["saved"] += result["saved"]
                self.save_run(run)
                self.data.export()
                print(f"За запуск: страниц {run['pages']}/{cfg['max_pages_per_run']}, попыток фото {run['attempted']}/{cfg['max_downloads_per_run']}, сохранено {run['saved']}", flush=True)
                if run["attempted"] >= cfg["max_downloads_per_run"]:
                    run["reason"] = "download_limit"
                    break
                if run["pages"] >= cfg["max_pages_per_run"]:
                    if result["attempted"] >= batch_limit:
                        continue
                    run["reason"] = "page_limit"
                    break
                fetched = 0
                for _ in range(min(cfg["batch_pages"], cfg["max_pages_per_run"] - run["pages"])):
                    if not self.fetch_page(network):
                        break
                    run["pages"] += 1
                    fetched += 1
                    self.save_run(run)
                if not fetched:
                    if result["attempted"] >= batch_limit:
                        continue
                    run["reason"] = "sources_exhausted"
                    break
            return run
        except BaseException as error:
            run["reason"] = str(error) or type(error).__name__
            raise
        finally:
            run["finished_at"] = datetime.now(timezone.utc).isoformat()
            # A network stop can interrupt download() before it returns its counters.
            if 'state' in locals():
                run["attempted"] = len(state["attempted_ids"])
                total_saved = self.db.execute("SELECT COUNT(*) FROM photos WHERE status='saved'").fetchone()[0]
                run["saved"] = total_saved - started_saved
                run["saved_total"] = total_saved
            self.save_run(run)
            self.data.export()
            report = self.report()
            (self.data.out / "bulk_status.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Массовая загрузка фотографий поездов с продолжением")
    parser.add_argument("action", choices=["run", "status", "stop"])
    parser.add_argument("--config", type=Path, default=HERE / "download_config.json")
    parser.add_argument("--max-pages", type=int, help="Лимит страниц только для этого запуска")
    parser.add_argument("--max-images", type=int, help="Лимит попыток фотографий только для этого запуска")
    args = parser.parse_args(argv)
    job = None
    try:
        cfg = settings(args.config, args.max_pages, args.max_images)
        cfg["out"].mkdir(parents=True, exist_ok=True)
        if args.action == "stop":
            (cfg["out"] / "STOP").touch()
            print("Запрошена остановка после текущего запроса")
            return 0
        if args.action == "status":
            job = BulkJob(cfg)
            report = job.report()
            try:
                with process_lock(cfg["out"]):
                    report["running"] = False
            except StopParsing:
                report["running"] = True
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        with process_lock(cfg["out"]):
            logs = cfg["out"] / "logs"
            logs.mkdir(exist_ok=True)
            log = logs / (datetime.now().strftime("%Y%m%d_%H%M%S") + ".log")
            with log.open("a", encoding="utf-8") as handle, contextlib.redirect_stdout(Tee(sys.stdout, handle)), contextlib.redirect_stderr(Tee(sys.stderr, handle)):
                print(f"Загрузка: {cfg['out']}\nЖурнал: {log}", flush=True)
                job = BulkJob(cfg)
                result = job.run()
                print("Завершено:", json.dumps(result, ensure_ascii=False), flush=True)
        return 0
    except (StopParsing, KeyboardInterrupt) as error:
        print("ОСТАНОВЛЕНО:", str(error) or "пользователем", flush=True)
        return 3
    except Exception as error:
        print(f"ОШИБКА: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return 1
    finally:
        if job:
            job.db.close()


if __name__ == "__main__":
    raise SystemExit(main())
