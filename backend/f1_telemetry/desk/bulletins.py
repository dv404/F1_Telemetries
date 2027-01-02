"""Accept only race grids from the official document feed with verifiable publication times."""

import io
import re
from datetime import UTC, datetime
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from pypdf import PdfReader

from .feeds import fetch, slug
from .store import calendar, read, save


def publication(title):
    match = re.search(r"Published on (\d{2}\.\d{2}\.\d{2} \d{2}:\d{2}) CE[S]?T", title)
    if not match:
        return None
    # FIA labels the Paris clock CET throughout the season.
    return (
        datetime.strptime(match[1], "%d.%m.%y %H:%M")
        .replace(tzinfo=ZoneInfo("Europe/Paris"))
        .astimezone(UTC)
    )


def read_grid(url):
    loc = urlsplit(url)
    if (
        loc.scheme != "https"
        or loc.netloc != "www.fia.com"
        or not loc.path.startswith("/system/files/decision-document/")
        or not loc.path.endswith(".pdf")
    ):
        raise ValueError("Unexpected document location")
    reader = PdfReader(io.BytesIO(fetch(url, binary=True)))
    if not 1 <= len(reader.pages) <= 5:
        raise ValueError("Unexpected grid document length")
    text = reader.pages[-1].extract_text()
    rows = {}
    for line in text.splitlines():
        match = re.match(r"^\s*(\d{1,2})\s+(\d{1,2})\s+(.+)", line)
        if match:
            pos = int(match[1])
            if pos in rows:
                raise ValueError("Duplicate grid row")
            rows[pos] = [int(match[2]), match[3][:64]]
    if len(rows) < 15 or max(rows) > 26:
        raise ValueError("Incomplete grid")
    return [rows[k] for k in sorted(rows)]


def match_grid(rows, seats):
    # Match independent of permanent numbers, which change for title holders.
    ids = []
    for _, text in rows:
        names = [d["id"] for d in seats if slug(d["name"]) in slug(text)]
        if len(names) != 1 or names[0] in ids:
            return []
        ids.append(names[0])
    if len(ids) < len(seats) - 4:
        return []
    return ids + sorted(d["id"] for d in seats if d["id"] not in ids)


def update_grid():
    now = datetime.now(UTC)
    for event in calendar():
        if abs((datetime.fromisoformat(event["date"]).date() - now.date()).days) > 1:
            continue
        doc = final_grid(read("FIA.json", []), event["date"], now)
        if not doc:
            continue
        cached = read("official.json", {})
        if cached.get("url") != doc["url"]:
            rows = read_grid(doc["url"])
            save(
                "official.json",
                {"date": event["date"], "url": doc["url"], "rows": rows},
            )
        return "FIA grid published"
    return "Awaiting starting grid"


def final_grid(docs, day, cutoff):
    valid = []
    for doc in docs:
        when = publication(doc["title"])
        if (
            when
            and when.date().isoformat() == day
            and when < cutoff
            and "Final Starting Grid" in doc["title"]
            and "Sprint" not in doc["title"]
        ):
            valid.append((when, doc))
    return max(valid, key=lambda v: v[0])[1] if valid else None
