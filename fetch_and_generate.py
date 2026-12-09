#!/usr/bin/env python3
"""
News2Notes Daily Current Affairs Pipeline (v2: AI editor + fact check, no human review)
---------------------------------------------------------------------------------------
1. Fetch exam-relevant RSS feeds (RBI, The Hindu, PIB, NewsOnAir, Indian Express).
2. Drop already-seen links, junk keywords and stale items.
3. AI EDITOR: one Gemini call scores every candidate 0-10 for exam value, assigns an
   exam level (ADVANCED / INTERMEDIATE / BASIC), subject and a topic key for duplicates.
4. SELECT: score >= MIN_SCORE, one story per topic, max 3 per source, max 3 per subject,
   at most MAX_CARDS. Slow news day -> fewer cards, never filler.
5. WRITE: Gemini turns each pick into a bilingual (EN + HI) card with an MCQ.
6. FACT CHECK: a second Gemini call compares each card with its source; doubtful cards
   are dropped.
7. Update public/latest.json, public/archive/YYYY-MM.json, public/manifest.json and
   data/seen_urls.json.

Usage:
  python3 fetch_and_generate.py --dry-run          # fetch + prefilter only, no API key needed
  python3 fetch_and_generate.py --max-cards 10     # full run (needs GEMINI_API_KEY)
"""

import argparse
import datetime
import email.utils
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "feeds_config.json"
SEEN_PATH = ROOT / "data" / "seen_urls.json"
LATEST_PATH = ROOT / "public" / "latest.json"
MANIFEST_PATH = ROOT / "public" / "manifest.json"
ARCHIVE_DIR = ROOT / "public" / "archive"
DRY_RUN_OUT = ROOT / "data" / "dry_run_candidates.json"
EDITOR_LOG = ROOT / "data" / "last_editor_report.json"

FEED_URL_DEFAULT = "https://kishaniglesias1-ai.github.io/news2notes-feed/latest.json"
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)
IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))

VALID_EXAMS = {"UPSC", "STATE_PCS", "SSC", "BANKING", "RAILWAYS", "DEFENCE", "CUET"}
VALID_LEVELS = {"ADVANCED", "INTERMEDIATE", "BASIC"}
SUBJECTS = [
    "Polity & Governance", "Economy & Banking", "Science & Tech", "International Relations",
    "Environment & Ecology", "Defence & Security", "Awards & Sports", "National Affairs",
    "Indices & Reports",
]

MIN_SCORE = 7
MAX_PER_SOURCE = 3
MAX_PER_SUBJECT = 3
MAX_AGE_DAYS = 3
MAX_CANDIDATES_FOR_EDITOR = 150
EDITOR_BATCH = 30
MIN_SECONDS_BETWEEN_CALLS = 7  # stay under the free-tier requests-per-minute limit
SAME_STORY_SIMILARITY = 0.45
LATEST_CAP = 150

FALLBACK_MODELS = ["gemini-3.6-flash", "gemini-flash-latest", "gemini-3.5-flash-lite"]

# ---------------------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------------------

EDITOR_PROMPT = """You are the chief current-affairs editor of News2Notes, an app for Indian competitive-exam aspirants
(UPSC, State PCS, SSC, Banking, Railways, Defence, CUET). Below are today's raw news items as a JSON list.

Score EVERY item from 0 to 10 for how likely it is to be asked in these exams.

HIGH (8-10): new government schemes/policies/laws/bills, constitutional or Supreme Court matters, RBI monetary policy
decisions (repo rate etc.), major appointments (heads of constitutional bodies, armed forces, RBI, international bodies),
national/international indices and reports with India's rank, ISRO/DRDO/science milestones, defence exercises and
acquisitions, bilateral/multilateral summits and agreements, awards (Padma, Nobel, Bharat Ratna, national awards),
major sports events/titles, environment (COP, new Ramsar sites, protected areas, species), GI tags, firsts and records.
MEDIUM (5-7): useful but secondary national news, state-level schemes, economic data releases.
LOW (0-4): routine notices (T-bill/bond auction results, individual co-operative bank penalties or direction extensions,
tenders, circulars without policy change), crime, accidents, political statements/rallies/allegations, opinion pieces,
entertainment, local city news, stock market moves, weather.

Also assign:
- "level": the exam tier this item suits best:
    "ADVANCED"     = analytical/policy depth for UPSC & State PCS
    "INTERMEDIATE" = economy/banking/awareness depth for Banking exams & CUET
    "BASIC"        = one-line factual GK for SSC, Railways & Defence
- "subject": one of %s
- "exams": 1-4 of ["UPSC","STATE_PCS","SSC","BANKING","RAILWAYS","DEFENCE","CUET"]
- "topic_key": a short lowercase slug naming the underlying event, IDENTICAL for items about the same event or the
  same kind of routine notice (e.g. all co-op bank direction extensions -> "rbi-coop-bank-directions").

Return ONLY JSON: {"items": [{"i": <number>, "score": <0-10>, "level": "...", "subject": "...", "exams": [...],
"topic_key": "...", "why": "<max 12 words>"}]}
Include every item exactly once.

ITEMS:
%s"""

CARD_PROMPT = """You are the senior current-affairs editor for News2Notes, an Indian competitive-exam preparation app.

Convert the news item below into ONE bilingual (English + Hindi) ExamCard JSON object.
Target level: {level} ({level_hint}).

RULES:
1. English "headline": <= 12 words, crisp and factual.
2. English "bullets": exactly 3 short bullets totalling 45-65 words. Use ONLY facts present in the source
   (figures, dates, ministries, institutions). Never invent facts. If the source is thin, keep bullets general
   rather than guessing numbers.
3. English "static_gk": 1-2 sentences linking the news to stable syllabus facts (Constitutional Article,
   HQ/establishment year, Act year, etc.). Only well-established facts.
4. Hindi ("hi"): natural, accurate Hindi with standard competitive-exam terms (e.g. संविधान संशोधन, मौद्रिक नीति,
   रक्षा अनुसंधान). Not a word-for-word translation. "bullets" must have 3 items.
5. "mcq": one fresh 4-option exam-grade MCQ matching the target level, "correct_index" 0..3, same in "en" and "hi",
   with a 1-2 sentence "explanation". Exactly one option must be correct.
6. "importance": "HIGH", "MEDIUM" or "LOW".

SOURCE ITEM:
- Source Name: {source_name}
- Source URL: {url}
- Published Date: {published_date}
- Title: {title}
- Summary: {summary}

Return ONLY valid JSON in exactly this structure:
{{
  "importance": "HIGH",
  "content": {{
    "en": {{"headline": "...", "bullets": ["...", "...", "..."], "static_gk": "..."}},
    "hi": {{"headline": "...", "bullets": ["...", "...", "..."], "static_gk": "..."}}
  }},
  "mcq": {{
    "difficulty": "MEDIUM",
    "target_exam": "UPSC",
    "en": {{"question": "...", "options": ["...", "...", "...", "..."], "correct_index": 0, "explanation": "..."}},
    "hi": {{"question": "...", "options": ["...", "...", "...", "..."], "correct_index": 0, "explanation": "..."}}
  }}
}}"""

CHECK_PROMPT = """You are a strict fact-checker for an exam-preparation app. Students will memorise this card, so errors
are costly.

SOURCE (the only ground truth for news facts):
Title: {title}
Summary: {summary}

CARD (English part):
{card}

Check:
1. Every number, date, name and organisation in the headline and bullets is supported by the SOURCE
   (paraphrase is fine; facts absent from the source are NOT supported).
2. The static GK line is a well-established, correct fact.
3. The MCQ has exactly one correct option, the marked option is that correct one, and the explanation agrees.

Return ONLY JSON: {{"ok": true/false, "problems": ["<short description>", ...]}}
Set "ok" to false if ANY check fails."""

LEVEL_HINTS = {
    "ADVANCED": "UPSC & State PCS: explain significance, link to policy/constitution",
    "INTERMEDIATE": "Banking & CUET: precise economic/awareness facts",
    "BASIC": "SSC, Railways & Defence: simple one-line facts, who/what/where",
}

# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------


def log(msg: str) -> None:
    print(msg, flush=True)


def clean_text(raw: str) -> str:
    text = html.unescape(raw or "")
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def http_get(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers={
        "User-Agent": BROWSER_UA,
        "Accept": "application/rss+xml, application/xml, text/xml, */*",
        "Accept-Language": "en-IN,en;q=0.9",
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def parse_date(raw: str) -> datetime.datetime | None:
    if not raw:
        return None
    try:
        dt = email.utils.parsedate_to_datetime(raw)
    except Exception:
        try:
            dt = datetime.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except Exception:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt


def parse_feed(xml_bytes: bytes, source_name: str, priority: int) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    root = ET.fromstring(xml_bytes)
    for item in root.findall(".//item"):
        title = clean_text(item.findtext("title") or "")
        link = (item.findtext("link") or "").strip()
        if title and link:
            items.append({
                "source_name": source_name, "priority": priority, "title": title, "url": link,
                "summary": clean_text(item.findtext("description") or "")[:900],
                "pub_raw": clean_text(item.findtext("pubDate") or ""),
            })
    if not items:
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        for entry in root.findall(".//atom:entry", ns):
            title = clean_text(entry.findtext("atom:title", default="", namespaces=ns))
            link_el = entry.find("atom:link", ns)
            link = (link_el.attrib.get("href", "") if link_el is not None else "").strip()
            if title and link:
                items.append({
                    "source_name": source_name, "priority": priority, "title": title, "url": link,
                    "summary": clean_text(entry.findtext("atom:summary", default="", namespaces=ns))[:900],
                    "pub_raw": clean_text(entry.findtext("atom:updated", default="", namespaces=ns)),
                })
    return items


class Gemini:
    """Small Gemini REST client with retries and model fallback."""

    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.models = [model] + [m for m in FALLBACK_MODELS if m != model]
        self.calls = 0
        self._last_call = 0.0

    def _post(self, model: str, prompt: str) -> dict[str, Any]:
        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def json(self, prompt: str) -> Any:
        last_err: Exception | None = None
        while self.models:
            model = self.models[0]
            for attempt in range(4):
                try:
                    gap = time.time() - self._last_call
                    if gap < MIN_SECONDS_BETWEEN_CALLS:
                        time.sleep(MIN_SECONDS_BETWEEN_CALLS - gap)
                    self._last_call = time.time()
                    self.calls += 1
                    data = self._post(model, prompt)
                    parts = data["candidates"][0]["content"]["parts"]
                    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                    text = text.strip()
                    fence = chr(96) * 3
                    if text.startswith(fence):
                        text = text.strip(chr(96)).strip()
                        if text.lower().startswith("json"):
                            text = text[4:].strip()
                    return json.loads(text)
                except urllib.error.HTTPError as e:
                    last_err = e
                    if e.code == 404:
                        log(f"[GEMINI] model '{model}' not available, trying next")
                        break
                    if e.code in (429, 500, 502, 503, 504):
                        wait = 20 * (attempt + 1)
                        log(f"[GEMINI] {model}: HTTP {e.code}, retrying in {wait}s")
                        time.sleep(wait)
                        continue
                    raise
                except (TimeoutError, urllib.error.URLError, ConnectionError, OSError) as e:
                    last_err = e
                    wait = 20 * (attempt + 1)
                    log(f"[GEMINI] {model}: network/timeout ({type(e).__name__}), retrying in {wait}s")
                    time.sleep(wait)
                    continue
                except (json.JSONDecodeError, KeyError, IndexError) as e:
                    last_err = e
                    log(f"[GEMINI] {model}: unreadable reply ({type(e).__name__}), retrying")
                    time.sleep(3)
                    continue
            log(f"[GEMINI] giving up on '{model}', switching to backup model")
            self.models.pop(0)
        raise RuntimeError(f"No working Gemini model: {last_err}")


STOPWORDS = {"the", "a", "an", "of", "to", "in", "on", "for", "and", "with", "by", "at", "as", "is", "its",
             "from", "after", "over", "into", "be", "will", "has", "have", "are", "was", "were", "crore", "lakh"}


def headline_words(title: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", title.lower().replace("\u20b9", " "))
    return {w for w in words if w not in STOPWORDS and len(w) > 1}


def same_story(a: set[str], b: set[str]) -> bool:
    if not a or not b:
        return False
    return len(a & b) / len(a | b) >= SAME_STORY_SIMILARITY


def validate_card(body: dict[str, Any]) -> bool:
    try:
        en, hi = body["content"]["en"], body["content"]["hi"]
        assert len(en["headline"]) > 4 and len(hi["headline"]) > 4
        assert len(en["bullets"]) == 3 and len(hi["bullets"]) == 3
        assert all(len(b) > 8 for b in en["bullets"] + hi["bullets"])
        assert len(en["static_gk"]) > 8 and len(hi["static_gk"]) > 8
        me, mh = body["mcq"]["en"], body["mcq"]["hi"]
        assert len(me["options"]) == 4 and len(mh["options"]) == 4
        assert len({o.strip().lower() for o in me["options"]}) == 4
        assert me["correct_index"] in (0, 1, 2, 3) and mh["correct_index"] == me["correct_index"]
        assert len(me["question"]) > 10 and len(me["explanation"]) > 10
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="News2Notes daily RSS-to-cards pipeline")
    parser.add_argument("--max-cards", type=int, default=10)
    parser.add_argument("--min-score", type=int, default=MIN_SCORE)
    parser.add_argument("--model", default=os.environ.get("GEMINI_MODEL", FALLBACK_MODELS[0]))
    parser.add_argument("--dry-run", action="store_true", help="Fetch and prefilter only, no Gemini calls")
    args = parser.parse_args()

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    seen_urls: set[str] = set(json.loads(SEEN_PATH.read_text(encoding="utf-8"))) if SEEN_PATH.exists() else set()
    exclude_kw = [k.lower() for k in config.get("exclude_keywords", [])]
    now = datetime.datetime.now(datetime.timezone.utc)

    # 1. Fetch
    raw_items: list[dict[str, Any]] = []
    for feed in config["feeds"]:
        try:
            parsed = parse_feed(http_get(feed["url"]), feed["name"], feed.get("priority", 1))
            log(f"[RSS] {feed['name']}: {len(parsed)} items")
            raw_items.extend(parsed)
        except Exception as e:
            log(f"[RSS WARN] {feed['name']} failed: {e}")

    # 2. Prefilter
    candidates: list[dict[str, Any]] = []
    urls_in_run: set[str] = set()
    titles_in_run: set[str] = set()
    for it in raw_items:
        url, title_key = it["url"], re.sub(r"\W+", " ", it["title"].lower()).strip()
        if url in seen_urls or url in urls_in_run or title_key in titles_in_run or len(it["title"]) < 15:
            continue
        blob = f"{it['title']} {it['summary']}".lower()
        if any(k in blob for k in exclude_kw):
            continue
        pub = parse_date(it["pub_raw"])
        if pub and (now - pub).days > MAX_AGE_DAYS:
            continue
        urls_in_run.add(url)
        titles_in_run.add(title_key)
        candidates.append(it)
    candidates.sort(key=lambda x: x["priority"], reverse=True)
    candidates = candidates[:MAX_CANDIDATES_FOR_EDITOR]
    log(f"[FILTER] {len(candidates)} fresh candidates after prefilter")

    if args.dry_run:
        DRY_RUN_OUT.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"[DRY RUN] saved candidates to {DRY_RUN_OUT}")
        return 0
    if not candidates:
        log("[DONE] Nothing new to evaluate today.")
        return 0

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        log("ERROR: GEMINI_API_KEY is not set.")
        return 1
    gemini = Gemini(api_key, args.model)

    # 3. AI editor
    listing = [{"i": i, "source": c["source_name"], "title": c["title"], "summary": c["summary"][:250]}
               for i, c in enumerate(candidates)]
    verdicts: list[dict[str, Any]] = []
    for start in range(0, len(listing), EDITOR_BATCH):
        batch = listing[start:start + EDITOR_BATCH]
        try:
            reply = gemini.json(EDITOR_PROMPT % (json.dumps(SUBJECTS), json.dumps(batch, ensure_ascii=False)))
            reply = reply.get("items", []) if isinstance(reply, dict) else reply
            verdicts.extend(v for v in reply if isinstance(v, dict))
            log(f"[EDITOR] batch {start // EDITOR_BATCH + 1}: scored {len(reply)} items")
        except Exception as e:
            log(f"[EDITOR WARN] batch starting at {start} failed: {e}")
    if not verdicts:
        log("ERROR: the AI editor could not score any items (Gemini unavailable). Nothing published.")
        return 1
    scored: list[dict[str, Any]] = []
    for v in verdicts:
        try:
            idx = int(v["i"])
            if not 0 <= idx < len(candidates):
                continue
            c = dict(candidates[idx])
            c["score"] = float(v.get("score", 0))
            c["level"] = str(v.get("level", "")).upper()
            c["level"] = c["level"] if c["level"] in VALID_LEVELS else "BASIC"
            c["subject"] = v.get("subject") if v.get("subject") in SUBJECTS else "National Affairs"
            c["exams"] = [e for e in v.get("exams", []) if e in VALID_EXAMS] or ["SSC"]
            c["topic_key"] = str(v.get("topic_key") or f"item-{idx}").lower()
            c["why"] = v.get("why", "")
            scored.append(c)
        except Exception:
            continue
    log(f"[EDITOR] scored {len(scored)}/{len(candidates)} items")

    # 4. Select with diversity limits
    scored.sort(key=lambda x: (x["score"], x["priority"]), reverse=True)
    picks: list[dict[str, Any]] = []
    used_topics: set[str] = set()
    used_words: list[set[str]] = []
    per_source: dict[str, int] = {}
    per_subject: dict[str, int] = {}
    for c in scored:
        if c["score"] < args.min_score:
            break
        if c["topic_key"] in used_topics:
            continue
        words = headline_words(c["title"])
        if any(same_story(words, w) for w in used_words):
            log(f"[DUP] same story as an earlier pick: {c['title'][:70]}")
            continue
        if per_source.get(c["source_name"], 0) >= MAX_PER_SOURCE:
            continue
        if per_subject.get(c["subject"], 0) >= MAX_PER_SUBJECT:
            continue
        picks.append(c)
        used_words.append(words)
        used_topics.add(c["topic_key"])
        per_source[c["source_name"]] = per_source.get(c["source_name"], 0) + 1
        per_subject[c["subject"]] = per_subject.get(c["subject"], 0) + 1
        if len(picks) >= args.max_cards:
            break
    for c in picks:
        log(f"[PICK] {c['score']:.0f}/10 {c['level']:<12} {c['subject']:<24} {c['title'][:70]}")
    log(f"[SELECT] {len(picks)} items passed (min score {args.min_score})")

    # Everything the editor looked at is now "seen", so it is not re-scored tomorrow.
    for c in scored:
        seen_urls.add(c["url"])

    # 5 + 6. Write cards and fact-check them
    today_iso = datetime.datetime.now(IST).strftime("%Y-%m-%d")
    month_key = today_iso[:7]
    dataset = json.loads(LATEST_PATH.read_text(encoding="utf-8")) if LATEST_PATH.exists() else {"cards": []}
    existing_cards: list[dict[str, Any]] = dataset.get("cards", [])
    next_serial = max((c.get("serial_no", 0) for c in existing_cards), default=0) + 1

    new_cards: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for item in picks:
        try:
            body = gemini.json(CARD_PROMPT.format(
                level=item["level"], level_hint=LEVEL_HINTS[item["level"]],
                source_name=item["source_name"], url=item["url"], published_date=today_iso,
                title=item["title"], summary=item["summary"] or item["title"],
            ))
            if not validate_card(body):
                rejected.append({"title": item["title"], "reason": "format check failed"})
                log(f"[SKIP] format check failed: {item['title'][:60]}")
                continue
            check = gemini.json(CHECK_PROMPT.format(
                title=item["title"], summary=item["summary"] or item["title"],
                card=json.dumps({"content": body["content"]["en"], "mcq": body["mcq"]["en"]}, ensure_ascii=False),
            ))
            if not check.get("ok", False):
                rejected.append({"title": item["title"], "reason": "fact check", "problems": check.get("problems", [])})
                log(f"[SKIP] fact check failed: {item['title'][:60]} -> {check.get('problems')}")
                continue
            card = {
                "serial_no": next_serial,
                "id": f"n2n-{today_iso}-{next_serial:04d}",
                "published_date": today_iso,
                "revision_bucket": "DAILY",
                "exams": item["exams"],
                "subject": item["subject"],
                "importance": body.get("importance", "MEDIUM") if body.get("importance") in ("HIGH", "MEDIUM", "LOW") else "MEDIUM",
                "level": item["level"],
                "ai_score": item["score"],
                "source": {"name": item["source_name"], "url": item["url"]},
                "content": body["content"],
                "mcq": body["mcq"],
            }
            new_cards.append(card)
            next_serial += 1
            log(f"[OK] {card['id']} [{card['level']}] {card['content']['en']['headline']}")
        except Exception as e:
            rejected.append({"title": item["title"], "reason": f"error: {e}"})
            log(f"[GEMINI WARN] failed on '{item['title'][:50]}': {e}")

    EDITOR_LOG.write_text(json.dumps({
        "run_at": datetime.datetime.now(IST).isoformat(timespec="seconds"),
        "candidates": len(candidates), "picked": len(picks), "published": len(new_cards),
        "gemini_calls": gemini.calls,
        "top_scored": [{"score": c["score"], "level": c["level"], "source": c["source_name"],
                        "title": c["title"], "why": c["why"]} for c in scored[:25]],
        "rejected": rejected,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    SEEN_PATH.write_text(json.dumps(sorted(seen_urls), ensure_ascii=False, indent=2), encoding="utf-8")

    if not new_cards:
        log("[DONE] No card passed all checks today. Feed unchanged.")
        return 0

    # 7. Publish files
    merged = (new_cards + existing_cards)[:LATEST_CAP]
    LATEST_PATH.write_text(json.dumps({
        "schema_version": "1.1", "month": month_key, "total_cards": len(merged), "cards": merged,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = ARCHIVE_DIR / f"{month_key}.json"
    archived = json.loads(archive_path.read_text(encoding="utf-8")).get("cards", []) if archive_path.exists() else []
    archive_cards = new_cards + archived
    archive_path.write_text(json.dumps({
        "schema_version": "1.1", "month": month_key, "total_cards": len(archive_cards), "cards": archive_cards,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    old_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {}
    MANIFEST_PATH.write_text(json.dumps({
        "version": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generated_at": datetime.datetime.now(IST).isoformat(timespec="seconds"),
        "feed_url": old_manifest.get("feed_url", FEED_URL_DEFAULT),
        "total_cards": len(merged),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    log(f"[SUCCESS] Published {len(new_cards)} cards. Feed now has {len(merged)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
