#!/usr/bin/env python3
"""
News2Notes Daily Current Affairs Pipeline
----------------------------------------
1. Fetches Indian exam-relevant RSS feeds (PIB, RBI, NewsOnAir, The Hindu, Indian Express).
2. Deduplicates against data/seen_urls.json and ranks items for UPSC/SSC/Banking/Defence relevance.
3. Calls Gemini API (GEMINI_API_KEY) with strict JSON schema to produce bilingual EN+HI ExamCards.
4. Validates every card and updates public/latest.json, public/archive/YYYY-MM.json, and public/manifest.json.

Usage:
  python3 fetch_and_generate.py --dry-run                # Test RSS fetch & ranking without API key
  python3 fetch_and_generate.py --max-cards 10           # Generate & merge up to 10 new cards
"""

import argparse
import datetime
import html
import json
import os
import re
import sys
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

USER_AGENT = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
VALID_EXAMS = {"UPSC", "STATE_PCS", "SSC", "BANKING", "RAILWAYS", "DEFENCE", "CUET"}

GEMINI_PROMPT_TEMPLATE = """You are the senior current-affairs editor for News2Notes, an Indian competitive-exam preparation app (UPSC, State PCS, SSC, Banking, Railways, Defence, CUET).

Convert the following verified news item into ONE bilingual (English + Hindi) ExamCard JSON object.

RULES:
1. English `headline`: <= 12 words, crisp and factual.
2. English `bullets`: exactly 3 short bullets totaling 45-65 words. Include exact figures, dates, ministries, or institutions from the source. Never invent facts not present in the source.
3. English `static_gk`: 1-2 sentences linking this news to static syllabus facts (e.g., Constitutional Article, HQ/establishment year of RBI/ISRO, Act year).
4. Hindi (`hi`): natural, accurate Hindi using standard Indian competitive-exam terminology (e.g., संविधान संशोधन, मौद्रिक नीति, रक्षा अनुसंधान), NOT awkward literal translation. `bullets` must have 3 items.
5. `exams`: pick 1 to 4 relevant tags from ["UPSC", "STATE_PCS", "SSC", "BANKING", "RAILWAYS", "DEFENCE", "CUET"].
6. `subject`: pick one of "Polity & Governance", "Economy & Banking", "Science & Tech", "International Relations", "Environment & Ecology", "Defence & Security", "Awards & Sports", "National Affairs", "Indices & Reports".
7. `importance`: "HIGH", "MEDIUM", or "LOW".
8. `mcq`: create a fresh, exam-grade 4-option MCQ (`correct_index` 0..3) in both `en` and `hi` with a concise 1-2 sentence `explanation`.

SOURCE ITEM:
- Source Name: {source_name}
- Source URL: {url}
- Published Date: {published_date}
- Title: {title}
- Summary: {summary}

Return ONLY valid JSON matching this exact structure:
{{
  "exams": ["UPSC", "SSC"],
  "subject": "Economy & Banking",
  "importance": "HIGH",
  "content": {{
    "en": {{
      "headline": "...",
      "bullets": ["...", "...", "..."],
      "static_gk": "..."
    }},
    "hi": {{
      "headline": "...",
      "bullets": ["...", "...", "..."],
      "static_gk": "..."
    }}
  }},
  "mcq": {{
    "difficulty": "MEDIUM",
    "target_exam": "UPSC",
    "en": {{
      "question": "...",
      "options": ["...", "...", "...", "..."],
      "correct_index": 0,
      "explanation": "..."
    }},
    "hi": {{
      "question": "...",
      "options": ["...", "...", "...", "..."],
      "correct_index": 0,
      "explanation": "..."
    }}
  }}
}}"""


def clean_text(raw: str) -> str:
    text = html.unescape(raw or "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def http_get(url: str, timeout: int = 15) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def parse_rss_items(xml_bytes: bytes, source_name: str, priority: int) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    root = ET.fromstring(xml_bytes)

    # Support both RSS 2.0 (<item>) and Atom (<entry>)
    for item in root.findall(".//item"):
        title = clean_text(item.findtext("title") or "")
        link = (item.findtext("link") or "").strip()
        desc = clean_text(item.findtext("description") or "")
        pub = clean_text(item.findtext("pubDate") or "")
        if title and link:
            items.append({
                "source_name": source_name,
                "priority": priority,
                "title": title,
                "url": link,
                "summary": desc[:900],
                "pub_raw": pub,
            })

    if not items:
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        for entry in root.findall(".//atom:entry", ns):
            title = clean_text(entry.findtext("atom:title", default="", namespaces=ns))
            link_el = entry.find("atom:link", ns)
            link = (link_el.attrib.get("href", "") if link_el is not None else "").strip()
            desc = clean_text(entry.findtext("atom:summary", default="", namespaces=ns))
            pub = clean_text(entry.findtext("atom:updated", default="", namespaces=ns))
            if title and link:
                items.append({
                    "source_name": source_name,
                    "priority": priority,
                    "title": title,
                    "url": link,
                    "summary": desc[:900],
                    "pub_raw": pub,
                })
    return items


def score_item(item: dict[str, Any], include_kw: list[str], exclude_kw: list[str]) -> int:
    blob = f"{item['title']} {item['summary']}".lower()
    if any(bad in blob for bad in exclude_kw):
        return -100
    hits = sum(1 for kw in include_kw if kw in blob)
    return item["priority"] * 2 + hits


def call_gemini(prompt: str, api_key: str, model: str) -> dict[str, Any]:
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json"
        }
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(raw_text)


def validate_generated(card_body: dict[str, Any]) -> bool:
    try:
        en = card_body["content"]["en"]
        hi = card_body["content"]["hi"]
        assert len(en["headline"]) > 4 and len(hi["headline"]) > 4
        assert len(en["bullets"]) == 3 and len(hi["bullets"]) == 3
        assert len(en["static_gk"]) > 8 and len(hi["static_gk"]) > 8
        mcq_en = card_body["mcq"]["en"]
        mcq_hi = card_body["mcq"]["hi"]
        assert len(mcq_en["options"]) == 4 and len(mcq_hi["options"]) == 4
        assert mcq_en["correct_index"] in (0, 1, 2, 3)
        assert mcq_hi["correct_index"] == mcq_en["correct_index"]
        exams = [e for e in card_body["exams"] if e in VALID_EXAMS]
        assert len(exams) >= 1
        card_body["exams"] = exams
        return True
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="News2Notes daily RSS-to-JSON pipeline")
    parser.add_argument("--max-cards", type=int, default=10, help="Max new cards to generate per run")
    parser.add_argument("--model", default=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"))
    parser.add_argument("--dry-run", action="store_true", help="Fetch & rank RSS feeds without calling Gemini")
    args = parser.parse_args()

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    seen_urls = set(json.loads(SEEN_PATH.read_text(encoding="utf-8"))) if SEEN_PATH.exists() else set()

    candidates: list[dict[str, Any]] = []
    for feed in config["feeds"]:
        try:
            raw = http_get(feed["url"])
            parsed = parse_rss_items(raw, feed["name"], feed.get("priority", 1))
            print(f"[RSS] {feed['name']}: fetched {len(parsed)} items")
            candidates.extend(parsed)
        except Exception as e:
            print(f"[RSS WARN] {feed['name']} failed: {e}", file=sys.stderr)

    # Deduplicate and rank
    unique: dict[str, dict[str, Any]] = {}
    for item in candidates:
        url = item["url"]
        if url in seen_urls or url in unique:
            continue
        s = score_item(item, config["include_keywords"], config["exclude_keywords"])
        if s > 0:
            item["score"] = s
            unique[url] = item

    ranked = sorted(unique.values(), key=lambda x: x["score"], reverse=True)[: args.max_cards]
    print(f"[RANK] Selected {len(ranked)} new exam-relevant items")

    if args.dry_run:
        DRY_RUN_OUT.write_text(json.dumps(ranked, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[DRY RUN] Saved {len(ranked)} candidates to {DRY_RUN_OUT}")
        return 0

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("ERROR: GEMINI_API_KEY is not set. Run with --dry-run or export GEMINI_API_KEY.", file=sys.stderr)
        return 1

    today_iso = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d")
    month_key = today_iso[:7]
    dataset = json.loads(LATEST_PATH.read_text(encoding="utf-8")) if LATEST_PATH.exists() else {
        "schema_version": "1.0",
        "month": month_key,
        "total_cards": 0,
        "cards": []
    }
    existing_cards: list[dict[str, Any]] = dataset.get("cards", [])
    next_serial = max((c.get("serial_no", 0) for c in existing_cards), default=0) + 1

    new_cards: list[dict[str, Any]] = []
    for item in ranked:
        prompt = GEMINI_PROMPT_TEMPLATE.format(
            source_name=item["source_name"],
            url=item["url"],
            published_date=today_iso,
            title=item["title"],
            summary=item["summary"] or item["title"],
        )
        try:
            generated = call_gemini(prompt, api_key, args.model)
            if not validate_generated(generated):
                print(f"[SKIP] Validation failed for: {item['title'][:60]}")
                continue
            card = {
                "serial_no": next_serial,
                "id": f"n2n-{today_iso}-{next_serial:04d}",
                "published_date": today_iso,
                "revision_bucket": "DAILY",
                "exams": generated["exams"],
                "subject": generated["subject"],
                "importance": generated.get("importance", "MEDIUM"),
                "source": {"name": item["source_name"], "url": item["url"]},
                "content": generated["content"],
                "mcq": generated["mcq"],
            }
            new_cards.append(card)
            seen_urls.add(item["url"])
            next_serial += 1
            print(f"[OK] Generated {card['id']}: {card['content']['en']['headline']}")
        except Exception as e:
            print(f"[GEMINI WARN] Failed on '{item['title'][:50]}': {e}", file=sys.stderr)

    if not new_cards:
        print("[DONE] No new valid cards generated today.")
        return 0

    # Prepend newest cards so FeedScreen shows today's news first
    merged_cards = new_cards + existing_cards
    capped_latest = merged_cards[:150]

    latest_payload = {
        "schema_version": "1.0",
        "month": month_key,
        "total_cards": len(capped_latest),
        "cards": capped_latest,
    }
    LATEST_PATH.write_text(json.dumps(latest_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    archive_path = ARCHIVE_DIR / f"{month_key}.json"
    archive_existing = json.loads(archive_path.read_text(encoding="utf-8")).get("cards", []) if archive_path.exists() else []
    archive_cards = new_cards + archive_existing
    archive_path.write_text(json.dumps({
        "schema_version": "1.0",
        "month": month_key,
        "total_cards": len(archive_cards),
        "cards": archive_cards,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # Preserve configured feed_url if user already replaced placeholder
    old_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {}
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    now_ist = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5, minutes=30))).isoformat(timespec="seconds")
    MANIFEST_PATH.write_text(json.dumps({
        "version": now_utc,
        "generated_at": now_ist,
        "feed_url": old_manifest.get("feed_url", "https://kishaniglesias1-ai.github.io/news2notes-feed/latest.json"),
        "total_cards": len(capped_latest),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    SEEN_PATH.write_text(json.dumps(sorted(seen_urls), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SUCCESS] Added {len(new_cards)} cards. Total in latest.json: {len(capped_latest)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
