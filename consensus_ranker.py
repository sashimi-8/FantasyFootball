#!/usr/bin/env python3
"""
consensus_ranker.py

On-demand fantasy assistant:
- Fetches Sleeper canonical players
- Scrapes FantasyPros (static parse + Playwright fallback) and CBS rankings
- Normalizes and fuzzy-matches names
- Produces a weighted consensus ranking
- Supports --ask "natural question" for quick answers (no model required)
"""

import argparse
import json
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import requests
from bs4 import BeautifulSoup

# optional rapidfuzz
try:
    from rapidfuzz import process, fuzz
    HAVE_RAPIDFUZZ = True
except Exception:
    import difflib
    HAVE_RAPIDFUZZ = False

# optional Playwright
try:
    from playwright.sync_api import sync_playwright
    HAVE_PLAYWRIGHT = True
except Exception:
    HAVE_PLAYWRIGHT = False

# Optional model call (Ollama via openai client)
try:
    from openai import OpenAI
    HAVE_OPENAI = True
except Exception:
    HAVE_OPENAI = False

# -------------------------
# Config
# -------------------------
CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

SLEEPER_URL = "https://api.sleeper.app/v1/players/nfl"
FP_RB_URL = "https://www.fantasypros.com/nfl/rankings/rb.php"
FP_WR_URL = "https://www.fantasypros.com/nfl/rankings/wr.php"
FP_QB_URL = "https://www.fantasypros.com/nfl/rankings/qb.php"
CBS_RANKINGS_URL = "https://www.cbssports.com/fantasy/football/rankings/"

SLEEPER_CACHE = CACHE_DIR / "sleeper_players.json"
SLEEPER_TTL = timedelta(hours=24)

# source weights (tweakable)
SOURCE_WEIGHTS = {
    "fantasypros": 1.0,
    "cbs": 0.8
}

# -------------------------
# Utilities
# -------------------------
def now_ts():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def safe_get(url, timeout=20):
    headers = {"User-Agent": "Mozilla/5.0 (compatible; FantasyAssistant/1.0)"}
    r = requests.get(url, headers=headers, timeout=timeout)
    r.raise_for_status()
    return r.text

# -------------------------
# 1) Sleeper canonical players
# -------------------------
def fetch_sleeper_players(force=False):
    if SLEEPER_CACHE.exists() and not force:
        mtime = datetime.fromtimestamp(SLEEPER_CACHE.stat().st_mtime)
        if datetime.now() - mtime < SLEEPER_TTL:
            try:
                return json.loads(SLEEPER_CACHE.read_text(encoding="utf-8"))
            except Exception:
                pass
    print("Downloading Sleeper players...")
    r = requests.get(SLEEPER_URL, timeout=30)
    r.raise_for_status()
    players = r.json()
    SLEEPER_CACHE.write_text(json.dumps(players), encoding="utf-8")
    print(f"Saved {len(players)} players to {SLEEPER_CACHE}")
    return players

def build_name_index(sleeper_players):
    name_to_id = {}
    for pid, info in sleeper_players.items():
        if not isinstance(info, dict):
            continue
        name = info.get("full_name") or info.get("name") or info.get("display_name")
        if not name:
            continue
        name_to_id[name] = pid
        name_to_id[name.lower()] = pid
        norm = re.sub(r"[^\w\s]", "", name).strip()
        name_to_id[norm] = pid
        name_to_id[norm.lower()] = pid
        parts = name.split()
        if len(parts) >= 2:
            last_first = f"{parts[-1]}, {' '.join(parts[:-1])}"
            name_to_id[last_first] = pid
            name_to_id[last_first.lower()] = pid
    return name_to_id

# -------------------------
# 2) Scrape FantasyPros (static parse + Playwright fallback)
# -------------------------
def parse_fp_static(html):
    soup = BeautifulSoup(html, "html.parser")
    rows = []
    # Try common table rows
    table_rows = soup.select("table tbody tr")
    if not table_rows:
        table_rows = soup.select("tbody tr")
    for r in table_rows:
        cols = r.find_all("td")
        if not cols:
            continue
        # FantasyPros often has rank, player, team columns
        name = None
        team = None
        # heuristics
        if len(cols) >= 2:
            name = cols[1].get_text(" ", strip=True)
        if len(cols) >= 3:
            team = cols[2].get_text(" ", strip=True)
        if not name:
            a = r.find("a")
            if a:
                name = a.get_text(" ", strip=True)
        if name:
            name = re.sub(r"^\d+\.\s*", "", name).strip()
            rows.append({"player": name, "team": team, "source": "fantasypros"})
    return rows

def scrape_fp_playwright(url):
    if not HAVE_PLAYWRIGHT:
        print("Playwright not available; skipping Playwright fallback.")
        return []
    players = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64)")
            # block heavy resources
            def route_handler(route):
                req = route.request
                if req.resource_type in ("image", "font", "stylesheet"):
                    return route.abort()
                return route.continue_()
            page.route("**/*", route_handler)
            page.set_default_navigation_timeout(90000)
            page.goto(url, wait_until="domcontentloaded", timeout=90000)
            page.wait_for_timeout(1200)
            # scroll to trigger lazy loads
            for _ in range(3):
                page.evaluate("window.scrollTo(0, document.body.scrollHeight);")
                page.wait_for_timeout(600)
            html = page.content()
            browser.close()
            players = parse_fp_static(html)
    except Exception as e:
        print("Playwright fallback failed:", e)
    return players

def scrape_fantasypros_for_position(position_url):
    try:
        html = safe_get(position_url)
        rows = parse_fp_static(html)
        if rows:
            print(f"FantasyPros static parse found {len(rows)} rows for {position_url}")
            return rows
    except Exception as e:
        print("Static FantasyPros parse failed:", e)
    print("Trying Playwright fallback for FantasyPros...")
    return scrape_fp_playwright(position_url)

# -------------------------
# 3) Scrape CBS rankings (simple)
# -------------------------
def scrape_cbs_rankings():
    try:
        html = safe_get(CBS_RANKINGS_URL)
        soup = BeautifulSoup(html, "html.parser")
        rows = []
        # try to find ranking rows
        candidates = soup.select(".rankingsTable tbody tr") or soup.select("tbody tr")
        for r in candidates:
            # try to find player name
            name_el = r.select_one(".playerName") or r.select_one("a")
            team_el = r.select_one(".team") or r.select_one(".playerTeam")
            if name_el:
                name = name_el.get_text(" ", strip=True)
                name = re.sub(r"^\d+\.\s*", "", name).strip()
                team = team_el.get_text(" ", strip=True) if team_el else None
                rows.append({"player": name, "team": team, "source": "cbs"})
        if rows:
            print(f"CBS parse found {len(rows)} rows")
            return rows
    except Exception as e:
        print("CBS scrape failed:", e)
    return []

# -------------------------
# 4) Matching and consensus
# -------------------------
def fuzzy_match(scraped_name, name_index):
    if not scraped_name:
        return None, 0.0, None
    # exact
    if scraped_name in name_index:
        return name_index[scraped_name], 100.0, scraped_name
    if scraped_name.lower() in name_index:
        return name_index[scraped_name.lower()], 100.0, scraped_name.lower()
    norm = re.sub(r"[^\w\s]", "", scraped_name).strip()
    if norm in name_index:
        return name_index[norm], 99.0, norm
    if HAVE_RAPIDFUZZ:
        choices = list(name_index.keys())
        match = process.extractOne(scraped_name, choices, scorer=fuzz.WRatio)
        if match:
            matched_name, score, _ = match
            return name_index.get(matched_name), float(score), matched_name
    else:
        choices = list(name_index.keys())
        matches = difflib.get_close_matches(scraped_name, choices, n=1, cutoff=0.6)
        if matches:
            matched = matches[0]
            score = difflib.SequenceMatcher(None, scraped_name, matched).ratio() * 100.0
            return name_index.get(matched), float(score), matched
    return None, 0.0, None

def build_structured_from_sources(sources_rows, sleeper_players, name_index):
    # sources_rows: list of tuples (source_name, rows_list)
    # convert each source ranking to scores: top rank -> high score
    per_source_scores = {}
    for source_name, rows in sources_rows:
        scores = {}
        n = max(1, len(rows))
        for idx, item in enumerate(rows, start=1):
            player = item.get("player")
            # score: higher for better rank; normalized 0-100
            score = max(0.0, 100.0 * (n - (idx - 1)) / n)
            scores[player] = score
        per_source_scores[source_name] = scores

    # aggregate by matching to canonical players
    aggregated = {}
    for source_name, scores in per_source_scores.items():
        weight = SOURCE_WEIGHTS.get(source_name, 1.0)
        for scraped_name, score in scores.items():
            pid, conf, matched_name = fuzzy_match(scraped_name, name_index)
            key = pid if pid else scraped_name
            if key not in aggregated:
                aggregated[key] = {
                    "player_id": pid,
                    "aliases": set(),
                    "scores": [],
                    "sources": {}
                }
            aggregated[key]["aliases"].add(scraped_name)
            aggregated[key]["scores"].append(score * weight)
            aggregated[key]["sources"].setdefault(source_name, []).append({"scraped": scraped_name, "score": score, "match_conf": conf, "matched_name": matched_name})

    # compute average score
    out = []
    for key, info in aggregated.items():
        avg_score = sum(info["scores"]) / max(1, len(info["scores"]))
        pid = info["player_id"]
        canonical = {}
        if pid and pid in sleeper_players:
            canonical = sleeper_players.get(pid) or {}
        name = canonical.get("full_name") if canonical.get("full_name") else (list(info["aliases"])[0] if info["aliases"] else key)
        team = canonical.get("team") or None
        position = canonical.get("position") or None
        out.append({
            "player_id": pid,
            "player": name,
            "team": team,
            "position": position,
            "consensus_score": avg_score,
            "sources": info["sources"],
            "aliases": list(info["aliases"])
        })
    # sort descending by consensus_score
    out_sorted = sorted(out, key=lambda x: x["consensus_score"], reverse=True)
    return out_sorted

# -------------------------
# 5) Simple question answering (no model)
# -------------------------
def answer_query_simple(query, consensus_list, position=None, top_n=12):
    q = query.lower()
    # If user asks "who should I start" or "start this week", return top players for position
    if "start" in q or "who should i start" in q:
        # filter by position if provided
        candidates = [p for p in consensus_list if (not position or (p.get("position") and p.get("position").lower() == position.lower()))]
        if not candidates:
            candidates = consensus_list
        # return top N
        top = candidates[:top_n]
        lines = []
        for i, p in enumerate(top, start=1):
            lines.append(f"{i}. {p['player']} ({p.get('team') or 'Unknown'}) — score {p['consensus_score']:.1f}")
        return "Top recommended starters:\n" + "\n".join(lines)
    # If user asks for "rankings" or "top RBs"
    if "ranking" in q or "rank" in q or "top" in q:
        candidates = [p for p in consensus_list if (not position or (p.get("position") and p.get("position").lower() == position.lower()))]
        if not candidates:
            candidates = consensus_list
        top = candidates[:top_n]
        lines = [f"{i}. {p['player']} ({p.get('team') or 'Unknown'}) — score {p['consensus_score']:.1f}" for i, p in enumerate(top, start=1)]
        return "Consensus ranking:\n" + "\n".join(lines)
    # fallback: return top overall
    top = consensus_list[:top_n]
    lines = [f"{i}. {p['player']} ({p.get('team') or 'Unknown'}) — score {p['consensus_score']:.1f}" for i, p in enumerate(top, start=1)]
    return "Top consensus players:\n" + "\n".join(lines)

# -------------------------
# 6) Orchestrator
# -------------------------
def run_pipeline(force=False, ask=None, position=None, top_n=12):
    sleeper_players = fetch_sleeper_players(force=force)
    name_index = build_name_index(sleeper_players)

    # Scrape sources
    print("Scraping FantasyPros RBs/WRs/QBs...")
    fp_rows = []
    fp_rows += scrape_fantasypros_for_position(FP_RB_URL)
    fp_rows += scrape_fantasypros_for_position(FP_WR_URL)
    fp_rows += scrape_fantasypros_for_position(FP_QB_URL)

    print("Scraping CBS rankings...")
    cbs_rows = scrape_cbs_rankings()

    # If no rows found from FP, warn and continue with CBS only
    sources = []
    if fp_rows:
        sources.append(("fantasypros", fp_rows))
    if cbs_rows:
        sources.append(("cbs", cbs_rows))

    if not sources:
        print("No live sources found. Exiting.")
        return

    consensus = build_structured_from_sources(sources, sleeper_players, name_index)

    # Save results
    ts = now_ts()
    out_file = RESULTS_DIR / f"consensus_{ts}.json"
    out_file.write_text(json.dumps(consensus, indent=2), encoding="utf-8")
    print(f"Saved consensus to {out_file}")

    # Print top N
    print("\nTop consensus players:")
    for i, p in enumerate(consensus[:top_n], start=1):
        print(f"{i}. {p['player']} ({p.get('team') or 'Unknown'}) — score {p['consensus_score']:.1f}")

    # If user asked a question, answer simply
    if ask:
        ans = answer_query_simple(ask, consensus, position=position, top_n=top_n)
        print("\nAnswer:")
        print(ans)
        # save answer
        ans_file = RESULTS_DIR / f"answer_{ts}.txt"
        ans_file.write_text(ans, encoding="utf-8")
        print(f"Saved answer to {ans_file}")

# -------------------------
# CLI
# -------------------------
def parse_args():
    p = argparse.ArgumentParser(description="On-demand fantasy consensus ranker and assistant.")
    p.add_argument("--force", action="store_true", help="Force refresh of Sleeper cache.")
    p.add_argument("--ask", type=str, help="Ask a question (e.g., 'Who should I start this week?').")
    p.add_argument("--position", type=str, help="Position filter for ask (RB, WR, QB).")
    p.add_argument("--top", type=int, default=12, help="How many top players to show.")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    try:
        run_pipeline(force=args.force, ask=args.ask, position=args.position, top_n=args.top)
    except KeyboardInterrupt:
        print("Interrupted.")
        sys.exit(0)
    except Exception as e:
        print("Fatal error:", e)
        sys.exit(1)
