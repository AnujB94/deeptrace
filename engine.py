"""
Semantic Research Engine — Core Pipeline
Uses SearXNG for retrieval (free, no API key needed)
"""

import asyncio
import json
import os
import random
from dataclasses import dataclass, field

from dotenv import load_dotenv
load_dotenv()

import httpx
from groq import Groq

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Public SearXNG instances — rotated to spread load
SEARXNG_INSTANCES = [
    os.getenv("SEARXNG_URL", ""),          # user-defined takes priority
    "https://searx.be",
    "https://searx.tiekoetter.com",
    "https://search.bus-hit.me",
    "https://searx.fmac.xyz",
]
SEARXNG_INSTANCES = [u for u in SEARXNG_INSTANCES if u]  # drop empty


# ──────────────────────────────────────────
# Data models
# ──────────────────────────────────────────

@dataclass
class Post:
    text: str
    url: str
    platform: str
    author: str = ""
    metadata: dict = field(default_factory=dict)
    relevance_score: float = 0.0
    extracted: dict = field(default_factory=dict)


@dataclass
class ResearchResult:
    query: str
    intent: dict
    posts: list[Post]
    patterns: list[dict]
    summary: str


# ──────────────────────────────────────────
# STEP 1 — Query decomposer
# ──────────────────────────────────────────

def decompose_query(query: str) -> dict:
    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a search intent analyzer. Given a user query, extract structured intent as JSON.\n"
                    "Return exactly: {topic, location, intent, content_type, "
                    "search_keywords (list of 4 short search strings), platforms}"
                ),
            },
            {"role": "user", "content": query},
        ],
    )
    return json.loads(response.choices[0].message.content)


# ──────────────────────────────────────────
# STEP 2 — Multi-platform retriever
# ──────────────────────────────────────────

SITE_MAP = {
    "reddit":  "site:reddit.com",
    "quora":   "site:quora.com",
    "medium":  "site:medium.com",
}

async def _searxng_search(query: str, count: int = 8) -> list[dict]:
    """
    Search via SearXNG. Tries each instance in order with a short
    delay between requests so we don't trigger 429s.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; DeepTrace/1.0)",
        "Accept": "application/json",
    }
    params = {
        "q": query,
        "format": "json",
        "categories": "general",
        "language": "en",
    }

    instances = SEARXNG_INSTANCES.copy()
    random.shuffle(instances)   # spread load across instances

    for base_url in instances:
        try:
            async with httpx.AsyncClient(timeout=15) as http:
                resp = await http.get(
                    f"{base_url}/search",
                    params=params,
                    headers=headers,
                )
                if resp.status_code == 429:
                    continue     # try next instance
                resp.raise_for_status()
                data = resp.json()

            return [
                {
                    "text":  item.get("content", item.get("title", "")),
                    "url":   item.get("url", ""),
                    "title": item.get("title", ""),
                }
                for item in data.get("results", [])[:count]
                if item.get("url")
            ]
        except Exception:
            continue    # try next instance

    print(f"   ⚠ All SearXNG instances failed for: '{query[:60]}'")
    return []


def _detect_platform(url: str) -> str:
    u = url.lower()
    if "reddit.com"  in u: return "reddit"
    if "quora.com"   in u: return "quora"
    if "medium.com"  in u: return "medium"
    if "twitter.com" in u or "x.com" in u: return "twitter"
    return "web"


async def _fetch_page_text(url: str) -> str:
    """Fetch readable text from a page."""
    skip = ["twitter.com", "x.com", "facebook.com", "instagram.com", "linkedin.com"]
    if any(s in url for s in skip):
        return ""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        async with httpx.AsyncClient(timeout=12, follow_redirects=True) as http:
            resp = await http.get(url, headers=headers)
            resp.raise_for_status()
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        paragraphs = [
            el.get_text(" ", strip=True)
            for el in soup.find_all(["p", "li"])
            if len(el.get_text(strip=True)) > 60
        ]
        return " ".join(paragraphs[:10])[:2000]
    except Exception:
        return ""


async def retrieve_all(intent: dict) -> list[Post]:
    """
    Build search queries and run them sequentially with a small delay
    to avoid rate-limiting public SearXNG instances.
    """
    keywords = intent.get("search_keywords", [intent.get("topic", "")])
    platforms = list(SITE_MAP.keys())   # reddit, quora, medium

    # Build a focused set of queries (keep total low to avoid 429s)
    # Strategy: top 2 keywords × 3 platforms + 2 broad queries = 8 total
    queries = []
    for kw in keywords[:2]:
        for platform in platforms:
            queries.append(f"{SITE_MAP[platform]} {kw}")
    for kw in keywords[:2]:
        queries.append(kw)

    print(f"   Running {len(queries)} searches (sequential, 1s delay)...")

    # Sequential with delay — much kinder to public instances
    all_results = []
    for i, q in enumerate(queries):
        if i > 0:
            await asyncio.sleep(1.2)    # 1.2s between requests
        results = await _searxng_search(q, count=6)
        all_results.append(results)
        if results:
            print(f"   [{i+1}/{len(queries)}] ✓ {len(results)} results — {q[:55]}")
        else:
            print(f"   [{i+1}/{len(queries)}] ✗ no results  — {q[:55]}")

    # Deduplicate
    seen_urls: set[str] = set()
    posts: list[Post] = []
    for batch in all_results:
        for item in batch:
            url = item["url"]
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            posts.append(Post(
                text=item["text"] or item["title"],
                url=url,
                platform=_detect_platform(url),
            ))

    print(f"   Found {len(posts)} unique URLs — fetching page content...")

    # Fetch page text concurrently (cap at 20)
    texts = await asyncio.gather(*[_fetch_page_text(p.url) for p in posts[:20]])
    for post, text in zip(posts[:20], texts):
        if text.strip():
            post.text = text

    return posts


# ──────────────────────────────────────────
# STEP 3 — Semantic filter
# ──────────────────────────────────────────

def filter_posts(posts: list[Post], intent: dict, batch_size: int = 10) -> list[Post]:
    topic        = intent.get("topic", "")
    content_type = intent.get("content_type", "first-person experience")
    location     = intent.get("location", "")
    relevant     = []

    for i in range(0, len(posts), batch_size):
        batch    = posts[i : i + batch_size]
        numbered = "\n\n".join(
            f"[{j}] {p.platform.upper()}: {p.text[:500]}"
            for j, p in enumerate(batch)
        )
        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"You filter web search results. Topic: '{topic}'. "
                        f"Location: '{location}'. Content type needed: '{content_type}'.\n"
                        "Return JSON: {results: [{index, relevant: bool, score: 0-1, reason: str}]}"
                    ),
                },
                {"role": "user", "content": numbered},
            ],
        )
        data = json.loads(response.choices[0].message.content)
        for item in data.get("results", []):
            idx = item.get("index", -1)
            if item.get("relevant") and 0 <= idx < len(batch):
                post = batch[idx]
                post.relevance_score = item.get("score", 0.5)
                relevant.append(post)

    relevant.sort(key=lambda p: p.relevance_score, reverse=True)
    return relevant


# ──────────────────────────────────────────
# STEP 4 — Information extractor
# ──────────────────────────────────────────

def extract_insights(posts: list[Post], intent: dict) -> list[Post]:
    topic = intent.get("topic", "")
    for post in posts[:20]:
        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"Extract structured insights about '{topic}' from this text.\n"
                        "Return JSON with relevant fields: path_type, background, "
                        "steps (list), companies, timeframe, location, advice, outcome. "
                        "Only include fields actually present in the text."
                    ),
                },
                {"role": "user", "content": post.text[:1500]},
            ],
        )
        post.extracted = json.loads(response.choices[0].message.content)
    return posts


# ──────────────────────────────────────────
# STEP 5 — Pattern discovery
# ──────────────────────────────────────────

def discover_patterns(posts: list[Post], intent: dict) -> list[dict]:
    if not posts:
        return []
    combined = "\n\n".join(
        f"Post {i+1} [{p.platform}]: {json.dumps(p.extracted)}"
        for i, p in enumerate(posts[:15])
    )
    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "Analyze these extracted insights and identify the top recurring patterns/paths.\n"
                    "Return JSON: {patterns: [{label, percentage, description, key_steps: list, examples: list}]}\n"
                    "Limit to 5 most common patterns. Percentages should sum to ~100."
                ),
            },
            {"role": "user", "content": combined},
        ],
    )
    return json.loads(response.choices[0].message.content).get("patterns", [])


# ──────────────────────────────────────────
# STEP 6 — Final summary
# ──────────────────────────────────────────

def generate_summary(query: str, patterns: list[dict], posts: list[Post]) -> str:
    patterns_text = json.dumps(patterns, indent=2)
    top_posts = "\n".join(f"- [{p.platform}] {p.text[:300]}" for p in posts[:5])
    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a research analyst. Write a crisp, insightful summary of findings. "
                    "Use plain language. Be specific. Cite real patterns."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Query: {query}\n\nPatterns found:\n{patterns_text}\n\n"
                    f"Top sources:\n{top_posts}\n\n"
                    "Write a 150-200 word research summary."
                ),
            },
        ],
    )
    return response.choices[0].message.content


# ──────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────

async def run_pipeline(query: str) -> ResearchResult:
    print(f"\n🔍 Query: {query}")

    print("⚙️  Decomposing query...")
    intent = decompose_query(query)
    print(f"   Intent: {intent}")

    print("🌐  Retrieving from all platforms...")
    raw_posts = await retrieve_all(intent)
    print(f"   Retrieved {len(raw_posts)} raw posts")

    print("🧠  Filtering with LLM...")
    relevant_posts = filter_posts(raw_posts, intent)
    print(f"   {len(relevant_posts)} relevant posts kept")

    print("🔬  Extracting structured insights...")
    enriched_posts = extract_insights(relevant_posts, intent)

    print("🗂️  Discovering patterns...")
    patterns = discover_patterns(enriched_posts, intent)

    print("📝  Generating summary...")
    summary = generate_summary(query, patterns, enriched_posts)

    return ResearchResult(
        query=query,
        intent=intent,
        posts=enriched_posts,
        patterns=patterns,
        summary=summary,
    )
