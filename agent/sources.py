"""Literature & patent search sources used by the OrderDP research agent.

Every source returns normalized records:
    {
        "source": "arxiv" | "openalex" | "patent" | "github",
        "id": stable identifier,
        "title": str,
        "abstract": str,
        "date": "YYYY-MM-DD" or "YYYY",
        "venue": str,
        "url": str,
        "extra": dict,
    }

All network responses are cached on disk under ``agent/cache`` so that the
agent's search tree and the generated review can be replayed deterministically.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

CACHE_DIR = Path(__file__).resolve().parent / "cache"
USER_AGENT = "OrderDP-Research-Agent/1.0 (course project; contact: siye566)"
ATOM_NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def _cache_key(source: str, payload: Any) -> str:
    raw = json.dumps([source, payload], sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _cache_get(source: str, payload: Any) -> Any | None:
    path = CACHE_DIR / f"{source}-{_cache_key(source, payload)}.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _cache_put(source: str, payload: Any, value: Any) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{source}-{_cache_key(source, payload)}.json"
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _http_get(url: str, headers: dict[str, str] | None = None, timeout: int = 20, retries: int = 2) -> bytes:
    req_headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    if headers:
        req_headers.update(headers)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001 - retried below
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET {url} failed: {last_err}")


def arxiv_search(query: str, max_results: int = 10, sort_by: str = "relevance") -> list[dict]:
    """Search arXiv's public Atom API."""
    cached = _cache_get("arxiv", [query, max_results, sort_by])
    if cached is not None:
        return cached
    params = urllib.parse.urlencode(
        {
            "search_query": query,
            "start": 0,
            "max_results": max_results,
            "sortBy": sort_by,
            "sortOrder": "descending",
        }
    )
    url = "https://export.arxiv.org/api/query?" + params
    data = _http_get(url)
    root = ET.fromstring(data)
    records = []
    for entry in root.findall("a:entry", ATOM_NS):
        eid = entry.find("a:id", ATOM_NS).text.strip()
        comment = entry.find("arxiv:comment", ATOM_NS)
        journal = entry.find("arxiv:journal_ref", ATOM_NS)
        records.append(
            {
                "source": "arxiv",
                "id": eid.rsplit("/", 1)[-1],
                "title": " ".join(entry.find("a:title", ATOM_NS).text.split()),
                "abstract": " ".join(entry.find("a:summary", ATOM_NS).text.split()),
                "date": entry.find("a:published", ATOM_NS).text.strip()[:10],
                "venue": (journal.text.strip() if journal is not None and journal.text else ""),
                "url": eid.replace("http://", "https://"),
                "extra": {
                    "comment": (comment.text.strip() if comment is not None and comment.text else ""),
                    "authors": [a.find("a:name", ATOM_NS).text for a in entry.findall("a:author", ATOM_NS)],
                    "categories": [c.get("term") for c in entry.findall("a:category", ATOM_NS)],
                },
            }
        )
    _cache_put("arxiv", [query, max_results, sort_by], records)
    return records


def _reconstruct_abstract(inverted: dict | None) -> str:
    if not inverted:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted.items():
        for idx in idxs:
            positions.append((idx, word))
    positions.sort()
    return " ".join(word for _, word in positions)


def openalex_search(query: str, per_page: int = 10, from_date: str = "2023-01-01") -> list[dict]:
    """Search OpenAlex works (journals + conference proceedings + repositories)."""
    cached = _cache_get("openalex", [query, per_page, from_date])
    if cached is not None:
        return cached
    params = urllib.parse.urlencode(
        {
            "search": query,
            "per-page": per_page,
            "sort": "relevance_score:desc",
            "filter": f"from_publication_date:{from_date}",
            "mailto": "research@example.com",
        }
    )
    url = "https://api.openalex.org/works?" + params
    raw = _http_get(url)
    payload = json.loads(raw.decode("utf-8"))
    records = []
    for work in payload.get("results", []):
        loc = work.get("primary_location") or {}
        source_obj = loc.get("source") or {}
        records.append(
            {
                "source": "openalex",
                "id": work.get("id", ""),
                "title": work.get("display_name") or "",
                "abstract": _reconstruct_abstract(work.get("abstract_inverted_index")),
                "date": str(work.get("publication_year") or ""),
                "venue": source_obj.get("display_name") or "",
                "url": work.get("doi") or work.get("id") or "",
                "extra": {
                    "cited_by_count": work.get("cited_by_count", 0),
                    "type": work.get("type", ""),
                    "authors": [
                        (a.get("author") or {}).get("display_name", "")
                        for a in work.get("authorships", [])[:8]
                    ],
                },
            }
        )
    _cache_put("openalex", [query, per_page, from_date], records)
    return records


def patents_search(query: str, num: int = 10) -> list[dict]:
    """Search Google Patents' public XHR endpoint for invention prior art.

    Failures are negatively cached (empty list) so repeated runs are fast and
    deterministic; the tool log still records the query and 0 hits.
    """
    cached = _cache_get("patents", [query, num])
    if cached is not None:
        return cached
    inner = urllib.parse.urlencode({"q": query, "num": num})
    url = "https://patents.google.com/xhr/query?" + urllib.parse.urlencode({"url": inner})
    try:
        raw = _http_get(url, headers={"Accept": "application/json"}, timeout=15, retries=2)
        payload = json.loads(raw.decode("utf-8"))
    except Exception:
        _cache_put("patents", [query, num], [])
        return []
    records = []
    clusters = ((payload.get("results") or {}).get("cluster")) or []
    for cluster in clusters:
        for item in cluster.get("result", []):
            patent = item.get("patent") or {}
            snippet = re.sub(r"<[^>]+>", "", patent.get("snippet", "") or "")
            records.append(
                {
                    "source": "patent",
                    "id": patent.get("publication_number", ""),
                    "title": (patent.get("title") or "").replace("&hellip;", "…").strip(" ."),
                    "abstract": " ".join(snippet.split()),
                    "date": patent.get("priority_date") or patent.get("filing_date") or "",
                    "venue": "Google Patents",
                    "url": f"https://patents.google.com/patent/{patent.get('publication_number', '')}/en",
                    "extra": {
                        "assignee": patent.get("assignee", ""),
                        "inventor": patent.get("inventor", ""),
                        "grant_date": patent.get("grant_date", ""),
                        "publication_date": patent.get("publication_date", ""),
                    },
                }
            )
    _cache_put("patents", [query, num], records)
    return records


def github_search(query: str, per_page: int = 5) -> list[dict]:
    """Search GitHub repositories (optional; uses GITHUB_TOKEN when present)."""
    cached = _cache_get("github", [query, per_page])
    if cached is not None:
        return cached
    params = urllib.parse.urlencode({"q": query, "sort": "stars", "order": "desc", "per_page": per_page})
    url = "https://api.github.com/search/repositories?" + params
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        raw = _http_get(url, headers=headers, retries=2)
        payload = json.loads(raw.decode("utf-8"))
    except Exception:
        return []
    records = []
    for repo in payload.get("items", []):
        records.append(
            {
                "source": "github",
                "id": repo.get("full_name", ""),
                "title": repo.get("full_name", ""),
                "abstract": repo.get("description") or "",
                "date": (repo.get("pushed_at") or "")[:10],
                "venue": "GitHub",
                "url": repo.get("html_url", ""),
                "extra": {
                    "stars": repo.get("stargazers_count", 0),
                    "language": repo.get("language") or "",
                    "created_at": (repo.get("created_at") or "")[:10],
                },
            }
        )
    _cache_put("github", [query, per_page], records)
    return records
