"""HTTP helper with a small disk cache.

Every public API call goes through ``get_json`` / ``get_text``. Answers are
cached on disk so repeated questions are instant, the public APIs are not
hammered, and a demo still works when the network is slow: if a request
fails, an expired cached copy is returned instead.
"""

import hashlib
import json
import time

import requests

from config import CACHE_DIR, CACHE_TTL_HOURS, HTTP_TIMEOUT, USER_AGENT

_session = requests.Session()
_session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "en"})


class FetchError(RuntimeError):
    """Raised when a resource cannot be fetched and nothing is cached."""


def _cache_path(key: str):
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
    return CACHE_DIR / f"{digest}.json"


def _read_cache(key: str, allow_stale: bool = False):
    path = _cache_path(key)
    if not path.exists():
        return None
    try:
        entry = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    age_hours = (time.time() - entry["saved_at"]) / 3600
    if age_hours <= CACHE_TTL_HOURS or allow_stale:
        return entry["body"]
    return None


def _write_cache(key: str, body) -> None:
    entry = {"saved_at": time.time(), "body": body}
    try:
        _cache_path(key).write_text(json.dumps(entry), encoding="utf-8")
    except OSError:
        pass  # caching is best effort


def _fetch(method: str, url: str, params=None, data=None, as_json=True):
    key = json.dumps([method, url, params, data], sort_keys=True, default=str)
    cached = _read_cache(key)
    if cached is not None:
        return cached
    try:
        response = _session.request(
            method, url, params=params, data=data, timeout=HTTP_TIMEOUT
        )
        response.raise_for_status()
        body = response.json() if as_json else response.text
    except (requests.RequestException, ValueError) as exc:
        stale = _read_cache(key, allow_stale=True)
        if stale is not None:
            return stale
        raise FetchError(f"Could not reach {url}: {exc}") from exc
    # Overpass answers "200 OK" with no elements and a remark when it is
    # overloaded or times out: that is a failure, and must not be cached
    # (or the empty answer would be served for a week).
    remark = body.get("remark", "") if isinstance(body, dict) else ""
    if "error" in remark.lower() or "timed out" in remark.lower():
        stale = _read_cache(key, allow_stale=True)
        if stale is not None:
            return stale
        raise FetchError(f"{url} is overloaded: {remark[:120]}")
    _write_cache(key, body)
    return body


def get_json(url: str, params=None):
    return _fetch("GET", url, params=params)


def post_json(url: str, data=None):
    return _fetch("POST", url, data=data)


def get_text(url: str, params=None) -> str:
    return _fetch("GET", url, params=params, as_json=False)


def cached_call(key: str, func):
    """Cache the result of any JSON-serialisable call (e.g. a web search)."""
    cached = _read_cache(key)
    if cached is not None:
        return cached
    try:
        body = func()
    except Exception:
        stale = _read_cache(key, allow_stale=True)
        if stale is not None:
            return stale
        raise
    if body:
        _write_cache(key, body)
    return body
