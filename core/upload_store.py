# core/upload_store.py
# ──────────────────────────────────────────────────────────────────────────────
# Per-upload Pinecone namespaces with automatic expiry (decision A12).
# Lightweight on purpose: stdlib + pinecone only, so the scheduled purge job can
# import it without sentence_transformers / torch.
#
# Namespace name: "u-<created unix seconds>-<12 hex chars>". The creation time
# is encoded in the name, so expiry needs no extra metadata store. The default
# namespace ("") holds the evaluation corpus and is never touched here.
# ──────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import logging
import os
import re
import time
import uuid
from typing import Iterable, List, Optional

log = logging.getLogger(__name__)

UPLOAD_TTL_SECONDS = 5 * 3600
_NS_RE = re.compile(r"^u-(\d+)-[0-9a-f]{12}$")

_INDEX = None


def new_upload_namespace(now: Optional[float] = None) -> str:
    if now is None:
        now = time.time()
    return f"u-{int(now)}-{uuid.uuid4().hex[:12]}"


def namespace_created_at(ns: str) -> Optional[int]:
    m = _NS_RE.match(ns or "")
    return int(m.group(1)) if m else None


def expired_namespaces(names: Iterable[str], now: float, max_age_s: float) -> List[str]:
    out = []
    for n in names:
        created = namespace_created_at(n)
        if created is not None and now - created > max_age_s:
            out.append(n)
    return out


def _get_index():
    global _INDEX
    if _INDEX is None:
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except Exception:
            pass
        from pinecone import Pinecone
        key = os.getenv("PINECONE_API_KEY", "").strip()
        if not key:
            raise EnvironmentError("PINECONE_API_KEY is not set.")
        _INDEX = Pinecone(api_key=key).Index(os.getenv("PINECONE_INDEX_NAME", "trini-ai"))
    return _INDEX


def delete_namespace(ns: str) -> None:
    """Delete every vector in `ns`. Refuses the default namespace."""
    if not ns:
        return
    try:
        _get_index().delete(delete_all=True, namespace=ns)
    except Exception as e:
        text = str(e)
        if "404" in text or "not found" in text.lower():
            return
        log.warning("delete_namespace(%s) failed: %s", ns, e)


def purge_expired_uploads(max_age_s: float = UPLOAD_TTL_SECONDS,
                          now: Optional[float] = None) -> int:
    """Delete all upload namespaces older than `max_age_s`. Returns the count."""
    if now is None:
        now = time.time()
    index = _get_index()
    stats = index.describe_index_stats()
    namespaces = getattr(stats, "namespaces", None) or {}
    old = expired_namespaces(list(namespaces), now, max_age_s)
    for ns in old:
        delete_namespace(ns)
    return len(old)
