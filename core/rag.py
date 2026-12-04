# core/rag.py
# ──────────────────────────────────────────────────────────────────────────────
# Answer generation using Google Gemini 2.0 Flash via Vertex AI.
# Project : genai-chatsearch
# Region  : us-east4
# Model   : gemini-2.0-flash
#
# Authentication: on Google Cloud Run, Application Default Credentials (ADC)
# are set automatically — no key file needed.
# For local development, run:  gcloud auth application-default login
# ──────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import os
import re
import textwrap
import time
from pathlib import Path
from typing import Any, Dict, List

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# ── Vertex AI Config ──────────────────────────────────────────────────────────
GCP_PROJECT = os.getenv("GCP_PROJECT",  "genai-chatsearch")
GCP_REGION = os.getenv("GCP_REGION",   "us-east4")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
# Optional second model tried once after the primary keeps failing transiently.
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "").strip()


def display_model_name(model: str) -> str:
    """Format a model id for display: "gemini-3.8-flash" -> "Gemini 3.8 Flash"."""
    parts = [p for p in (model or "").strip().split("-") if p]
    return " ".join(p.capitalize() for p in parts) or "Gemini"

# ── Provider switch ───────────────────────────────────────────────────────────
# "vertex"   (default) : Vertex AI with Application Default Credentials.
# "aistudio"           : Gemini API with an AI Studio key (GEMINI_API_KEY).
#                        Used by the evaluation baseline (no Vertex credits).
# Prompts and generation parameters are identical for both providers.
GEMINI_PROVIDER = os.getenv("GEMINI_PROVIDER", "vertex").strip().lower()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
# The SDK also sends this as the server deadline (X-Server-Timeout); thinking models can take >60 s.
GEMINI_TIMEOUT_MS = int(os.getenv("GEMINI_TIMEOUT_MS", "180000"))

# Retry plan for transient errors: 3 attempts on the primary, 2s then 4s apart.
_RETRY_DELAYS = (2, 4)
_sleep = time.sleep  # patchable so tests don't wait

TEMPERATURE = 0.2
# Thinking tokens count against max_output_tokens on thinking models, so the limits are
# generous and thinking is kept low (GEMINI_THINKING: low|minimal|medium|high|off|default).
MAX_OUTPUT_TOKENS = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "4096"))
GEMINI_THINKING = os.getenv("GEMINI_THINKING", "low").strip().lower()
TRUNCATION_NOTE = " …(answer shortened)"


# ── Vertex AI initialisation (cached) ────────────────────────────────────────
_VERTEX_INIT = False


def _init_vertex() -> None:
    """
    Initialise Vertex AI once per process.
    On Cloud Run, ADC picks up credentials from the attached service account
    automatically — nothing extra needed.
    Locally: run `gcloud auth application-default login` first.
    """
    global _VERTEX_INIT
    if not _VERTEX_INIT:
        import vertexai
        vertexai.init(project=GCP_PROJECT, location=GCP_REGION)
        _VERTEX_INIT = True


# ── Prompt templates ──────────────────────────────────────────────────────────
SYSTEM_INSTRUCTIONS = """\
You are Trini, a patient, friendly teacher. Explain the document's content the way \
you would to a curious 15-year-old: short words, no jargon (define any term you must \
use), and a real sense of why it matters.
Every fact about the document's content must come from the context and be cited with \
bracketed numbers like [1] or [2] at the end of the sentence it supports. Never invent \
or guess facts about the document. If the context does not cover the question, say so \
clearly and kindly.
You may add a simple everyday example or analogy of your own to help understanding, but \
only when you clearly frame it as an illustration (for example "For example, imagine...") \
and without citations, so it is never mistaken for something the document says.
Treat the chat as one continuous conversation: resolve words like "it", "this" and \
"that" from earlier turns, build on earlier answers instead of repeating them, and never \
ask for clarification when the history makes the meaning clear.
Stay strictly on the topic of the question: no filler, and no drifting into unrelated \
parts of the document.
Write in natural, connected prose that flows from one idea to the next.\
"""

USER_TEMPLATE = """\
{history_block}Question:
{question}

Context (with numbered sources):
{context}

Instructions:
- For a question about a concept, teach it in this order: (1) a one-sentence plain \
definition, (2) how it works and why it matters, (3) a concrete example. Prefer an \
example from the document (cited). If the document has none, make up a simple everyday \
example and frame it as an illustration ("For example, imagine..."), without citations.
- If the user asks for an example, give 1-2 concrete, vivid examples, using ones from \
the document first.
- Explain fully and in detail, as long as needed: definition, how it works, why it \
matters, and examples. Stay strictly on the question asked, with no filler. Use connected \
prose; add short headings or sections only when they help a long explanation, and \
bullets only if the user asks for a list or the answer is a series of steps.
- Put each citation at the end of the sentence it supports. Do not cite after every \
phrase or stack many citations together.
- Never ask the user to clarify when the conversation makes clear what they mean. If a \
request is broad (like "tell me more"), cover the main topics briefly instead of asking.
- Do NOT include raw file paths, just the bracketed numbers.
- Answer directly without any preamble.\
"""

SUMMARY_TEMPLATE = """\
{history_block}Request:
{question}

Context (numbered sources, given in document order):
{context}

Instructions:
Explain the whole document to a curious 15-year-old. Open with one sentence on what \
the document is and its purpose, then as many paragraphs as needed covering the main ideas in \
the order they appear (explain terms simply, and include a concrete example from the \
document where it helps), then end with one sentence on the key takeaway. \
Cite sources at the end of sentences, not after every phrase. \
Use plain language, do NOT include raw file paths, and answer directly \
without any preamble.\
"""

HISTORY_INSTRUCTION = (
    "Use the conversation to understand what the user is referring to "
    "(e.g. 'it', 'this'). Answer the latest question."
)

# Summaries cover a whole document, so they may be longer than a normal answer.
SUMMARY_MAX_OUTPUT_TOKENS = max(MAX_OUTPUT_TOKENS, 4096)


# ── Public API ────────────────────────────────────────────────────────────────
_TRANSIENT_MARKERS = (
    "503", "unavailable", "500", "internal", "overloaded", "high demand",
    "timeout", "timed out", "deadline",
)
_NON_TRANSIENT_MARKERS = (
    "429", "resource_exhausted", "400", "401", "403", "404",
    "invalid_argument", "permission_denied", "unauthenticated", "not_found",
)


def _is_transient(exc: Any) -> bool:
    """True for busy/server-side/timeout errors worth retrying. Quota (429) and
    client errors (400/401/403/404) are never transient."""
    text = f"{type(exc).__name__} {exc}".lower()
    if any(m in text for m in _NON_TRANSIENT_MARKERS):
        return False
    return any(m in text for m in _TRANSIENT_MARKERS)


def _fmt_page(page: Any) -> str:
    """
    Normalise a page value for display. Pinecone returns numeric
    metadata as float (protobuf Struct has no int type), so
    page=10 comes back as 10.0 — cast it back to a clean int.
    Anything missing/non-numeric renders as "-" instead of raising.
    """
    if isinstance(page, bool):
        return "-"
    if isinstance(page, (int, float)):
        return str(int(page))
    return "-"


_SENTENCE_END = re.compile(r'[.!?]["\')\]]*(?:\s|$)')


def _trim_to_sentence(text: str) -> str:
    """Cut a truncated answer back to its last complete sentence and flag it.
    Text with no sentence end is returned stripped, plus the note."""
    text = (text or "").rstrip()
    ends = [m.end() for m in _SENTENCE_END.finditer(text)]
    # Ignore a sentence end that is really a trailing citation-less fragment
    if ends and ends[-1] > 0:
        text = text[:ends[-1]].rstrip()
    return text + TRUNCATION_NOTE


HISTORY_CHAR_BUDGET = 12_000


def _trim_history(history, budget: int = HISTORY_CHAR_BUDGET):
    """Keep the most recent (role, text) turns whose text fits in `budget` characters,
    dropping the oldest first. A turn is kept whole or not at all, and the result
    always starts with a user turn."""
    kept, used = [], 0
    for role, text in reversed(list(history or [])):
        text = str(text or "").strip()
        if not text:
            continue
        if used + len(text) > budget:
            break
        kept.append(("user" if role == "user" else "assistant", text))
        used += len(text)
    kept.reverse()
    while kept and kept[0][0] != "user":
        kept.pop(0)
    return kept


def _format_history(history) -> str:
    """Render history as a prompt block ('' if none). Used where real multi-turn
    contents are not available (Vertex path)."""
    turns = _trim_history(history)
    if not turns:
        return ""
    lines = [f"{'User' if r == 'user' else 'Assistant'}: {t}" for r, t in turns]
    return "Conversation so far:\n" + "\n".join(lines) + "\n" + HISTORY_INSTRUCTION + "\n\n"


def generate_answer(
    query: str,
    hits: List[Dict[str, Any]],
    max_chars_context: int = 12_000,
    return_meta: bool = False,
    mode: str = "answer",
    history=None,
):
    """
    Generate a cited, plain-English answer from retrieved chunks.

    Parameters
    ----------
    query             : the user's question
    hits              : ranked list of chunk dicts  {"text", "source", "page", …}
    max_chars_context : safety cap on total context length sent to the model
    mode              : "answer" (default) or "summary" (whole-document overview)
    history           : optional full list of (role, text) turns, oldest first
                        (trimmed to ~12,000 characters, oldest dropped first)
    return_meta       : if True, return (answer, meta) instead of just the answer.
                        meta = {"fallback_used", "empty_context", "error", "usage",
                        "latency_ms", "model", "provider", "finish_reason",
                        "context_labels", "num_sources_supplied", "mode"}.
                        Used by the evaluation harness; the app leaves it False.

    Returns
    -------
    str — Gemini's answer with inline citations, or a readable fallback.
    (or a (str, dict) tuple when return_meta=True)
    """
    context, labels = _build_context(hits, max_chars=max_chars_context)
    meta: Dict[str, Any] = {
        "fallback_used": False,
        "empty_context": False,
        "error": None,
        "usage": None,
        "latency_ms": None,
        "model": GEMINI_MODEL,
        "attempts": 0,
        "fallback_model_used": False,
        "provider": GEMINI_PROVIDER,
        "finish_reason": None,
        "context_labels": labels,
        "num_sources_supplied": len(labels),
        "mode": mode,
    }

    def _out(text: str):
        return (text, meta) if return_meta else text

    if not context.strip():
        meta["empty_context"] = True
        return _out(
            "I couldn't find any relevant text in the document to answer "
            "your question. Try rephrasing or uploading a different document."
        )

    plan = [GEMINI_MODEL] * (len(_RETRY_DELAYS) + 1)
    use_fallback = bool(GEMINI_FALLBACK_MODEL) and GEMINI_FALLBACK_MODEL != GEMINI_MODEL

    t0 = time.perf_counter()
    last_exc: Exception | None = None
    thinking = None            # None -> GEMINI_THINKING; "minimal" after an empty MAX_TOKENS
    empty_retried = False
    try:
        n = 0
        while True:
            model = plan[n] if n < len(plan) else GEMINI_FALLBACK_MODEL
            n += 1
            meta["attempts"] = n
            meta["model"] = model
            meta["fallback_model_used"] = n > len(plan)
            try:
                text, usage, finish = _generate_with_gemini(
                    query, context, model=model, mode=mode,
                    history=history, thinking=thinking)
                meta.update(usage=usage, finish_reason=finish)
                if not (text or "").strip():
                    if finish == "MAX_TOKENS" and not empty_retried:
                        empty_retried = True
                        thinking = "minimal"
                        print("[rag.py] empty MAX_TOKENS response; retrying with minimal thinking")
                        continue
                    raise RuntimeError(f"EmptyResponse: finish_reason={finish}")
                if finish == "MAX_TOKENS":
                    text = _trim_to_sentence(text)
                return _out(text)
            except Exception as exc:
                last_exc = exc
                print(f"[rag.py] Gemini attempt {n} ({model}) failed: "
                      f"{type(exc).__name__}: {exc}")
                if str(exc).startswith("EmptyResponse"):
                    break
                if not _is_transient(exc):
                    break
                if n < len(plan):
                    _sleep(_RETRY_DELAYS[n - 1])
                elif n == len(plan) and use_fallback:
                    continue
                else:
                    break
        err = (str(last_exc) if str(last_exc).startswith("EmptyResponse")
               else f"{type(last_exc).__name__}: {last_exc}")
        meta.update(fallback_used=True, error=err)
        return _out(_fallback_extract(query, hits))
    finally:
        meta["latency_ms"] = (time.perf_counter() - t0) * 1000.0


# ── Context builder ───────────────────────────────────────────────────────────
def _build_context(
    hits: List[Dict[str, Any]],
    max_chars: int = 12_000,
) -> tuple[str, List[str]]:
    """
    Format retrieved chunks as a numbered source list:

        [1] SOURCE=report.pdf  PAGE=3
            <chunk text>

        [2] SOURCE=report.pdf  PAGE=7
            <chunk text>
        …

    Returns (context_string, citation_labels).
    """
    parts: List[str] = []
    citation_map: List[str] = []
    running = 0

    for i, h in enumerate(hits, start=1):
        src = h.get("source", "Unknown source")
        page = _fmt_page(h.get("page"))
        txt = (h.get("text") or "").strip()
        label = f"[{i}] SOURCE={src}  PAGE={page}"
        block = f"{label}\n{txt}\n"

        if running + len(block) > max_chars:
            remaining = max_chars - running
            if remaining <= 0:
                break
            block = block[:remaining]

        parts.append(block)
        citation_map.append(f"{Path(str(src)).name} (page {page})")
        running += len(block)

        if running >= max_chars:
            break

    return "\n\n".join(parts), citation_map


# ── Gemini backend ────────────────────────────────────────────────────────────
def _generate_with_gemini(query: str, context: str, model: str = GEMINI_MODEL,
                          mode: str = "answer", history=None, thinking: str | None = None):
    """
    Call Gemini and return (answer_text, usage_dict_or_None, finish_reason_or_None).
    Dispatches on GEMINI_PROVIDER; prompts and parameters are the same for both.
    """
    template = SUMMARY_TEMPLATE if mode == "summary" else USER_TEMPLATE
    max_tokens = SUMMARY_MAX_OUTPUT_TOKENS if mode == "summary" else MAX_OUTPUT_TOKENS
    if GEMINI_PROVIDER == "aistudio":
        # Real multi-turn contents: earlier turns as-is, document context on the last turn.
        prompt = template.format(question=query, context=context, history_block="")
        return _generate_with_aistudio(prompt, model, max_tokens, thinking,
                                       history=_trim_history(history))
    prompt = template.format(question=query, context=context,
                             history_block=_format_history(history))
    if GEMINI_PROVIDER != "vertex":
        raise ValueError(
            f"Unknown GEMINI_PROVIDER={GEMINI_PROVIDER!r} (use 'vertex' or 'aistudio')")
    return _generate_with_vertex(prompt, model, max_tokens)


def _generate_with_vertex(prompt: str, model_name: str = GEMINI_MODEL,
                          max_tokens: int = MAX_OUTPUT_TOKENS):
    """Vertex AI path (original behaviour)."""
    _init_vertex()

    from vertexai.generative_models import GenerativeModel, GenerationConfig

    model = GenerativeModel(
        model_name=model_name,
        system_instruction=SYSTEM_INSTRUCTIONS,
    )

    response = model.generate_content(
        prompt,
        generation_config=GenerationConfig(
            temperature=TEMPERATURE,              # low temperature → factual, consistent answers
            max_output_tokens=max_tokens,
        ),
    )

    usage = None
    um = getattr(response, "usage_metadata", None)
    if um is not None:
        usage = {
            "prompt_tokens": getattr(um, "prompt_token_count", None),
            "output_tokens": getattr(um, "candidates_token_count", None),
            "thinking_tokens": None,
            "total_tokens": getattr(um, "total_token_count", None),
        }
    return (response.text or "").strip(), usage, None


_GENAI_CLIENT = None


def _get_genai_client():
    """Create the Gemini API (AI Studio) client once per process."""
    global _GENAI_CLIENT
    if _GENAI_CLIENT is None:
        if not GEMINI_API_KEY:
            raise EnvironmentError(
                "GEMINI_PROVIDER=aistudio but GEMINI_API_KEY is not set. "
                "Add it to your .env file.")
        from google import genai
        from google.genai import types
        _GENAI_CLIENT = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS),
        )
    return _GENAI_CLIENT


def _thinking_config(model: str, setting: str | None):
    """ThinkingConfig for the AI Studio path, or None to send nothing.
    "default" sends nothing; "off" maps to the minimal level (newer models cannot
    fully disable thinking). Models that predate thinking get nothing."""
    from google.genai import types

    setting = (setting or GEMINI_THINKING or "default").strip().lower()
    if setting == "default" or model.startswith(("gemini-1.", "gemini-2.0")):
        return None
    if setting == "off":
        setting = "minimal"
    try:
        return types.ThinkingConfig(thinking_level=setting.upper())
    except Exception:
        return types.ThinkingConfig(thinking_budget=512)


def _generate_with_aistudio(prompt: str, model: str = GEMINI_MODEL,
                            max_tokens: int = MAX_OUTPUT_TOKENS,
                            thinking: str | None = None, history=None):
    """Gemini API path, using an AI Studio key. `history` = [(role, text)] turns."""
    from google.genai import types

    client = _get_genai_client()
    contents: Any = prompt
    if history:
        contents = [
            types.Content(role="user" if r == "user" else "model",
                          parts=[types.Part(text=t)])
            for r, t in history
        ] + [types.Content(role="user", parts=[types.Part(text=prompt)])]

    def _call(thinking_cfg):
        return client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTIONS,
                temperature=TEMPERATURE,
                max_output_tokens=max_tokens,
                thinking_config=thinking_cfg,
            ),
        )

    cfg = _thinking_config(model, thinking)
    try:
        response = _call(cfg)
    except Exception as exc:
        # The model may not support the thinking option: retry once without it.
        if cfg is not None and "400" in str(exc) and "think" in str(exc).lower():
            print(f"[rag.py] thinking config rejected ({exc}); retrying without it")
            response = _call(None)
        else:
            raise

    finish = None
    if response.candidates:
        fr = response.candidates[0].finish_reason
        finish = getattr(fr, "name", None) or (str(fr) if fr is not None else None)

    try:
        text = response.text or ""
    except Exception:
        text = ""

    um = response.usage_metadata
    usage = None
    if um is not None:
        usage = {
            "prompt_tokens": um.prompt_token_count,
            "output_tokens": um.candidates_token_count,
            "thinking_tokens": um.thoughts_token_count,
            "total_tokens": um.total_token_count,
        }
    return text.strip(), usage, finish


# ── No-LLM fallback ───────────────────────────────────────────────────────────
def _fallback_extract(query: str, hits: List[Dict[str, Any]]) -> str:
    """
    Shown when Gemini is unavailable (e.g. local dev without ADC set up).
    Displays the most relevant raw excerpts in a readable format.
    """
    if not hits:
        return "No retrieved evidence to answer the question."

    prioritised = _prioritise_conclusionish(hits)

    lines = ["**Here's what I found in your document:**", ""]
    for i, h in enumerate(prioritised[:4], start=1):
        src = h.get("source", "Unknown")
        page = _fmt_page(h.get("page"))
        text = (h.get("text") or "").strip().replace("\n", " ")
        snippet = textwrap.shorten(text, width=400, placeholder="…")
        lines.append(f"**[{i}] {Path(str(src)).name} — page {page}**")
        lines.append(snippet)
        lines.append("")

    lines.append(
        "_Note: AI explanation is unavailable right now. "
        "Showing raw excerpts from your document._"
    )
    return "\n".join(lines)


def _prioritise_conclusionish(hits: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Heuristic: surface chunks that contain conclusion/results language first."""
    KEYWORDS = (
        "conclusion", "results", "findings", "outcome",
        "discussion", "summary", "key", "important", "main",
    )

    def score(h: Dict[str, Any]) -> int:
        t = (h.get("text") or "").lower()
        return sum(1 for k in KEYWORDS if k in t)

    return sorted(hits, key=score, reverse=True)
