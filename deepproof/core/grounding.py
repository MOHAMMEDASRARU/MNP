"""Deterministic grounding checker verifying agent findings against raw tool outputs."""

from __future__ import annotations

import re
from typing import Any

# Canonical and Claude-alias tool names mapped to canonical tool keys
CANONICAL_TOOLS: tuple[str, ...] = (
    "metadata",
    "image_detector",
    "reconstruction",
    "physics_checker",
    "semantic_inspector",
    "asr",
    "voice_detector",
    "lipsync",
    "factcheck",
)

TOOL_ALIASES: dict[str, str] = {
    "metadata": "metadata",
    "inspect_metadata": "metadata",
    "image_detector": "image_detector",
    "detect_image_forgery": "image_detector",
    "reconstruction": "reconstruction",
    "test_vae_reconstruction": "reconstruction",
    "physics_checker": "physics_checker",
    "check_facial_physics": "physics_checker",
    "semantic_inspector": "semantic_inspector",
    "inspect_semantics": "semantic_inspector",
    "asr": "asr",
    "transcribe_audio": "asr",
    "voice_detector": "voice_detector",
    "detect_voice_spoof": "voice_detector",
    "lipsync": "lipsync",
    "check_lipsync": "lipsync",
    "factcheck": "factcheck",
    "factcheck_claims": "factcheck",
}

_TOOL_NAME_RE = re.compile(
    r"\b(" + "|".join(sorted(TOOL_ALIASES.keys(), key=len, reverse=True)) + r")\b",
    flags=re.IGNORECASE,
)

# Language names <-> ISO codes (canonicalized lowercase full name)
ISO_TO_LANGUAGE: dict[str, str] = {
    "en": "english",
    "ta": "tamil",
    "hi": "hindi",
    "fr": "french",
    "es": "spanish",
    "de": "german",
    "ar": "arabic",
    "zh": "chinese",
    "ja": "japanese",
    "ko": "korean",
    "te": "telugu",
    "ml": "malayalam",
    "kn": "kannada",
    "bn": "bengali",
    "mr": "marathi",
    "gu": "gujarati",
    "pa": "punjabi",
    "ur": "urdu",
    "pt": "portuguese",
    "ru": "russian",
    "it": "italian",
    "nl": "dutch",
    "tr": "turkish",
    "pl": "polish",
    "vi": "vietnamese",
    "id": "indonesian",
    "th": "thai",
}

LANGUAGE_SYNONYMS: dict[str, str] = {
    **{name: name for name in ISO_TO_LANGUAGE.values()},
    "mandarin": "chinese",
    "cantonese": "chinese",
}

# "polish" lowercase is an ordinary English noun/verb ("visual polish"), so require capitalized "Polish"
_AMBIGUOUS_LOWERCASE_LANGS = {"polish"}
_UNAMBIGUOUS_LANGS = sorted(set(LANGUAGE_SYNONYMS.keys()) - _AMBIGUOUS_LOWERCASE_LANGS, key=len, reverse=True)
_LANG_NAME_RE = re.compile(r"\b(" + "|".join(_UNAMBIGUOUS_LANGS) + r")\b", flags=re.IGNORECASE)
_CAP_LANG_RE = re.compile(r"\b(Polish)\b")
_EXPLICIT_ISO_RE = re.compile(
    r"(?:\b(?:language|lang)\s*[:=]\s*|\bin\s+\(|\()([a-z]{2})\b",
    flags=re.IGNORECASE,
)

_URL_RE = re.compile(r"https?://[^\s<>()\"'\]]+", flags=re.IGNORECASE)
_CLOCK_TS_RE = re.compile(r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?(?:\.(\d+))?\b")
_UNIT_TS_RE = re.compile(
    r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)\s*(ms|seconds|second|secs|sec|s)\b",
    flags=re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?)(%?)(?![A-Za-z0-9_])")
_HEX_TOKEN_RE = re.compile(r"\b[0-9a-f]{8,}\b", flags=re.IGNORECASE)

_TIMESTAMP_KEYS = {"start", "end", "start_sec", "end_sec", "duration", "duration_sec", "timestamp"}
_TIME_REGION_TOOLS = {"voice_detector", "lipsync"}


def _normalize_url(url: str) -> str:
    cleaned = url.strip().rstrip(".,;:!?)]'\"")
    if cleaned.lower().startswith(("http://", "https://")):
        scheme, rest = cleaned.split("://", 1)
        cleaned = f"{scheme.lower()}://{rest}"
    return cleaned.rstrip("/")


def _extract_urls(text: str) -> tuple[list[str], str]:
    urls: list[str] = []

    def _repl(match: re.Match[str]) -> str:
        norm = _normalize_url(match.group(0))
        if norm:
            urls.append(norm)
        return " "

    masked = _URL_RE.sub(_repl, text)
    return urls, masked


def _extract_timestamps(text: str) -> tuple[list[tuple[str, float, bool]], str]:
    """Return ``([(raw, seconds, has_decimal), ...], masked_text)``."""
    found: list[tuple[str, float, bool]] = []

    def _clock_repl(match: re.Match[str]) -> str:
        p1, p2, p3, frac = match.groups()
        has_dec = frac is not None
        sec_frac = float(f"0.{frac}") if frac else 0.0
        if p3 is not None:
            secs = int(p1) * 3600 + int(p2) * 60 + int(p3) + sec_frac
        else:
            secs = int(p1) * 60 + int(p2) + sec_frac
        found.append((match.group(0), float(secs), has_dec))
        return " "

    def _unit_repl(match: re.Match[str]) -> str:
        num_str, unit = match.group(1), match.group(2).lower()
        val = float(num_str)
        if unit == "ms":
            val = val / 1000.0
        has_dec = "." in num_str and unit != "ms"
        found.append((match.group(0), val, has_dec))
        return " "

    masked = _CLOCK_TS_RE.sub(_clock_repl, text)
    masked = _UNIT_TS_RE.sub(_unit_repl, masked)
    return found, masked


def _extract_languages(text: str) -> set[str]:
    langs: set[str] = set()
    for m in _LANG_NAME_RE.finditer(text):
        canon = LANGUAGE_SYNONYMS.get(m.group(1).lower())
        if canon:
            langs.add(canon)
    for m in _CAP_LANG_RE.finditer(text):
        canon = LANGUAGE_SYNONYMS.get(m.group(1).lower())
        if canon:
            langs.add(canon)
    for m in _EXPLICIT_ISO_RE.finditer(text):
        canon = ISO_TO_LANGUAGE.get(m.group(1).lower())
        if canon:
            langs.add(canon)
    return langs


def _extract_tools(text: str) -> set[str]:
    tools: set[str] = set()
    for m in _TOOL_NAME_RE.finditer(text):
        canon = TOOL_ALIASES.get(m.group(1).lower())
        if canon:
            tools.add(canon)
    return tools


def _extract_numbers(text: str) -> list[tuple[str, float, bool, int]]:
    """Return ``[(raw_token, numeric_val, is_percent, decimal_places), ...]`` from masked text."""
    # Strip long hex hashes so SHA-256 prefixes aren't misread as numeric metrics
    cleaned = _HEX_TOKEN_RE.sub(" ", text)
    items: list[tuple[str, float, bool, int]] = []
    for m in _NUMBER_RE.finditer(cleaned):
        num_str, pct = m.group(1), m.group(2)
        dec_places = len(num_str.split(".", 1)[1]) if "." in num_str else 0
        items.append((m.group(0), float(num_str), bool(pct), dec_places))
    return items


def _collect_tool_grounding_facts(tool_outputs: dict[str, Any]) -> dict[str, Any]:
    """Collect grounded URLs, timestamps, tool names, languages, and numbers from tool outputs."""
    ref_urls: set[str] = set()
    ref_timestamps: list[float] = []
    ref_tools: set[str] = set()
    ref_languages: set[str] = set()
    ref_numbers: list[float] = []

    def _walk(obj: Any, parent_key: str = "", active_tool: str = "") -> None:
        if obj is None or isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            val = float(obj)
            ref_numbers.append(val)
            if parent_key.lower() in _TIMESTAMP_KEYS:
                ref_timestamps.append(val)
            return
        if isinstance(obj, str):
            urls, after_urls = _extract_urls(obj)
            ref_urls.update(urls)
            ts_list, after_ts = _extract_timestamps(after_urls)
            ref_timestamps.extend(sec for _, sec, _ in ts_list)
            ref_languages.update(_extract_languages(after_urls))
            if parent_key.lower() in {"language", "lang", "speech_language"}:
                canon = ISO_TO_LANGUAGE.get(obj.strip().lower()) or LANGUAGE_SYNONYMS.get(
                    obj.strip().lower()
                )
                if canon:
                    ref_languages.add(canon)
            for _, num_val, is_pct, _ in _extract_numbers(after_ts):
                ref_numbers.append(num_val)
                if is_pct:
                    ref_numbers.append(num_val / 100.0)
            return
        if isinstance(obj, dict):
            tool_ctx = active_tool
            if isinstance(obj.get("tool"), str) and obj["tool"].strip():
                t_canon = TOOL_ALIASES.get(obj["tool"].strip().lower(), obj["tool"].strip().lower())
                ref_tools.add(t_canon)
                tool_ctx = t_canon
            for k, v in obj.items():
                k_str = str(k)
                k_canon = TOOL_ALIASES.get(k_str.lower())
                if k_canon:
                    ref_tools.add(k_canon)
                _walk(v, parent_key=k_str, active_tool=k_canon or tool_ctx)
            return
        if isinstance(obj, (list, tuple)):
            if (
                parent_key == "bbox"
                and active_tool in _TIME_REGION_TOOLS
                and len(obj) == 4
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj)
            ):
                ref_timestamps.append(float(obj[0]) / 1000.0)
                ref_timestamps.append(float(obj[2]) / 1000.0)
            for item in obj:
                _walk(item, parent_key=parent_key, active_tool=active_tool)

    if isinstance(tool_outputs, dict):
        for k, v in tool_outputs.items():
            k_canon = TOOL_ALIASES.get(str(k).lower(), str(k).lower())
            ref_tools.add(k_canon)
            _walk(v, parent_key=str(k), active_tool=k_canon)

    return {
        "urls": ref_urls,
        "timestamps": ref_timestamps,
        "tools": ref_tools,
        "languages": ref_languages,
        "numbers": ref_numbers,
    }


def _number_matches(val: float, dec_places: int, refs: list[float], is_percent: bool = False) -> bool:
    """Return True if ``val`` matches any reference value (allowing 2-decimal rounding)."""
    candidates = [val]
    if is_percent:
        candidates.append(val / 100.0)
    tol = 0.005001 if dec_places <= 2 else 1e-6
    for cand in candidates:
        for ref in refs:
            if abs(cand - ref) <= tol:
                return True
    return False


def _timestamp_matches(sec: float, has_dec: bool, raw: str, ref_timestamps: list[float]) -> bool:
    """Return True if timestamp ``sec`` matches any timestamp in tool outputs (to 2 decimals)."""
    tol = 0.005001 if (has_dec or ":" not in raw) else 0.500001
    for ref in ref_timestamps:
        if abs(sec - ref) <= 0.005001:
            return True
        if ":" in raw and not has_dec and abs(sec - round(ref)) <= 1e-6 and tol >= 0.5:
            return True
    return False


def check_grounding(
    key_findings: list[str],
    tool_outputs: dict[str, Any],
) -> dict[str, Any]:
    """Verify every number, timestamp, tool name, language, and URL in ``key_findings`` against ``tool_outputs``.

    Args:
        key_findings: List of plain-language finding strings returned by the agent.
        tool_outputs: Structured dict of tool outputs returned during the run.

    Returns:
        ``{"ok": bool, "ungrounded": [{"index": int, "finding": str, "reasons": [...], "items": {...}}, ...]}``
    """
    refs = _collect_tool_grounding_facts(tool_outputs or {})
    ungrounded: list[dict[str, Any]] = []

    for idx, raw_finding in enumerate(key_findings or []):
        finding = str(raw_finding).strip()
        if not finding:
            continue

        reasons: list[str] = []
        missing_items: dict[str, list[str]] = {
            "urls": [],
            "tools": [],
            "languages": [],
            "timestamps": [],
            "numbers": [],
        }

        urls, after_urls = _extract_urls(finding)
        for u in urls:
            if u not in refs["urls"]:
                missing_items["urls"].append(u)
                reasons.append(f"URL '{u}' not present in tool outputs")

        for t_name in sorted(_extract_tools(after_urls)):
            if t_name not in refs["tools"]:
                missing_items["tools"].append(t_name)
                reasons.append(f"Tool '{t_name}' not present in tool outputs")

        for lang in sorted(_extract_languages(after_urls)):
            if lang not in refs["languages"]:
                missing_items["languages"].append(lang)
                reasons.append(f"Language '{lang}' not present in tool outputs")

        ts_list, after_ts = _extract_timestamps(after_urls)
        for raw_ts, sec, has_dec in ts_list:
            if not _timestamp_matches(sec, has_dec, raw_ts, refs["timestamps"]):
                missing_items["timestamps"].append(raw_ts)
                reasons.append(f"Timestamp '{raw_ts}' ({sec:.2f}s) not present in tool outputs")

        # Mask tool aliases and language names so identifiers containing numbers don't re-trigger
        after_ident = _TOOL_NAME_RE.sub(" ", after_ts)
        for raw_num, num_val, is_pct, dec_places in _extract_numbers(after_ident):
            if not _number_matches(num_val, dec_places, refs["numbers"], is_percent=is_pct):
                missing_items["numbers"].append(raw_num)
                reasons.append(f"Number '{raw_num}' not supported by tool outputs")

        if reasons:
            ungrounded.append(
                {
                    "index": idx,
                    "finding": finding,
                    "reasons": reasons,
                    "items": missing_items,
                }
            )

    return {
        "ok": len(ungrounded) == 0,
        "ungrounded": ungrounded,
    }

