"""Claim fact-checking (Claude + web search) and multilingual rule-based scam-pattern detection."""

from __future__ import annotations

import json
import logging
import re
from typing import Any
from urllib.parse import quote_plus

import httpx

import config
from tools.base import clamp01, make_tool_result

logger = logging.getLogger("deepproof.tools.factcheck")

SCAM_PATTERNS: dict[str, tuple[str, tuple[str, ...]]] = {
    "urgency": (
        "High-pressure urgency or deadline threat detected",
        (
            "urgent", "immediately", "right now", "within 2 hours", "within an hour", "act fast",
            "account will be blocked", "suspended today", "expire today", "last warning",
            "அவசரம்", "உடனடியாக", "இப்போதே", "तुरंत", "तुरन्त", "जल्दी", "अभी", "आखिरी चेतावनी",
        ),
    ),
    "otp_or_bank_details": (
        "Sensitive OTP, PIN, KYC, or bank credential request detected",
        (
            "otp", "one time password", "one-time password", "cvv", "pin number", "atm pin",
            "bank details", "account number", "ifsc", "kyc", "aadhaar", "pan card", "credit card",
            "ஓடிபி", "கடவுச்சொல்", "வங்கி விவரம்", "கணக்கு விவரம்", "கணக்கு எண்",
            "ओटीपी", "पिन", "खाता संख्या", "खाता नंबर", "बैंक विवरण", "आधार", "केवाईसी",
        ),
    ),
    "official_or_relative_impersonation": (
        "Possible official authority or distressed relative impersonation pattern detected",
        (
            "police", "cbi", "ncb", "customs", "rbi", "income tax", "cyber cell", "trai",
            "arrest warrant", "digital arrest", "supreme court", "judge", "kidnapped", "accident",
            "hospital emergency", "don't tell anyone",
            "காவல்துறை", "அதிகாரி", "நீதிமன்றம்", "விபத்து",
            "पुलिस", "सीबीआई", "कस्टम", "अधिकारी", "डिजिटल अरेस्ट", "गिरफ्तारी", "दुर्घटना",
        ),
    ),
    "money_transfer_request": (
        "Direct money transfer, UPI, bail, or fee payment request detected",
        (
            "transfer money", "send money", "pay immediately", "upi", "gpay", "google pay",
            "phonepe", "paytm", "wire transfer", "gift card", "bail money", "fine amount",
            "processing fee", "crypto", "bitcoin",
            "பணம் அனுப்பு", "பணம் செலுத்து", "யுபிஐ",
            "पैसे भेजो", "पैसे ट्रांसफर", "रुपये भेजो", "जुर्माना", "जमानत",
        ),
    ),
}


def detect_scam_patterns(transcript: str) -> list[dict[str, Any]]:
    """Rule-based multilingual (EN/TA/HI) scam-pattern detector that runs even without an API key."""
    if not transcript or not transcript.strip():
        return []
    low = transcript.lower()
    findings: list[dict[str, Any]] = []
    for category, (warning_msg, keywords) in SCAM_PATTERNS.items():
        hits = [kw for kw in keywords if kw.lower() in low]
        if hits:
            findings.append(
                {
                    "category": category,
                    "matched_terms": hits[:5],
                    "warning": f"{warning_msg} (matched: {', '.join(hits[:4])}).",
                }
            )
    return findings


def extract_claims_with_claude(transcript: str, max_claims: int = 4) -> list[dict[str, str]]:
    """Use Claude to extract verifiable claims and translate non-English claims into English search queries."""
    api_key = config.ANTHROPIC_API_KEY
    if not api_key:
        return []

    import anthropic

    client = anthropic.Anthropic(api_key=api_key, timeout=25.0)
    msg = client.messages.create(
        model=config.ANTHROPIC_MODEL,
        max_tokens=600,
        temperature=0.0,
        system=(
            "You extract objectively verifiable factual claims from speech transcripts (English, Tamil, or Hindi). "
            "Ignore opinions, greetings, small talk, and filler. "
            "For each claim, also provide an accurate English web search query (translating Tamil/Hindi claims into English). "
            'Return ONLY a JSON array of up to 4 objects: [{"claim": "...", "english_query": "..."}]. '
            "If there are no verifiable factual claims, return []."
        ),
        messages=[{"role": "user", "content": transcript[:4000]}],
    )
    raw = "".join(b.text for b in msg.content if hasattr(b, "text")).strip()
    m = re.search(r"\[.*\]", raw, flags=re.DOTALL)
    if not m:
        return []
    parsed = json.loads(m.group(0))
    if not isinstance(parsed, list):
        return []

    out: list[dict[str, str]] = []
    for item in parsed[:max_claims]:
        if isinstance(item, dict) and str(item.get("claim", "")).strip():
            claim_txt = str(item["claim"]).strip()
            query_txt = str(item.get("english_query") or claim_txt).strip()
            out.append({"claim": claim_txt, "english_query": query_txt})
        elif isinstance(item, str) and item.strip():
            out.append({"claim": item.strip(), "english_query": item.strip()})
    return out


def search_web_evidence(query: str, max_results: int = 4) -> list[dict[str, str]]:
    """Search the web via DuckDuckGo (`ddgs`) with Wikipedia API fallback."""
    results: list[dict[str, str]] = []
    try:
        from ddgs import DDGS

        with DDGS(timeout=10) as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                url = str(item.get("href") or item.get("link") or "").strip()
                title = str(item.get("title") or "").strip()
                body = str(item.get("body") or item.get("snippet") or "").strip()
                if url and (title or body):
                    results.append({"title": title, "snippet": body, "url": url})
    except Exception as exc:
        logger.debug("DDGS search failed for query %r: %s", query, exc)

    if results:
        return results[:max_results]

    try:
        url = (
            "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json"
            f"&srlimit={max_results}&srsearch={quote_plus(query)}"
        )
        resp = httpx.get(url, timeout=8.0, headers={"User-Agent": "DeepProof-GenAI/1.0"})
        if resp.status_code == 200:
            payload = resp.json()
            for hit in payload.get("query", {}).get("search", [])[:max_results]:
                title = str(hit.get("title", "")).strip()
                snippet = re.sub(r"<[^>]+>", "", str(hit.get("snippet", ""))).strip()
                page_url = f"https://en.wikipedia.org/wiki/{quote_plus(title.replace(' ', '_'))}"
                if title:
                    results.append({"title": title, "snippet": snippet, "url": page_url})
    except Exception as exc:
        logger.debug("Wikipedia fallback search failed: %s", exc)

    return results[:max_results]


def evaluate_claim_with_claude(claim: str, snippets: list[dict[str, str]]) -> dict[str, Any]:
    """Ask Claude to classify claim using web sources; strictly forces UNVERIFIABLE without sources."""
    sources = [s["url"] for s in snippets if s.get("url")][:3]
    if not snippets or not sources:
        return {
            "claim": claim,
            "verdict": "UNVERIFIABLE",
            "rationale": "No web sources found; cannot confirm or refute without sources.",
            "sources": [],
        }

    api_key = config.ANTHROPIC_API_KEY
    if not api_key:
        return {
            "claim": claim,
            "verdict": "UNVERIFIABLE",
            "rationale": "ANTHROPIC_API_KEY not configured for claim adjudication.",
            "sources": sources,
        }

    import anthropic

    client = anthropic.Anthropic(api_key=api_key, timeout=25.0)
    sources_text = "\n".join(
        f"- [{s['title']}]({s['url']}): {s['snippet']}" for s in snippets if s.get("url")
    )
    prompt = (
        f"Claim: {claim}\n\nWeb Search Sources:\n{sources_text}\n\n"
        "Using ONLY the retrieved sources above, label the claim as SUPPORTED, CONTRADICTED, or UNVERIFIABLE. "
        'Respond strictly as JSON: {"verdict": "SUPPORTED"|"CONTRADICTED"|"UNVERIFIABLE", "reason": "one concise line"}'
    )
    msg = client.messages.create(
        model=config.ANTHROPIC_MODEL,
        max_tokens=220,
        temperature=0.0,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = "".join(b.text for b in msg.content if hasattr(b, "text")).strip()
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    verdict = "UNVERIFIABLE"
    reason = "Retrieved web sources were inconclusive."
    if m:
        parsed = json.loads(m.group(0))
        cand = str(parsed.get("verdict", "UNVERIFIABLE")).upper().strip()
        if cand in {"SUPPORTED", "CONTRADICTED", "UNVERIFIABLE"}:
            verdict = cand
        reason = str(parsed.get("reason") or parsed.get("rationale") or reason).strip()

    # Never output SUPPORTED/CONTRADICTED without external source URLs
    if not sources:
        verdict = "UNVERIFIABLE"

    return {
        "claim": claim,
        "verdict": verdict,
        "rationale": reason,
        "sources": sources,
    }


def verify_transcript_claims(
    transcript: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run rule-based scam detection and (if ANTHROPIC_API_KEY set) Claude claim fact-checking.

    Returns:
        ``(evaluated_claims, scam_patterns, tool_result)``
    """
    if not transcript or not transcript.strip():
        return (
            [],
            [],
            make_tool_result(
                "factcheck",
                applicable=False,
                evidence=["No speech transcript provided for claim fact-checking or scam detection."],
            ),
        )

    scam_patterns = detect_scam_patterns(transcript)
    scam_evidence = [f"Scam pattern warning [{p['category']}]: {p['warning']}" for p in scam_patterns]

    if not config.ANTHROPIC_API_KEY:
        reason = "ANTHROPIC_API_KEY is missing; LLM claim extraction and fact-checking skipped gracefully."
        return (
            [],
            scam_patterns,
            make_tool_result(
                "factcheck",
                applicable=False,
                evidence=[reason] + scam_evidence,
            ),
        )

    try:
        extracted = extract_claims_with_claude(transcript)
    except Exception as exc:
        logger.warning("Claude claim extraction failed: %s", exc)
        return (
            [],
            scam_patterns,
            make_tool_result(
                "factcheck",
                applicable=False,
                evidence=[f"Claim extraction skipped due to LLM error: {exc}"] + scam_evidence,
                error=f"{type(exc).__name__}: {exc}",
            ),
        )

    if not extracted:
        return (
            [],
            scam_patterns,
            make_tool_result(
                "factcheck",
                applicable=False,
                evidence=["No objectively verifiable factual claims extracted from transcript."] + scam_evidence,
            ),
        )

    evaluated: list[dict[str, Any]] = []
    for item in extracted:
        snippets = search_web_evidence(item["english_query"], max_results=4)
        try:
            evaluated.append(evaluate_claim_with_claude(item["claim"], snippets))
        except Exception as exc:
            logger.warning("Claude claim evaluation failed: %s", exc)
            evaluated.append(
                {
                    "claim": item["claim"],
                    "verdict": "UNVERIFIABLE",
                    "rationale": f"Adjudication error: {exc}",
                    "sources": [s["url"] for s in snippets if s.get("url")][:3],
                }
            )

    n_supported = sum(1 for c in evaluated if c["verdict"] == "SUPPORTED")
    n_contradicted = sum(1 for c in evaluated if c["verdict"] == "CONTRADICTED")
    n_unverifiable = sum(1 for c in evaluated if c["verdict"] == "UNVERIFIABLE")

    if n_contradicted > 0 and n_supported == 0:
        fake_score = 0.78
        confidence = 0.60
    elif n_contradicted > 0:
        fake_score = 0.65
        confidence = 0.52
    elif n_supported > 0 and n_unverifiable == 0:
        fake_score = 0.24
        confidence = 0.55
    elif n_supported > 0:
        fake_score = 0.35
        confidence = 0.42
    else:
        fake_score = 0.50
        confidence = 0.25

    evidence: list[str] = [
        f"Checked {len(evaluated)} claim(s): {n_supported} supported, {n_contradicted} contradicted, {n_unverifiable} unverifiable."
    ]
    for item in evaluated:
        srcs = ", ".join(item["sources"]) if item["sources"] else "no external URLs retrieved"
        evidence.append(
            f"[{item['verdict']}] {item['claim']} — {item['rationale']} (Sources: {srcs})"
        )
    evidence.extend(scam_evidence)

    result = make_tool_result(
        "factcheck",
        applicable=True,
        fake_score=clamp01(fake_score),
        confidence=clamp01(confidence),
        evidence=evidence,
        regions=[],
        heatmap_path=None,
        ood_score=None,
        error=None,
    )
    return evaluated, scam_patterns, result


def run_factcheck(transcript: str) -> dict[str, Any]:
    """Public tool-contract entry point for fact-checking a speech transcript."""
    _, _, result = verify_transcript_claims(transcript)
    return result
