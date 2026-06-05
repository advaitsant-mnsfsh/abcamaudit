import asyncio
import hashlib
import json
from json import JSONDecodeError
import os
import urllib.request
import urllib.error
from dataclasses import dataclass
from typing import Any


SPEC_PROMPT = """Your job is to convert raw human input into a structured evaluation specification.

INPUT:
{user_input}

---

TASK:

1. Identify the SINGLE PRIMARY INTENT of the parameter
2. Extract ONLY signals that directly contribute to that intent
3. IGNORE all secondary UX aspects

---

CRITICAL RULES:

- You MUST define:
  - primary_intent (ONE concept only)
  - allowed_concepts (list containing ONLY the primary intent)

- DO NOT include unrelated UX concepts like:
  - cost clarity (unless explicitly primary)
  - usability
  - trust
  - general UX improvements

- Signals must ONLY relate to the primary intent

---

OUTPUT JSON:

{{
  "parameter": "<name>",
  "primary_intent": "<single concept>",
  "allowed_concepts": ["<same as primary_intent>"],
  "signals": [
    {{
      "name": "<signal_name>",
      "concept": "<must equal primary_intent>",
      "impact": "high | medium | low",
      "description": "<what it represents>",
      "semantic_indicators": [
        "<phrase>",
        "<phrase>"
      ]
    }}
  ]
}}

Return ONLY JSON.
"""


EVAL_PROMPT = """You are a UX change evaluation engine.

INPUT:
1. Evaluation specification (signals, concepts, impact, primary_intent, allowed_concepts)
2. OCR text from detected UI changes

EVALUATION SPECIFICATION:
{spec_json}

OCR TEXT:
{ocr_text}

---

TASK:

Determine whether the detected UI change is relevant STRICTLY for the given parameter.

---

SCOPE ENFORCEMENT:

- You must ONLY evaluate relevance within the parameter’s scope
- The parameter scope is defined by:
  - primary_intent
  - allowed_concepts

- A change is relevant ONLY if it matches signals belonging to allowed_concepts
- Ignore any UX impact outside these concepts

---

STRICT RELEVANCE CRITERIA:

A change is relevant ONLY if ALL conditions are met:

1. It semantically matches a defined signal
2. The signal’s concept is within allowed_concepts
3. The OCR evidence is meaningful and complete
4. The concept MUST equal primary_intent (not just be in allowed_concepts)

If ANY condition fails:
- relevant = false
- matches = []

---

NOISE FILTERING:

Ignore:
- single words
- partial or cropped text
- repeated fragments
- zoomed text portions
- non-meaningful UI fragments

Prefer:
- complete phrases
- user-facing labels
- actionable UI text

---

DECISION RULE:

- If unsure → return relevant = false
- Do NOT infer beyond the given specification
- Do NOT generalize across UX concepts

---

OUTPUT JSON:

{{
  "relevant": true | false,
  "matches": [
    {{
      "signal": "<signal_name>",
      "concept": "<concept_name>",
      "impact": "high | medium | low",
      "evidence": "<exact phrase from OCR>"
    }}
  ],
  "reason": "<short explanation>"
}}

Return ONLY JSON.
"""


def _extract_output_text(resp_json: dict) -> str:
    pieces: list[str] = []
    for item in resp_json.get("output", []) or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for content in item.get("content", []) or []:
            if isinstance(content, dict) and content.get("type") == "output_text":
                t = content.get("text")
                if isinstance(t, str) and t.strip():
                    pieces.append(t)
    return "\n".join(pieces).strip()


def _call_openai_responses_api(*, api_key: str, model: str, prompt: str) -> dict:
    body = {
        "model": model,
        "input": prompt,
        # Strict JSON output.
        "format": {"type": "json_object"},
    }

    req = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=90) as resp:
        data = resp.read()
    return json.loads(data.decode("utf-8"))


def _call_gemini_generate_content(*, api_key: str, model: str, prompt: str) -> dict:
    """
    Calls Google Generative Language API (Gemini) generateContent endpoint.
    Returns the raw JSON response.
    """
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        # Ask Gemini to return strict JSON text (still validate after).
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.2,
        },
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = resp.read()
        return json.loads(data.decode("utf-8"))
    except urllib.error.HTTPError as e:
        # Read response body for actionable error details.
        try:
            raw = e.read() or b""
            text = raw.decode("utf-8", errors="replace")
            # Keep message compact (FastAPI will include it in response detail).
            if len(text) > 2000:
                text = text[:2000] + "…"
        except Exception:
            text = ""
        raise RuntimeError(f"Gemini HTTP {getattr(e, 'code', '???')}: {text or str(e)}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Gemini connection error: {e}") from e


def _extract_gemini_text(resp_json: dict) -> str:
    if "error" in resp_json:
        err_msg = resp_json["error"].get("message", "Unknown Gemini API error")
        raise RuntimeError(f"Gemini API returned an error: {err_msg}")
    try:
        cand = (resp_json.get("candidates") or [])[0]
        content = cand.get("content") or {}
        parts = content.get("parts") or []
        texts = []
        for p in parts:
            if isinstance(p, dict) and isinstance(p.get("text"), str):
                texts.append(p["text"])
        return "\n".join(texts).strip()
    except Exception:
        return ""


def _get_openai_api_key(request_api_key: str | None) -> str:
    if request_api_key and request_api_key.strip():
        return request_api_key.strip()
    env_key = os.environ.get("OPENAI_API_KEY") or ""
    if not env_key:
        raise RuntimeError("Missing OpenAI API key. Set OPENAI_API_KEY or provide api_key in the request.")
    return env_key


def _get_model() -> str:
    # Default to Gemini unless explicitly overridden.
    return (
        os.environ.get("GEMINI_MODEL")
        or os.environ.get("OPENAI_MODEL")
        or "gemini-2.5-flash"
    )


def _load_dotenv_if_present():
    """
    Minimal .env loader (no external dependency).
    Loads key=value lines from `.env` into process env only if the key is not already set.

    Searches (in order):
    - repo root: `<repo>/.env`
    - backend dir: `<repo>/backend/.env`
    - current working directory: `./.env`
    """
    def load_file(env_path: str) -> None:
        if not os.path.isfile(env_path):
            return
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s or s.startswith("#") or "=" not in s:
                        continue
                    k, v = s.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if not k:
                        continue
                    if os.environ.get(k) is None:
                        os.environ[k] = v
        except Exception:
            return

    try:
        here = os.path.dirname(os.path.abspath(__file__))
        repo_root = os.path.dirname(here)
        load_file(os.path.join(repo_root, ".env"))
        load_file(os.path.join(here, ".env"))
        load_file(os.path.join(os.getcwd(), ".env"))
    except Exception:
        return


def _get_gemini_api_key(override_key: str | None) -> str:
    candidates = [
        (override_key or "").strip(),
        (os.environ.get("GEMINI_API_KEY") or "").strip(),
        (os.environ.get("GEMINI_API_Key") or "").strip(),
        (os.environ.get("GOOGLE_API_KEY") or "").strip(),
    ]
    for c in candidates:
        if c:
            return c
    raise RuntimeError("Missing Gemini API key. Set GEMINI_API_KEY / GEMINI_API_Key / GOOGLE_API_KEY or pass api_key.")


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_spec(spec: dict):
    assert isinstance(spec, dict)
    assert isinstance(spec.get("parameter"), str) and spec["parameter"].strip()
    assert isinstance(spec.get("signals"), list)
    for s in spec["signals"]:
        assert isinstance(s, dict)
        assert isinstance(s.get("name"), str) and s["name"].strip()
        assert isinstance(s.get("concept"), str) and s["concept"].strip()
        assert s.get("impact") in ("high", "medium", "low")
        assert isinstance(s.get("description"), str)
        assert isinstance(s.get("semantic_indicators"), list)
        for ind in s["semantic_indicators"]:
            assert isinstance(ind, str)


def validate_evaluation(result: dict):
    assert isinstance(result, dict)
    assert isinstance(result.get("relevant"), bool)
    assert isinstance(result.get("matches"), list)
    for m in result["matches"]:
        assert isinstance(m, dict)
        assert isinstance(m.get("signal"), str)
        assert isinstance(m.get("concept"), str)
        assert m.get("impact") in ("high", "medium", "low")
        assert isinstance(m.get("evidence"), str)
    assert isinstance(result.get("reason"), str)


_SPEC_CACHE: dict[str, dict] = {}


_load_dotenv_if_present()


async def generate_evaluation_spec(*, user_input: str, api_key: str | None = None) -> dict:
    user_input = (user_input or "").strip()
    if not user_input:
        raise ValueError("parameter_input is required.")

    cache_key = _hash_text(user_input)
    cached = _SPEC_CACHE.get(cache_key)
    if cached:
        return cached

    model = _get_model()
    prompt = SPEC_PROMPT.format(user_input=user_input)

    if model.lower().startswith("gemini"):
        key = _get_gemini_api_key(api_key)
        resp_json = await asyncio.to_thread(_call_gemini_generate_content, api_key=key, model=model, prompt=prompt)
        out_text = _extract_gemini_text(resp_json)
    else:
        key = _get_openai_api_key(api_key)
        resp_json = await asyncio.to_thread(_call_openai_responses_api, api_key=key, model=model, prompt=prompt)
        out_text = _extract_output_text(resp_json)

    if not out_text:
        raise RuntimeError("Spec generation returned empty output.")
    try:
        spec = json.loads(out_text)
    except JSONDecodeError as e:
        snippet = out_text[:800] + ("…" if len(out_text) > 800 else "")
        raise RuntimeError(f"Spec JSON parse failed: {e}. Output starts with: {snippet!r}") from e
    validate_spec(spec)
    _SPEC_CACHE[cache_key] = spec
    return spec


async def evaluate_change(*, spec: dict, ocr_text: str, api_key: str | None = None) -> dict:
    model = _get_model()

    spec_json = json.dumps(spec, ensure_ascii=False, indent=2)
    prompt = EVAL_PROMPT.format(spec_json=spec_json, ocr_text=(ocr_text or "").strip())

    if model.lower().startswith("gemini"):
        key = _get_gemini_api_key(api_key)
        resp_json = await asyncio.to_thread(_call_gemini_generate_content, api_key=key, model=model, prompt=prompt)
        out_text = _extract_gemini_text(resp_json)
    else:
        key = _get_openai_api_key(api_key)
        resp_json = await asyncio.to_thread(_call_openai_responses_api, api_key=key, model=model, prompt=prompt)
        out_text = _extract_output_text(resp_json)

    if not out_text:
        raise RuntimeError("Change evaluation returned empty output.")
    try:
        result = json.loads(out_text)
    except JSONDecodeError as e:
        snippet = out_text[:800] + ("…" if len(out_text) > 800 else "")
        raise RuntimeError(f"Evaluation JSON parse failed: {e}. Output starts with: {snippet!r}") from e
    validate_evaluation(result)
    return result
