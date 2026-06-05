import base64
import json
import os
import urllib.request
import urllib.error
from typing import Any


def _build_vision_prompt(*, parameter_config: dict) -> str:
    """
    Prompt for deterministic-first pipeline fallback.
    Returns a JSON object only.
    """
    cfg = json.dumps(parameter_config or {}, ensure_ascii=False)
    return (
        "You are a UI visual semantics classifier for screenshot crops.\n"
        "Your job is NOT OCR. Interpret the visual UI elements.\n\n"
        "Given the parameter configuration JSON, identify meaningful UI objects\n"
        "(icons, logos, badges, chips, buttons, widgets, clusters) and map them\n"
        "to the most relevant semantic categories/signals implied by the config.\n\n"
        "Return ONLY JSON with this schema:\n"
        "{\n"
        '  "detected_visual_elements": ["..."],\n'
        '  "semantic_category": ["..."],\n'
        '  "confidence": 0.0,\n'
        '  "reasoning": "..." \n'
        "}\n\n"
        "PARAMETER_CONFIG_JSON:\n"
        f"{cfg}\n"
    )


def _call_gemini_vision_generate_content(*, api_key: str, model: str, prompt: str, image_bytes: bytes) -> dict:
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    body = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "image/png",
                            "data": base64.b64encode(image_bytes).decode("ascii"),
                        }
                    },
                ],
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": 0.1,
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
        try:
            raw = e.read() or b""
            text = raw.decode("utf-8", errors="replace")
        except Exception:
            text = ""
        raise RuntimeError(f"Gemini vision HTTP {getattr(e, 'code', '???')}: {text or str(e)}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Gemini vision connection error: {e}") from e


def _extract_gemini_text(resp_json: dict) -> str:
    if "error" in resp_json:
        err_msg = resp_json["error"].get("message", "Unknown Gemini API error")
        raise RuntimeError(f"Gemini API returned an error: {err_msg}")
    try:
        cand = (resp_json.get("candidates") or [])[0]
        content = cand.get("content") or {}
        parts = content.get("parts") or []
        texts: list[str] = []
        for p in parts:
            if isinstance(p, dict) and isinstance(p.get("text"), str):
                texts.append(p["text"])
        return "\n".join(texts).strip()
    except Exception:
        return ""


def analyze_visual_region(
    *,
    image_bytes: bytes,
    parameter_config: dict,
    api_key: str,
) -> dict[str, Any]:
    """
    Vision-capable LLM fallback (Gemini) for low-confidence OCR crops.
    Enabled only when VISION_FALLBACK_ENABLED=1.
    """
    if os.environ.get("VISION_FALLBACK_ENABLED", "").strip() not in ("1", "true", "yes", "on"):
        return {
            "detected_visual_elements": [],
            "semantic_category": [],
            "confidence": 0.0,
            "reasoning": "Vision fallback disabled (set VISION_FALLBACK_ENABLED=1).",
        }

    model = os.environ.get("VISION_MODEL") or os.environ.get("GEMINI_MODEL") or "gemini-2.5-flash"
    prompt = _build_vision_prompt(parameter_config=parameter_config)
    resp_json = _call_gemini_vision_generate_content(api_key=api_key, model=model, prompt=prompt, image_bytes=image_bytes)
    out_text = _extract_gemini_text(resp_json)
    if not out_text:
        raise RuntimeError("Vision fallback returned empty output.")
    try:
        return json.loads(out_text)
    except Exception as e:
        snippet = out_text[:800] + ("…" if len(out_text) > 800 else "")
        raise RuntimeError(f"Vision fallback JSON parse failed: {e}. Output starts with: {snippet!r}") from e

