import asyncio
import json
import os
import urllib.request


PROMPT_TEMPLATE = """You are generating a STRICT configuration for a rule-based UX evaluation engine.

INPUT:
{parameter_text}

OUTPUT: ONLY valid JSON. No explanation.

SCHEMA:

{{
  "parameter": "<string>",
  "signals": {{
    "<signal_name>": {{
      "keywords": ["regex-compatible lowercase patterns"],
      "concept": "<concept_name>",
      "description_added": "<short human sentence>",
      "description_removed": "<short human sentence>"
    }}
  }},
  "concepts": {{
    "<concept_name>": {{
      "impact": "high | medium | low"
    }}
  }}
}}

RULES:

1. Each section becomes ONE concept.
2. Extract ONLY meaningful keywords from examples.
3. Keywords MUST:
   - be lowercase
   - be short (1–3 words)
   - be regex-compatible
   - avoid generic words like "summary", "info", "text"
   - prefer specific phrases like "order summary", "pay now"

4. Each signal must map to EXACTLY ONE concept.
5. Use max 3–6 keywords per signal.
6. Generate clean signal names in snake_case.
7. "Everything else" → impact = low (no signals needed).

8. Descriptions must be:
   - user-facing
   - non-technical
   - max 8 words
   - clear action (e.g. "Order summary section added")

9. DO NOT:
   - invent unrelated signals
   - include vague keywords
   - include uppercase text
   - include explanations

10. Ensure JSON is VALID and PARSEABLE.

OUTPUT ONLY JSON.
"""


def validate_config(config: dict):
    assert isinstance(config, dict)
    assert "signals" in config
    assert "concepts" in config

    assert isinstance(config["signals"], dict)
    assert isinstance(config["concepts"], dict)

    for signal, meta in config["signals"].items():
        assert isinstance(signal, str) and signal
        assert isinstance(meta, dict)

        assert isinstance(meta.get("keywords"), list)
        assert 1 <= len(meta["keywords"]) <= 6
        for kw in meta["keywords"]:
            assert isinstance(kw, str)
            assert 0 < len(kw) < 50

        if "exclude_keywords" in meta:
            assert isinstance(meta.get("exclude_keywords"), list)
            for ex in meta.get("exclude_keywords") or []:
                assert isinstance(ex, str)
                assert 0 < len(ex) < 50

        assert isinstance(meta.get("concept"), str) and meta["concept"]
        assert meta["concept"] in config["concepts"]

        assert "description_added" in meta
        assert "description_removed" in meta

        assert isinstance(meta.get("description_added"), str)
        assert isinstance(meta.get("description_removed"), str)

    for concept, meta in config["concepts"].items():
        assert isinstance(concept, str) and concept
        assert isinstance(meta, dict)
        assert meta.get("impact") in ["high", "medium", "low"]


def safe_save_config(new_config: dict, path: str):
    try:
        validate_config(new_config)

        os.makedirs(os.path.dirname(path), exist_ok=True)
        temp_path = path + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(new_config, f, ensure_ascii=False, indent=2)
        os.replace(temp_path, path)
        return True
    except Exception as e:
        print("Config validation failed:", e)
        return False


def _extract_output_text(resp_json: dict) -> str:
    # The Responses API returns an array of output items; extract concatenated output_text items.
    # Docs: output[].content[] items of type "output_text" contain "text".
    pieces: list[str] = []
    for item in resp_json.get("output", []) or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") != "message":
            continue
        for content in item.get("content", []) or []:
            if isinstance(content, dict) and content.get("type") == "output_text":
                t = content.get("text")
                if isinstance(t, str) and t.strip():
                    pieces.append(t)
    return "\n".join(pieces).strip()


def _call_openai_responses_api(prompt: str) -> dict:
    api_key = os.environ.get("OPENAI_API_KEY") or ""
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY env var.")

    model = os.environ.get("OPENAI_MODEL") or "gpt-4.1-mini"

    body = {
        "model": model,
        "input": prompt,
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

    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    return json.loads(data.decode("utf-8"))


async def generate_config(parameter_text: str) -> dict:
    prompt = PROMPT_TEMPLATE.format(parameter_text=parameter_text)
    resp_json = await asyncio.to_thread(_call_openai_responses_api, prompt)
    output_text = _extract_output_text(resp_json)
    if not output_text:
        raise RuntimeError("LLM returned no output_text.")
    try:
        cfg = json.loads(output_text)
        validate_config(cfg)
        return cfg
    except json.JSONDecodeError as e:
        raise RuntimeError(f"LLM output was not valid JSON: {e}")
