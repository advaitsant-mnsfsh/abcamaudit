import base64
import os
import traceback
from typing import Any
import re
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

import cv2
import numpy as np
from diff_engine import find_changed_regions
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from image_detector import ImageDetector
from icon_detector import detect_icons, icon_signals
from llm_pipeline import evaluate_change, generate_evaluation_spec
from vision_fallback import analyze_visual_region

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

image_detector = ImageDetector()
REPO_ROOT = os.path.dirname(BASE_DIR)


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
        load_file(os.path.join(REPO_ROOT, ".env"))
        load_file(os.path.join(BASE_DIR, ".env"))
        load_file(os.path.join(os.getcwd(), ".env"))
    except Exception:
        return


def _resolve_gemini_api_key(form_key: str | None) -> str | None:
    candidates = [
        (form_key or "").strip(),
        (os.environ.get("GEMINI_API_KEY") or "").strip(),
        (os.environ.get("GEMINI_API_Key") or "").strip(),
        (os.environ.get("GOOGLE_API_KEY") or "").strip(),
    ]
    for c in candidates:
        if c:
            return c
    return None


def should_escalate_to_llm(
    *,
    old_confidence: float | None,
    matched_signals: dict[str, bool] | None,
    extracted_text: str,
) -> bool:
    """
    Deterministic escalation rule:
    - Only consider baseline (old) OCR confidence.
    - Escalate when confidence is low AND no meaningful signals matched,
      or when OCR is too short / gibberish-like.
    """
    # any matched signal counts as meaningful
    has_signal = any(bool(v) for v in (matched_signals or {}).values())
    text = (extracted_text or "").strip()

    # low confidence + no signals
    if (old_confidence is not None) and (float(old_confidence) < 0.65) and (not has_signal):
        return True

    # extremely short text (icons often OCR as "x", "f", "in")
    if len(text) < 4 and (not has_signal):
        return True

    # gibberish / symbols only
    cleaned = re.sub(r"\s+", " ", text)
    if (not has_signal) and cleaned:
        # no letters and very few digits => symbols/noise
        if re.fullmatch(r"[^A-Za-z0-9]+", cleaned):
            return True
        # single token of non-word-ish chars (e.g. oo0, exe, @@@)
        tokens = re.findall(r"[A-Za-z0-9]+", cleaned)
        if len(tokens) <= 1 and len(cleaned) <= 6:
            # token has no vowels or looks like random mix
            t = tokens[0] if tokens else ""
            if t and (not re.search(r"[aeiouAEIOU]", t)):
                return True

    return False


_load_dotenv_if_present()


def _to_b64_png(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


# Static UI
STATIC_DIR = os.path.join(BASE_DIR, "static")
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/.well-known/appspecific/com.chrome.devtools.json")
async def chrome_devtools_probe():
    return Response(status_code=204)


@app.get("/")
async def index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.isfile(index_path):
        raise HTTPException(status_code=404, detail="UI not found.")
    return FileResponse(index_path)


@app.get("/healthz")
async def healthz():
    key_present = _resolve_gemini_api_key(None) is not None
    return {
        "status": "ok",
        "gemini_key_present": key_present,
        "gemini_model": os.environ.get("GEMINI_MODEL") or "gemini-2.5-flash",
    }


# --------------------------------------------
# OLD ENDPOINT (unchanged)
# --------------------------------------------
@app.post("/feature-impact")
async def feature_impact_analysis(
    altered_file: UploadFile = File(...),
    original_file: UploadFile = File(...),
):
    altered_bytes = await altered_file.read()
    original_bytes = await original_file.read()

    try:
        _, _, regions = find_changed_regions(
            original_bytes=original_bytes,
            altered_bytes=altered_bytes,
            debug_dir=os.environ.get("DIFF_DEBUG_DIR"),
        )
    except Exception as e:
        return {"status": "error", "message": f"Diff failed: {e}"}

    def get_top_regions(rs, k=3):
        prim = [r for r in rs if getattr(r, "level", "") == "primary"]
        prim = sorted(prim, key=lambda r: (r.area, r.changed_ratio), reverse=True)
        return prim[:k]

    top_regions = get_top_regions(regions)

    diff_regions = []
    ocr_texts = []

    for r in top_regions:
        baseline_icons = detect_icons(r.original_crop_bgr)
        altered_icons = detect_icons(r.altered_crop_bgr)
        removed_icons = sorted(set(baseline_icons) - set(altered_icons))
        added_icons = sorted(set(altered_icons) - set(baseline_icons))
        icon_delta = removed_icons + added_icons
        vision_escalated = False
        vision_result = None
        analysis_source = "ocr"

        diff_regions.append(
            {
                "bbox": [r.x, r.y, r.w, r.h],
                "baseline_crop": _to_b64_png(r.original_crop_bgr),
                "altered_crop": _to_b64_png(r.altered_crop_bgr),
                # Additive: deterministic visual icon detections for this region (delta only).
                "visual_signals_detected": icon_delta,
                "analysis_source": analysis_source,
                "ocr_confidence": None,
                "vision_escalated": vision_escalated,
                "vision_result": vision_result,
            }
        )

        crop_png = cv2.imencode(".png", r.original_crop_bgr)[1].tobytes()
        ocr = await image_detector.ocr_text(crop_png)

        if ocr.get("status") == "success" and (ocr.get("text") or "").strip():
            ocr_texts.append(ocr.get("text"))

    return {
        "comparison": {"diff_regions": diff_regions},
        "ocr_text": "\n\n".join(ocr_texts),
    }


# --------------------------------------------
# NEW MAIN ENDPOINT (FIXED)
# --------------------------------------------
@app.post("/analyze-ui-change")
async def analyze_ui_change(
    parameter_input: str = Form(...),
    baseline_file: UploadFile = File(...),
    altered_file: UploadFile = File(...),
    api_key: str | None = Form(None),
):
    baseline_bytes = await baseline_file.read()
    altered_bytes = await altered_file.read()

    # -------- STAGE 1 --------
    try:
        resolved_key = _resolve_gemini_api_key(api_key)
        if not resolved_key:
            raise HTTPException(
                status_code=500,
                detail=(
                    "Missing Gemini API key. Provide `api_key` form field or set one of: "
                    "GEMINI_API_KEY / GEMINI_API_Key / GOOGLE_API_KEY (can be loaded from `.env`)."
                ),
            )

        spec = await generate_evaluation_spec(
            user_input=parameter_input,
            api_key=resolved_key
        )

    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"LLM error: {str(e)}")

    # -------- STAGE 2 --------
    _, _, regions = find_changed_regions(
        original_bytes=baseline_bytes,
        altered_bytes=altered_bytes,
        debug_dir=os.environ.get("DIFF_DEBUG_DIR"),
    )

    def get_top_regions(rs, k=3):
        prim = [r for r in rs if getattr(r, "level", "") == "primary"]
        prim = sorted(prim, key=lambda r: (r.area, r.changed_ratio), reverse=True)
        return prim[:k]

    top_regions = get_top_regions(regions)

    ocr_texts = []
    diff_regions = []

    for r in top_regions:
        baseline_icons = detect_icons(r.original_crop_bgr)
        altered_icons = detect_icons(r.altered_crop_bgr)
        removed_icons = sorted(set(baseline_icons) - set(altered_icons))
        added_icons = sorted(set(altered_icons) - set(baseline_icons))
        icon_delta = removed_icons + added_icons

        diff_regions.append(
            {
                "bbox": [r.x, r.y, r.w, r.h],
                "baseline_crop": _to_b64_png(r.original_crop_bgr),
                "altered_crop": _to_b64_png(r.altered_crop_bgr),
                # Additive: deterministic visual icon detections for this region (delta only).
                "visual_signals_detected": icon_delta,
            }
        )

        old_png = cv2.imencode(".png", r.original_crop_bgr)[1].tobytes()
        new_png = cv2.imencode(".png", r.altered_crop_bgr)[1].tobytes()

        old_ocr = await image_detector.ocr_text(old_png)
        new_ocr = await image_detector.ocr_text(new_png)

        old_text = (old_ocr.get("text") or "").strip()
        new_text = (new_ocr.get("text") or "").strip()
        old_conf = old_ocr.get("confidence")
        new_conf = new_ocr.get("confidence")

        # Determine whether OCR provides meaningful deterministic signals (config-driven).
        try:
            runtime_cfg = image_detector.load_runtime_config()
            matched_signals = image_detector.detect_signals_from_config(old_text, runtime_cfg)
        except Exception:
            matched_signals = {}

        vision_escalated = False
        analysis_source = "ocr"
        vision_result = None

        # Escalate to vision LLM only when OCR is unreliable and no signals matched.
        if should_escalate_to_llm(
            old_confidence=old_conf if isinstance(old_conf, (int, float)) else None,
            matched_signals=matched_signals,
            extracted_text=old_text,
        ):
            try:
                vision_escalated = True
                analysis_source = "vision_llm"
                vision_result = analyze_visual_region(
                    image_bytes=old_png,
                    parameter_config=spec,
                    api_key=resolved_key,
                )
            except Exception as e:
                # Fallback should never break the main flow.
                vision_result = {
                    "detected_visual_elements": [],
                    "semantic_category": [],
                    "confidence": 0.0,
                    "reasoning": f"Vision fallback failed: {e}",
                }

        if old_text or new_text:
            def fmt_conf(v):
                if isinstance(v, (int, float)):
                    return f"{float(v):.2f}"
                return "n/a"

            ocr_texts.append(f"OCR_CONF old={fmt_conf(old_conf)} new={fmt_conf(new_conf)}\n{old_text}\n{new_text}")
        else:
            # Still log confidence for debug visibility even if text is empty.
            def fmt_conf(v):
                if isinstance(v, (int, float)):
                    return f"{float(v):.2f}"
                return "n/a"
            ocr_texts.append(f"OCR_CONF old={fmt_conf(old_conf)} new={fmt_conf(new_conf)}")

        # Add deterministic icon evidence to the same evidence stream (without replacing OCR).
        # This helps relevance when icons/logos are meaningful but OCR is empty/noisy.
        if icon_delta:
            ocr_texts.append(
                "ICON_DELTA: "
                + ", ".join(icon_delta)
                + " | SIGNALS: "
                + ", ".join(icon_signals(icon_delta))
            )

        # Additive: if escalated, inject vision findings as pseudo-signals/evidence
        # into the SAME downstream evaluation text stream.
        if vision_escalated and isinstance(vision_result, dict):
            det = vision_result.get("detected_visual_elements") or []
            cats = vision_result.get("semantic_category") or []
            conf = vision_result.get("confidence")
            reason = vision_result.get("reasoning") or ""
            ocr_texts.append(
                "VISION_FALLBACK: "
                + json.dumps(
                    {
                        "detected_visual_elements": det,
                        "semantic_category": cats,
                        "confidence": conf,
                        "reasoning": reason,
                    },
                    ensure_ascii=False,
                )
            )

        # Patch last diff region metadata with per-region analysis info.
        diff_regions[-1]["analysis_source"] = analysis_source
        diff_regions[-1]["ocr_confidence"] = old_conf if isinstance(old_conf, (int, float)) else None
        diff_regions[-1]["vision_escalated"] = bool(vision_escalated)
        diff_regions[-1]["vision_result"] = vision_result

    combined_text = "\n\n".join(ocr_texts).strip()

    # -------- STAGE 3 --------
    try:
        evaluation = await evaluate_change(
            spec=spec,
            ocr_text=combined_text,
            api_key=resolved_key
        )
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"LLM error: {str(e)}")

    return {
        "spec": spec,
        "comparison": {"diff_regions": diff_regions},
        "ocr_text": combined_text,
        "evaluation": evaluation,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
