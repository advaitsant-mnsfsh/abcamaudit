import io
import json
import os
from functools import lru_cache
import re

import pytesseract
from PIL import Image
from pytesseract import TesseractNotFoundError


class ImageDetector:
    def __init__(self):
        tesseract_cmd = os.environ.get("TESSERACT_CMD")
        if not tesseract_cmd:
            default_candidates = [
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            ]
            for candidate in default_candidates:
                if os.path.isfile(candidate):
                    tesseract_cmd = candidate
                    break

        if tesseract_cmd and os.path.isfile(tesseract_cmd):
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    def _ensure_tesseract(self):
        try:
            _ = pytesseract.get_tesseract_version()
            return None
        except TesseractNotFoundError:
            return (
                "OCR requires Tesseract. Install Tesseract and ensure `tesseract.exe` is on PATH, "
                "or set env var TESSERACT_CMD to the full path of tesseract.exe."
            )

    async def ocr_text(self, image_bytes: bytes) -> dict:
        try:
            t_err = self._ensure_tesseract()
            if t_err:
                return {"status": "error", "message": t_err}

            image = Image.open(io.BytesIO(image_bytes))
            # PSM 6 = Assume a single uniform block of text. Better for UI crops.
            config = "--psm 6"
            text = pytesseract.image_to_string(image, config=config) or ""

            # Confidence: parse per-token conf from image_to_data (no extra deps).
            # Tesseract reports conf in [0,100] or -1 for non-word rows.
            conf01 = None
            try:
                tsv = pytesseract.image_to_data(image, config=config, output_type=pytesseract.Output.STRING) or ""
                confs: list[int] = []
                lines = [ln for ln in tsv.splitlines() if ln.strip()]
                if lines:
                    header = lines[0].split("\t")
                    conf_idx = header.index("conf") if "conf" in header else -1
                    text_idx = header.index("text") if "text" in header else -1
                    if conf_idx >= 0:
                        for ln in lines[1:]:
                            parts = ln.split("\t")
                            if len(parts) <= conf_idx:
                                continue
                            # Only count rows that contain actual token text (filters noise).
                            if text_idx >= 0 and len(parts) > text_idx and not (parts[text_idx] or "").strip():
                                continue
                            try:
                                c = int(float(parts[conf_idx]))
                            except Exception:
                                continue
                            if c >= 0:
                                confs.append(c)
                if confs:
                    conf01 = float(sum(confs) / float(len(confs))) / 100.0
            except Exception:
                conf01 = None

            return {
                "status": "success",
                "text": text,
                "confidence": conf01,
                "extracted_text_sample": text[:500],
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    @staticmethod
    @lru_cache(maxsize=1)
    def load_runtime_config() -> dict:
        # backend/ is the CWD when starting via run_app.bat. Resolve config from repo root.
        base_dir = os.path.dirname(os.path.abspath(__file__))
        repo_root = os.path.dirname(base_dir)
        config_path = os.path.join(repo_root, "config", "runtime_config.json")
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def detect_signals_from_config(self, text: str, config: dict) -> dict:
        cleaned = self.clean_text(text or "")
        print("OCR TEXT:", cleaned[:500])

        signals: dict[str, bool] = {}
        for signal, meta in (config.get("signals") or {}).items():
            signals[signal] = False
            for pattern in (meta.get("keywords") or []):
                try:
                    pat = (pattern or "").strip()
                    if not pat:
                        continue

                    # If the pattern looks like a plain token/phrase, add word boundaries.
                    # If it's already a regex (contains metacharacters), use as-is.
                    is_regexy = bool(re.search(r"[\\[\\]().|+*?{}^$\\\\]", pat))
                    if (not is_regexy) and (" " not in pat):
                        pat = rf"\\b{re.escape(pat)}\\b"
                    elif (not is_regexy) and (" " in pat):
                        # Keep multi-word phrases intact; boundary at ends only.
                        pat = rf"\\b{re.escape(pat)}\\b"

                    if re.search(pat, cleaned):
                        excluded = False
                        for ex in (meta.get("exclude_keywords") or []):
                            ex_clean = self.clean_text(ex)
                            if ex_clean and ex_clean in cleaned:
                                excluded = True
                                break
                        if not excluded:
                            signals[signal] = True
                            break
                except Exception:
                    continue

        print("DETECTED SIGNALS:", signals)
        return signals

    @staticmethod
    def clean_text(text: str) -> str:
        text = (text or "").lower()
        text = re.sub(r"[^a-z0-9\\s]", " ", text)
        text = re.sub(r"\\s+", " ", text).strip()
        return text
