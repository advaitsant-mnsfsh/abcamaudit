# Audit Scorer - Handover Documentation

This document serves as a comprehensive technical handover for the **Audit Scorer** web application. It outlines the expected system inputs, outputs, file structure, and processing pipeline logic to facilitate maintenance, testing, and development by the client and their developers.

---

## 📥 1. Expected Inputs

The system processes two layers of inputs: the **Runtime/Process Configuration** (environment variables and local JSON configs) and the **Request Payload** sent from the client-side user interface.

### A. Request Payload (HTTP POST `/analyze-ui-change`)
The main endpoint expects a `multipart/form-data` request with the following fields:

| Field Name | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `parameter_input` | `string` | **Yes** | Natural language text defining the evaluation criteria (e.g., goals, UX guidelines, review questions, or evaluation rubric). |
| `baseline_file` | `file` (Image) | **Yes** | The reference screenshot representing the original or "before" UI state (accepts `.png`, `.jpg`, `.jpeg`). |
| `altered_file` | `file` (Image) | **Yes** | The modified screenshot representing the new or "after" UI state (accepts `.png`, `.jpg`, `.jpeg`). |
| `api_key` | `string` | No | Optional Gemini API key. If omitted, the system falls back to environment variables. |

### B. Environment Variables (`.env`)
The backend expects a `.env` file at the repository root containing key environment variables:
- `GEMINI_API_Key`: Your Google Gemini API access key.
- `GEMINI_MODEL`: The LLM used for spec compilation and evaluation (defaults to `gemini-2.5-flash`).
- `VISION_FALLBACK_ENABLED`: A boolean-equivalent flag (`1`, `true`, `yes`) to enable/disable multimodal analysis on low-confidence image crops.
- `VISION_MODEL`: The Gemini multimodal model for vision analysis (defaults to `gemini-2.5-flash`).
- `ICON_MATCH_THRESHOLD`: Decimal threshold in `[0, 1]` for the deterministic icon template-matcher (defaults to `0.72`).

### C. Rule-Based Keywords Configuration (`config/runtime_config.json`)
This static configuration map defines the keywords, expected concepts, and impacts used to pre-filter OCR strings before LLM evaluation. Below is an example structure:

```json
{
  "parameter": "checkout_experience",
  "signals": {
    "payment_methods": {
      "keywords": ["credit card", "debit card", "purchase order"],
      "exclude_keywords": [],
      "concept": "transaction_capability",
      "description_added": "payment options clearly available",
      "description_removed": "payment options not visible"
    }
  },
  "concepts": {
    "transaction_capability": {
      "impact": "high"
    }
  }
}
```

---

## 📤 2. Generated Outputs

The `/analyze-ui-change` endpoint returns a structured JSON payload with four primary blocks: `spec`, `comparison`, `ocr_text`, and `evaluation`.

### Schema and Key-by-Key Breakdown

```json
{
  "spec": {
    "parameter": "checkout_experience",
    "primary_intent": "transaction_capability",
    "allowed_concepts": ["transaction_capability"],
    "signals": [
      {
        "name": "payment_methods",
        "concept": "transaction_capability",
        "impact": "high",
        "description": "presence of payment methods",
        "semantic_indicators": ["credit card", "debit card"]
      }
    ]
  },
  "comparison": {
    "diff_regions": [
      {
        "bbox": [100, 250, 400, 150],
        "baseline_crop": "iVBORw0KGgoAAAANS...",
        "altered_crop": "iVBORw0KGgoAAAANS...",
        "visual_signals_detected": ["linkedin"],
        "analysis_source": "vision_llm",
        "ocr_confidence": 0.32,
        "vision_escalated": true,
        "vision_result": {
          "detected_visual_elements": ["linkedin logo icon"],
          "semantic_category": ["social_presence"],
          "confidence": 0.90,
          "reasoning": "A circular blue icon containing 'in' logo is visible."
        }
      }
    ]
  },
  "ocr_text": "OCR_CONF old=0.32 new=0.95\nOriginal crop text...\nAltered crop text...\nICON_DELTA: linkedin | SIGNALS: social_presence\nVISION_FALLBACK: {...}",
  "evaluation": {
    "relevant": true,
    "matches": [
      {
        "signal": "payment_methods",
        "concept": "transaction_capability",
        "impact": "high",
        "evidence": "credit card"
      }
    ],
    "reason": "The baseline image lacked credit card symbols, which were added to the altered layout."
  }
}
```

### JSON Fields Explained

1. **`spec`**: The compiled target parameters extracted by the LLM from the user's natural language criteria input. It specifies the allowed scope and filters out irrelevant UX noise.
2. **`comparison.diff_regions`**: A list of isolated UI change crops:
   - `bbox`: Coordinates of the bounding box `[x, y, width, height]`.
   - `baseline_crop` / `altered_crop`: Base64-encoded PNG strings of the image sections.
   - `visual_signals_detected`: Names of visual icons matched deterministically (e.g., social logos).
   - `analysis_source`: Path taken to parse the crop (`ocr` or `vision_llm`).
   - `ocr_confidence`: Mean character-level confidence score from Tesseract.
   - `vision_escalated` / `vision_result`: Multimodal LLM analysis output if fallback was triggered.
3. **`ocr_text`**: Raw textual timeline evidence combining OCR text, detected icons, and visual description outputs.
4. **`evaluation`**: The final LLM judgment:
   - `relevant`: Boolean indicating if the change maps to the requested parameters.
   - `matches`: Specific signals identified, their severity impact (`high`/`medium`/`low`), and the matched phrases (`evidence`).
   - `reason`: A short explanation justifying the evaluation.

---

## 🏗️ 3. Pipeline Architecture & Engine Logic

The application divides processing into a sequential three-stage pipeline to achieve robust, noise-tolerant UI change scoring.

```
Request ──> [Stage 1: LLM Spec Compiler] ──> [Stage 2: Vision & Extraction] ──> [Stage 3: LLM Eval] ──> Response
```

### Stage 1: Spec Compilation
Takes the user's unstructured guidelines (`parameter_input`) and formats them into a strict target spec. This defines the criteria bound to block irrelevant shifts (e.g., ignoring a color change if the user only asked about text clarity).

### Stage 2: Classical Vision & Extraction
This stage isolates exactly *where* and *what* changed before passing context to the LLM:
1. **Alignment**: Applies ECC and ORB mapping to realign the screenshot frames, accounting for minor device scale and shift discrepancies.
2. **Multi-Signal Masking**: Generates five mathematical change-detection layers:
   - **SSIM** (Structural Similarity index)
   - **Grayscale Absdiff** (Absolute Difference)
   - **Canny Edge XOR**
   - **LAB Delta-E** (Color distance)
   - **Adaptive Threshold Shape Difference**
3. **Fusion & Denoising**: The masks are fused. Pixels must have multi-mask agreement to survive, filtering out font rendering and anti-aliasing variations.
4. **Macro & Micro Extraction**: 
   - Uses a DBSCAN-like coordinate grouping algorithm (`_cluster_points_eps`) to cluster contiguous text lines/layouts into "macro" sections.
   - Preserves small isolated elements (e.g., chat buttons, badges) as "micro" signals while suppressing micro-signals engulfed by massive structural changes.
5. **OCR and Icon Template Matching**:
   - Extracts character sequences from baseline and altered crops using Tesseract OCR.
   - Runs multi-scale template matching across templates in the assets library to identify added or removed icon assets.
6. **Vision Fallback**: If OCR fails, produces low confidence (`< 0.65`), or detects symbols/gibberish, the crop is dispatched to Gemini Multimodal Vision. The LLM translates the image crop directly into text categories mapping to the spec.

### Stage 3: LLM Evaluation & Validation
Uses the evaluation prompt (`llm_pipeline.py`) to cross-reference the consolidated evidence stream (consisting of OCR text, icon matches, and vision fallbacks) against the spec criteria. If a match is found within the allowed concepts, the system labels the change as relevant, assigns the corresponding impact level, and produces a human-readable explanation.

---

## 📂 4. File-by-File Breakdown

- **`backend/api.py`**: Initiates FastAPI. Handles routing, file streams, endpoint definitions, and triggers the orchestrator stages.
- **`backend/diff_engine.py`**: Holds all computer vision code. Handles image decoding, pixel alignment, mask calculations, fusion, clustering algorithms, and region isolation.
- **`backend/image_detector.py`**: Handles Tesseract configurations, executes OCR, calculates confidence arrays, loads the runtime config, and checks regex keyword configurations.
- **`backend/icon_detector.py`**: Executes grayscale and edge-based multi-scale template matching to detect social and messaging icons.
- **`backend/llm_pipeline.py`**: Handles LLM communications. Houses the raw prompts (`SPEC_PROMPT`, `EVAL_PROMPT`), API connection logic, JSON parsers, and validation schemas.
- **`backend/vision_fallback.py`**: Formulates the prompt and structures the payload sent to the Gemini Vision API for visual region classification.
- **`backend/config_generator.py`**: Helper utility to generate JSON configurations for rule-based matching.
- **`backend/static/`**: Contains the client dashboard UI.
  - `index.html`: Structuring form and result cards.
  - `app.js`: Connects form submissions to endpoint requests, handles base64 image displays, and processes debug details.
  - `styles.css`: Implements styles and responsive grid layouts.
