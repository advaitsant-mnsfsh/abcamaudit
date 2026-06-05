# Audit Scorer - UI Change Analyzer

Audit Scorer is an automated layout regression analysis engine. It matches visual layout differences across web/app screens using pixel-level alignment (ECC & ORB), multi-mask change fusion (SSIM, Canny, LAB, adaptive thresholds), deterministic icon template matching, OCR text classification, and Large Language Model (LLM) validation.

---

## 🛠️ Prerequisites

Before running the application, make sure your system has the following installed:

1. **Python 3.10+**: Ensure Python is installed and added to your system's environment variables (`PATH`), or use the bundled runtime executable configured in `run_app.bat`.
2. **Tesseract OCR (Windows)**:
   - The application uses Tesseract for region-based OCR.
   - Download and install the Tesseract installer for Windows.
   - The system automatically detects Tesseract if installed at default paths:
     - `C:\Program Files\Tesseract-OCR\tesseract.exe`
     - `C:\Program Files (x86)\Tesseract-OCR\tesseract.exe`
   - Alternatively, you can add `tesseract.exe` to your Windows system `PATH`.

---

## 🚀 Getting Started & Setup

If you pull this repository or download it as a ZIP folder, several files and folders are excluded (ignored) for security and storage optimization. Follow these steps to configure and launch:

### 1. Recreate the Environment File (`.env`)
The `.env` file is excluded from Git to protect API keys. You must create a new file named `.env` at the root folder of the project and populate it with the following variables:

```ini
# Your Gemini API Key
GEMINI_API_Key=YOUR_GEMINI_API_KEY_HERE

# Model configuration
GEMINI_MODEL=gemini-2.5-flash
VISION_MODEL=gemini-2.5-flash

# Enable / Disable vision fallback logic (1 = True, 0 = False)
VISION_FALLBACK_ENABLED=1

# (Optional) Customize icon match threshold (default is 0.72)
# ICON_MATCH_THRESHOLD=0.72
```

### 2. Auto-Install Dependencies
The `vendor/` folder (which holds Python dependencies) is excluded from the repository.
- You **do not** need to manually run `pip install`.
- When you run the application launch script, it checks if required modules (`fastapi`, `uvicorn`, `pytesseract`, `PIL`, `cv2`, `numpy`, etc.) are missing. If they are, it automatically installs them into the local `vendor/` folder during startup.

### 3. Run the Application
Double-click or execute the startup script from the root folder:

```cmd
run_app.bat
```

This script will:
- Check for the Python executable path.
- Verify the Tesseract OCR installation location.
- Install any missing backend packages.
- Start the backend FastAPI server on `http://localhost:8000` (or a custom port if specified as an argument, e.g., `run_app.bat 8080`).

---

## 💻 Using the Application

1. Open your web browser and navigate to **`http://localhost:8000`**.
2. **Parameter Definition**: Paste your natural language evaluation guidelines, checklist questions, or scoring rubric in the textarea.
3. **Upload Files**: Upload your baseline (original) screenshot and altered (modified) screenshot.
4. **Debug Options**: Check the **Show debug** box if you want to inspect:
   - The exact JSON spec generated from your guidelines.
   - The consolidated OCR text and template-matching deltas.
   - The raw JSON response payload from the backend.
5. Click **Run Analysis** to execute the pipeline.
