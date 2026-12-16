"""OCR and AI Vision Image Intelligence service."""

from pathlib import Path
from typing import Any, Optional

from PIL import Image
import pytesseract

from app.config import settings
from app.services.ai_service import ai_service


ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

MIME_MAP = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


def run_ocr(image_path: Path) -> tuple[str, bool]:
    """Run Tesseract OCR on an image if available. Returns (text, ocr_available)."""
    try:
        if settings.TESSERACT_CMD:
            pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD
        with Image.open(image_path) as img:
            text = (pytesseract.image_to_string(img) or "").strip()
        return text, True
    except Exception:
        return "", False


def analyze_image_intelligence(
    image_path: Path,
    custom_prompt: Optional[str] = None,
    provider_override: Optional[str] = None,
) -> dict[str, Any]:
    """Extract OCR text and run multimodal AI Vision analysis on an uploaded image."""
    ext = image_path.suffix.lower()
    mime_type = MIME_MAP.get(ext, "image/png")
    image_bytes = image_path.read_bytes()

    ocr_text, ocr_available = run_ocr(image_path)

    system_instruction = (
        "You are LUMEN Image Intelligence, an expert visual analyst for academic diagrams, "
        "charts, tables, equations, technical illustrations, and handwritten/printed notes. "
        "Only report trends, numbers, and text that are genuinely visible in the image. "
        "If something is illegible or absent, state 'Not clearly visible in the image'."
    )

    user_focus = custom_prompt or "Perform a complete visual and textual intelligence extraction."
    prompt = (
        f"Task: {user_focus}\n"
        f"OCR pre-extracted text (may be empty or partial): {ocr_text or 'None'}\n\n"
        "Return a JSON object with this exact schema:\n"
        "{\n"
        '  "title": "Concise title describing the image",\n'
        '  "image_type": "diagram | chart | equation | notes | table | document | photo",\n'
        '  "image_description": "Detailed description of what is shown",\n'
        '  "extracted_text": "All visible text, labels, and equations transcribed accurately",\n'
        '  "main_observations": ["observation 1", "observation 2"],\n'
        '  "important_concepts": ["concept 1", "concept 2"],\n'
        '  "step_by_step_explanation": ["Step 1: ...", "Step 2: ..."],\n'
        '  "diagram_or_chart_insights": "Component relationships or visible chart trends/values (or Not applicable)",\n'
        '  "key_takeaways": ["takeaway 1", "takeaway 2"],\n'
        '  "follow_up_questions": ["question 1", "question 2", "question 3"]\n'
        "}"
    )

    ai_result = ai_service.analyze_image(
        image_bytes=image_bytes,
        mime_type=mime_type,
        prompt=prompt,
        system_instruction=system_instruction,
        json_mode=True,
        provider_override=provider_override,
    )

    if isinstance(ai_result, dict):
        ai_result["ocr_available"] = ocr_available
        if not ai_result.get("extracted_text") and ocr_text:
            ai_result["extracted_text"] = ocr_text
        return ai_result

    return {
        "title": image_path.name,
        "image_type": "image",
        "image_description": str(ai_result),
        "extracted_text": ocr_text,
        "main_observations": [],
        "important_concepts": [],
        "step_by_step_explanation": [],
        "diagram_or_chart_insights": "",
        "key_takeaways": [],
        "follow_up_questions": [],
        "ocr_available": ocr_available,
    }
