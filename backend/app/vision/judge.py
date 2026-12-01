"""Damage referee module using LLM vision."""
import json
import logging
import os
import re
from typing import Any, Dict, Optional
from PIL import Image
from app.config import settings

logger = logging.getLogger(__name__)


REFEREE_PROMPT = (
    "You are comparing two photos of the same vehicle taken at pickup and return. "
    "Report only NEW physical damage (scratches, dents, cracks, missing parts). "
    "Ignore lighting, shadows, dirt, reflections and camera angle differences. "
    "If unsure, say no new damage and explain. "
    "Output must be strictly valid JSON with this exact schema: "
    '{"new_damage": bool, "description": str, "location": str, "confidence": float, "photo_quality_ok": bool}'
)


def _strip_markdown_fences(text: str) -> str:
    """Strip markdown code block fences and whitespace from response."""
    text = text.strip()
    # Check if text is enclosed in ```...``` or ```json...```
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text


def _parse_referee_json(raw_text: str) -> Optional[Dict[str, Any]]:
    """Parse JSON defensively, normalizing required fields."""
    cleaned = _strip_markdown_fences(raw_text)
    try:
        data = json.loads(cleaned)
    except Exception:
        # Try finding the first {...} block in case of surrounding text
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            try:
                data = json.loads(match.group(0))
            except Exception:
                return None
        else:
            return None

    if not isinstance(data, dict):
        return None

    # Defensive type conversions and validations
    new_damage = bool(data.get("new_damage", False))
    description = str(data.get("description", "") or "")
    location = str(data.get("location", "") or "")
    
    try:
        confidence = float(data.get("confidence", 0.0))
        confidence = max(0.0, min(1.0, confidence))
    except (ValueError, TypeError):
        confidence = 0.0

    photo_quality_ok = bool(data.get("photo_quality_ok", True))

    return {
        "new_damage": new_damage,
        "description": description,
        "location": location,
        "confidence": confidence,
        "photo_quality_ok": photo_quality_ok,
    }


def _call_gemini_vision(before_path: str, after_path: str, angle: str, prompt: str) -> str:
    """Call Google Gemini vision API with explicit request timeout."""
    if not os.path.exists(before_path) or not os.path.exists(after_path):
        raise FileNotFoundError(f"Missing inspection photo file for angle={angle}")

    # Attempt using google-genai (new SDK)
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(
            api_key=settings.llm_api_key,
            http_options=types.HttpOptions(timeout=20000, api_version="v1beta"),
        )
        img_before = Image.open(before_path)
        img_after = Image.open(after_path)
        contents = [
            prompt,
            f"Vehicle Angle: {angle}",
            "Image 1 (Pickup / Before):",
            img_before,
            "Image 2 (Return / After):",
            img_after,
        ]
        primary_model = settings.llm_model or "gemini-2.5-flash"
        try:
            response = client.models.generate_content(
                model=primary_model,
                contents=contents,
            )
        except Exception as primary_err:
            err_lower = str(primary_err).lower()
            transient_tokens = ("503", "504", "429", "unavailable", "deadline_exceeded", "resource_exhausted", "timeout", "timed out")
            if any(tok in err_lower for tok in transient_tokens) and primary_model != "gemini-2.5-flash-lite":
                logger.warning("Vision model %s hit transient error (%s); retrying with gemini-2.5-flash-lite", primary_model, str(primary_err)[:120])
                response = client.models.generate_content(
                    model="gemini-2.5-flash-lite",
                    contents=contents,
                )
            else:
                raise
        return response.text or ""
    except ImportError:
        # Fallback to google-generativeai
        import google.generativeai as gai
        gai.configure(api_key=settings.llm_api_key)
        model = gai.GenerativeModel(settings.llm_model or "gemini-1.5-flash")
        img_before = Image.open(before_path)
        img_after = Image.open(after_path)
        response = model.generate_content(
            [prompt, f"Vehicle Angle: {angle}", "Pickup / Before:", img_before, "Return / After:", img_after]
        )
        return response.text or ""


def judge_pair(before_path: str, after_path: str, angle: str) -> Dict[str, Any]:
    """
    Compare two photos of the vehicle at pickup and return.
    Reports new physical damage with defensive parsing and retry logic.
    """
    api_key = settings.llm_api_key
    if not api_key:
        return {
            "new_damage": False,
            "description": "LLM API key not configured",
            "location": "",
            "confidence": 0.0,
            "photo_quality_ok": False,
        }

    raw_response = ""
    had_provider_error = False
    # First attempt
    try:
        raw_response = _call_gemini_vision(before_path, after_path, angle, REFEREE_PROMPT)
        parsed = _parse_referee_json(raw_response)
        if parsed is not None:
            return parsed
    except FileNotFoundError as fnf:
        logger.warning("%s", str(fnf))
        return {
            "new_damage": False,
            "description": str(fnf),
            "location": "",
            "confidence": 0.0,
            "photo_quality_ok": False,
        }
    except Exception as e:
        had_provider_error = True
        logger.warning("Vision LLM call failed for angle=%s: %s", angle, str(e))
        raw_response = f"LLM call exception: {str(e)}"

    # Retry once on bad JSON or failure
    retry_prompt = (
        f"{REFEREE_PROMPT}\n"
        "IMPORTANT: Your previous response was not valid JSON. "
        "Output ONLY the raw JSON object and nothing else."
    )
    try:
        retry_response = _call_gemini_vision(before_path, after_path, angle, retry_prompt)
        parsed = _parse_referee_json(retry_response)
        if parsed is not None:
            return parsed
        had_provider_error = False
    except Exception as e:
        had_provider_error = True
        logger.error("Vision LLM retry failed for angle=%s: %s", angle, str(e))
        retry_response = f"Retry exception: {str(e)}"

    # Fallback to new_damage=false with error note
    res: Dict[str, Any] = {
        "new_damage": False,
        "description": f"Failed to parse referee response (raw: {raw_response[:200]!r})",
        "location": "",
        "confidence": 0.0,
        "photo_quality_ok": False,
    }
    if had_provider_error:
        res["llm_error"] = True
    return res
