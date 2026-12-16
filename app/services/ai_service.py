"""Centralized AI provider abstraction (Gemini primary, OpenAI optional)."""

import base64
import json
import re
from typing import Any, Optional

from app.config import settings


class AIProviderError(Exception):
    """Base exception for AI provider errors."""


class MissingAPIKeyError(AIProviderError):
    """Raised when the configured AI provider API key is missing."""


class AIRateLimitError(AIProviderError):
    """Raised when the upstream AI provider returns a rate limit error."""


def _mask_key(key: str) -> str:
    if not key or len(key) < 8:
        return "Not configured"
    return f"Configured ({key[:4]}...{key[-4:]})"


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _parse_json_response(raw: str) -> Any:
    cleaned = _strip_json_fences(raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Attempt to extract first JSON object or array
        obj_match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned)
        if obj_match:
            try:
                return json.loads(obj_match.group(1))
            except json.JSONDecodeError as exc:
                raise AIProviderError(
                    f"AI returned malformed JSON output: {exc}"
                ) from exc
        raise AIProviderError("AI response did not contain valid JSON.")


class AIService:
    """Unified interface for Gemini and OpenAI text, JSON, vision, and embeddings."""

    def resolve_provider(self, provider_override: Optional[str] = None) -> str:
        provider = (provider_override or settings.AI_PROVIDER or "gemini").lower().strip()
        if provider not in ("gemini", "openai"):
            provider = "gemini"
        return provider

    def get_provider_status(self, provider_override: Optional[str] = None) -> dict[str, Any]:
        active = self.resolve_provider(provider_override)
        gemini_ready = bool(settings.GEMINI_API_KEY and settings.GEMINI_API_KEY.strip())
        openai_ready = bool(settings.OPENAI_API_KEY and settings.OPENAI_API_KEY.strip())
        active_ready = gemini_ready if active == "gemini" else openai_ready
        return {
            "active_provider": active,
            "active_ready": active_ready,
            "gemini": {
                "configured": gemini_ready,
                "status": _mask_key(settings.GEMINI_API_KEY),
                "model": settings.GEMINI_MODEL,
            },
            "openai": {
                "configured": openai_ready,
                "status": _mask_key(settings.OPENAI_API_KEY),
                "model": settings.OPENAI_MODEL,
            },
        }

    def _get_gemini_client(self):
        api_key = (settings.GEMINI_API_KEY or "").strip()
        if not api_key:
            raise MissingAPIKeyError(
                "Gemini API key is not configured. Add GEMINI_API_KEY to your .env file "
                "or configure it in Settings to run AI analyses."
            )
        from google import genai
        return genai.Client(api_key=api_key)

    def _get_openai_client(self):
        api_key = (settings.OPENAI_API_KEY or "").strip()
        if not api_key:
            raise MissingAPIKeyError(
                "OpenAI API key is not configured. Add OPENAI_API_KEY to your .env file "
                "or switch your AI provider to Gemini in Settings."
            )
        from openai import OpenAI
        return OpenAI(api_key=api_key)

    def _handle_provider_exception(self, provider: str, exc: Exception) -> None:
        msg = str(exc)
        lower = msg.lower()
        if "api key" in lower or "unauthorized" in lower or "401" in lower or "403" in lower:
            raise AIProviderError(
                f"Invalid or unauthorized {provider.upper()} API key. Please verify your key in .env."
            ) from exc
        if "429" in lower or "rate limit" in lower or "quota" in lower or "resource_exhausted" in lower:
            raise AIRateLimitError(
                f"{provider.upper()} rate limit or quota reached. Please wait a moment and try again."
            ) from exc
        raise AIProviderError(f"{provider.upper()} request failed: {msg}") from exc

    def _gemini_generate_with_fallback(self, client, contents, config):
        try:
            return client.models.generate_content(
                model=settings.GEMINI_MODEL,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            msg = str(exc).lower()
            if (
                ("404" in msg or "not_found" in msg or "no longer available" in msg)
                and settings.GEMINI_MODEL != "gemini-3.5-flash-lite"
            ):
                return client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=contents,
                    config=config,
                )
            raise

    def generate_text(
        self,
        prompt: str,
        system_instruction: str = "",
        temperature: float = 0.3,
        provider_override: Optional[str] = None,
    ) -> str:
        provider = self.resolve_provider(provider_override)
        if provider == "gemini":
            client = self._get_gemini_client()
            try:
                from google.genai import types
                config = types.GenerateContentConfig(
                    temperature=temperature,
                    system_instruction=system_instruction or None,
                )
                response = self._gemini_generate_with_fallback(
                    client, prompt, config
                )
                return (response.text or "").strip()
            except AIProviderError:
                raise
            except Exception as exc:
                self._handle_provider_exception("gemini", exc)
        else:
            client = self._get_openai_client()
            try:
                messages = []
                if system_instruction:
                    messages.append({"role": "system", "content": system_instruction})
                messages.append({"role": "user", "content": prompt})
                response = client.chat.completions.create(
                    model=settings.OPENAI_MODEL,
                    messages=messages,
                    temperature=temperature,
                )
                return (response.choices[0].message.content or "").strip()
            except AIProviderError:
                raise
            except Exception as exc:
                self._handle_provider_exception("openai", exc)
        return ""

    def generate_json(
        self,
        prompt: str,
        system_instruction: str = "",
        temperature: float = 0.2,
        provider_override: Optional[str] = None,
    ) -> Any:
        provider = self.resolve_provider(provider_override)
        json_instruction = (
            f"{system_instruction}\n\n"
            "CRITICAL: Return ONLY valid JSON matching the requested schema. "
            "Do not wrap in markdown or include extra commentary."
        ).strip()

        if provider == "gemini":
            client = self._get_gemini_client()
            try:
                from google.genai import types
                config = types.GenerateContentConfig(
                    temperature=temperature,
                    system_instruction=json_instruction,
                    response_mime_type="application/json",
                )
                response = self._gemini_generate_with_fallback(
                    client, prompt, config
                )
                return _parse_json_response(response.text or "{}")
            except AIProviderError:
                raise
            except Exception as exc:
                self._handle_provider_exception("gemini", exc)
        else:
            client = self._get_openai_client()
            try:
                messages = [
                    {"role": "system", "content": json_instruction},
                    {"role": "user", "content": prompt},
                ]
                response = client.chat.completions.create(
                    model=settings.OPENAI_MODEL,
                    messages=messages,
                    temperature=temperature,
                    response_format={"type": "json_object"},
                )
                return _parse_json_response(response.choices[0].message.content or "{}")
            except AIProviderError:
                raise
            except Exception as exc:
                self._handle_provider_exception("openai", exc)

    def analyze_image(
        self,
        image_bytes: bytes,
        mime_type: str,
        prompt: str,
        system_instruction: str = "",
        json_mode: bool = False,
        provider_override: Optional[str] = None,
    ) -> Any:
        provider = self.resolve_provider(provider_override)
        if provider == "gemini":
            client = self._get_gemini_client()
            try:
                from google.genai import types
                part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
                config_kwargs: dict[str, Any] = {
                    "temperature": 0.2,
                    "system_instruction": system_instruction or None,
                }
                if json_mode:
                    config_kwargs["response_mime_type"] = "application/json"
                response = self._gemini_generate_with_fallback(
                    client, [part, prompt], types.GenerateContentConfig(**config_kwargs)
                )
                text = (response.text or "").strip()
                return _parse_json_response(text) if json_mode else text
            except AIProviderError:
                raise
            except Exception as exc:
                self._handle_provider_exception("gemini", exc)
        else:
            client = self._get_openai_client()
            try:
                b64 = base64.b64encode(image_bytes).decode("utf-8")
                messages = []
                if system_instruction:
                    messages.append({"role": "system", "content": system_instruction})
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime_type};base64,{b64}"},
                            },
                        ],
                    }
                )
                kwargs: dict[str, Any] = {
                    "model": settings.OPENAI_MODEL,
                    "messages": messages,
                    "temperature": 0.2,
                }
                if json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                response = client.chat.completions.create(**kwargs)
                text = (response.choices[0].message.content or "").strip()
                return _parse_json_response(text) if json_mode else text
            except AIProviderError:
                raise
            except Exception as exc:
                self._handle_provider_exception("openai", exc)

    def embed_texts(
        self,
        texts: list[str],
        provider_override: Optional[str] = None,
    ) -> list[list[float]]:
        """Generate dense embeddings via configured provider, with local fallback."""
        if not texts:
            return []
        provider = self.resolve_provider(provider_override)
        try:
            if provider == "gemini" and (settings.GEMINI_API_KEY or "").strip():
                client = self._get_gemini_client()
                result = client.models.embed_content(
                    model=settings.GEMINI_EMBEDDING_MODEL,
                    contents=texts,
                )
                return [list(e.values) for e in result.embeddings]
            if provider == "openai" and (settings.OPENAI_API_KEY or "").strip():
                client = self._get_openai_client()
                result = client.embeddings.create(
                    model=settings.OPENAI_EMBEDDING_MODEL,
                    input=texts,
                )
                return [list(item.embedding) for item in result.data]
        except Exception:
            # Fall back to deterministic local hash-embedding if remote embedding fails
            pass
        return [_local_hash_embedding(t) for t in texts]


def _local_hash_embedding(text: str, dims: int = 128) -> list[float]:
    """Deterministic lightweight local vector embedding for offline/fallback RAG."""
    import math
    vec = [0.0] * dims
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if not tokens:
        return vec
    for tok in tokens:
        idx = hash(tok) % dims
        vec[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec]


def wrap_untrusted_source(label: str, content: str) -> str:
    """Wrap untrusted document/transcript text so the LLM treats it strictly as data."""
    return (
        f"<untrusted_source_data label=\"{label}\">\n"
        f"{content}\n"
        f"</untrusted_source_data>"
    )


ai_service = AIService()
