"""
llm.py
طبقة بسيطة فوق أي LLM. باقي المشروع بيتعامل مع LLM بس، مش مع مزوّد معين.
"""

import os
from abc import ABC, abstractmethod

from dotenv import load_dotenv

load_dotenv()  # بيقرأ .env ويحط المفاتيح في environment variables


class LLM(ABC):
    @abstractmethod
    def generate(self, system: str, user: str, max_tokens: int = 1000) -> str:
        """يبعت Prompt للموديل ويرجّع نص الإجابة."""


class AnthropicLLM(LLM):
    def __init__(self, model: str | None = None):
        import anthropic

        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY مش موجود. اكتبه في ملف .env")
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model or os.getenv("LLM_MODEL", "claude-haiku-5-5")

    def generate(self, system: str, user: str, max_tokens: int = 1000) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in response.content if b.type == "text")


class GeminiLLM(LLM):
    def __init__(self, model: str | None = None):
        from google import genai

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY مش موجود. اكتبه في ملف .env")
        self.client = genai.Client(api_key=api_key)
        self.model = model or os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")

    def generate(self, system: str, user: str, max_tokens: int = 1000) -> str:
        import time

        from google.genai import errors, types

        # ملاحظة: max_tokens مش بنمرّره عن قصد. موديلات Gemini الحديثة بتفكر
        # داخلياً قبل ما ترد، وده ممكن ياكل الحد ويرجّع رد فاضي.
        config = types.GenerateContentConfig(
            system_instruction=system,
            http_options=types.HttpOptions(
                timeout=90 * 1000,  # 90 ثانية للطلب الواحد (بالميلي ثانية)
                retry_options=types.HttpRetryOptions(attempts=1),  # نمنع التداخل مع حلقتنا
            ),
        )
        waits = [5, 15, 30]  # ثواني الانتظار قبل كل إعادة محاولة

        for attempt in range(len(waits) + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model, contents=user, config=config
                )
                break
            except Exception as e:
                if isinstance(e, errors.APIError):
                    retriable = getattr(e, "code", None) in (429, 500, 503, 504)
                else:
                    # مهلة أو مشكلة اتصال بالشبكة
                    name = type(e).__name__
                    retriable = any(k in name for k in ("Timeout", "Connect", "Disconnect", "Read"))
                if not retriable or attempt == len(waits):
                    raise
                print(f"  فشل ({type(e).__name__})، هستنى {waits[attempt]} ثانية وأعيد المحاولة...")
                time.sleep(waits[attempt])

        if not response.text:
            raise RuntimeError("الموديل رجّع رد فاضي (ممكن الرد اتحجب أو حصل خطأ)")
        return response.text


def get_llm() -> LLM:
    """نقطة واحدة نغيّر منها المزوّد (gemini / anthropic / وبعدين Ollama المحلي)."""
    provider = os.getenv("LLM_PROVIDER", "gemini")
    if provider == "gemini":
        return GeminiLLM()
    if provider == "anthropic":
        return AnthropicLLM()
    raise ValueError(f"مزوّد غير معروف: {provider}")