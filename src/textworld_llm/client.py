from __future__ import annotations

from dataclasses import dataclass

from openai import OpenAI


@dataclass(frozen=True)
class LLMConfig:
    model: str
    base_url: str
    api_key: str
    temperature: float = 0.0
    max_tokens: int = 2048
    reasoning: bool = False


class ChatLLM:
    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.client = OpenAI(api_key=config.api_key, base_url=config.base_url)

    def complete(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None) -> str:
        request = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens or self.config.max_tokens,
        }
        if not self.config.reasoning:
            request["temperature"] = self.config.temperature
        response = self.client.chat.completions.create(**request)
        return response.choices[0].message.content or ""
