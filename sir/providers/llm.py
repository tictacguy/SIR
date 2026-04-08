"""LLM provider abstraction and implementations."""

from __future__ import annotations

import asyncio
import os
from abc import ABC, abstractmethod
from typing import Any


class LLMProvider(ABC):
    @abstractmethod
    async def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        """Send messages and return the raw text response."""

    async def embed(self, text: str) -> list[float]:
        """Generate embedding vector. Override for real embeddings."""
        raise NotImplementedError


# ── Ollama ──────────────────────────────────────────────────────────

class OllamaProvider(LLMProvider):
    def __init__(self, model: str = "qwen2.5:14b", host: str | None = None,
                 embed_model: str | None = None):
        self.model = model
        self.host = host or os.getenv("OLLAMA_HOST")
        self.embed_model = embed_model

    async def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        from ollama import chat as ollama_chat

        def _call() -> str:
            opts: dict[str, Any] = {"model": self.model, "messages": messages}
            if self.host:
                opts["host"] = self.host
            return ollama_chat(**opts).message.content

        return await asyncio.to_thread(_call)

    async def embed(self, text: str) -> list[float]:
        if not self.embed_model:
            raise NotImplementedError("Set embed_model to use Ollama embeddings")
        from ollama import embed as ollama_embed

        def _call() -> list[float]:
            opts: dict[str, Any] = {"model": self.embed_model, "input": text}
            if self.host:
                opts["host"] = self.host
            return ollama_embed(**opts).embeddings[0]

        return await asyncio.to_thread(_call)


# ── OpenAI ──────────────────────────────────────────────────────────

class OpenAIProvider(LLMProvider):
    """OpenAI provider. Also works as base for any OpenAI-compatible API."""

    def __init__(self, model: str = "gpt-4o", api_key: str | None = None,
                 base_url: str | None = None, embed_model: str = "text-embedding-3-small"):
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url
        self.embed_model = embed_model

    async def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
        resp = await client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=kwargs.get("temperature", 0.2),
            response_format={"type": "json_object"},
        )
        return resp.choices[0].message.content

    async def embed(self, text: str) -> list[float]:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
        resp = await client.embeddings.create(model=self.embed_model, input=text)
        return resp.data[0].embedding


# ── Claude (Anthropic) ──────────────────────────────────────────────

class ClaudeProvider(LLMProvider):
    def __init__(self, model: str = "claude-sonnet-4-20250514",
                 api_key: str | None = None):
        self.model = model
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")

    async def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        from anthropic import AsyncAnthropic

        client = AsyncAnthropic(api_key=self.api_key)
        system = [m["content"] for m in messages if m["role"] == "system"]
        chat = [m for m in messages if m["role"] != "system"]
        resp = await client.messages.create(
            model=self.model,
            max_tokens=kwargs.get("max_tokens", 4096),
            system=system[0] if system else "",
            messages=chat,
        )
        return resp.content[0].text


# ── Gemini (Google) ─────────────────────────────────────────────────

class GeminiProvider(OpenAIProvider):
    """Google Gemini via OpenAI-compatible API."""

    def __init__(self, model: str = "gemini-2.5-flash", api_key: str | None = None):
        super().__init__(
            model=model,
            api_key=api_key or os.getenv("GEMINI_API_KEY"),
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )


# ── AWS Bedrock ─────────────────────────────────────────────────────

class BedrockProvider(LLMProvider):
    def __init__(self, model: str = "anthropic.claude-sonnet-4-20250514-v1:0",
                 region: str | None = None, bearer_token: str | None = None):
        self.model = model
        self.region = region or os.getenv("AWS_REGION", "us-east-1")
        self.bearer_token = bearer_token or os.getenv("AWS_BEARER_TOKEN_BEDROCK")

    async def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        import boto3
        from botocore.config import Config

        def _call() -> str:
            config = Config(read_timeout=300, connect_timeout=10,
                            retries={"max_attempts": 3, "mode": "adaptive"})
            client_kwargs: dict[str, Any] = {
                "service_name": "bedrock-runtime",
                "region_name": self.region,
                "config": config,
            }
            if self.bearer_token:
                client_kwargs["aws_access_key_id"] = "BEDROCK_API_KEY"
                client_kwargs["aws_secret_access_key"] = self.bearer_token

            client = boto3.client(**client_kwargs)

            system = [{"text": m["content"]} for m in messages if m["role"] == "system"]
            chat = [{"role": m["role"], "content": [{"text": m["content"]}]}
                    for m in messages if m["role"] != "system"]

            req: dict[str, Any] = {
                "modelId": self.model,
                "messages": chat,
                "inferenceConfig": {"maxTokens": kwargs.get("max_tokens", 4096)},
            }
            if system:
                req["system"] = system

            resp = client.converse(**req)
            for item in resp["output"]["message"]["content"]:
                if "text" in item:
                    return item["text"]
            raise ValueError("No text in Bedrock response")

        return await asyncio.to_thread(_call)


# ── OpenRouter ──────────────────────────────────────────────────────

class OpenRouterProvider(OpenAIProvider):
    """OpenRouter — access 200+ models via OpenAI-compatible API."""

    def __init__(self, model: str = "openai/gpt-4o", api_key: str | None = None):
        super().__init__(
            model=model,
            api_key=api_key or os.getenv("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
        )


# ── Perplexity ──────────────────────────────────────────────────────

class PerplexityProvider(OpenAIProvider):
    """Perplexity Sonar — OpenAI-compatible API."""

    def __init__(self, model: str = "sonar-pro", api_key: str | None = None):
        super().__init__(
            model=model,
            api_key=api_key or os.getenv("PERPLEXITY_API_KEY"),
            base_url="https://api.perplexity.ai",
        )


# ── Mistral ─────────────────────────────────────────────────────────

class MistralProvider(OpenAIProvider):
    """Mistral AI — OpenAI-compatible API."""

    def __init__(self, model: str = "mistral-large-latest", api_key: str | None = None):
        super().__init__(
            model=model,
            api_key=api_key or os.getenv("MISTRAL_API_KEY"),
            base_url="https://api.mistral.ai/v1",
        )
