"""Pinned Groq completion and cached GPT-OSS tokenization adapters."""

import asyncio
import json
import os
from hashlib import sha256
from pathlib import Path
from typing import Any

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncGroq,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)
from tokenizers import Tokenizer

from chronorag.contracts.budgets import BudgetTracker, Usage, count
from chronorag.errors import BudgetExceeded, ChronoRAGError, ContractError, ErrorCode
from chronorag.evidence.contracts import TokenCounter
from chronorag.generation.contracts import MODEL_ID, Completion

TOKENIZER_REVISION = "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"
TOKENIZER_URL = (
    f"https://huggingface.co/openai/gpt-oss-120b/resolve/{TOKENIZER_REVISION}/tokenizer.json"
)
TOKENIZER_SHA256 = "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3"
TOKENIZER_FILENAME = "gpt-oss-120b-tokenizer.json"


class GPTOSSTokenCounter:
    """Load only the already prepared, hash-verified model tokenizer asset."""

    def __init__(self) -> None:
        directory = os.environ.get("CHRONORAG_TOKENIZER_CACHE", ".dist/tokenizers")
        if not directory:
            raise ContractError("tokenizer caching cannot be disabled")
        path = Path(directory) / TOKENIZER_FILENAME
        try:
            with path.open("rb") as stream:
                payload = stream.read(33_554_433)
        except OSError as error:
            raise ChronoRAGError(
                ErrorCode.NOT_FOUND, "prepare the GPT-OSS tokenizer cache before asking"
            ) from error
        if len(payload) > 33_554_432 or sha256(payload).hexdigest() != TOKENIZER_SHA256:
            raise ContractError("GPT-OSS tokenizer cache failed integrity verification")
        self.encoding = Tokenizer.from_str(payload.decode("utf-8"))
        self.encoding.no_truncation()
        self.encoding.no_padding()
        self.encoding.encode_special_tokens = True

    def count(self, text: str) -> int:
        if len(text.encode("utf-8")) > 2_097_152:
            raise BudgetExceeded("generation_input_bytes")
        return len(self.encoding.encode(text, add_special_tokens=False).ids)


class GroqCompletionProvider:
    def __init__(self, key: str, counter: TokenCounter, *, client: AsyncGroq | None = None) -> None:
        if not key.strip():
            raise ContractError("set GROQ_API_KEY in the environment")
        self.counter = counter
        self.client = client or AsyncGroq(
            api_key=key, base_url="https://api.groq.com", max_retries=0
        )
        if str(self.client.base_url).rstrip("/") != "https://api.groq.com":
            raise ContractError("Groq generation uses only the official API host")

    async def complete(
        self,
        *,
        system: str,
        user: str,
        schema: dict[str, Any],
        max_output_tokens: int,
        budget: BudgetTracker,
    ) -> Completion:
        if type(max_output_tokens) is not int or not 1 <= max_output_tokens <= 2048:
            raise ContractError("invalid generation output limit")
        serialized = json.dumps(
            {"system": system, "user": user, "schema": schema}, ensure_ascii=False
        )
        if len(serialized.encode("utf-8")) > 2_097_152:
            raise BudgetExceeded("generation_input_bytes")
        task = asyncio.create_task(asyncio.to_thread(self.counter.count, serialized))
        try:
            async with asyncio.timeout(budget.remaining_seconds):
                counted = await asyncio.shield(task)
        except (TimeoutError, asyncio.CancelledError) as cancelled:
            try:
                await task
            finally:
                if isinstance(cancelled, TimeoutError):
                    raise ChronoRAGError(
                        ErrorCode.TIMEOUT, "Groq token counting timed out"
                    ) from cancelled
                raise cancelled
        count(counted, "generation_input_tokens")
        estimate = counted + 512
        budget.reserve(Usage(calls=1, tokens=estimate + max_output_tokens))
        try:
            async with asyncio.timeout(budget.remaining_seconds):
                response = await self.client.with_options(
                    max_retries=0,
                    timeout=budget.remaining_seconds,
                ).chat.completions.create(
                    model=MODEL_ID,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "chronorag_answer",
                            "strict": True,
                            "schema": schema,
                        },
                    },
                    max_completion_tokens=max_output_tokens,
                    reasoning_effort="low",
                    temperature=0,
                    stream=False,
                    store=False,
                )
            if response.model != MODEL_ID or len(response.choices) != 1 or response.usage is None:
                raise ChronoRAGError(
                    ErrorCode.BACKEND_FAILURE, "Groq returned an invalid completion envelope"
                )
            choice = response.choices[0]
            if choice.finish_reason == "length":
                raise BudgetExceeded("generation_output")
            if (
                choice.finish_reason != "stop"
                or choice.message.tool_calls
                or choice.message.content is None
            ):
                raise ChronoRAGError(
                    ErrorCode.BACKEND_FAILURE, "Groq did not return a complete text answer"
                )
            usage = response.usage
            completion = Completion(
                choice.message.content, usage.prompt_tokens, usage.completion_tokens
            )
            if (
                completion.prompt_tokens > estimate
                or completion.completion_tokens > max_output_tokens
            ):
                raise BudgetExceeded("provider_accounting")
            return completion
        except (TimeoutError, APITimeoutError) as error:
            raise ChronoRAGError(ErrorCode.TIMEOUT, "Groq request timed out") from error
        except RateLimitError as error:
            raise BudgetExceeded("groq_rate_limit") from error
        except (AuthenticationError, PermissionDeniedError) as error:
            raise ChronoRAGError(
                ErrorCode.INVALID_INPUT, "Groq authentication or access failed"
            ) from error
        except (BadRequestError, NotFoundError) as error:
            raise ChronoRAGError(
                ErrorCode.UNSUPPORTED, "Groq rejected the configured model or response schema"
            ) from error
        except (APIConnectionError, APIStatusError) as error:
            raise ChronoRAGError(ErrorCode.BACKEND_FAILURE, "Groq request failed") from error
        except (ValueError, TypeError, AttributeError) as error:
            raise ChronoRAGError(
                ErrorCode.BACKEND_FAILURE, "Groq returned invalid response fields"
            ) from error

    async def close(self) -> None:
        await self.client.close()
