"""OCR client for the local LightOnOCR llama.cpp server.

Sends image-only chat-completion requests to the configured base URL and
returns an intermediate page-result representation. Failure semantics follow
R7: connection/API/timeout failures abort the run (``OCRAbortError``); an
empty or truncated model response is a warn-status result, not an exception.
The only retry is for a truncated response (``finish_reason == "length"``):
up to ``MAX_ATTEMPTS`` attempts with a fixed delay between them. There is no
health-check or server-management logic (R10).
"""

from __future__ import annotations

import base64
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import openai

# Dense pages (e.g. a W-2 form) need more than the server's default generation
# cap of 4096 tokens; without an explicit max_tokens the response is cut off
# mid-content with finish_reason "length". 8192 leaves room for the prompt
# (image tokens) within the server's 8196-token context window.
MAX_TOKENS = 8192

# A model that loops and exhausts the token window usually recovers on a
# fresh request; retry truncated responses up to this many total attempts,
# waiting RETRY_DELAY_SECONDS between attempts.
MAX_ATTEMPTS = 3
RETRY_DELAY_SECONDS = 5.0

# The local server ignores authentication; any non-empty key satisfies the client.
_PLACEHOLDER_API_KEY = "ocr2md"


class PageStatus(Enum):
    """Outcome of OCRing one page or image."""

    SUCCESS = "success"
    EMPTY = "empty"
    TRUNCATED = "truncated"


@dataclass(frozen=True)
class PageResult:
    """Intermediate representation decoupling the client from output and progress.

    ``page`` identifies the source: the 1-based page number for PDFs, or the
    input file name for standalone images.
    """

    page: str
    text: str
    status: PageStatus
    attempts: int = 1


class OCRAbortError(RuntimeError):
    """Fatal OCR-level failure; the caller must abort the whole run (R7)."""


class OCRClient:
    """Issues image-only OCR requests to the configured local server."""

    def __init__(
        self,
        base_url: str,
        model_name: str,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._base_url = base_url
        self._model_name = model_name
        self._sleep = sleep
        self._client = openai.OpenAI(
            base_url=base_url,
            api_key=_PLACEHOLDER_API_KEY,
            # No SDK retries: the server is an external precondition (R10).
            # Truncation retries are handled explicitly in ocr_image.
            max_retries=0,
        )

    def ocr_image(
        self, page: str, image_png: bytes, *, grounding: bool = False
    ) -> PageResult:
        """OCR one RGB PNG raster and return its page result.

        The request carries only the image — no prompt or instruction text (R4).
        With ``grounding``, the ``grounding`` prompt is appended after the
        image so the model returns labelled bounding boxes (B2).

        A response with ``finish_reason == "length"`` (the model exhausted
        the token window) is retried with the identical request, up to
        ``MAX_ATTEMPTS`` total attempts, waiting ``RETRY_DELAY_SECONDS``
        between attempts. The first non-``length`` response ends the loop;
        only its text and status are returned.
        """
        data_url = "data:image/png;base64," + base64.b64encode(image_png).decode("ascii")
        content: list[dict] = [
            {"type": "image_url", "image_url": {"url": data_url}},
        ]
        if grounding:
            content.append({"type": "text", "text": "grounding"})
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                completion = self._client.chat.completions.create(
                    model=self._model_name,
                    max_tokens=MAX_TOKENS,
                    messages=[{"role": "user", "content": content}],
                )
            except openai.APIConnectionError as exc:
                raise OCRAbortError(
                    f"cannot reach the OCR server at {self._base_url}: "
                    f"{_connection_detail(exc)}"
                ) from exc
            except openai.APIError as exc:
                raise OCRAbortError(f"OCR request failed: {exc}") from exc

            choice = completion.choices[0]
            if choice.finish_reason == "length" and attempt < MAX_ATTEMPTS:
                self._sleep(RETRY_DELAY_SECONDS)
                continue
            text = choice.message.content or ""
            if choice.finish_reason == "length":
                status = PageStatus.TRUNCATED
            elif not text.strip():
                status = PageStatus.EMPTY
            else:
                status = PageStatus.SUCCESS
            return PageResult(page=page, text=text, status=status, attempts=attempt)


def _connection_detail(exc: openai.APIConnectionError) -> str:
    """Unwrap the httpx cause behind a bare ``Connection error.`` message.

    The SDK's message hides whether the server was unreachable or dropped
    the connection mid-request; the chained cause distinguishes them.
    """
    cause = exc.__cause__
    while cause is not None:
        if str(cause):
            return str(cause)
        cause = cause.__cause__
    return str(exc)