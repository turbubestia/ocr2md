"""OCR client for the local LightOnOCR llama.cpp server.

Sends image-only chat-completion requests to the configured base URL and
returns an intermediate page-result representation. Failure semantics follow
R7: connection/API/timeout failures abort the run (``OCRAbortError``); an
empty model response is a warn-status result, not an exception. There is no
retry, health-check, or server-management logic (R10).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from enum import Enum

import openai

# The local server ignores authentication; any non-empty key satisfies the client.
_PLACEHOLDER_API_KEY = "ocr2md"


class PageStatus(Enum):
    """Outcome of OCRing one page or image."""

    SUCCESS = "success"
    EMPTY = "empty"


@dataclass(frozen=True)
class PageResult:
    """Intermediate representation decoupling the client from output and progress.

    ``page`` identifies the source: the 1-based page number for PDFs, or the
    input file name for standalone images.
    """

    page: str
    text: str
    status: PageStatus


class OCRAbortError(RuntimeError):
    """Fatal OCR-level failure; the caller must abort the whole run (R7)."""


class OCRClient:
    """Issues image-only OCR requests to the configured local server."""

    def __init__(self, base_url: str, model_name: str) -> None:
        self._base_url = base_url
        self._model_name = model_name
        self._client = openai.OpenAI(
            base_url=base_url,
            api_key=_PLACEHOLDER_API_KEY,
            # No retries: the server is an external precondition (R10).
            max_retries=0,
        )

    def ocr_image(self, page: str, image_png: bytes) -> PageResult:
        """OCR one RGB PNG raster and return its page result.

        The request carries only the image — no prompt or instruction text (R4).
        """
        data_url = "data:image/png;base64," + base64.b64encode(image_png).decode("ascii")
        try:
            completion = self._client.chat.completions.create(
                model=self._model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }
                ],
            )
        except openai.APIConnectionError as exc:
            raise OCRAbortError(
                f"cannot reach the OCR server at {self._base_url}: {exc}"
            ) from exc
        except openai.APIError as exc:
            raise OCRAbortError(f"OCR request failed: {exc}") from exc

        text = completion.choices[0].message.content or ""
        status = PageStatus.SUCCESS if text.strip() else PageStatus.EMPTY
        return PageResult(page=page, text=text, status=status)