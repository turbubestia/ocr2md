"""Shared test helpers.

The OCR server is mocked at the HTTP boundary: the real ``openai`` client and
the real ``OCRClient`` request-shaping code run, but traffic is routed through
an ``httpx2.MockTransport`` so no test needs a live llama.cpp server.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import httpx2
import openai
import pypdfium2

import ocr2md.ocr_client as ocr_client_module

Handler = Callable[[httpx2.Request], httpx2.Response]


def chat_completion(text: str) -> httpx2.Response:
    """Build a canned OpenAI chat-completion response carrying ``text``."""
    return httpx2.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "LightOnOCR-3-0.8B",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
        },
    )


def install_mock_server(monkeypatch, handler: Handler) -> list[httpx2.Request]:
    """Route OCRClient traffic through ``handler``; return captured requests."""
    captured: list[httpx2.Request] = []

    def transport_handler(request: httpx2.Request) -> httpx2.Response:
        captured.append(request)
        return handler(request)

    real_openai = openai.OpenAI

    def mock_openai(*args, **kwargs):
        kwargs["http_client"] = httpx2.Client(
            transport=httpx2.MockTransport(transport_handler)
        )
        return real_openai(*args, **kwargs)

    monkeypatch.setattr(ocr_client_module.openai, "OpenAI", mock_openai)
    return captured


def request_body(request: httpx2.Request) -> dict:
    return json.loads(request.content)


def make_pdf(path: Path, page_sizes: list[tuple[float, float]]) -> None:
    """Create a blank PDF fixture with the given page sizes (points)."""
    document = pypdfium2.PdfDocument.new()
    for width, height in page_sizes:
        document.new_page(width, height)
    document.save(str(path))
    document.close()