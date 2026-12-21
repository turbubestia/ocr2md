"""Shared test helpers.

The OCR server is mocked at the HTTP boundary: the real ``openai`` client and
the real ``OCRClient`` request-shaping code run, but traffic is routed through
an ``httpx2.MockTransport`` so no test needs a live llama.cpp server.
"""

from __future__ import annotations

import base64
import io
import json
import threading
from pathlib import Path
from typing import Callable

import httpx2
import openai
import pypdfium2
from PIL import Image

import ocr2md.ocr_client as ocr_client_module

Handler = Callable[[httpx2.Request], httpx2.Response]


def chat_completion(text: str, finish_reason: str = "stop") -> httpx2.Response:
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
                    "finish_reason": finish_reason,
                }
            ],
        },
    )


def sequence_handler(responses: list[httpx2.Response]) -> Handler:
    """Return a handler yielding each canned response in order, thread-safely."""

    lock = threading.Lock()
    iterator = iter(responses)

    def handler(request: httpx2.Request) -> httpx2.Response:
        with lock:
            return next(iterator)

    return handler


def install_mock_server(monkeypatch, handler: Handler) -> list[httpx2.Request]:
    """Route OCRClient traffic through ``handler``; return captured requests.

    Safe under concurrent conversions: the capture list only uses ``append``
    (atomic), but ``handler`` runs in worker threads and must be thread-safe
    on its own — route per-document behavior off the request content (see
    :func:`image_dimensions`).
    """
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


def image_dimensions(request: httpx2.Request) -> tuple[int, int]:
    """Pixel size of the image carried by an OCR request.

    Enables per-document routing in handlers during parallel runs: fixtures
    with distinguishable sizes keep response/failure injection deterministic.
    """
    body = request_body(request)
    url = body["messages"][0]["content"][0]["image_url"]["url"]
    data = base64.b64decode(url.split(",", 1)[1])
    with Image.open(io.BytesIO(data)) as image:
        return image.size


def make_pdf_corpus(
    directory: Path,
    stems: list[str],
    page_size: tuple[float, float] = (612, 792),
    pages: int = 1,
) -> list[Path]:
    """Create one PDF per stem in ``directory``; return the created paths."""
    paths = []
    for stem in stems:
        path = directory / f"{stem}.pdf"
        make_pdf(path, [page_size] * pages)
        paths.append(path)
    return paths