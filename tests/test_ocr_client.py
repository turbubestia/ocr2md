"""Unit tests for the OCR client (R4, R7, R10), server mocked at HTTP level."""

from __future__ import annotations

import httpx2
import pytest

from conftest import chat_completion, install_mock_server, request_body
from ocr2md.ocr_client import MAX_TOKENS, OCRAbortError, OCRClient, PageStatus

BASE_URL = "http://127.0.0.1:8080"
MODEL_ID = "LightOnOCR-3-0.8B"


def make_client(base_url=BASE_URL, model_name=MODEL_ID):
    return OCRClient(base_url, model_name)


def test_success_returns_text(monkeypatch):
    captured = install_mock_server(monkeypatch, lambda req: chat_completion("# Hello"))

    result = make_client().ocr_image("1", b"png-bytes")

    assert result.status is PageStatus.SUCCESS
    assert result.text == "# Hello"
    assert result.page == "1"
    assert len(captured) == 1


def test_request_shape_is_image_only_with_fixed_target(monkeypatch):
    captured = install_mock_server(monkeypatch, lambda req: chat_completion("ok"))

    make_client().ocr_image("scan.png", b"png-bytes")

    request = captured[0]
    assert str(request.url) == f"{BASE_URL}/chat/completions"
    body = request_body(request)
    assert body["model"] == MODEL_ID
    assert body["max_tokens"] == MAX_TOKENS
    messages = body["messages"]
    assert len(messages) == 1
    content = messages[0]["content"]
    # Only the image — no prompt/instruction text anywhere (R4).
    assert [part["type"] for part in content] == ["image_url"]
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_grounding_request_appends_grounding_prompt(monkeypatch):
    captured = install_mock_server(monkeypatch, lambda req: chat_completion("ok"))

    make_client().ocr_image("1", b"png-bytes", grounding=True)

    content = request_body(captured[0])["messages"][0]["content"]
    assert [part["type"] for part in content] == ["image_url", "text"]
    assert content[1] == {"type": "text", "text": "grounding"}


def test_empty_response_is_warn_status(monkeypatch):
    install_mock_server(monkeypatch, lambda req: chat_completion(""))

    result = make_client().ocr_image("1", b"png-bytes")

    assert result.status is PageStatus.EMPTY
    assert result.text == ""


def test_length_finish_reason_is_truncated_status(monkeypatch):
    install_mock_server(
        monkeypatch, lambda req: chat_completion("# Cut off", finish_reason="length")
    )

    result = make_client().ocr_image("1", b"png-bytes")

    assert result.status is PageStatus.TRUNCATED
    assert result.text == "# Cut off"


def test_connection_failure_is_fatal_with_base_url(monkeypatch):
    def handler(request):
        raise httpx2.ConnectError("Connection refused")

    install_mock_server(monkeypatch, handler)

    with pytest.raises(OCRAbortError) as exc_info:
        make_client().ocr_image("1", b"png-bytes")
    assert BASE_URL in str(exc_info.value)
    assert "Connection refused" in str(exc_info.value)


def test_dropped_connection_surfaces_underlying_cause(monkeypatch):
    def handler(request):
        raise httpx2.RemoteProtocolError("Server disconnected without sending a response")

    install_mock_server(monkeypatch, handler)

    with pytest.raises(OCRAbortError) as exc_info:
        make_client().ocr_image("1", b"png-bytes")
    assert BASE_URL in str(exc_info.value)
    assert "Server disconnected without sending a response" in str(exc_info.value)


def test_custom_target_is_used(monkeypatch):
    captured = install_mock_server(monkeypatch, lambda req: chat_completion("ok"))

    make_client("http://192.168.1.147:8080", "Custom-1.0").ocr_image(
        "scan.png", b"png-bytes"
    )

    request = captured[0]
    assert str(request.url) == "http://192.168.1.147:8080/chat/completions"
    assert request_body(request)["model"] == "Custom-1.0"


def test_connection_failure_names_custom_url(monkeypatch):
    def handler(request):
        raise httpx2.ConnectError("Connection refused")

    install_mock_server(monkeypatch, handler)

    with pytest.raises(OCRAbortError) as exc_info:
        make_client("http://192.168.1.147:8080").ocr_image("1", b"png-bytes")
    assert "http://192.168.1.147:8080" in str(exc_info.value)


def test_api_error_is_fatal(monkeypatch):
    def handler(request):
        return httpx2.Response(500, json={"error": {"message": "model failure"}})

    install_mock_server(monkeypatch, handler)

    with pytest.raises(OCRAbortError):
        make_client().ocr_image("1", b"png-bytes")


def test_client_disables_retries(monkeypatch):
    install_mock_server(monkeypatch, lambda req: chat_completion("ok"))

    client = make_client()
    assert client._client.max_retries == 0  # noqa: SLF001 — R10 guarantee