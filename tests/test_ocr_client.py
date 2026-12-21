"""Unit tests for the OCR client (R4, R7, R10), server mocked at HTTP level."""

from __future__ import annotations

import httpx2
import pytest

from conftest import (
    chat_completion,
    install_mock_server,
    request_body,
    sequence_handler,
)
from ocr2md.ocr_client import (
    MAX_ATTEMPTS,
    MAX_TOKENS,
    OCRAbortError,
    OCRClient,
    PageStatus,
    RETRY_DELAY_SECONDS,
)

BASE_URL = "http://127.0.0.1:8080"
MODEL_ID = "LightOnOCR-3-0.8B"


def make_client(base_url=BASE_URL, model_name=MODEL_ID, **kwargs):
    return OCRClient(base_url, model_name, **kwargs)


def make_client_no_sleep(**kwargs):
    """Client whose retry waits are recorded instead of actually sleeping."""
    waits: list[float] = []
    return make_client(sleep=waits.append, **kwargs), waits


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
    captured = install_mock_server(
        monkeypatch, lambda req: chat_completion("# Cut off", finish_reason="length")
    )
    client, waits = make_client_no_sleep()

    result = client.ocr_image("1", b"png-bytes")

    assert result.status is PageStatus.TRUNCATED
    assert result.text == "# Cut off"
    assert result.attempts == MAX_ATTEMPTS
    assert len(captured) == MAX_ATTEMPTS
    assert waits == [RETRY_DELAY_SECONDS] * (MAX_ATTEMPTS - 1)


def test_length_with_empty_text_is_truncated_and_retried(monkeypatch):
    captured = install_mock_server(
        monkeypatch, lambda req: chat_completion("", finish_reason="length")
    )
    client, waits = make_client_no_sleep()

    result = client.ocr_image("1", b"png-bytes")

    assert result.status is PageStatus.TRUNCATED
    assert result.text == ""
    assert len(captured) == MAX_ATTEMPTS
    assert waits == [RETRY_DELAY_SECONDS] * (MAX_ATTEMPTS - 1)


def test_truncated_then_success_uses_final_attempt(monkeypatch):
    captured = install_mock_server(
        monkeypatch,
        sequence_handler(
            [
                chat_completion("# Cut off", finish_reason="length"),
                chat_completion("# Complete"),
            ]
        ),
    )
    client, waits = make_client_no_sleep()

    result = client.ocr_image("1", b"png-bytes")

    assert result.status is PageStatus.SUCCESS
    assert result.text == "# Complete"
    assert result.attempts == 2
    assert len(captured) == 2
    assert waits == [RETRY_DELAY_SECONDS]


def test_truncated_twice_then_success_uses_third_attempt(monkeypatch):
    captured = install_mock_server(
        monkeypatch,
        sequence_handler(
            [
                chat_completion("# Cut off", finish_reason="length"),
                chat_completion("# Still cut off", finish_reason="length"),
                chat_completion("# Complete"),
            ]
        ),
    )
    client, waits = make_client_no_sleep()

    result = client.ocr_image("1", b"png-bytes")

    assert result.status is PageStatus.SUCCESS
    assert result.text == "# Complete"
    assert result.attempts == 3
    assert len(captured) == 3
    assert waits == [RETRY_DELAY_SECONDS, RETRY_DELAY_SECONDS]


def test_truncated_then_empty_stops_and_reports_empty(monkeypatch):
    captured = install_mock_server(
        monkeypatch,
        sequence_handler(
            [
                chat_completion("# Cut off", finish_reason="length"),
                chat_completion(""),
            ]
        ),
    )
    client, waits = make_client_no_sleep()

    result = client.ocr_image("1", b"png-bytes")

    assert result.status is PageStatus.EMPTY
    assert result.text == ""
    assert result.attempts == 2
    assert len(captured) == 2
    assert waits == [RETRY_DELAY_SECONDS]


def test_connection_failure_on_retry_aborts(monkeypatch):
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise httpx2.ConnectError("Connection refused")
        return chat_completion("# Cut off", finish_reason="length")

    captured = install_mock_server(monkeypatch, handler)
    client, waits = make_client_no_sleep()

    with pytest.raises(OCRAbortError):
        client.ocr_image("1", b"png-bytes")

    assert len(captured) == 2
    assert waits == [RETRY_DELAY_SECONDS]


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