"""OCR model configuration: defaults, settings file, resolution, and saving.

The effective model URL and model name resolve per field as CLI flag >
``~/.config/ocr2md/settings.json`` > built-in default. A supplied flag
ignores the stored value for that field entirely, so a valid flag repairs a
bad stored value. Resolved values are verified before anything is saved.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_BASE_URL = "http://127.0.0.1:8080"
DEFAULT_MODEL_ID = "LightOnOCR-3-0.8B"

_MODEL_URL_KEY = "model_url"
_MODEL_NAME_KEY = "model_name"


class SettingsError(RuntimeError):
    """Fatal configuration failure; the caller must abort before conversion."""


@dataclass(frozen=True)
class ModelConfig:
    """The effective OCR server URL and model name for a run."""

    base_url: str
    model_name: str


def settings_path() -> Path:
    """Settings location: literal ``.config`` under the home directory."""
    return Path.home() / ".config" / "ocr2md" / "settings.json"


def resolve_config(
    model_url: str | None = None,
    model_name: str | None = None,
    path: Path | None = None,
) -> ModelConfig:
    """Resolve the effective configuration from flags, settings, and defaults.

    The settings file is always read when present, even when both flags are
    supplied. Missing or empty stored values fall back to the default for
    that field; wrong-typed stored values abort only when no flag overrides
    the field.
    """
    settings_file = path if path is not None else settings_path()
    stored = _load_stored(settings_file)
    base_url = _resolve_field(
        model_url,
        _MODEL_URL_KEY,
        DEFAULT_BASE_URL,
        stored,
        settings_file,
        "--model-url",
    )
    model = _resolve_field(
        model_name,
        _MODEL_NAME_KEY,
        DEFAULT_MODEL_ID,
        stored,
        settings_file,
        "--model-name",
    )
    _verify_base_url(base_url)
    if not model:
        raise SettingsError("model name must not be empty")
    return ModelConfig(base_url=base_url, model_name=model)


def save_config(config: ModelConfig, path: Path | None = None) -> None:
    """Persist the full resolved configuration, atomically via a temp file."""
    settings_file = path if path is not None else settings_path()
    payload = {_MODEL_URL_KEY: config.base_url, _MODEL_NAME_KEY: config.model_name}
    tmp_path: Path | None = None
    try:
        settings_file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=settings_file.parent,
            prefix=settings_file.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, settings_file)
    except OSError as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise SettingsError(
            f"cannot write settings file {settings_file}: {exc}"
        ) from exc


def _load_stored(path: Path) -> dict | None:
    """Return the parsed settings object, or ``None`` when the file is absent."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise SettingsError(f"cannot read settings file {path}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SettingsError(f"invalid JSON in settings file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise SettingsError(f"settings file {path} must contain a JSON object")
    return data


def _resolve_field(
    flag_value: str | None,
    key: str,
    default: str,
    stored: dict | None,
    path: Path,
    flag_name: str,
) -> str:
    if flag_value is not None:
        value = flag_value.strip()
        if not value:
            raise SettingsError(f"{flag_name} must not be empty")
        return value
    if stored is not None and key in stored:
        raw = stored[key]
        if not isinstance(raw, str):
            raise SettingsError(
                f"settings file {path}: {key!r} must be a string, "
                f"got {type(raw).__name__}"
            )
        value = raw.strip()
        if value:
            return value
    return default


def _verify_base_url(value: str) -> None:
    try:
        parsed = urlparse(value)
    except ValueError as exc:
        raise SettingsError(f"invalid model URL {value!r}: {exc}") from exc
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise SettingsError(
            f"invalid model URL {value!r}: expected an http(s) URL with a host"
        )
