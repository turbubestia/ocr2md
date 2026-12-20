"""Unit tests for model configuration resolution and persistence."""

from __future__ import annotations

import json

import pytest

from ocr2md.settings import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL_ID,
    ModelConfig,
    SettingsError,
    resolve_config,
    save_config,
    settings_path,
)


def write_settings(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")


def test_settings_path_uses_dot_config_under_home(monkeypatch, tmp_path):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)

    assert settings_path() == tmp_path / ".config" / "ocr2md" / "settings.json"


def test_no_flags_no_file_uses_defaults(tmp_path):
    config = resolve_config(path=tmp_path / "settings.json")

    assert config == ModelConfig(DEFAULT_BASE_URL, DEFAULT_MODEL_ID)


def test_flags_win_over_stored_values(tmp_path):
    settings = tmp_path / "settings.json"
    write_settings(settings, {"model_url": "http://stored:1", "model_name": "Stored"})

    config = resolve_config(
        "http://flag:2", "FlagModel", path=settings
    )

    assert config == ModelConfig("http://flag:2", "FlagModel")


def test_single_flag_merges_other_field_from_settings(tmp_path):
    settings = tmp_path / "settings.json"
    write_settings(settings, {"model_url": "http://stored:1"})

    config = resolve_config(model_name="FlagModel", path=settings)

    assert config == ModelConfig("http://stored:1", "FlagModel")


def test_missing_stored_key_falls_back_to_default(tmp_path):
    settings = tmp_path / "settings.json"
    write_settings(settings, {"model_url": "http://stored:1"})

    config = resolve_config(path=settings)

    assert config == ModelConfig("http://stored:1", DEFAULT_MODEL_ID)


@pytest.mark.parametrize("empty", ["", "   "])
def test_empty_stored_value_falls_back_to_default(tmp_path, empty):
    settings = tmp_path / "settings.json"
    write_settings(settings, {"model_name": empty})

    config = resolve_config(path=settings)

    assert config.model_name == DEFAULT_MODEL_ID


def test_values_are_trimmed(tmp_path):
    settings = tmp_path / "settings.json"
    write_settings(settings, {"model_url": "  http://stored:1  "})

    config = resolve_config(" http://flag:2 ", " FlagModel ", path=settings)

    assert config == ModelConfig("http://flag:2", "FlagModel")


def test_unknown_keys_are_ignored(tmp_path):
    settings = tmp_path / "settings.json"
    write_settings(settings, {"model_name": "Stored", "extra": 42})

    config = resolve_config(path=settings)

    assert config.model_name == "Stored"


def test_malformed_json_aborts(tmp_path):
    settings = tmp_path / "settings.json"
    write_settings(settings, "{not json")

    with pytest.raises(SettingsError, match="settings.json"):
        resolve_config(path=settings)


def test_non_object_top_level_aborts(tmp_path):
    settings = tmp_path / "settings.json"
    write_settings(settings, ["model_url"])

    with pytest.raises(SettingsError, match="settings.json"):
        resolve_config(path=settings)


def test_unreadable_settings_aborts(tmp_path):
    settings = tmp_path / "settings.json"
    settings.mkdir()

    with pytest.raises(SettingsError, match="settings.json"):
        resolve_config(path=settings)


@pytest.mark.parametrize("bad", [8080, None, True, ["x"]])
def test_wrong_typed_stored_value_aborts(tmp_path, bad):
    settings = tmp_path / "settings.json"
    write_settings(settings, {"model_url": bad})

    with pytest.raises(SettingsError, match="settings.json"):
        resolve_config(path=settings)


def test_flag_overrides_wrong_typed_stored_value(tmp_path):
    settings = tmp_path / "settings.json"
    write_settings(settings, {"model_url": 8080})

    config = resolve_config("http://flag:2", path=settings)

    assert config.base_url == "http://flag:2"


def test_flag_overrides_invalid_stored_url(tmp_path):
    settings = tmp_path / "settings.json"
    write_settings(settings, {"model_url": "ftp://stored"})

    config = resolve_config("http://flag:2", path=settings)

    assert config.base_url == "http://flag:2"


def test_malformed_json_aborts_even_with_both_flags(tmp_path):
    settings = tmp_path / "settings.json"
    write_settings(settings, "{not json")

    with pytest.raises(SettingsError, match="settings.json"):
        resolve_config("http://flag:2", "FlagModel", path=settings)


@pytest.mark.parametrize(
    "bad_url", ["ftp://host", "http://", "not-a-url", "http://?x", ""]
)
def test_invalid_flag_url_aborts(tmp_path, bad_url):
    with pytest.raises(SettingsError):
        resolve_config(bad_url, path=tmp_path / "settings.json")


def test_invalid_stored_url_aborts(tmp_path):
    settings = tmp_path / "settings.json"
    write_settings(settings, {"model_url": "ftp://stored"})

    with pytest.raises(SettingsError):
        resolve_config(path=settings)


@pytest.mark.parametrize("bad_name", ["", "   "])
def test_empty_flag_model_name_aborts(tmp_path, bad_name):
    with pytest.raises(SettingsError):
        resolve_config(model_name=bad_name, path=tmp_path / "settings.json")


def test_save_writes_both_fields_and_creates_directories(tmp_path):
    settings = tmp_path / ".config" / "ocr2md" / "settings.json"

    save_config(ModelConfig("http://flag:2", "FlagModel"), path=settings)

    assert json.loads(settings.read_text(encoding="utf-8")) == {
        "model_url": "http://flag:2",
        "model_name": "FlagModel",
    }
    assert list(settings.parent.glob("*.tmp")) == []


def test_save_overwrites_existing_file(tmp_path):
    settings = tmp_path / "settings.json"
    write_settings(settings, {"model_url": "http://old:1", "model_name": "Old"})

    save_config(ModelConfig("http://new:2", "New"), path=settings)

    assert json.loads(settings.read_text(encoding="utf-8")) == {
        "model_url": "http://new:2",
        "model_name": "New",
    }


def test_save_failure_aborts(tmp_path):
    settings = tmp_path / "settings.json"
    settings.mkdir()

    with pytest.raises(SettingsError, match="settings.json"):
        save_config(ModelConfig("http://flag:2", "FlagModel"), path=settings)
