"""Built-in schemas must load from package data, with a checkout fallback.

The canonical files stay at the repository root. Identical copies ship inside
corpus_studio.schemas so a non-editable wheel install can resolve them through
importlib.resources even when the checkout path is absent.
"""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path

import pytest

from corpus_studio.schemas import registry
from corpus_studio.schemas.base import DatasetSchema
from corpus_studio.schemas.registry import list_builtin_schemas, load_builtin_schema

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REPO_SCHEMA_DIR = _REPO_ROOT / "schemas" / "builtin"


def _package_schema_names() -> list[str]:
    directory = files("corpus_studio.schemas").joinpath("builtin")
    return sorted(
        item.name
        for item in directory.iterdir()
        if item.is_file() and item.name.endswith(".schema.json")
    )


def test_package_data_ships_the_builtin_schemas():
    names = _package_schema_names()
    assert names, "built-in schemas were not found on the package-data path"
    assert "instruction.schema.json" in names

    resource = files("corpus_studio.schemas").joinpath("builtin", "instruction.schema.json")
    schema = DatasetSchema.model_validate(json.loads(resource.read_text(encoding="utf-8")))
    assert schema.id == "instruction"


def test_packaged_schemas_match_repository_root_copies():
    repo_files = sorted(_REPO_SCHEMA_DIR.glob("*.schema.json"))
    assert repo_files, "canonical built-in schemas are missing from the repository root"
    package_dir = files("corpus_studio.schemas").joinpath("builtin")
    packaged_names = set(_package_schema_names())
    repo_names = {path.name for path in repo_files}
    assert packaged_names == repo_names
    for path in repo_files:
        packaged = package_dir.joinpath(path.name)
        assert packaged.read_bytes() == path.read_bytes(), path.name


def test_load_and_list_use_package_data_when_checkout_path_is_absent(monkeypatch, tmp_path):
    missing = tmp_path / "no-checkout" / "schemas" / "builtin"
    monkeypatch.setattr(registry, "builtin_schema_dir", lambda: missing)

    listed = list_builtin_schemas()
    assert listed, "package-data listing returned no built-in schemas"
    loaded = load_builtin_schema("instruction")
    assert loaded.id == "instruction"
    assert {schema.id for schema in listed} >= {"instruction", "chat", "preference"}


def test_checkout_fallback_loads_schemas_when_package_data_is_absent(monkeypatch):
    monkeypatch.setattr(registry, "_package_schema_files", lambda: [])

    listed = list_builtin_schemas()
    assert listed, "checkout fallback listing returned no built-in schemas"
    loaded = load_builtin_schema("instruction")
    assert loaded.id == "instruction"
    checkout_ids = {
        DatasetSchema.model_validate(json.loads(path.read_text(encoding="utf-8"))).id
        for path in registry.builtin_schema_dir().glob("*.schema.json")
    }
    assert {schema.id for schema in listed} == checkout_ids


def test_unknown_schema_still_fails_on_the_package_data_path():
    with pytest.raises(ValueError, match="Unknown schema: missing_schema"):
        load_builtin_schema("missing_schema")


def test_unknown_schema_still_fails_on_the_checkout_fallback(monkeypatch):
    monkeypatch.setattr(registry, "_package_schema_files", lambda: [])
    with pytest.raises(ValueError, match="Unknown schema: missing_schema"):
        load_builtin_schema("missing_schema")
