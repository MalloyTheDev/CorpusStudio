import json
import re
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path

from corpus_studio.schemas.base import DatasetSchema

# Schema ids are simple lowercase identifiers; anything else (e.g. path
# separators or "..") is rejected so a schema id can never traverse the
# filesystem when composed into a .schema.json path.
_SCHEMA_ID_PATTERN = re.compile(r"[a-z0-9_]+")
_SCHEMA_FILENAME_SUFFIX = ".schema.json"


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def builtin_schema_dir() -> Path:
    """Checkout location of the canonical built-in schemas.

    Editable installs and the current test suite still resolve this path. Wheel
    installs load the packaged copies through importlib.resources instead.
    """
    return repository_root() / "schemas" / "builtin"


def _package_builtin_dir() -> Traversable:
    return files("corpus_studio.schemas").joinpath("builtin")


def _package_schema_files() -> list[Traversable]:
    directory = _package_builtin_dir()
    try:
        if not directory.is_dir():
            return []
        return sorted(
            (
                item
                for item in directory.iterdir()
                if item.is_file() and item.name.endswith(_SCHEMA_FILENAME_SUFFIX)
            ),
            key=lambda item: item.name,
        )
    except (FileNotFoundError, NotADirectoryError, OSError):
        return []


def _load_schema_json(text: str) -> DatasetSchema:
    return DatasetSchema.model_validate(json.loads(text))


def load_builtin_schema(schema_id: str) -> DatasetSchema:
    if not _SCHEMA_ID_PATTERN.fullmatch(schema_id or ""):
        raise ValueError(f"Unknown schema: {schema_id}")

    package_files = _package_schema_files()
    if package_files:
        resource = _package_builtin_dir().joinpath(f"{schema_id}{_SCHEMA_FILENAME_SUFFIX}")
        if not resource.is_file():
            raise ValueError(f"Unknown schema: {schema_id}")
        return _load_schema_json(resource.read_text(encoding="utf-8"))

    path = builtin_schema_dir() / f"{schema_id}{_SCHEMA_FILENAME_SUFFIX}"
    if not path.exists():
        raise ValueError(f"Unknown schema: {schema_id}")
    return _load_schema_json(path.read_text(encoding="utf-8"))


def list_builtin_schemas() -> list[DatasetSchema]:
    package_files = _package_schema_files()
    if package_files:
        return [_load_schema_json(item.read_text(encoding="utf-8")) for item in package_files]

    schemas = []
    for path in sorted(builtin_schema_dir().glob(f"*{_SCHEMA_FILENAME_SUFFIX}")):
        schemas.append(_load_schema_json(path.read_text(encoding="utf-8")))
    return schemas
