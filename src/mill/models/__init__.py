"""Pinned model components and the verified local folders they load from.

`pins.json` is the only source of model versions. Each component is one published
set, so optional ones install separately and unchanged ones are reused. Loading
never downloads: only `aleo-mill models install` uses the network. Stdlib only.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from mill.models.manifest import (
    SCHEMA,
    ModelError,
    check_keys,
    manifest_digest,
    read_pin_file,
    validate_manifest,
)
from mill.models.store import default_store_root, set_dir, verified_set

PINS_PATH = Path(__file__).with_name("pins.json")
ROLES = ("embedding", "reranker", "reader")

_COMPONENT_KEYS = {"role", "optional", "model_ids", "license", "notice", "manifest"}


@dataclass(frozen=True)
class Component:
    name: str
    role: str
    # Optional components are never installed unless named.
    optional: bool
    # Configured model names this component serves.
    model_ids: tuple[str, ...]
    license: str
    # Terms to show at install time; empty when there is nothing beyond the license.
    notice: str
    manifest: dict

    @property
    def digest(self) -> str:
        return manifest_digest(self.manifest)


def parse_components(raw: object) -> dict[str, Component]:
    top = check_keys(raw, {"schema", "components"}, "pins")
    if type(top["schema"]) is not int or top["schema"] != SCHEMA:
        raise ModelError(f"pins: unsupported schema {top['schema']!r}")
    if not isinstance(top["components"], dict) or not top["components"]:
        raise ModelError("pins: components must be a non-empty object")
    components: dict[str, Component] = {}
    for name, entry in top["components"].items():
        entry = check_keys(entry, _COMPONENT_KEYS, name)
        ids = entry["model_ids"]
        if entry["role"] not in ROLES:
            raise ModelError(f"{name}: unknown role {entry['role']!r}")
        if type(entry["optional"]) is not bool:
            raise ModelError(f"{name}: optional must be a boolean")
        if not isinstance(ids, list) or not all(isinstance(i, str) and i for i in ids):
            raise ModelError(f"{name}: model_ids must be a list of names")
        manifest = validate_manifest(entry["manifest"])
        if entry["role"] != "reader" and len(manifest["repos"]) != 1:
            raise ModelError(f"{name}: expected exactly one repo")
        if not isinstance(entry["license"], str) or not entry["license"]:
            raise ModelError(f"{name}: license must be a non-empty string")
        if not isinstance(entry["notice"], str):
            raise ModelError(f"{name}: notice must be a string")
        components[name] = Component(
            name=name,
            role=entry["role"],
            optional=entry["optional"],
            model_ids=tuple(ids),
            license=entry["license"],
            notice=entry["notice"],
            manifest=manifest,
        )
    return components


@lru_cache(maxsize=1)
def load_components() -> dict[str, Component]:
    return parse_components(read_pin_file(PINS_PATH))


def get_component(name: str) -> Component:
    components = load_components()
    if name not in components:
        raise ModelError(f"unknown model component {name!r}; known: {', '.join(components)}")
    return components[name]


def component_for_model(model_id: str, role: str) -> Component | None:
    for component in load_components().values():
        if component.role == role and model_id in component.model_ids:
            return component
    return None


def install_command(component: Component) -> str:
    suffix = f" --component {component.name}" if component.optional else ""
    return f"aleo-mill models install{suffix}"


def is_installed(component: Component) -> bool:
    """A set is published for the current pins. Does not verify it."""
    return set_dir(default_store_root(), component.manifest).is_dir()


def check_library(component: Component) -> None:
    """Raise if the installed library is not the version its models were pinned for."""
    expected = component.manifest.get("docling_version")
    if expected is None:
        return
    try:
        found = version("docling")
    except PackageNotFoundError:
        return
    if found != expected:
        raise ModelError(
            f"{component.name} {found} is installed, but its models are pinned for {expected}. "
            "Run `uv sync`, or review and update the pins (docs/TEST_MODELS.md)."
        )


def component_path(name: str) -> Path:
    """Verified folder for a component. Never downloads."""
    component = get_component(name)
    try:
        return verified_set(default_store_root(), component.manifest)
    except (ModelError, OSError) as exc:
        raise ModelError(
            f"{name} models are not installed or failed verification ({exc}). "
            f"Run `{install_command(component)}`, or `aleo-mill models import` without a network."
        ) from exc


def model_path(model_id: str, role: str) -> Path:
    """Verified local folder for a configured embedding or reranker model."""
    component = component_for_model(model_id, role)
    if component is None:
        known = [m for c in load_components().values() if c.role == role for m in c.model_ids]
        raise ModelError(
            f"{model_id} is not a pinned {role} model, so Mill will not load it. "
            f"Pinned: {', '.join(known) or '(none)'}."
        )
    return component_path(component.name) / component.manifest["repos"][0]["dest"]
