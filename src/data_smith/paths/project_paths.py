"""Project-root discovery and dataset path construction.

The central rule: **DataSmith never uses its own location to find the
project.** The consuming project's root is found from, in order of priority:

1. an explicit ``project_root`` argument;
2. the ``DATA_SMITH_PROJECT_ROOT`` environment variable;
3. an upward search from the file that defines the dataset class (``anchor``);
4. an upward search from the current working directory.

If steps 3 and 4 both find a project and disagree, or neither finds one,
a :class:`~data_smith.exceptions.ProjectRootError` is raised. Nothing is
guessed and nothing is created on disk during discovery.

The upward search looks for the marker files in ``markers`` (default
``pyproject.toml``). A ``pyproject.toml`` that contains a
``[tool.data_smith]`` table outranks a nearer plain one, which settles
nested-project and monorepo layouts.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from ..exceptions import ConfigurationError, ProjectRootError


ENV_PROJECT_ROOT: Final = "DATA_SMITH_PROJECT_ROOT"
ENV_DATA_DIR: Final = "DATA_SMITH_DATA_DIR"

DEFAULT_MARKERS: Final[tuple[str, ...]] = ("pyproject.toml",)
DEFAULT_DATA_DIR_NAME: Final = "data"
CONFIG_TABLE: Final = "data_smith"

AREAS: Final[tuple[str, ...]] = (
	"raw",
	"processed",
	"artifacts",
	"models",
	"results",
	"figures",
)

DEFAULT_LAYOUT: Final[Mapping[str, str]] = MappingProxyType(
	{area: area for area in AREAS}
)

_SITE_PACKAGES: Final = frozenset({"site-packages", "dist-packages"})
_ALLOWED_CONFIG_KEYS: Final = frozenset({"data_dir"})
_INVALID_NAME_CHARS: Final = frozenset('\\/:*?"<>|')

_FIX_HINT: Final = (
	f"Pass project_root=... when creating the dataset, set the "
	f"{ENV_PROJECT_ROOT} environment variable, or add a "
	"[tool.data_smith] table to the project's pyproject.toml."
)


@dataclass(frozen=True)
class ProjectPaths:
	"""The resolved location of a consuming project.

	Attributes:
		root: The project's root directory.
		data_dir: The directory that holds one sub-directory per dataset.
		root_source: How the root was found: ``"explicit"``, ``"env"``,
			``"class_file"`` or ``"cwd"``.
	"""

	root: Path
	data_dir: Path
	root_source: str


@dataclass(frozen=True)
class DatasetPaths:
	"""The directories that belong to a single dataset.

	Nothing is created on disk.
	"""

	root: Path
	raw: Path
	processed: Path
	artifacts: Path
	models: Path
	results: Path
	figures: Path

	def area(self, name: str) -> Path:
		"""Return the directory for ``name`` (one of :data:`AREAS`)."""
		if name not in AREAS:
			raise ConfigurationError(
				f"Unknown area {name!r}. "
				f"Expected one of: {', '.join(AREAS)}."
			)
		path: Path = getattr(self, name)
		return path

	def as_dict(self) -> dict[str, Path]:
		"""Return the six area directories keyed by area name."""
		return {area: self.area(area) for area in AREAS}


# ----------------------------------------------------------------------------- discovery


def resolve_project_paths(
	*,
	project_root: str | os.PathLike[str] | None = None,
	data_dir: str | os.PathLike[str] | None = None,
	anchor: str | os.PathLike[str] | None = None,
	cwd: str | os.PathLike[str] | None = None,
	markers: Sequence[str] = DEFAULT_MARKERS,
	env: Mapping[str, str] | None = None,
) -> ProjectPaths:
	"""Locate the consuming project and its data directory.

	Args:
		project_root: Explicit project root. Highest priority.
		data_dir: Explicit data directory. Relative paths are resolved
			against the root.
		anchor: A file or directory inside the consuming project, normally
			the source file of the dataset class. Used for the upward
			search (step 3).
		cwd: Directory for the working-directory search (step 4).
			Defaults to the current working directory.
		markers: File or directory names that identify a project root.
		env: Environment mapping to read from. Defaults to ``os.environ``.

	Raises:
		ProjectRootError: The root could not be determined, or two
			strategies disagree.
		ConfigurationError: A ``[tool.data_smith]`` table or a path
			setting is invalid.
	"""
	environment = os.environ if env is None else env
	marker_names = _normalize_markers(markers)
	root, source = _resolve_root(
		project_root, anchor, cwd, marker_names, environment
	)
	return ProjectPaths(
		root=root,
		data_dir=_resolve_data_dir(root, data_dir, environment),
		root_source=source,
	)


def _normalize_markers(markers: Sequence[str]) -> tuple[str, ...]:
	valid = not isinstance(markers, str) and bool(markers)
	if not valid or not all(
		isinstance(m, str) and m for m in markers
	):
		raise ConfigurationError(
			"markers must be a non-empty sequence of non-empty strings."
		)
	return tuple(markers)


def _resolve_root(
	project_root: str | os.PathLike[str] | None,
	anchor: str | os.PathLike[str] | None,
	cwd: str | os.PathLike[str] | None,
	markers: tuple[str, ...],
	env: Mapping[str, str],
) -> tuple[Path, str]:
	if project_root is not None:
		return (
			_validated_root(project_root, "the project_root argument"),
			"explicit",
		)

	env_root = env.get(ENV_PROJECT_ROOT)
	if env_root:
		return (
			_validated_root(
				env_root,
				f"the {ENV_PROJECT_ROOT} environment variable",
			),
			"env",
		)

	anchor_root = (
		_search_upward(Path(anchor), markers)
		if anchor is not None
		else None
	)
	cwd_root = _search_upward(_working_directory(cwd), markers)

	if (
		anchor_root is not None
		and cwd_root is not None
		and anchor_root != cwd_root
	):
		raise ProjectRootError(
			"Ambiguous project root: the dataset class is defined in "
			"the project at "
			f"{anchor_root}, but the working directory is inside "
			f"the project at {cwd_root}. "
			+ _FIX_HINT
		)

	if anchor_root is not None:
		return anchor_root, "class_file"
	if cwd_root is not None:
		return cwd_root, "cwd"

	raise ProjectRootError(
		f"Could not find a project root (looked for "
		f"{', '.join(markers)} above the dataset class's source file "
		"and above the working directory). "
		+ _FIX_HINT
	)


def _validated_root(
	value: str | os.PathLike[str],
	origin: str,
) -> Path:
	path = Path(value).expanduser().resolve()
	if not path.is_dir():
		raise ProjectRootError(
			f"Project root from {origin} is not an existing directory: "
			f"{path}"
		)
	return path


def _working_directory(
	cwd: str | os.PathLike[str] | None,
) -> Path:
	if cwd is not None:
		return Path(cwd)
	try:
		return Path.cwd()
	except FileNotFoundError:  # the working directory was deleted
		return Path(os.sep)


def _search_upward(
	start: Path,
	markers: tuple[str, ...],
) -> Path | None:
	"""Return the project root above ``start``, or ``None``.

	A directory whose ``pyproject.toml`` has a ``[tool.data_smith]``
	table wins over any nearer plain marker. Starting points inside
	``site-packages`` are ignored: an installed library says nothing
	about the project that uses it.
	"""
	current = start.expanduser().resolve()
	if not current.is_dir():
		current = current.parent
	if _SITE_PACKAGES.intersection(current.parts):
		return None

	nearest: Path | None = None
	for directory in (current, *current.parents):
		if _tool_table(directory / "pyproject.toml") is not None:
			return directory
		if nearest is None and any(
			(directory / marker).exists() for marker in markers
		):
			nearest = directory
	return nearest


def _tool_table(pyproject: Path) -> Mapping[str, Any] | None:
	"""Return the ``[tool.data_smith]`` table of ``pyproject``,
	or ``None`` if absent or unreadable.
	"""
	try:
		with pyproject.open("rb") as handle:
			document = tomllib.load(handle)
	except (OSError, tomllib.TOMLDecodeError):
		return None
	table = document.get("tool", {}).get(CONFIG_TABLE)
	return table if isinstance(table, dict) else None


# ----------------------------------------------------------------------------- data directory


def _read_config(root: Path) -> Mapping[str, Any]:
	pyproject = root / "pyproject.toml"
	if not pyproject.is_file():
		return {}
	try:
		with pyproject.open("rb") as handle:
			document = tomllib.load(handle)
	except tomllib.TOMLDecodeError as exc:
		raise ConfigurationError(
			f"Invalid TOML in {pyproject}: {exc}"
		) from exc

	table = document.get("tool", {}).get(CONFIG_TABLE, {})
	if not isinstance(table, dict):
		raise ConfigurationError(
			f"[tool.{CONFIG_TABLE}] in {pyproject} must be a table."
		)

	unknown = set(table) - _ALLOWED_CONFIG_KEYS
	if unknown:
		raise ConfigurationError(
			f"Unknown key(s) in [tool.{CONFIG_TABLE}] of {pyproject}: "
			f"{', '.join(sorted(unknown))}. "
			f"Allowed: {', '.join(sorted(_ALLOWED_CONFIG_KEYS))}."
		)
	return table


def _resolve_data_dir(
	root: Path,
	data_dir: str | os.PathLike[str] | None,
	env: Mapping[str, str],
) -> Path:
	"""Apply the precedence: argument, environment,
	``[tool.data_smith]``, then ``data``.
	"""
	chosen: str | os.PathLike[str]
	if data_dir is not None:
		chosen = data_dir
	elif env.get(ENV_DATA_DIR):
		chosen = env[ENV_DATA_DIR]
	else:
		configured = _read_config(root).get(
			"data_dir",
			DEFAULT_DATA_DIR_NAME,
		)
		if not isinstance(configured, str) or not configured.strip():
			raise ConfigurationError(
				"data_dir in [tool.data_smith] must be a non-empty string."
			)
		chosen = configured

	path = Path(chosen).expanduser()
	return (path if path.is_absolute() else root / path).resolve()


# ----------------------------------------------------------------------------- dataset paths


def validate_dataset_name(name: str) -> str:
	"""Return ``name`` if it is safe to use as a single directory name.

	Raises:
		ConfigurationError: ``name`` is empty, contains path separators
			or other characters that are invalid in file names, or is
			``.`` or ``..``.
	"""
	if not isinstance(name, str) or not name:
		raise ConfigurationError(
			"dataset_name must be a non-empty string."
		)
	if (
		name != name.strip()
		or name in {".", ".."}
		or name.endswith(".")
		or any(
			char in _INVALID_NAME_CHARS or ord(char) < 32
			for char in name
		)
	):
		raise ConfigurationError(
			f"Invalid dataset_name {name!r}: it must be a single, "
			"valid directory name."
		)
	return name


def build_dataset_paths(
	project: ProjectPaths,
	dataset_name: str,
	layout: Mapping[str, str] | None = None,
) -> DatasetPaths:
	"""Build the directories of one dataset, optionally with a
	customised layout.

	Args:
		project: The resolved project.
		dataset_name: Name of the dataset directory under
			``project.data_dir``.
		layout: Overrides for the default sub-directory names,
			e.g. ``{"raw": "source"}``. Keys must be in :data:`AREAS`;
			values must be distinct relative paths.
	"""
	name = validate_dataset_name(dataset_name)
	merged = _merge_layout(layout)
	base = project.data_dir / name
	return DatasetPaths(
		root=base,
		**{
			area: base / relative
			for area, relative in merged.items()
		},
	)


def _merge_layout(
	layout: Mapping[str, str] | None,
) -> dict[str, str]:
	merged = dict(DEFAULT_LAYOUT)
	if layout:
		unknown = set(layout) - set(AREAS)
		if unknown:
			raise ConfigurationError(
				f"Unknown layout area(s): {', '.join(sorted(unknown))}. "
				f"Expected: {', '.join(AREAS)}."
			)
		merged.update(layout)

	seen: dict[str, str] = {}
	for area, relative in merged.items():
		candidate = (
			Path(relative)
			if isinstance(relative, str) and relative.strip()
			else None
		)
		if (
			candidate is None
			or candidate.anchor
			or candidate.drive
			or ".." in candidate.parts
			or candidate.as_posix() == "."
		):
			raise ConfigurationError(
				f"Layout entry {area!r} must be a relative path "
				"inside the dataset directory, "
				f"got {relative!r}."
			)

		key = candidate.as_posix()
		if key in seen:
			raise ConfigurationError(
				f"Layout entries {seen[key]!r} and {area!r} "
				f"share {key!r}."
			)
		seen[key] = area

	return merged


def safe_join(
	base: Path,
	*parts: str | os.PathLike[str],
) -> Path:
	"""Join ``parts`` onto ``base``, refusing results that escape ``base``.

	Symbolic links are not resolved; only ``..`` segments and absolute
	parts are rejected.

	Raises:
		ValueError: A part is absolute, or the result lies outside ``base``.
	"""
	base_path = Path(os.path.normpath(base))
	for part in parts:
		piece = Path(part)
		if piece.anchor or piece.drive:
			raise ValueError(
				f"Path must be relative to {base_path}, got {str(part)!r}."
			)

	candidate = Path(
		os.path.normpath(base_path.joinpath(*parts))
	)
	if candidate != base_path and base_path not in candidate.parents:
		raise ValueError(
			f"Path {str(candidate)!r} escapes {str(base_path)!r}."
		)
	return candidate

