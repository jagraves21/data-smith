"""Project-root discovery and dataset path construction."""

from __future__ import annotations

from .project_paths import (
	AREAS,
	DEFAULT_LAYOUT,
	DEFAULT_MARKERS,
	ENV_DATA_DIR,
	ENV_PROJECT_ROOT,
	DatasetPaths,
	ProjectPaths,
	build_dataset_paths,
	resolve_project_paths,
	safe_join,
	validate_dataset_name,
)


__all__ = [
	"AREAS",
	"DEFAULT_LAYOUT",
	"DEFAULT_MARKERS",
	"ENV_DATA_DIR",
	"ENV_PROJECT_ROOT",
	"DatasetPaths",
	"ProjectPaths",
	"build_dataset_paths",
	"resolve_project_paths",
	"safe_join",
	"validate_dataset_name",
]

