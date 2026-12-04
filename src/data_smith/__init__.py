"""DataSmith: reusable dataset-management infrastructure for ML and data
science projects.

DataSmith provides generic functionality and base classes only. Datasets
belong to the projects that use it.
"""

from __future__ import annotations

from .base import DatasetManager

from .exceptions import (
	ConfigurationError,
	DataSmithError,
	DownloadError,
	MissingDependencyError,
	ModelLoadError,
	ProjectRootError,
	SerializationError,
	UnsupportedFormatError,
)


__all__ = [
	"DatasetManager",

	"ConfigurationError",
	"DataSmithError",
	"DownloadError",
	"MissingDependencyError",
	"ModelLoadError",
	"ProjectRootError",
	"SerializationError",
	"UnsupportedFormatError",
]

