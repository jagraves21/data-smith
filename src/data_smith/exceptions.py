"""Exceptions raised by DataSmith.

DataSmith raises Python's built-in exceptions where they describe the problem
well (``FileNotFoundError``, ``FileExistsError``, ``ValueError``) and defines
its own only for conditions a caller may reasonably want to catch separately.
"""

from __future__ import annotations


class DataSmithError(Exception):
	"""Base class for every DataSmith-specific exception."""


class ProjectRootError(DataSmithError):
	"""The consuming project's root directory could not be determined
	unambiguously.
	"""


class ConfigurationError(DataSmithError, ValueError):
	"""A dataset, layout or project configuration value is invalid."""


class UnsupportedFormatError(DataSmithError, ValueError):
	"""A file format is unknown, or the requested operation is not
	supported for it.
	"""


class MissingDependencyError(DataSmithError, ImportError):
	"""An optional dependency required for the requested operation is
	not installed.
	"""


class SerializationError(DataSmithError):
	"""An object could not be written to, or read from, a file."""


class ModelLoadError(SerializationError):
	"""A persisted model could not be loaded."""


class DownloadError(DataSmithError):
	"""A download failed or produced an incomplete file."""

