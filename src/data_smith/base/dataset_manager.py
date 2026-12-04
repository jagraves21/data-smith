"""The ``DatasetManager`` base class.

Consuming projects subclass :class:`DatasetManager` to define their own
datasets. The base class provides everything generic (paths, file reading
and writing, caching helpers) and declares the operations that only a
concrete dataset can implement as *optional hooks*: they are not abstract,
and they raise ``NotImplementedError`` until a subclass overrides them.
A dataset implements only the hooks it supports.

DataSmith itself contains no datasets and keeps no registry of them.
"""

from __future__ import annotations

import inspect
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

from ..exceptions import ConfigurationError

from ..paths.project_paths import (
	DEFAULT_LAYOUT,
	DEFAULT_MARKERS,
	DatasetPaths,
	ProjectPaths,
	build_dataset_paths,
	resolve_project_paths,
	safe_join,
	validate_dataset_name,
)

from ..storage.data import read_data, write_data

PathLike = str | os.PathLike[str]


class DatasetManager:
	"""Base class for project-owned datasets.

	Define a dataset by subclassing and, usually, setting ``dataset_name``::

		class RNA(DatasetManager):
			dataset_name = "RNA"

			def load_training_data(self):
				return self.load_file("train.csv", area="raw")

	**Identity.** ``dataset_name`` names the dataset's directory under the
	project's data directory. It comes from, in order: the ``dataset_name``
	constructor argument, the class attribute, the class name. The bare
	``DatasetManager`` class has no default and needs the argument. The name
	must be a single valid directory name.

	**Configuration (class attributes, all optional).**

	* ``layout``: overrides for the sub-directory names, e.g.
	  ``{"raw": "source"}``.
	* ``markers``: file names that identify the project root while searching
	  upwards.

	**Optional hooks.** :meth:`download_dataset`, :meth:`load_data`,
	:meth:`load_training_data` and :meth:`load_testing_data` raise
	``NotImplementedError`` unless overridden. Use :meth:`supports` to ask
	whether a dataset implements one.

	**Generic methods.** :meth:`save_file`, :meth:`load_file`,
	:meth:`file_exists`, :meth:`load_or_build` and :meth:`path` work on any
	dataset. They are deliberately named differently from the hooks so a
	dataset can define ``load_data`` however it likes.

	Creating an instance does no work: the project root is discovered lazily,
	the first time paths are needed, and directories are only created when
	something is written.
	"""

	dataset_name: str
	layout: ClassVar[Mapping[str, str]] = DEFAULT_LAYOUT
	markers: ClassVar[Sequence[str]] = DEFAULT_MARKERS

	_HOOKS: ClassVar[tuple[str, ...]] = (
		"download_dataset",
		"load_data",
		"load_training_data",
		"load_testing_data",
	)

	def __init__(
		self,
		*,
		dataset_name: str | None = None,
		project_root: PathLike | None = None,
		data_dir: PathLike | None = None,
	) -> None:
		"""Create a dataset manager. Nothing is looked up or created on disk.

		Args:
			dataset_name: Overrides the class's ``dataset_name``. Required for
				the bare ``DatasetManager`` class.
			project_root: Explicit project root. Otherwise it is discovered
				on first use.
			data_dir: Explicit data directory (absolute, or relative to the
				project root).

		Raises:
			ConfigurationError: The dataset name is missing or invalid.
		"""
		if dataset_name is None and type(self) is DatasetManager:
			raise ConfigurationError(
				"DatasetManager needs a dataset name. Subclass it and set "
				"dataset_name, or pass dataset_name=... when creating it."
			)
		chosen = dataset_name
		if chosen is None:
			chosen = (
				getattr(type(self), "dataset_name", None)
				or type(self).__name__
			)
		self.dataset_name = validate_dataset_name(chosen)
		self._project_root = project_root
		self._data_dir = data_dir
		self._project: ProjectPaths | None = None
		self._paths: DatasetPaths | None = None

	def __repr__(self) -> str:
		return f"{type(self).__name__}(dataset_name={self.dataset_name!r})"

	# --------------------------------------------------------------------- paths

	@property
	def project(self) -> ProjectPaths:
		"""The consuming project's resolved root and data directory
		(discovered lazily).
		"""
		if self._project is None:
			self._project = resolve_project_paths(
				project_root=self._project_root,
				data_dir=self._data_dir,
				anchor=_source_file(type(self)),
				markers=self.markers,
			)
		return self._project

	@property
	def paths(self) -> DatasetPaths:
		"""This dataset's directories. Accessing them does not create
		anything.
		"""
		if self._paths is None:
			self._paths = build_dataset_paths(
				self.project, self.dataset_name, self.layout
			)
		return self._paths

	def path(
		self,
		area: str,
		*parts: PathLike,
		create: bool = False,
	) -> Path:
		"""Return a path inside one of the dataset's areas.

		Args:
			area: ``raw``, ``processed``, ``artifacts``, ``models``,
				``results`` or ``figures``.
			*parts: Path components below the area directory.
			create: Create the *area directory* (not the returned path)
				if it is missing.

		Raises:
			ConfigurationError: ``area`` is not a known area.
			ValueError: ``parts`` is absolute or escapes the area directory.
		"""
		base = self.paths.area(area)
		joined = safe_join(base, *parts)
		if create:
			base.mkdir(parents=True, exist_ok=True)
		return joined

	# ------------------------------------------------------------- generic files

	def save_file(
		self,
		obj: Any,
		name: PathLike,
		*,
		area: str = "processed",
		subdir: PathLike | None = None,
		fmt: str | None = None,
		overwrite: bool = False,
		append: bool = False,
		**kwargs: Any,
	) -> Path:
		"""Atomically write ``obj`` into one of the dataset's areas.

		See :func:`data_smith.storage.data.write_data` for formats,
		``overwrite``/``append`` semantics and extra keyword arguments.
		Directories are created as needed.

		Args:
			obj: The object to store.
			name: File name, including its extension (which selects the format).
			area: Target area. Defaults to ``"processed"``.
			subdir: Optional sub-directory inside the area, e.g. an
				experiment name.

		Returns:
			The path that was written.
		"""
		target = self._file_path(area, name, subdir)
		return write_data(
			obj,
			target,
			fmt=fmt,
			overwrite=overwrite,
			append=append,
			**kwargs,
		)

	def load_file(
		self,
		name: PathLike,
		*,
		area: str = "raw",
		subdir: PathLike | None = None,
		fmt: str | None = None,
		**kwargs: Any,
	) -> Any:
		"""Read a file from one of the dataset's areas (default ``"raw"``).

		See :func:`data_smith.storage.data.read_data`.

		Raises:
			FileNotFoundError: The file does not exist; the message shows
				the full path.
		"""
		return read_data(
			self._file_path(area, name, subdir),
			fmt=fmt,
			**kwargs,
		)

	def file_exists(
		self,
		name: PathLike,
		*,
		area: str = "processed",
		subdir: PathLike | None = None,
	) -> bool:
		"""Return whether a file exists in one of the dataset's areas."""
		return self._file_path(area, name, subdir).is_file()

	def load_or_build(
		self,
		name: PathLike,
		build: Callable[[], Any],
		*,
		area: str = "processed",
		subdir: PathLike | None = None,
		fmt: str | None = None,
		rebuild: bool = False,
		load_kwargs: Mapping[str, Any] | None = None,
		save_kwargs: Mapping[str, Any] | None = None,
	) -> Any:
		"""Load a cached file, or build and save it when it is missing.

		Use it to skip an expensive step once its result exists::

			features = ds.load_or_build(
				"features.parquet", lambda: compute_features(raw)
			)

		Args:
			build: Zero-argument callable that produces the object. Called
				only when the file is missing or ``rebuild`` is true.
			rebuild: Ignore an existing file and replace it with a fresh build.
			load_kwargs: Extra keyword arguments for reading.
			save_kwargs: Extra keyword arguments for writing.

		Returns:
			The loaded object, or on a fresh build the object ``build``
			returned (not a copy read back from disk, so types may differ
			slightly between the first and later runs).
		"""
		if not rebuild and self.file_exists(
			name, area=area, subdir=subdir
		):
			return self.load_file(
				name,
				area=area,
				subdir=subdir,
				fmt=fmt,
				**(load_kwargs or {}),
			)
		built = build()
		self.save_file(
			built,
			name,
			area=area,
			subdir=subdir,
			fmt=fmt,
			overwrite=True,
			**(save_kwargs or {}),
		)
		return built

	def _file_path(
		self,
		area: str,
		name: PathLike,
		subdir: PathLike | None,
	) -> Path:
		parts: list[PathLike] = (
			[] if subdir is None else [subdir]
		)
		return safe_join(self.paths.area(area), *parts, name)

	# ------------------------------------------------------------------- logging

	@property
	def logger(self) -> logging.Logger:
		"""A logger named ``data_smith.<dataset_name>``. It is not
		configured here.
		"""
		return logging.getLogger(f"data_smith.{self.dataset_name}")

	# ---------------------------------------------------------- optional hooks

	def download_dataset(self, *args: Any, **kwargs: Any) -> Any:
		"""Download this dataset's source files. Override if the dataset
		supports it.
		"""
		raise self._unimplemented("download_dataset")

	def load_data(self, *args: Any, **kwargs: Any) -> Any:
		"""Load the dataset as a whole. Override if the dataset supports it."""
		raise self._unimplemented("load_data")

	def load_training_data(self, *args: Any, **kwargs: Any) -> Any:
		"""Load the training split. Override if the dataset has one."""
		raise self._unimplemented("load_training_data")

	def load_testing_data(self, *args: Any, **kwargs: Any) -> Any:
		"""Load the testing split. Override if the dataset has one."""
		raise self._unimplemented("load_testing_data")

	def supports(self, hook: str) -> bool:
		"""Return whether this dataset overrides the optional hook
		``hook``.

		Raises:
			ConfigurationError: ``hook`` is not one of the optional hooks.
		"""
		if hook not in self._HOOKS:
			raise ConfigurationError(
				f"{hook!r} is not an optional hook. Hooks: "
				f"{', '.join(self._HOOKS)}."
			)
		return (
			getattr(type(self), hook)
			is not getattr(DatasetManager, hook)
		)

	def _unimplemented(self, hook: str) -> NotImplementedError:
		return NotImplementedError(
			f"{type(self).__name__} does not implement {hook}(). "
			"Override it in the dataset class if this dataset supports it."
		)


def _source_file(cls: type) -> Path | None:
	"""Return the file that defines ``cls``, or ``None`` (interactive
	sessions, notebooks).
	"""
	try:
		return Path(inspect.getfile(cls))
	except (TypeError, OSError):
		return None

