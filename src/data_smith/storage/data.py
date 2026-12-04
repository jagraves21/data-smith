"""Format-aware reading and writing of data files.

Two functions do the work: :func:`read_data` and :func:`write_data`.
The file format is inferred from the file extension (or given with
``fmt=``) and looked up in a small, fixed registry: ``csv``, ``excel``,
``parquet``, ``json`` and ``pickle``.

Writing is always **atomic**. Data is written to a temporary file next
to the target and renamed into place only when the write succeeded,
so a crash or an exception can never leave a half-written or corrupted
file behind. By default an existing file is never overwritten; pass
``overwrite=True`` to replace it or ``append=True`` to add rows to it.

Appending is safe for the same reason: the existing file is copied
(CSV) or read and combined (Parquet, JSON) into the temporary file
first. The price is that an append costs time proportional to the size
of the existing file. Writers are assumed to be single-process; there
is no locking between concurrent writers.

Pickle files can execute arbitrary code when loaded. Only read pickles
you trust.
"""

from __future__ import annotations

import json
import os
import pickle
import shutil
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import pandas as pd

from ..exceptions import (
	ConfigurationError,
	DataSmithError,
	MissingDependencyError,
	SerializationError,
	UnsupportedFormatError,
)

PathLike = str | os.PathLike[str]


# =============================================================================
# Atomic Writes
# =============================================================================

@contextmanager
def atomic_path(path: PathLike) -> Iterator[Path]:
	"""Yield a temporary path next to ``path`` and move it into place
	on success.

	Write the new content to the yielded path. When the ``with`` block
	finishes normally the temporary file is flushed to disk and renamed
	over ``path`` (an atomic operation on the same filesystem). If the
	block raises, the temporary file is deleted and ``path`` is left
	exactly as it was. Parent directories are created as needed.

	The temporary file keeps the target's extension, so libraries that
	infer a format or compression from the file name behave identically.
	"""
	target = Path(path)
	target.parent.mkdir(parents=True, exist_ok=True)
	temporary = target.with_name(
		f".{target.stem}.{uuid.uuid4().hex[:12]}{target.suffix}"
	)
	try:
		yield temporary
		if not temporary.is_file():
			raise SerializationError(f"Nothing was written for {target}.")
		_fsync(temporary)
		os.replace(temporary, target)
	except BaseException:
		temporary.unlink(missing_ok=True)
		raise


def _fsync(path: Path) -> None:
	"""Flush ``path`` to disk. Best effort: some platforms and filesystems
	refuse.
	"""
	with suppress(OSError), path.open("rb+") as handle:
		os.fsync(handle.fileno())


# =============================================================================
# Format Specifications
# =============================================================================

@dataclass(frozen=True)
class _FormatSpec:
	name: str
	extensions: tuple[str, ...]
	reader: Callable[..., Any]
	writer: Callable[..., None]
	appender: Callable[..., None] | None = None
	extra: str | None = None  # Name of the pip extra for this dependency.


def _require_frame(obj: Any, fmt: str) -> pd.DataFrame:
	if not isinstance(obj, pd.DataFrame):
		raise SerializationError(
			f"The {fmt} format stores pandas DataFrames, "
			f"got {type(obj).__name__}."
		)
	return obj


def _json_default(value: Any) -> Any:
	"""Make NumPy scalars/arrays, paths and dates JSON-serialisable
	without importing NumPy.
	"""
	if isinstance(value, os.PathLike):
		return os.fspath(value)
	if hasattr(value, "tolist"):
		return value.tolist()
	if hasattr(value, "isoformat"):
		return value.isoformat()
	raise TypeError(
		f"Object of type {type(value).__name__} is not JSON serializable"
	)


def _concat_frames(
	obj: Any,
	existing: pd.DataFrame,
	fmt: str,
	path: Path,
) -> pd.DataFrame:
	frame = _require_frame(obj, fmt)
	if list(existing.columns) != list(frame.columns):
		raise SerializationError(
			f"Cannot append to {path}: the columns differ.\n"
			f"  existing: {list(existing.columns)}\n"
			f"  new:      {list(frame.columns)}"
		)
	both_default_index = (
		isinstance(existing.index, pd.RangeIndex)
		and isinstance(frame.index, pd.RangeIndex)
	)
	return pd.concat([existing, frame], ignore_index=both_default_index)


# CSV

_COMPRESSED_SUFFIXES: Final = frozenset(
	{".gz", ".bz2", ".zip", ".xz", ".zst", ".tar"}
)


def _read_csv(path: Path, **kwargs: Any) -> Any:
	return pd.read_csv(path, **kwargs)


def _write_csv(obj: Any, path: Path, **kwargs: Any) -> None:
	kwargs.setdefault("index", False)
	_require_frame(obj, "csv").to_csv(path, **kwargs)


def _append_csv(
	obj: Any,
	existing: Path,
	temporary: Path,
	**kwargs: Any,
) -> None:
	frame = _require_frame(obj, "csv")
	for forbidden in ("header", "mode", "compression"):
		if forbidden in kwargs:
			raise ConfigurationError(
				f"{forbidden!r} cannot be set when appending to a CSV file."
			)
	if existing.suffix.lower() in _COMPRESSED_SUFFIXES:
		raise UnsupportedFormatError(
			"Appending to compressed CSV files is not supported."
		)
	kwargs.setdefault("index", False)
	encoding = kwargs.pop("encoding", None) or "utf-8"

	if existing.stat().st_size == 0:
		# An empty file has no header to match.
		frame.to_csv(temporary, encoding=encoding, **kwargs)
		return

	expected_header = frame.head(0).to_csv(**kwargs)
	with existing.open("r", encoding=encoding, newline="") as handle:
		actual_header = handle.readline()
	if actual_header.rstrip("\r\n") != expected_header.rstrip("\r\n"):
		raise SerializationError(
			f"Cannot append to {existing}: the columns differ.\n"
			f"  existing header: {actual_header.rstrip()!r}\n"
			f"  new header:      {expected_header.rstrip()!r}"
		)

	shutil.copyfile(existing, temporary)
	with temporary.open("rb") as raw:
		raw.seek(-1, os.SEEK_END)
		ends_with_newline = raw.read(1) == b"\n"
	with temporary.open("a", encoding=encoding, newline="") as handle:
		if not ends_with_newline:
			handle.write(kwargs.get("lineterminator") or os.linesep)
		frame.to_csv(handle, header=False, **kwargs)


# Excel

def _read_excel(path: Path, **kwargs: Any) -> Any:
	return pd.read_excel(path, **kwargs)


def _write_excel(obj: Any, path: Path, **kwargs: Any) -> None:
	kwargs.setdefault("index", False)
	_require_frame(obj, "excel").to_excel(path, **kwargs)


# Parquet

def _read_parquet(path: Path, **kwargs: Any) -> Any:
	return pd.read_parquet(path, **kwargs)


def _write_parquet(obj: Any, path: Path, **kwargs: Any) -> None:
	_require_frame(obj, "parquet").to_parquet(path, **kwargs)


def _append_parquet(
	obj: Any,
	existing: Path,
	temporary: Path,
	**kwargs: Any,
) -> None:
	combined = _concat_frames(
		obj,
		pd.read_parquet(existing),
		"parquet",
		existing,
	)
	combined.to_parquet(temporary, **kwargs)


# JSON

def _read_json(
	path: Path,
	*,
	as_dataframe: bool = False,
	**kwargs: Any,
) -> Any:
	if as_dataframe:
		kwargs.setdefault("orient", "table")
		return pd.read_json(path, **kwargs)
	with path.open("r", encoding="utf-8") as handle:
		return json.load(handle, **kwargs)


def _write_json(obj: Any, path: Path, **kwargs: Any) -> None:
	if isinstance(obj, pd.DataFrame | pd.Series):
		kwargs.setdefault("orient", "table")
		obj.to_json(path, **kwargs)
		return
	kwargs.setdefault("indent", 2)
	kwargs.setdefault("default", _json_default)
	with path.open("w", encoding="utf-8") as handle:
		json.dump(obj, handle, **kwargs)


def _append_json(
	obj: Any,
	existing: Path,
	temporary: Path,
	**kwargs: Any,
) -> None:
	combined = _concat_frames(
		obj,
		_read_json(existing, as_dataframe=True),
		"json",
		existing,
	)
	_write_json(combined, temporary, **kwargs)


# Pickle

def _read_pickle(path: Path, **kwargs: Any) -> Any:
	with path.open("rb") as handle:
		return pickle.load(handle, **kwargs)  # noqa: S301


def _write_pickle(obj: Any, path: Path, **kwargs: Any) -> None:
	kwargs.setdefault("protocol", pickle.HIGHEST_PROTOCOL)
	with path.open("wb") as handle:
		pickle.dump(obj, handle, **kwargs)


# =============================================================================
# Format Registry
# =============================================================================

_SPECS: Final = (
	_FormatSpec("csv", (".csv",), _read_csv, _write_csv, _append_csv),
	_FormatSpec("excel", (".xlsx",), _read_excel, _write_excel, extra="excel"),
	_FormatSpec(
		"parquet",
		(".parquet", ".pq"),
		_read_parquet,
		_write_parquet,
		_append_parquet,
		"parquet",
	),
	_FormatSpec("json", (".json",), _read_json, _write_json, _append_json),
	_FormatSpec("pickle", (".pkl", ".pickle"), _read_pickle, _write_pickle),
)
_BY_NAME: Final = MappingProxyType({spec.name: spec for spec in _SPECS})
_BY_EXTENSION: Final = MappingProxyType(
	{ext: spec for spec in _SPECS for ext in spec.extensions}
)
_BY_ALIAS: Final = MappingProxyType(
	{
		**_BY_NAME,
		**{ext.lstrip("."): spec for ext, spec in _BY_EXTENSION.items()},
	}
)


def supported_formats() -> tuple[str, ...]:
	"""Return the names of the supported formats."""
	return tuple(_BY_NAME)


def _resolve_spec(path: Path, fmt: str | None) -> _FormatSpec:
	if fmt is not None:
		spec = _BY_ALIAS.get(fmt.lower().lstrip("."))
		if spec is None:
			raise UnsupportedFormatError(
				f"Unknown format {fmt!r}. Supported formats: "
				f"{', '.join(supported_formats())}."
			)
		return spec
	spec = _BY_EXTENSION.get(path.suffix.lower())
	if spec is None:
		shown = path.suffix or "no extension"
		raise UnsupportedFormatError(
			f"Cannot infer a format from {path.name!r} ({shown}). "
			f"Use a known extension "
			f"({', '.join(sorted(_BY_EXTENSION))}) or pass fmt= "
			f"one of: {', '.join(supported_formats())}."
		)
	return spec


def infer_format(path: PathLike, fmt: str | None = None) -> str:
	"""Return the canonical format name for ``path``, or for ``fmt``
	when it is given.

	Raises:
		UnsupportedFormatError: The extension or ``fmt`` is not supported.
	"""
	return _resolve_spec(Path(path), fmt).name


# =============================================================================
# Public API
# =============================================================================

def _run(
	spec: _FormatSpec,
	action: str,
	path: Path,
	operation: Callable[[], Any],
) -> Any:
	"""Run ``operation``, translating library errors into DataSmith
	exceptions.
	"""
	try:
		return operation()
	except DataSmithError:
		raise
	except ImportError as exc:
		if spec.extra is not None:
			raise MissingDependencyError(
				f"Cannot {action} {spec.name} files without an optional "
				f"dependency. "
				f'Install it with: pip install "data-smith[{spec.extra}]" '
				f"({exc})"
			) from exc
		raise SerializationError(
			f"Failed to {action} {spec.name} file {path}: {exc}"
		) from exc
	except (
		ValueError,
		TypeError,
		KeyError,
		EOFError,
		AttributeError,
		pickle.PickleError,
	) as exc:
		raise SerializationError(
			f"Failed to {action} {spec.name} file {path}: {exc}"
		) from exc


def read_data(
	path: PathLike,
	*,
	fmt: str | None = None,
	**kwargs: Any,
) -> Any:
	"""Read a data file.

	Args:
		path: File to read.
		fmt: Format name or extension (``"csv"``, ``"excel"``/``"xlsx"``,
			``"parquet"``, ``"json"``, ``"pickle"``). Inferred from the
			extension when omitted.
		**kwargs: Passed to the underlying reader (``pandas.read_csv``,
			``pandas.read_excel``, ``pandas.read_parquet``, ``json.load``,
			``pickle.load``). For JSON, ``as_dataframe=True`` reads a
			table written from a DataFrame.

	Returns:
		A DataFrame for csv/excel/parquet; the stored object for json/pickle.

	Raises:
		FileNotFoundError: ``path`` does not exist.
		UnsupportedFormatError: The format is unknown.
		MissingDependencyError: The format needs an optional dependency
			that is missing.
		SerializationError: The file exists but could not be parsed.
	"""
	file_path = Path(path)
	spec = _resolve_spec(file_path, fmt)
	if file_path.is_dir():
		raise IsADirectoryError(
			f"Expected a file but found a directory: {file_path}"
		)
	if not file_path.exists():
		raise FileNotFoundError(f"File not found: {file_path}")
	return _run(
		spec,
		"read",
		file_path,
		lambda: spec.reader(file_path, **kwargs),
	)


def write_data(
	obj: Any,
	path: PathLike,
	*,
	fmt: str | None = None,
	overwrite: bool = False,
	append: bool = False,
	**kwargs: Any,
) -> Path:
	"""Atomically write ``obj`` to ``path``.

	Args:
		obj: DataFrame (csv/excel/parquet), or any JSON-/pickle-able object.
		path: Destination. Parent directories are created.
		fmt: Format name or extension; inferred from the extension when
			omitted.
		overwrite: Replace an existing file. Without it an existing file
			is an error.
		append: Add the rows of a DataFrame to an existing file (creating
			it when missing). Supported for csv, parquet and json. The
			columns must match the existing file exactly. Cannot be
			combined with ``overwrite``.
		**kwargs: Passed to the underlying writer. CSV and Excel default
			to ``index=False``.

	Raises:
		FileExistsError: ``path`` exists and neither ``overwrite`` nor
			``append`` is set.
		ConfigurationError: ``overwrite`` and ``append`` were both set,
			or a keyword is not allowed in append mode.
		UnsupportedFormatError: The format is unknown or does not
			support appending.
		MissingDependencyError: The format needs an optional dependency
			that is missing.
		SerializationError: ``obj`` could not be written, or the columns
			differ on append.
	"""
	file_path = Path(path)
	if overwrite and append:
		raise ConfigurationError(
			"overwrite and append cannot both be True."
		)
	spec = _resolve_spec(file_path, fmt)
	if append and spec.appender is None:
		raise UnsupportedFormatError(
			f"Appending is not supported for the {spec.name} format."
		)
	if file_path.is_dir():
		raise IsADirectoryError(
			f"Expected a file path but found a directory: {file_path}"
		)

	exists = file_path.exists()
	if exists and not (overwrite or append):
		raise FileExistsError(
			f"{file_path} already exists. "
			"Pass overwrite=True to replace it or append=True to add to it."
		)

	appender = spec.appender
	with atomic_path(file_path) as temporary:
		if append and exists and appender is not None:
			_run(
				spec,
				"append to",
				file_path,
				lambda: appender(obj, file_path, temporary, **kwargs),
			)
		else:
			_run(
				spec,
				"write",
				file_path,
				lambda: spec.writer(obj, temporary, **kwargs),
			)
	return file_path

