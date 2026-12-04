"""Tests for format-aware reading/writing, atomic writes and append mode."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_smith.exceptions import (
	ConfigurationError,
	MissingDependencyError,
	SerializationError,
	UnsupportedFormatError,
)
from data_smith.storage.data import (
	atomic_path,
	infer_format,
	read_data,
	supported_formats,
	write_data,
)


def make_frame(start: int = 0, rows: int = 3) -> pd.DataFrame:
	values = range(start, start + rows)
	return pd.DataFrame(
		{
			"id": list(values),
			"score": [v / 2 for v in values],
			"tag": [f"t{v}" for v in values],
		}
	)


def files_in(directory: Path) -> list[str]:
	return sorted(p.name for p in directory.iterdir())


# ---------------------------------------------------------------- format lookup


@pytest.mark.parametrize(
	("name", "fmt", "expected"),
	[
		("a.csv", None, "csv"),
		("A.CSV", None, "csv"),
		("a.xlsx", None, "excel"),
		("a.parquet", None, "parquet"),
		("a.pq", None, "parquet"),
		("a.json", None, "json"),
		("a.pkl", None, "pickle"),
		("a.pickle", None, "pickle"),
		("a.txt", "csv", "csv"),
		("a", "xlsx", "excel"),
		("a", ".pkl", "pickle"),
		("a.csv", "JSON", "json"),
	],
)
def test_infer_format(name: str, fmt: str | None, expected: str) -> None:
	assert infer_format(name, fmt) == expected


@pytest.mark.parametrize(
	("name", "fmt"), [("a.txt", None), ("noext", None), ("a.csv", "xml")]
)
def test_unknown_formats_are_rejected(name: str, fmt: str | None) -> None:
	with pytest.raises(UnsupportedFormatError):
		infer_format(name, fmt)


def test_supported_formats_lists_the_five_formats() -> None:
	assert set(supported_formats()) == {
		"csv",
		"excel",
		"parquet",
		"json",
		"pickle",
	}


# ------------------------------------------------------------------ round trips


def test_csv_round_trip_preserves_the_frame(tmp_path: Path) -> None:
	frame = make_frame()
	path = write_data(frame, tmp_path / "frame.csv")
	assert path == tmp_path / "frame.csv"
	pd.testing.assert_frame_equal(read_data(path), frame)


def test_csv_index_can_be_written_and_read_back(tmp_path: Path) -> None:
	frame = make_frame().set_index("id")
	write_data(frame, tmp_path / "f.csv", index=True)
	pd.testing.assert_frame_equal(
		read_data(tmp_path / "f.csv", index_col=0), frame
	)


def test_csv_reader_options_are_passed_through(tmp_path: Path) -> None:
	write_data(make_frame(), tmp_path / "f.csv")
	loaded = read_data(tmp_path / "f.csv", usecols=["id"], nrows=2)
	assert list(loaded.columns) == ["id"]
	assert len(loaded) == 2


def test_excel_round_trip(tmp_path: Path) -> None:
	pytest.importorskip("openpyxl")
	frame = make_frame()
	write_data(frame, tmp_path / "f.xlsx")
	pd.testing.assert_frame_equal(read_data(tmp_path / "f.xlsx"), frame)


def test_parquet_round_trip(tmp_path: Path) -> None:
	pytest.importorskip("pyarrow")
	frame = make_frame()
	write_data(frame, tmp_path / "f.parquet")
	pd.testing.assert_frame_equal(read_data(tmp_path / "f.parquet"), frame)


def test_json_round_trips_plain_objects_and_numpy_values(
	tmp_path: Path,
) -> None:
	payload = {
		"auc": np.float32(0.5),
		"n": np.int64(3),
		"where": Path("x"),
		"ok": [1, 2],
	}
	write_data(payload, tmp_path / "metrics.json")
	assert read_data(tmp_path / "metrics.json") == {
		"auc": 0.5,
		"n": 3,
		"where": "x",
		"ok": [1, 2],
	}


def test_json_round_trips_a_dataframe_including_its_index(
	tmp_path: Path,
) -> None:
	frame = make_frame().set_index("tag")
	write_data(frame, tmp_path / "f.json")
	pd.testing.assert_frame_equal(
		read_data(tmp_path / "f.json", as_dataframe=True), frame
	)


def test_pickle_round_trips_arbitrary_objects(tmp_path: Path) -> None:
	payload = {"frame": make_frame(), "values": (1, 2.5, "x")}
	write_data(payload, tmp_path / "obj.pkl")
	loaded = read_data(tmp_path / "obj.pkl")
	pd.testing.assert_frame_equal(loaded["frame"], payload["frame"])
	assert loaded["values"] == payload["values"]


def test_fmt_overrides_the_extension(tmp_path: Path) -> None:
	write_data(make_frame(), tmp_path / "data.txt", fmt="csv")
	pd.testing.assert_frame_equal(
		read_data(tmp_path / "data.txt", fmt="csv"), make_frame()
	)


# ---------------------------------------------------------------- writing rules


def test_write_creates_parent_directories(tmp_path: Path) -> None:
	path = write_data(make_frame(), tmp_path / "a" / "b" / "f.csv")
	assert path.is_file()


def test_existing_file_is_not_overwritten_by_default(tmp_path: Path) -> None:
	path = write_data(make_frame(), tmp_path / "f.csv")
	before = path.read_bytes()
	with pytest.raises(FileExistsError, match="overwrite=True"):
		write_data(make_frame(10), path)
	assert path.read_bytes() == before


def test_overwrite_replaces_the_file(tmp_path: Path) -> None:
	path = write_data(make_frame(), tmp_path / "f.csv")
	write_data(make_frame(10, rows=2), path, overwrite=True)
	pd.testing.assert_frame_equal(read_data(path), make_frame(10, rows=2))


def test_overwrite_and_append_are_mutually_exclusive(tmp_path: Path) -> None:
	with pytest.raises(ConfigurationError, match="both"):
		write_data(
			make_frame(), tmp_path / "f.csv", overwrite=True, append=True
		)


def test_writing_to_a_directory_is_an_error(tmp_path: Path) -> None:
	(tmp_path / "folder.csv").mkdir()
	with pytest.raises(IsADirectoryError):
		write_data(make_frame(), tmp_path / "folder.csv", overwrite=True)


@pytest.mark.parametrize("name", ["f.csv", "f.xlsx", "f.parquet"])
def test_tabular_formats_reject_non_dataframes(
	tmp_path: Path, name: str
) -> None:
	with pytest.raises(SerializationError, match="DataFrame"):
		write_data({"not": "a frame"}, tmp_path / name)
	assert files_in(tmp_path) == []


def test_missing_optional_dependency_gives_an_install_hint(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	def fail(self: pd.DataFrame, *args: object, **kwargs: object) -> None:
		raise ImportError("Missing optional dependency 'pyarrow'")

	monkeypatch.setattr(pd.DataFrame, "to_parquet", fail)
	with pytest.raises(MissingDependencyError, match=r"data-smith\[parquet\]"):
		write_data(make_frame(), tmp_path / "f.parquet")
	assert files_in(tmp_path) == []


# ---------------------------------------------------------------- reading rules


def test_reading_a_missing_file_names_the_path(tmp_path: Path) -> None:
	with pytest.raises(FileNotFoundError, match="missing.csv"):
		read_data(tmp_path / "missing.csv")


def test_reading_a_directory_is_an_error(tmp_path: Path) -> None:
	(tmp_path / "folder.csv").mkdir()
	with pytest.raises(IsADirectoryError):
		read_data(tmp_path / "folder.csv")


def test_corrupt_pickle_raises_serialization_error(tmp_path: Path) -> None:
	(tmp_path / "bad.pkl").write_bytes(b"this is not a pickle")
	with pytest.raises(SerializationError, match="bad.pkl"):
		read_data(tmp_path / "bad.pkl")


def test_corrupt_json_raises_serialization_error(tmp_path: Path) -> None:
	(tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
	with pytest.raises(SerializationError, match="bad.json"):
		read_data(tmp_path / "bad.json")


# ---------------------------------------------------------------- atomic writes


def test_successful_write_leaves_no_temporary_files(tmp_path: Path) -> None:
	write_data(make_frame(), tmp_path / "f.csv")
	write_data({"a": 1}, tmp_path / "f.json")
	assert files_in(tmp_path) == ["f.csv", "f.json"]


def test_failed_write_leaves_no_file_behind(tmp_path: Path) -> None:
	with pytest.raises(SerializationError):
		write_data({"unpicklable": lambda: 1}, tmp_path / "f.pkl")
	assert files_in(tmp_path) == []


def test_failed_overwrite_keeps_the_original_file_intact(
	tmp_path: Path,
) -> None:
	path = write_data({"version": 1}, tmp_path / "model.pkl")
	original = path.read_bytes()
	with pytest.raises(SerializationError):
		write_data({"unpicklable": lambda: 1}, path, overwrite=True)
	assert path.read_bytes() == original
	assert files_in(tmp_path) == ["model.pkl"]


def test_atomic_path_replaces_the_target_on_success(tmp_path: Path) -> None:
	target = tmp_path / "out.txt"
	target.write_text("old", encoding="utf-8")
	with atomic_path(target) as temporary:
		assert temporary.parent == tmp_path
		assert temporary != target
		assert temporary.suffix == ".txt"
		temporary.write_text("new", encoding="utf-8")
		assert (
			target.read_text(encoding="utf-8") == "old"
		)  # not visible until the block ends
	assert target.read_text(encoding="utf-8") == "new"
	assert files_in(tmp_path) == ["out.txt"]


def test_atomic_path_cleans_up_when_the_block_raises(tmp_path: Path) -> None:
	target = tmp_path / "out.txt"
	target.write_text("old", encoding="utf-8")
	with (
		pytest.raises(RuntimeError, match="boom"),
		atomic_path(target) as temporary,
	):
		temporary.write_text("partial", encoding="utf-8")
		raise RuntimeError("boom")
	assert target.read_text(encoding="utf-8") == "old"
	assert files_in(tmp_path) == ["out.txt"]


def test_atomic_path_requires_the_block_to_write_something(
	tmp_path: Path,
) -> None:
	with (
		pytest.raises(SerializationError, match="Nothing was written"),
		atomic_path(tmp_path / "out.txt"),
	):
		pass
	assert files_in(tmp_path) == []


def test_atomic_path_creates_parent_directories(tmp_path: Path) -> None:
	with atomic_path(tmp_path / "x" / "y" / "out.txt") as temporary:
		temporary.write_text("hi", encoding="utf-8")
	assert (tmp_path / "x" / "y" / "out.txt").read_text(
		encoding="utf-8"
	) == "hi"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_written_files_get_normal_permissions_not_temp_file_permissions(
	tmp_path: Path,
) -> None:
	reference = tmp_path / "reference.txt"
	reference.write_text("x", encoding="utf-8")
	written = write_data(make_frame(), tmp_path / "f.csv")
	assert (written.stat().st_mode & 0o777) == (
		reference.stat().st_mode & 0o777
	)


# ------------------------------------------------------------------ append: csv


def test_append_creates_the_file_when_it_does_not_exist(tmp_path: Path) -> None:
	write_data(make_frame(), tmp_path / "f.csv", append=True)
	pd.testing.assert_frame_equal(read_data(tmp_path / "f.csv"), make_frame())


def test_csv_append_adds_rows_and_writes_the_header_once(
	tmp_path: Path,
) -> None:
	path = tmp_path / "results.csv"
	write_data(make_frame(0), path, append=True)
	write_data(make_frame(3), path, append=True)
	write_data(make_frame(6, rows=1), path, append=True)

	expected = pd.concat(
		[make_frame(0), make_frame(3), make_frame(6, rows=1)], ignore_index=True
	)
	pd.testing.assert_frame_equal(read_data(path), expected)
	assert path.read_text(encoding="utf-8").count("id,score,tag") == 1
	assert files_in(tmp_path) == ["results.csv"]


def test_csv_append_with_index_matches_an_indexed_file(tmp_path: Path) -> None:
	path = tmp_path / "f.csv"
	first = make_frame(0).set_index("id")
	second = make_frame(3).set_index("id")
	write_data(first, path, index=True)
	write_data(second, path, append=True, index=True)
	pd.testing.assert_frame_equal(
		read_data(path, index_col=0), pd.concat([first, second])
	)


def test_csv_append_with_different_columns_fails_and_leaves_the_file_unchanged(
	tmp_path: Path,
) -> None:
	path = write_data(make_frame(), tmp_path / "f.csv")
	before = path.read_bytes()
	with pytest.raises(SerializationError, match="columns differ"):
		write_data(
			make_frame(3).rename(columns={"score": "other"}), path, append=True
		)
	assert path.read_bytes() == before
	assert files_in(tmp_path) == ["f.csv"]


def test_csv_append_with_different_index_setting_is_detected(
	tmp_path: Path,
) -> None:
	path = write_data(make_frame(), tmp_path / "f.csv")  # written without index
	with pytest.raises(SerializationError, match="columns differ"):
		write_data(make_frame(3), path, append=True, index=True)


def test_csv_append_handles_a_file_without_a_trailing_newline(
	tmp_path: Path,
) -> None:
	path = tmp_path / "f.csv"
	path.write_text("id,score,tag\n0,0.0,t0", encoding="utf-8")
	write_data(make_frame(1, rows=1), path, append=True)
	loaded = read_data(path)
	assert loaded["id"].tolist() == [0, 1]


def test_csv_append_to_an_empty_file_writes_the_header(tmp_path: Path) -> None:
	path = tmp_path / "f.csv"
	path.write_text("", encoding="utf-8")
	write_data(make_frame(), path, append=True)
	pd.testing.assert_frame_equal(read_data(path), make_frame())


def test_csv_append_respects_a_custom_separator(tmp_path: Path) -> None:
	path = tmp_path / "f.csv"
	write_data(make_frame(0), path, sep=";")
	write_data(make_frame(3), path, append=True, sep=";")
	expected = pd.concat([make_frame(0), make_frame(3)], ignore_index=True)
	pd.testing.assert_frame_equal(read_data(path, sep=";"), expected)


@pytest.mark.parametrize("keyword", ["header", "mode", "compression"])
def test_csv_append_rejects_keywords_it_controls(
	tmp_path: Path, keyword: str
) -> None:
	path = write_data(make_frame(), tmp_path / "f.csv")
	with pytest.raises(ConfigurationError, match=keyword):
		write_data(make_frame(3), path, append=True, **{keyword: None})


def test_csv_append_rejects_non_dataframes(tmp_path: Path) -> None:
	path = write_data(make_frame(), tmp_path / "f.csv")
	before = path.read_bytes()
	with pytest.raises(SerializationError, match="DataFrame"):
		write_data([1, 2, 3], path, append=True)
	assert path.read_bytes() == before


def test_csv_append_to_compressed_files_is_unsupported(tmp_path: Path) -> None:
	path = tmp_path / "f.csv.gz"
	write_data(make_frame(), path, fmt="csv")
	with pytest.raises(UnsupportedFormatError, match="compressed"):
		write_data(make_frame(3), path, fmt="csv", append=True)


def test_interrupted_append_cannot_corrupt_the_existing_file(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	path = write_data(make_frame(), tmp_path / "f.csv")
	before = path.read_bytes()

	def explode(self: pd.DataFrame, *args: object, **kwargs: object) -> None:
		if kwargs.get("header") is False:  # the call that appends the new rows
			raise OSError("disk full")
		return original(self, *args, **kwargs)

	original = pd.DataFrame.to_csv
	monkeypatch.setattr(pd.DataFrame, "to_csv", explode)
	with pytest.raises(OSError, match="disk full"):
		write_data(make_frame(3), path, append=True)
	monkeypatch.setattr(pd.DataFrame, "to_csv", original)

	assert path.read_bytes() == before
	assert files_in(tmp_path) == ["f.csv"]


# -------------------------------------------------------- append: other formats


def test_json_append_combines_frames_with_a_default_index(
	tmp_path: Path,
) -> None:
	path = tmp_path / "f.json"
	write_data(make_frame(0), path)
	write_data(make_frame(3), path, append=True)
	expected = pd.concat([make_frame(0), make_frame(3)], ignore_index=True)
	pd.testing.assert_frame_equal(read_data(path, as_dataframe=True), expected)


def test_json_append_with_different_columns_fails(tmp_path: Path) -> None:
	path = write_data(make_frame(), tmp_path / "f.json")
	with pytest.raises(SerializationError, match="columns differ"):
		write_data(make_frame().drop(columns="tag"), path, append=True)


def test_parquet_append_combines_frames(tmp_path: Path) -> None:
	pytest.importorskip("pyarrow")
	path = tmp_path / "f.parquet"
	write_data(make_frame(0), path)
	write_data(make_frame(3), path, append=True)
	expected = pd.concat([make_frame(0), make_frame(3)], ignore_index=True)
	pd.testing.assert_frame_equal(read_data(path), expected)
	assert files_in(tmp_path) == ["f.parquet"]


@pytest.mark.parametrize("name", ["f.xlsx", "f.pkl"])
def test_append_is_unsupported_for_excel_and_pickle(
	tmp_path: Path, name: str
) -> None:
	with pytest.raises(UnsupportedFormatError, match="Appending"):
		write_data(make_frame(), tmp_path / name, append=True)
	assert files_in(tmp_path) == []


def test_many_appends_leave_a_single_clean_file(tmp_path: Path) -> None:
	path = tmp_path / "results.csv"
	for step in range(5):
		write_data(make_frame(step, rows=1), path, append=True)
	assert len(read_data(path)) == 5
	assert files_in(tmp_path) == ["results.csv"]
