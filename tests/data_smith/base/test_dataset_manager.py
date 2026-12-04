"""Tests for the DatasetManager base class and the extension contract."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from data_smith import DatasetManager
from data_smith.exceptions import ConfigurationError, ProjectRootError
from data_smith.paths.project_paths import ENV_PROJECT_ROOT

HOOKS = [
	"download_dataset",
	"load_data",
	"load_training_data",
	"load_testing_data",
]


class RNA(DatasetManager):
	dataset_name = "RNA"


class Unnamed(DatasetManager):
	pass


class WithLayout(DatasetManager):
	dataset_name = "WithLayout"
	layout = {"raw": "source", "figures": "plots"}


class Splits(DatasetManager):
	"""A dataset implementing two hooks, as a consuming project would."""

	dataset_name = "Splits"

	def load_training_data(self) -> pd.DataFrame:
		return self.load_file("train.csv", area="raw")

	def load_testing_data(self) -> pd.DataFrame:
		return self.load_file("test.csv", area="raw")


def frame(start: int = 0) -> pd.DataFrame:
	return pd.DataFrame({"x": [start, start + 1], "y": ["a", "b"]})


def files_in(directory: Path) -> list[str]:
	return sorted(p.name for p in directory.iterdir())


# --------------------------------------------------------------------- identity


def test_the_bare_base_class_needs_a_name() -> None:
	with pytest.raises(ConfigurationError, match="needs a dataset name"):
		DatasetManager()


def test_the_bare_base_class_works_with_an_explicit_name(project: Path) -> None:
	dataset = DatasetManager(dataset_name="Scratch", project_root=project)
	assert dataset.dataset_name == "Scratch"
	assert dataset.paths.root == project / "data" / "Scratch"


def test_class_attribute_sets_the_name() -> None:
	assert RNA().dataset_name == "RNA"


def test_name_defaults_to_the_class_name() -> None:
	assert Unnamed().dataset_name == "Unnamed"


def test_constructor_argument_overrides_the_class_attribute() -> None:
	assert RNA(dataset_name="RNA-small").dataset_name == "RNA-small"


@pytest.mark.parametrize("name", ["", "a/b", "..", " x"])
def test_invalid_names_are_rejected_at_construction(name: str) -> None:
	with pytest.raises(ConfigurationError):
		RNA(dataset_name=name)


def test_repr_shows_the_name_and_resolves_nothing(tmp_path: Path) -> None:
	dataset = RNA(project_root=tmp_path / "does-not-exist")
	assert repr(dataset) == "RNA(dataset_name='RNA')"


def test_instances_do_not_share_state(tmp_path: Path) -> None:
	first = RNA(project_root=tmp_path / "a")
	second = RNA(project_root=tmp_path / "b")
	assert first._project_root != second._project_root


# --------------------------------------------------------------------- laziness


def test_construction_does_no_discovery_and_touches_no_disk(
	tmp_path: Path,
) -> None:
	missing = tmp_path / "not-a-project"
	dataset = RNA(
		project_root=missing
	)  # would be invalid, but nothing is resolved yet
	assert not missing.exists()
	with pytest.raises(ProjectRootError):
		_ = dataset.paths


def test_paths_do_not_create_directories(project: Path) -> None:
	dataset = RNA(project_root=project)
	_ = dataset.paths
	assert not (project / "data").exists()


def test_paths_are_resolved_once(project: Path) -> None:
	dataset = RNA(project_root=project)
	assert dataset.paths is dataset.paths
	assert dataset.project is dataset.project


# ------------------------------------------------------------------------ paths


def test_default_paths(project: Path) -> None:
	dataset = RNA(project_root=project)
	base = project / "data" / "RNA"
	assert dataset.project.root == project
	assert dataset.paths.root == base
	for area in (
		"raw",
		"processed",
		"artifacts",
		"models",
		"results",
		"figures",
	):
		assert dataset.paths.area(area) == base / area


def test_custom_layout_from_the_class(project: Path) -> None:
	paths = WithLayout(project_root=project).paths
	assert paths.raw == project / "data" / "WithLayout" / "source"
	assert paths.figures == project / "data" / "WithLayout" / "plots"
	assert paths.models == project / "data" / "WithLayout" / "models"


def test_data_dir_argument_relative_and_absolute(
	project: Path, tmp_path: Path
) -> None:
	relative = RNA(project_root=project, data_dir="datasets")
	assert relative.paths.root == project / "datasets" / "RNA"
	absolute = RNA(project_root=project, data_dir=tmp_path / "elsewhere")
	assert absolute.paths.root == (tmp_path / "elsewhere").resolve() / "RNA"


def test_project_root_can_come_from_the_environment(
	project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setenv(ENV_PROJECT_ROOT, str(project))
	assert RNA().project.root == project


def test_path_helper_joins_safely_and_can_create_the_area(
	project: Path,
) -> None:
	dataset = RNA(project_root=project)
	target = dataset.path("results", "exp1", "metrics.json")
	assert (
		target == project / "data" / "RNA" / "results" / "exp1" / "metrics.json"
	)
	assert not dataset.paths.results.exists()
	dataset.path("results", create=True)
	assert dataset.paths.results.is_dir()


def test_path_helper_rejects_escapes_and_unknown_areas(project: Path) -> None:
	dataset = RNA(project_root=project)
	with pytest.raises(ValueError, match="escapes"):
		dataset.path("raw", "../../outside")
	with pytest.raises(ConfigurationError, match="Unknown area"):
		dataset.path("nope")


def _load_dataset_module(source_file: Path, module_name: str) -> Any:
	source_file.parent.mkdir(parents=True, exist_ok=True)
	source_file.write_text(
		"from data_smith import DatasetManager\n\n"
		"class FromProject(DatasetManager):\n"
		'    dataset_name = "FromProject"\n',
		encoding="utf-8",
	)
	spec = importlib.util.spec_from_file_location(module_name, source_file)
	assert spec is not None and spec.loader is not None
	module = importlib.util.module_from_spec(spec)
	sys.modules[module_name] = module
	try:
		spec.loader.exec_module(module)
	except BaseException:
		sys.modules.pop(module_name, None)
		raise
	return module


def test_root_is_found_from_the_class_source_file(
	project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	module_name = "df_test_project_datasets_ok"
	module = _load_dataset_module(
		project / "src" / "my_project" / "datasets.py", module_name
	)
	try:
		monkeypatch.chdir(
			project / "src"
		)  # a working directory deep inside the project
		dataset = module.FromProject()
		assert dataset.project.root == project
		assert dataset.project.root_source == "class_file"
	finally:
		sys.modules.pop(module_name, None)


def test_conflicting_class_file_and_working_directory_raise(
	project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	module_name = "df_test_project_datasets_conflict"
	module = _load_dataset_module(
		project / "src" / "my_project" / "datasets.py", module_name
	)
	other = tmp_path / "other-project"
	other.mkdir()
	(other / "pyproject.toml").write_text(
		'[project]\nname = "o"\n', encoding="utf-8"
	)
	try:
		monkeypatch.chdir(other)
		with pytest.raises(ProjectRootError, match="Ambiguous"):
			_ = module.FromProject().paths
	finally:
		sys.modules.pop(module_name, None)


def test_classes_without_a_source_file_fall_back_to_the_working_directory(
	project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	# Mimics a class defined in a notebook cell: its module has no
	# importable file.
	cell_class = type(
		"Cell", (DatasetManager,), {"__module__": "no_such_module_anywhere"}
	)
	monkeypatch.chdir(project)
	dataset = cell_class()
	assert dataset.project.root == project
	assert dataset.project.root_source == "cwd"


# --------------------------------------------------------------- optional hooks


@pytest.mark.parametrize("hook", HOOKS)
def test_unimplemented_hooks_raise_a_clear_error(hook: str) -> None:
	dataset = RNA()
	with pytest.raises(
		NotImplementedError, match=f"RNA does not implement {hook}"
	):
		getattr(dataset, hook)()


@pytest.mark.parametrize("hook", HOOKS)
def test_hooks_accept_any_arguments_before_failing(hook: str) -> None:
	with pytest.raises(NotImplementedError):
		getattr(RNA(), hook)("positional", keyword=1)


def test_hooks_are_not_abstract() -> None:
	# A dataset can be created without implementing any hook.
	assert RNA().dataset_name == "RNA"
	assert not getattr(DatasetManager, "__abstractmethods__", None)


def test_supports_reports_which_hooks_a_dataset_overrides(
	project: Path,
) -> None:
	splits = Splits(project_root=project)
	assert splits.supports("load_training_data")
	assert splits.supports("load_testing_data")
	assert not splits.supports("load_data")
	assert not splits.supports("download_dataset")
	assert not RNA().supports("load_training_data")


def test_supports_rejects_names_that_are_not_hooks() -> None:
	with pytest.raises(ConfigurationError, match="not an optional hook"):
		RNA().supports("save_file")


def test_a_subclass_can_implement_only_the_hooks_it_needs(
	project: Path,
) -> None:
	splits = Splits(project_root=project)
	splits.save_file(frame(0), "train.csv", area="raw")
	splits.save_file(frame(10), "test.csv", area="raw")
	pd.testing.assert_frame_equal(splits.load_training_data(), frame(0))
	pd.testing.assert_frame_equal(splits.load_testing_data(), frame(10))
	with pytest.raises(NotImplementedError, match="load_data"):
		splits.load_data()


def test_a_subclass_may_define_load_data_with_its_own_signature(
	project: Path,
) -> None:
	class Whole(DatasetManager):
		dataset_name = "Whole"

		def load_data(
			self,
			verbose: bool = False,  # noqa: ARG002
		) -> pd.DataFrame:
			return self.load_file("all.csv", area="raw")

	whole = Whole(project_root=project)
	whole.save_file(
		frame(), "all.csv", area="raw"
	)  # generic methods are unaffected
	pd.testing.assert_frame_equal(whole.load_data(), frame())
	assert whole.supports("load_data")


# ---------------------------------------------------------------- generic files


def test_save_file_defaults_to_processed_and_load_file_to_raw(
	project: Path,
) -> None:
	dataset = RNA(project_root=project)
	saved = dataset.save_file(frame(), "features.csv")
	assert saved == project / "data" / "RNA" / "processed" / "features.csv"
	pd.testing.assert_frame_equal(
		dataset.load_file("features.csv", area="processed"), frame()
	)
	with pytest.raises(FileNotFoundError, match=r"raw.*features.csv"):
		dataset.load_file("features.csv")


def test_directories_are_created_only_when_writing(project: Path) -> None:
	dataset = RNA(project_root=project)
	assert not (project / "data").exists()
	dataset.save_file(frame(), "a.csv", area="results", subdir="exp1")
	assert files_in(project / "data" / "RNA") == ["results"]
	assert files_in(project / "data" / "RNA" / "results" / "exp1") == ["a.csv"]


def test_save_file_refuses_to_overwrite_unless_asked(project: Path) -> None:
	dataset = RNA(project_root=project)
	dataset.save_file(frame(0), "a.csv")
	with pytest.raises(FileExistsError):
		dataset.save_file(frame(5), "a.csv")
	dataset.save_file(frame(5), "a.csv", overwrite=True)
	pd.testing.assert_frame_equal(
		dataset.load_file("a.csv", area="processed"), frame(5)
	)


def test_save_file_append_supports_incremental_results(project: Path) -> None:
	dataset = RNA(project_root=project)
	for step in range(3):
		dataset.save_file(
			frame(step * 2), "scores.csv", area="results", append=True
		)
	loaded = dataset.load_file("scores.csv", area="results")
	assert loaded["x"].tolist() == [0, 1, 2, 3, 4, 5]


def test_save_file_passes_format_and_writer_options(project: Path) -> None:
	dataset = RNA(project_root=project)
	dataset.save_file(frame(), "data.txt", fmt="csv", sep=";")
	loaded = dataset.load_file("data.txt", area="processed", fmt="csv", sep=";")
	pd.testing.assert_frame_equal(loaded, frame())


def test_file_methods_reject_paths_that_escape_the_dataset(
	project: Path,
) -> None:
	dataset = RNA(project_root=project)
	with pytest.raises(ValueError, match="escapes"):
		dataset.save_file(frame(), "../../evil.csv")
	with pytest.raises(ValueError, match="escapes"):
		dataset.load_file("a.csv", subdir="../..")
	with pytest.raises(ValueError, match="relative"):
		dataset.file_exists("/etc/passwd")
	assert not (project / "data").exists()


def test_file_methods_reject_unknown_areas(project: Path) -> None:
	with pytest.raises(ConfigurationError, match="Unknown area"):
		RNA(project_root=project).save_file(frame(), "a.csv", area="elsewhere")


def test_file_exists(project: Path) -> None:
	dataset = RNA(project_root=project)
	assert not dataset.file_exists("a.csv")
	dataset.save_file(frame(), "a.csv")
	assert dataset.file_exists("a.csv")
	assert not dataset.file_exists("a.csv", area="raw")
	assert not dataset.file_exists("a.csv", subdir="nested")


def test_custom_layout_is_used_by_file_methods(project: Path) -> None:
	dataset = WithLayout(project_root=project)
	saved = dataset.save_file(frame(), "a.csv", area="raw")
	assert saved == project / "data" / "WithLayout" / "source" / "a.csv"


# ---------------------------------------------------------------- load_or_build


def test_load_or_build_builds_once_then_loads(project: Path) -> None:
	dataset = RNA(project_root=project)
	calls: list[int] = []

	def build() -> pd.DataFrame:
		calls.append(1)
		return frame(7)

	first = dataset.load_or_build("expensive.csv", build)
	second = dataset.load_or_build("expensive.csv", build)
	assert len(calls) == 1
	pd.testing.assert_frame_equal(first, frame(7))
	pd.testing.assert_frame_equal(second, frame(7))
	assert dataset.file_exists("expensive.csv")


def test_load_or_build_rebuild_replaces_the_file(project: Path) -> None:
	dataset = RNA(project_root=project)
	dataset.load_or_build("x.csv", lambda: frame(1))
	rebuilt = dataset.load_or_build("x.csv", lambda: frame(2), rebuild=True)
	pd.testing.assert_frame_equal(rebuilt, frame(2))
	pd.testing.assert_frame_equal(
		dataset.load_file("x.csv", area="processed"), frame(2)
	)


def test_load_or_build_does_not_save_when_the_build_fails(
	project: Path,
) -> None:
	dataset = RNA(project_root=project)

	def broken() -> pd.DataFrame:
		raise RuntimeError("expensive step failed")

	with pytest.raises(RuntimeError, match="expensive step failed"):
		dataset.load_or_build("x.csv", broken)
	assert not dataset.file_exists("x.csv")


def test_load_or_build_forwards_options_and_location(project: Path) -> None:
	dataset = RNA(project_root=project)
	kwargs: dict[str, Any] = {"sep": ";"}
	dataset.load_or_build(
		"x.csv",
		lambda: frame(),
		area="artifacts",
		subdir="v1",
		save_kwargs=kwargs,
	)
	loaded = dataset.load_or_build(
		"x.csv",
		lambda: frame(99),
		area="artifacts",
		subdir="v1",
		load_kwargs=kwargs,
	)
	pd.testing.assert_frame_equal(loaded, frame())
	assert (project / "data" / "RNA" / "artifacts" / "v1" / "x.csv").is_file()


# ---------------------------------------------------------------------- logging


def test_logger_name_is_dataset_specific_and_unconfigured() -> None:
	assert RNA().logger.name == "data_smith.RNA"
	assert RNA(dataset_name="Other").logger.name == "data_smith.Other"
	assert RNA().logger.handlers == []
