"""Tests for project-root discovery, data directories and dataset paths."""

from __future__ import annotations

from pathlib import Path

import pytest

from data_smith.exceptions import ConfigurationError, ProjectRootError
from data_smith.paths import project_paths
from data_smith.paths.project_paths import (
	AREAS,
	ENV_DATA_DIR,
	ENV_PROJECT_ROOT,
	build_dataset_paths,
	resolve_project_paths,
	safe_join,
	validate_dataset_name,
)

NO_MARKER = ("data-smith-test-marker-that-does-not-exist",)


def make_project(
	directory: Path, pyproject: str = '[project]\nname = "p"\n'
) -> Path:
	directory.mkdir(parents=True, exist_ok=True)
	(directory / "pyproject.toml").write_text(pyproject, encoding="utf-8")
	return directory.resolve()


def make_file(path: Path) -> Path:
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text("", encoding="utf-8")
	return path


# --------------------------------------------------------------- root discovery


def test_explicit_root_has_highest_priority(
	project: Path, tmp_path: Path
) -> None:
	other = tmp_path / "other"
	other.mkdir()
	resolved = resolve_project_paths(
		project_root=other,
		env={ENV_PROJECT_ROOT: str(project)},
		anchor=project / "module.py",
		cwd=project,
	)
	assert resolved.root == other.resolve()
	assert resolved.root_source == "explicit"
	assert resolved.data_dir == other.resolve() / "data"


def test_explicit_root_must_exist(tmp_path: Path) -> None:
	with pytest.raises(ProjectRootError, match="project_root argument"):
		resolve_project_paths(project_root=tmp_path / "missing")


def test_environment_variable_is_used_and_validated(
	project: Path, tmp_path: Path
) -> None:
	resolved = resolve_project_paths(
		env={ENV_PROJECT_ROOT: str(project)}, cwd=tmp_path
	)
	assert (resolved.root, resolved.root_source) == (project, "env")

	with pytest.raises(ProjectRootError, match=ENV_PROJECT_ROOT):
		resolve_project_paths(env={ENV_PROJECT_ROOT: str(tmp_path / "missing")})


def test_environment_variable_is_read_from_the_real_environment(
	project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setenv(ENV_PROJECT_ROOT, str(project))
	assert resolve_project_paths().root == project


def test_anchor_search_finds_the_project_from_a_nested_file(
	project: Path,
) -> None:
	module = make_file(project / "src" / "my_project" / "datasets" / "rna.py")
	resolved = resolve_project_paths(anchor=module, cwd=project)
	assert (resolved.root, resolved.root_source) == (project, "class_file")


def test_anchor_search_works_when_cwd_is_elsewhere_and_finds_nothing(
	tmp_path: Path,
) -> None:
	root = tmp_path / "proj"
	(root / "proj.marker").parent.mkdir(parents=True)
	(root / "proj.marker").write_text("", encoding="utf-8")
	module = make_file(root / "src" / "pkg" / "mod.py")
	elsewhere = tmp_path / "elsewhere"
	elsewhere.mkdir()
	resolved = resolve_project_paths(
		anchor=module, cwd=elsewhere, markers=("proj.marker",)
	)
	assert resolved.root == root.resolve()


def test_nonexistent_anchor_file_uses_its_parent_directory(
	project: Path,
) -> None:
	resolved = resolve_project_paths(
		anchor=project / "src" / "not_created_yet.py", cwd=project
	)
	assert resolved.root == project


def test_cwd_search_is_used_when_there_is_no_anchor(project: Path) -> None:
	notebooks = project / "notebooks"
	notebooks.mkdir()
	resolved = resolve_project_paths(cwd=notebooks)
	assert (resolved.root, resolved.root_source) == (project, "cwd")


def test_default_cwd_is_the_process_working_directory(
	project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	notebooks = project / "notebooks"
	notebooks.mkdir()
	monkeypatch.chdir(notebooks)
	assert resolve_project_paths().root == project


def test_nearest_plain_marker_wins(tmp_path: Path) -> None:
	make_project(tmp_path / "outer")
	inner = make_project(tmp_path / "outer" / "inner")
	module = make_file(inner / "src" / "mod.py")
	assert resolve_project_paths(anchor=module, cwd=inner).root == inner


def test_tool_table_outranks_a_nearer_plain_pyproject(tmp_path: Path) -> None:
	monorepo = make_project(
		tmp_path / "mono", '[tool.data_smith]\ndata_dir = "shared"\n'
	)
	sub = make_project(monorepo / "services" / "api")
	module = make_file(sub / "src" / "mod.py")
	resolved = resolve_project_paths(anchor=module, cwd=sub)
	assert resolved.root == monorepo
	assert resolved.data_dir == monorepo / "shared"


def test_disagreeing_anchor_and_cwd_raise_and_name_both_projects(
	tmp_path: Path,
) -> None:
	first = make_project(tmp_path / "first")
	second = make_project(tmp_path / "second")
	module = make_file(first / "src" / "mod.py")
	with pytest.raises(ProjectRootError) as excinfo:
		resolve_project_paths(anchor=module, cwd=second)
	message = str(excinfo.value)
	assert str(first) in message
	assert str(second) in message
	assert ENV_PROJECT_ROOT in message


def test_anchor_inside_site_packages_is_ignored(tmp_path: Path) -> None:
	mine = make_project(tmp_path / "mine")
	library = make_project(tmp_path / "library")
	installed = make_file(
		library / ".venv" / "lib" / "site-packages" / "pkg" / "mod.py"
	)
	resolved = resolve_project_paths(anchor=installed, cwd=mine)
	assert (resolved.root, resolved.root_source) == (mine, "cwd")


def test_no_project_found_raises_with_guidance(tmp_path: Path) -> None:
	with pytest.raises(ProjectRootError, match="project_root=") as excinfo:
		resolve_project_paths(cwd=tmp_path, markers=NO_MARKER)
	assert ENV_PROJECT_ROOT in str(excinfo.value)


def test_custom_markers_are_honoured(tmp_path: Path) -> None:
	root = tmp_path / "repo"
	(root / ".git").mkdir(parents=True)
	assert (
		resolve_project_paths(cwd=root / ".git", markers=(".git",)).root
		== root.resolve()
	)


@pytest.mark.parametrize("markers", [(), "", "pyproject.toml", ("",), (1,)])
def test_invalid_markers_are_rejected(markers: object, project: Path) -> None:
	with pytest.raises(ConfigurationError, match="markers"):
		resolve_project_paths(
			cwd=project,
			markers=markers,  # type: ignore[arg-type]
		)


def test_discovery_does_not_touch_the_filesystem(project: Path) -> None:
	before = sorted(p.name for p in project.iterdir())
	resolved = resolve_project_paths(cwd=project)
	assert not resolved.data_dir.exists()
	assert sorted(p.name for p in project.iterdir()) == before


def test_framework_location_is_never_used_for_discovery() -> None:
	"""Invariant: discovery is never anchored on DataSmith's own location."""
	source = Path(project_paths.__file__).read_text(encoding="utf-8")
	assert "__file__" not in source.replace("ProjectPaths", "")


# --------------------------------------------------------------- data directory


def test_data_dir_defaults_to_data_under_the_root(project: Path) -> None:
	assert resolve_project_paths(cwd=project).data_dir == project / "data"


def test_data_dir_precedence_is_argument_then_env_then_config_then_default(
	tmp_path: Path,
) -> None:
	root = make_project(
		tmp_path / "p", '[tool.data_smith]\ndata_dir = "from_config"\n'
	)
	assert resolve_project_paths(cwd=root).data_dir == root / "from_config"

	env = {ENV_DATA_DIR: "from_env"}
	assert (
		resolve_project_paths(cwd=root, env=env).data_dir == root / "from_env"
	)

	argument = resolve_project_paths(cwd=root, env=env, data_dir="from_arg")
	assert argument.data_dir == root / "from_arg"


def test_absolute_data_dir_is_used_as_given(
	project: Path, tmp_path: Path
) -> None:
	elsewhere = tmp_path / "elsewhere" / "datasets"
	resolved = resolve_project_paths(cwd=project, data_dir=elsewhere)
	assert resolved.data_dir == elsewhere.resolve()


def test_invalid_toml_in_the_chosen_project_is_a_configuration_error(
	tmp_path: Path,
) -> None:
	root = make_project(tmp_path / "p", "this is = not [valid toml")
	with pytest.raises(ConfigurationError, match="Invalid TOML"):
		resolve_project_paths(project_root=root)


def test_unknown_config_key_is_rejected(tmp_path: Path) -> None:
	root = make_project(
		tmp_path / "p", "[tool.data_smith]\ndata_dri = 'typo'\n"
	)
	with pytest.raises(ConfigurationError, match="data_dri"):
		resolve_project_paths(project_root=root)


def test_non_string_data_dir_in_config_is_rejected(tmp_path: Path) -> None:
	root = make_project(tmp_path / "p", "[tool.data_smith]\ndata_dir = 3\n")
	with pytest.raises(ConfigurationError, match="data_dir"):
		resolve_project_paths(project_root=root)


# ---------------------------------------------------------------- dataset paths


def test_dataset_paths_use_the_default_layout(project: Path) -> None:
	paths = build_dataset_paths(resolve_project_paths(cwd=project), "RNA")
	base = project / "data" / "RNA"
	assert paths.root == base
	assert paths.as_dict() == {area: base / area for area in AREAS}
	assert paths.raw == base / "raw"
	assert not base.exists()  # building paths never creates directories


def test_dataset_paths_area_lookup(project: Path) -> None:
	paths = build_dataset_paths(resolve_project_paths(cwd=project), "RNA")
	assert paths.area("models") == paths.models
	with pytest.raises(ConfigurationError, match="Unknown area"):
		paths.area("nope")


def test_layout_overrides_individual_areas(project: Path) -> None:
	paths = build_dataset_paths(
		resolve_project_paths(cwd=project),
		"RNA",
		layout={"raw": "source", "figures": "plots/png"},
	)
	assert paths.raw == project / "data" / "RNA" / "source"
	assert paths.figures == project / "data" / "RNA" / "plots" / "png"
	assert paths.processed == project / "data" / "RNA" / "processed"


@pytest.mark.parametrize(
	"layout",
	[
		{"unknown": "x"},
		{"raw": "../escape"},
		{"raw": "/absolute"},
		{"raw": ""},
		{"raw": "."},
		{"raw": "same", "processed": "same"},
		{"raw": "processed"},  # collides with the default for "processed"
	],
)
def test_invalid_layouts_are_rejected(
	project: Path, layout: dict[str, str]
) -> None:
	with pytest.raises(ConfigurationError):
		build_dataset_paths(
			resolve_project_paths(cwd=project), "RNA", layout=layout
		)


@pytest.mark.parametrize(
	"name", ["RNA", "bit_mix", "BitMix-v2", "data set 1", "v1.5"]
)
def test_valid_dataset_names(name: str) -> None:
	assert validate_dataset_name(name) == name


@pytest.mark.parametrize(
	"name",
	[
		"",
		" ",
		".",
		"..",
		"a/b",
		"a\\b",
		" lead",
		"trail ",
		"dot.",
		"a:b",
		"x\x00y",
		"a?",
	],
)
def test_invalid_dataset_names(name: str) -> None:
	with pytest.raises(ConfigurationError):
		validate_dataset_name(name)


def test_non_string_dataset_name_is_rejected() -> None:
	with pytest.raises(ConfigurationError):
		validate_dataset_name(None)  # type: ignore[arg-type]


# -------------------------------------------------------------------- safe_join


def test_safe_join_allows_nested_relative_paths(tmp_path: Path) -> None:
	assert safe_join(tmp_path, "a", "b/c.csv") == tmp_path / "a" / "b" / "c.csv"
	assert safe_join(tmp_path) == tmp_path
	assert safe_join(tmp_path, "a/../b") == tmp_path / "b"


@pytest.mark.parametrize(
	"part", ["../outside.csv", "a/../../outside.csv", ".."]
)
def test_safe_join_rejects_escaping_paths(tmp_path: Path, part: str) -> None:
	with pytest.raises(ValueError, match="escapes"):
		safe_join(tmp_path, part)


def test_safe_join_rejects_absolute_parts(tmp_path: Path) -> None:
	with pytest.raises(ValueError, match="relative"):
		safe_join(tmp_path, "/etc/passwd")
