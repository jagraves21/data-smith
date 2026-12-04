import pytest

import data_smith.paths as paths
from data_smith.paths import project_paths


EXPECTED_EXPORTS = {
	"AREAS": project_paths,
	"DEFAULT_LAYOUT": project_paths,
	"DEFAULT_MARKERS": project_paths,
	"ENV_DATA_DIR": project_paths,
	"ENV_PROJECT_ROOT": project_paths,
	"DatasetPaths": project_paths,
	"ProjectPaths": project_paths,
	"build_dataset_paths": project_paths,
	"resolve_project_paths": project_paths,
	"safe_join": project_paths,
	"validate_dataset_name": project_paths,
}


class TestPathsPackageExports:
	def test_all_declares_expected_public_names(self) -> None:
		assert set(paths.__all__) == set(EXPECTED_EXPORTS)

	def test_all_contains_no_duplicates(self) -> None:
		assert len(paths.__all__) == len(set(paths.__all__))

	@pytest.mark.parametrize("name", sorted(EXPECTED_EXPORTS))
	def test_exports_object_from_defining_module(self, name: str) -> None:
		defining_module = EXPECTED_EXPORTS[name]

		assert getattr(paths, name) is getattr(defining_module, name)
