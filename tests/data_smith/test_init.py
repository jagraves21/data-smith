import pytest

import data_smith
from data_smith import base, exceptions


EXPECTED_EXPORTS = {
	"DatasetManager": base.dataset_manager,
	"ConfigurationError": exceptions,
	"DataSmithError": exceptions,
	"DownloadError": exceptions,
	"MissingDependencyError": exceptions,
	"ModelLoadError": exceptions,
	"ProjectRootError": exceptions,
	"SerializationError": exceptions,
	"UnsupportedFormatError": exceptions,
}


class TestTopLevelPackageExports:
	def test_all_contains_no_duplicates(self) -> None:
		assert len(data_smith.__all__) == len(set(data_smith.__all__))

	@pytest.mark.parametrize("name", sorted(EXPECTED_EXPORTS))
	def test_exports_object_from_defining_module(self, name: str) -> None:
		defining_module = EXPECTED_EXPORTS[name]

		assert getattr(data_smith, name) is getattr(defining_module, name)

	def test_exports_the_dataset_manager_base_class(self) -> None:
		assert data_smith.DatasetManager is base.DatasetManager

	def test_star_import_exposes_public_api(self) -> None:
		namespace: dict = {}

		exec("from data_smith import *", namespace)

		for name in data_smith.__all__:
			assert name in namespace
