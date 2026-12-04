import pytest

import data_smith.base as base
from data_smith.base import dataset_manager


EXPECTED_EXPORTS = {
	"DatasetManager": dataset_manager,
}


class TestBasePackageExports:
	def test_all_declares_expected_public_names(self) -> None:
		assert set(base.__all__) == set(EXPECTED_EXPORTS)

	def test_all_contains_no_duplicates(self) -> None:
		assert len(base.__all__) == len(set(base.__all__))

	@pytest.mark.parametrize("name", sorted(EXPECTED_EXPORTS))
	def test_exports_object_from_defining_module(self, name: str) -> None:
		defining_module = EXPECTED_EXPORTS[name]

		assert getattr(base, name) is getattr(defining_module, name)
