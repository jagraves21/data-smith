import pytest

import data_smith.storage as storage
from data_smith.storage import data


EXPECTED_EXPORTS = {
	"atomic_path": data,
	"infer_format": data,
	"read_data": data,
	"supported_formats": data,
	"write_data": data,
}


class TestStoragePackageExports:
	def test_all_declares_expected_public_names(self) -> None:
		assert set(storage.__all__) == set(EXPECTED_EXPORTS)

	def test_all_contains_no_duplicates(self) -> None:
		assert len(storage.__all__) == len(set(storage.__all__))

	@pytest.mark.parametrize("name", sorted(EXPECTED_EXPORTS))
	def test_exports_object_from_defining_module(self, name: str) -> None:
		defining_module = EXPECTED_EXPORTS[name]

		assert getattr(storage, name) is getattr(defining_module, name)
