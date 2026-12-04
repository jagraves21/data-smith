import pytest

from data_smith import exceptions
from data_smith.exceptions import (
	ConfigurationError,
	DataSmithError,
	DownloadError,
	MissingDependencyError,
	ModelLoadError,
	ProjectRootError,
	SerializationError,
	UnsupportedFormatError,
)


ALL_ERRORS = [
	ProjectRootError,
	ConfigurationError,
	UnsupportedFormatError,
	MissingDependencyError,
	SerializationError,
	ModelLoadError,
	DownloadError,
]


class TestExceptionHierarchy:
	@pytest.mark.parametrize("error", ALL_ERRORS)
	def test_every_error_derives_from_the_base_error(
		self, error: type[Exception]
	) -> None:
		assert issubclass(error, DataSmithError)

	def test_base_error_is_a_plain_exception(self) -> None:
		assert issubclass(DataSmithError, Exception)
		assert not issubclass(
			DataSmithError, (ValueError, OSError, ImportError)
		)

	@pytest.mark.parametrize(
		"error", [ConfigurationError, UnsupportedFormatError]
	)
	def test_invalid_input_errors_are_also_value_errors(
		self, error: type[Exception]
	) -> None:
		assert issubclass(error, ValueError)

	def test_missing_dependency_is_also_an_import_error(self) -> None:
		assert issubclass(MissingDependencyError, ImportError)

	def test_model_load_error_is_a_serialization_error(self) -> None:
		assert issubclass(ModelLoadError, SerializationError)

	def test_exceptions_module_defines_nothing_unlisted(self) -> None:
		defined = {
			name
			for name, value in vars(exceptions).items()
			if isinstance(value, type) and issubclass(value, DataSmithError)
		}

		assert defined == {
			error.__name__ for error in [*ALL_ERRORS, DataSmithError]
		}


class TestCatching:
	@pytest.mark.parametrize("error", ALL_ERRORS)
	def test_can_be_caught_as_the_base_error_and_keeps_its_message(
		self, error: type[Exception]
	) -> None:
		with pytest.raises(DataSmithError, match="the message"):
			raise error("the message")

	def test_configuration_error_is_caught_by_except_value_error(self) -> None:
		with pytest.raises(ValueError):
			raise ConfigurationError("bad value")

	def test_missing_dependency_is_caught_by_except_import_error(self) -> None:
		with pytest.raises(ImportError):
			raise MissingDependencyError("not installed")
