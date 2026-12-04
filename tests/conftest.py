"""Shared fixtures.

Every test works inside pytest's ``tmp_path``; nothing touches the repo.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from data_smith.paths.project_paths import ENV_DATA_DIR, ENV_PROJECT_ROOT


@pytest.fixture(autouse=True)
def _isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
	"""Keep a developer's DATA_SMITH_* variables from leaking into tests."""
	monkeypatch.delenv(ENV_PROJECT_ROOT, raising=False)
	monkeypatch.delenv(ENV_DATA_DIR, raising=False)


@pytest.fixture
def project(tmp_path: Path) -> Path:
	"""A minimal consuming project: a directory with a ``pyproject.toml``."""
	root = tmp_path / "my-project"
	root.mkdir()
	(root / "pyproject.toml").write_text(
		'[project]\nname = "my-project"\n', encoding="utf-8"
	)
	return root.resolve()
