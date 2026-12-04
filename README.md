# DataSmith

A modular, general-purpose Python framework for managing datasets in machine learning and data science projects.

DataSmith provides the reusable infrastructure that notebooks and project code otherwise repeat: where a dataset's files live, how they are read and written, and what a dataset has to implement. It does not contain any datasets. A project that uses DataSmith defines its own dataset classes, inherits from `DatasetManager`, and keeps all of its domain-specific logic.

## Goals

DataSmith aims to be a small, dependable infrastructure library, not a pipeline framework.

Capabilities include:

- Dataset and project path management, with project-root discovery that never depends on the working directory.
- Reading and writing CSV, Excel, Parquet, JSON, and Pickle files through one interface.
- Atomic writes that cannot leave a half-written file behind.
- Append mode for results that are expensive to produce.
- Caching of expensive processing steps.
- A dataset base class with optional hooks that datasets implement only when they support them.

Planned capabilities include:

- Model persistence (Joblib and Pickle).
- Figure saving.
- Downloading source files.
- Logging configuration.
- DataFrame inspection utilities.

## Defining a Dataset

A project defines its datasets by subclassing `DatasetManager`:

```python
from data_smith import DatasetManager


class Mushroom(DatasetManager):
	dataset_name = "Mushroom"

	def load_training_data(self):
		return self.load_file("training.csv", area="raw")

	def load_testing_data(self):
		return self.load_file("testing.csv", area="raw")
```

The project then creates its instances and exposes them however it likes, for example in its own `datasets/__init__.py`:

```python
mushroom = Mushroom()
```

Creating an instance does no work. The project root is discovered, and directories are created, only when a path is needed or a file is written. A notebook can use the dataset directly:

```python
from my_project import datasets

training = datasets.mushroom.load_training_data()
datasets.mushroom.save_file(features, "features.parquet")
datasets.mushroom.save_file(scores, "scores.csv", area="results", append=True)
```

DataSmith has no registry and needs no registration: it never learns which datasets exist.

### Identity and Configuration

A dataset's name is the name of its directory under the project's data directory. It comes from the `dataset_name` constructor argument, then the `dataset_name` class attribute, then the class name. The bare `DatasetManager` class has no default, so it needs the argument. The name must be a single valid directory name.

Class attributes configure a dataset:

| Attribute | Description | Default |
|---|---|---|
| `dataset_name` | The dataset's directory name. | The class name. |
| `layout` | Sub-directory names that replace the defaults, such as `{"raw": "source"}`. | `raw`, `processed`, `artifacts`, `models`, `results`, `figures` |
| `markers` | File names that identify a project root. | `("pyproject.toml",)` |

The constructor takes `dataset_name`, `project_root` and `data_dir`, all optional and keyword-only.

### Optional Hooks

`download_dataset()`, `load_data()`, `load_training_data()` and `load_testing_data()` are defined on the base class but are not abstract. Each raises `NotImplementedError` until a dataset overrides it, so a dataset implements only what it supports and is never forced into a training/testing shape:

```text
NotImplementedError: Mushroom does not implement load_data(). Override it in the dataset class if this dataset supports it.
```

`supports("load_training_data")` reports whether a dataset overrides a hook. The hooks accept any arguments, so a dataset chooses its own signatures.

### Paths

```python
mushroom.project.root    # the consuming project's root
mushroom.paths.root      # data/Mushroom
mushroom.paths.raw       # data/Mushroom/raw
mushroom.path("results", "experiment_1", "metrics.json")
```

`paths` has `raw`, `processed`, `artifacts`, `models`, `results` and `figures`. Accessing a path never creates it, and paths that would leave the dataset directory, such as `../outside`, are rejected.

## Project Root Discovery

DataSmith never uses its own location to find the project, so an installed copy in `site-packages` cannot be mistaken for the project. The root comes from the first of these that applies:

1. The `project_root` argument.
2. The `DATA_SMITH_PROJECT_ROOT` environment variable.
3. An upward search from the file that defines the dataset class.
4. An upward search from the working directory.

The search looks for `pyproject.toml`. A `pyproject.toml` with a `[tool.data_smith]` table outranks a nearer plain one, which settles nested projects. If steps 3 and 4 find different projects, or none is found, DataSmith raises `ProjectRootError` and says how to fix it. It never guesses and never writes to an unexpected location.

The data directory is `<root>/data` unless it is set, in order of priority, by the `data_dir` argument, the `DATA_SMITH_DATA_DIR` environment variable, or `data_dir` in `[tool.data_smith]`:

```toml
[tool.data_smith]
data_dir = "datasets"
```

## Files and Formats

`save_file()`, `load_file()`, `file_exists()` and `load_or_build()` work on any dataset. They are named differently from the hooks so a dataset can define `load_data()` however it likes.

```python
mushroom.save_file(frame, "features.parquet")                   # processed/ by default
mushroom.load_file("mushrooms.xlsx", area="raw", header=1)     # raw/ by default
mushroom.file_exists("features.parquet")
features = mushroom.load_or_build("features.parquet", lambda: compute(raw))
```

The format comes from the file extension, or from `fmt=`:

| Format | Extensions | Install | Append |
|---|---|---|---|
| CSV | `.csv` | Included | Yes |
| Excel | `.xlsx` | `data-smith[excel]` | No |
| Parquet | `.parquet`, `.pq` | `data-smith[parquet]` | Yes |
| JSON | `.json` | Included | Yes |
| Pickle | `.pkl`, `.pickle` | Included | No |

Extra keyword arguments go to the underlying library (`pandas.read_csv`, `pandas.DataFrame.to_parquet`, and so on). CSV and Excel files are written without the index unless `index=True`.

Without extras, a format that needs one raises `MissingDependencyError` with the command that installs it.

### Atomic Writes

Every write goes to a temporary file in the destination directory and is renamed into place only when it succeeded. A failed write leaves the original file untouched and no temporary files behind. The same machinery is available as `data_smith.storage.atomic_path`.

### Overwriting and Appending

An existing file is never overwritten unless `overwrite=True` is given. `append=True` adds the rows of a DataFrame to an existing file, or creates it, which suits results that are expensive to produce:

```python
for model in models:
	scores = evaluate(model)
	mushroom.save_file(scores, "scores.csv", area="results", append=True)
```

The columns must match the existing file exactly, otherwise nothing is written. Appending is atomic as well: the existing file is copied into the temporary file first, so an append costs time proportional to the size of the file. Writers are assumed to be single-process, and there is no locking between processes.

Pickle files can run arbitrary code when loaded. Only load pickles that you trust.

### Exceptions

| Exception | Raised when |
|---|---|
| `ProjectRootError` | The project root cannot be determined unambiguously. |
| `ConfigurationError` | A dataset name, layout or setting is invalid. |
| `UnsupportedFormatError` | A format is unknown, or does not support the operation. |
| `MissingDependencyError` | A format needs an optional dependency that is not installed. |
| `SerializationError` | A file cannot be written or read, or the columns differ on append. |

All of them derive from `DataSmithError`. DataSmith raises `FileNotFoundError` and `FileExistsError` for missing files and refused overwrites.

## Project Structure

```text
data-smith/
├── pyproject.toml
├── README.md
├── LICENSE
│
├── src/
│   └── data_smith/
│       ├── __init__.py
│       ├── exceptions.py
│       │
│       ├── base/
│       │   ├── __init__.py
│       │   └── dataset_manager.py
│       │
│       ├── paths/
│       │   ├── __init__.py
│       │   └── project_paths.py
│       │
│       └── storage/
│           ├── __init__.py
│           └── data.py
│
├── tests/
│
└── examples/
    ├── bitmix/
    │   ├── pyproject.toml
    │   ├── README.md
    │   └── src/
    │       └── bitmix/
    │
    └── mnist/
        ├── pyproject.toml
        ├── README.md
        └── src/
            └── mnist/
```

## Requirements

- Python 3.11+
- pandas
- joblib

## Installation

From the project root:

```bash
pip install -e ".[test]"
pip install -e ./examples/bitmix
pip install -e ./examples/mnist
```

In another project, install DataSmith as a dependency from a checkout:

```bash
pip install -e /path/to/data-smith
```

Once the package is published to an index, `pip install data-smith` works as well.

Optional dependencies are installed as extras:

```bash
pip install "data-smith[excel]"      # Excel files
pip install "data-smith[parquet]"    # Parquet files
```

The `test` extra installs pytest, the Excel library, and SciPy. Parquet is optional: add the `parquet` extra (`pip install -e ".[test,parquet]"`) to run the Parquet tests; CI does this.

## Examples

Examples are maintained independently from the core package.

Each example is a separate consuming project, with its own directory, dependencies, and installation instructions. It defines its own dataset classes and uses DataSmith as an installed dependency.

Available examples:

- [BitMix](examples/bitmix/): a generated dataset, with split loaders and results files.
- [MNIST](examples/mnist/): a downloaded dataset, fetched in one format and loaded from another.

## Testing

Run the test suite with:

```bash
pytest
```

The tests for the examples are part of this suite. Tests that need Parquet are skipped when `pyarrow` is not installed.

## Development Philosophy

Development priorities:

1. A strict boundary between the framework and the projects that use it.
2. Minimal boilerplate and sensible defaults.
3. Explicit behavior, with no hidden global state and no filesystem side effects on import.
4. Data safety: nothing is overwritten silently, and writes are atomic.
5. Clear errors that say how to fix the problem.
6. Testability.

DataSmith is infrastructure for managing datasets, not a pipeline or experiment-tracking framework.

## License

DataSmith is distributed under the [MIT License](LICENSE).

