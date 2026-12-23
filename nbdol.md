> built 2026-12-23 20:23 UTC from edee681 (main) · nbdol 0.0.3. Details: build_info.json

# index.html.md

# nbdol - Notebook Data Object Layer

Pythonic interface for Jupyter notebook manipulation using standard Python protocols (Mapping, Sequence, Iterable).

## Overview

`nbdol` provides a composable, functional approach to creating and modifying Jupyter notebooks. It uses built-in Python protocols to make notebook manipulation feel natural and intuitive.

### Key Features

- **List-like Notebook interface**: Notebooks behave as `MutableSequence` of cells
- **Dict-like file storage**: Manage notebook files using `MutableMapping` interface
- **Template system**: Composable cell generators using `Mapping` protocol
- **Integration ready**: Designed for use with cosmodata and cosmograph
- **Type-safe**: Proper type hints throughout
- **Built on nbformat**: Leverages the standard Jupyter notebook format library

## Installation

```bash
pip install nbdol
```

## Quick Start

### Create a Simple Notebook

```python
from nbdol import Notebook

# Create notebook
nb = Notebook()
nb.append_markdown("# My Analysis")
nb.append_code("import pandas as pd")
nb.append_code("df = pd.read_csv('data.csv')")

# Access like a list
print(f"Number of cells: {len(nb)}")
print(f"First cell: {nb[0]['source']}")

# Save
nb.save("analysis.ipynb")
```

### Manage Notebooks as Files

```python
from nbdol import NotebookStore

# Dict-like interface to notebook directory
store = NotebookStore("notebooks/")

# Save notebooks
store["analysis"] = nb  # Creates notebooks/analysis.ipynb

# Load notebooks
nb = store["analysis"]

# List notebooks
print(list(store))  # ['analysis', 'exploration', ...]

# Check existence
if "analysis" in store:
    print("Found it!")

# Delete
del store["old_notebook"]
```

### Generate from Metadata

```python
from nbdol import populate_notebook

# Metadata dict (e.g., from cosmodata)
metadata = {
    "title": "Bitcoin Analysis",
    "description": "BTC price history",
    "src": "https://example.com/bitcoin.parquet",
    "target_filename": "bitcoin.parquet",
}

# Generate notebook with templates
nb = populate_notebook(
    metadata,
    template_sequence=["intro", "setup", "load", "explore"],
    n_viz_cells=5,
    output_path="bitcoin.ipynb",
)
```

## Core Components

### Notebook (MutableSequence)

Acts like a list of cells with convenience methods:

```python
nb = Notebook()

# Add cells
nb.append_markdown("# Title")
nb.append_code("x = 42")

# List operations
nb.insert(1, markdown_cell("## Section"))
del nb[0]
cell = nb[2]
nb[3] = new_cell

# Iterate
for cell in nb:
    print(cell["cell_type"])

# Slice
first_five = nb[:5]

# Length
print(len(nb))
```

### NotebookStore (MutableMapping)

Manage notebooks in a directory using dict syntax:

```python
store = NotebookStore("notebooks/")

# Dict operations
store["name"] = notebook  # Save
nb = store["name"]  # Load
del store["name"]  # Delete
"name" in store  # Check existence
list(store)  # List all keys
len(store)  # Count notebooks

# Iteration
for key in store:
    nb = store[key]
    # process notebook
```

### CellTemplates (Mapping)

Registry of template functions:

```python
from nbdol import CellTemplates
import nbformat

templates = CellTemplates()


# Define template
def my_template(meta):
    yield nbformat.v4.new_markdown_cell(f"# {meta['title']}")
    yield nbformat.v4.new_code_cell("import pandas as pd")


# Register
templates.register("intro", my_template)

# Use in notebook
nb.extend_from_template(templates["intro"], {"title": "Test"})
```

## Integration with cosmodata

```python
from cosmodata import metas
from nbdol import NotebookStore, populate_notebook

# Create store
store = NotebookStore("cosmo_notebooks/notebooks/")

# Generate notebooks for datasets
for dataset_key in ["bitcoin", "weather", "covid"]:
    meta = metas[dataset_key]

    nb = populate_notebook(
        meta, template_sequence=["intro", "setup", "load", "explore"], n_viz_cells=5
    )

    # Add custom sections
    nb.append_markdown("## Custom Analysis")
    nb.append_code("# Your code here")

    # Save
    store[dataset_key] = nb
```

## Advanced Usage

### Custom Templates

```python
from nbdol import CellTemplates, Notebook
import nbformat

templates = CellTemplates()


@templates.register("custom_intro")
def custom_intro_template(meta):
    """Custom introduction with author info."""
    yield nbformat.v4.new_markdown_cell(f"# {meta['title']}")
    yield nbformat.v4.new_markdown_cell(f"*By {meta['author']}*")
    yield nbformat.v4.new_markdown_cell(f"**Date:** {meta['date']}")

    if "description" in meta:
        yield nbformat.v4.new_markdown_cell(f"## Overview\n\n{meta['description']}")


# Use template
nb = Notebook()
nb.extend_from_template(
    templates["custom_intro"],
    {"title": "Analysis", "author": "Jane Doe", "date": "2024-01-01"},
)
```

### Batch Operations

```python
# Add section to multiple notebooks
store = NotebookStore("notebooks/")

for key in store:
    nb = store[key]
    nb.append_markdown("## New Section")
    nb.append_code("# New code")
    store[key] = nb  # Save changes
```

### Modify Existing Notebooks

```python
# Load existing
nb = Notebook.from_file("existing.ipynb")

# Modify
nb[0]["source"] = "# Updated Title"
nb.insert(2, nbformat.v4.new_markdown_cell("## New Section"))
nb.append_code("# Additional code")

# Save
nb.save()  # Saves to original path
```

## Design Philosophy

`nbdol` follows these principles:

1. **Use built-in protocols**: Leverage `MutableSequence`, `MutableMapping`, etc.
2. **Composability**: Mix and match functions and classes
3. **Type safety**: Proper type hints throughout
4. **Minimal abstraction**: Thin wrappers over nbformat
5. **Discoverability**: Standard Python patterns feel natural

## API Reference

### Notebook

```python
class Notebook(MutableSequence):
    def __init__(self, cells=None, *, path=None)
    def append_markdown(self, content: str) -> None
    def append_code(self, code: str) -> None
    def extend_from_template(self, template_func, metadata: dict) -> None
    @classmethod
    def from_file(cls, path) -> 'Notebook'
    def save(self, path=None) -> None
    def to_dict(self) -> dict
    
    @property
    def cells -> list
    @property
    def metadata -> dict
```

### NotebookStore

```python
class NotebookStore(MutableMapping):
    def __init__(self, root_path='.', *, extension='.ipynb')
    # Implements: __getitem__, __setitem__, __delitem__, 
    #             __iter__, __len__, __contains__
```

### CellTemplates

```python
class CellTemplates(Mapping):
    def __init__(self)
    def register(self, name: str, template_func: Callable) -> None
    # Implements: __getitem__, __iter__, __len__
```

### Utility Functions

```python
def notebook_from_metadata(
    metadata: dict,
    *,
    templates=None,
    template_sequence=None
) -> Notebook

def populate_notebook(
    metadata: Mapping,
    *,
    template_sequence=('intro', 'setup', 'load', 'explore'),
    templates=None,
    output_path=None,
    n_viz_cells=0
) -> Notebook

def markdown_cell(content: str) -> dict
def code_cell(code: str) -> dict
```

## Default Templates

The library includes default templates for data analysis notebooks:

- **`intro`**: Dataset title, description, source info
- **`setup`**: Data parameters, package installation, imports
- **`load`**: Data loading code (cosmodata integration)
- **`explore`**: Data exploration/inspection code

These work with metadata dicts from cosmodata.

## Requirements

- Python 3.10+
- nbformat >= 5.0.0

## License

MIT

## Contributing

Contributions welcome! Please ensure:

- Code follows PEP 8
- All functions have docstrings with examples
- Tests pass
- Type hints are used


# api.html.md

# API reference

| [`nbdol`](_autosummary/nbdol.html.md#module-nbdol)   | Notebook Data Object Layer - Pythonic interface for Jupyter notebook manipulation.   |
|-----------------------------------------------------------------------|--------------------------------------------------------------------------------------|


# _autosummary/nbdol.html.md

# nbdol

Notebook Data Object Layer - Pythonic interface for Jupyter notebook manipulation.

This module provides a composable, functional approach to creating and modifying
Jupyter notebooks using standard Python protocols (Mapping, Sequence, Iterable).

### Examples

```pycon
>>> from nbdol import Notebook
>>> nb = Notebook()
>>> nb.append_markdown("# Analysis")
>>> nb.append_code("import pandas as pd")
>>> len(nb)
2
```

### Functions

| [`notebook_from_metadata`](_autosummary/nbdol.html.md#nbdol.notebook_from_metadata)(metadata, \*[, ...])   | Create notebook from metadata dict using template sequence.             |
|------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------|
| [`populate_notebook`](_autosummary/nbdol.html.md#nbdol.populate_notebook)(metadata, \*[, ...])        | Higher-level function to create and optionally save populated notebook. |
| [`markdown_cell`](_autosummary/nbdol.html.md#nbdol.markdown_cell)(content)                        | Create a markdown cell dict.                                            |
| [`code_cell`](_autosummary/nbdol.html.md#nbdol.code_cell)(code)                               | Create a code cell dict.                                                |

### Classes

| [`Notebook`](_autosummary/nbdol.html.md#nbdol.Notebook)([cells, path])               | A Jupyter notebook represented as a mutable sequence of cells.   |
|----------------------------------------------------------------------------------------|------------------------------------------------------------------|
| [`NotebookStore`](_autosummary/nbdol.html.md#nbdol.NotebookStore)([root_path, extension]) | File-based notebook storage with dict-like interface.            |
| [`CellTemplates`](_autosummary/nbdol.html.md#nbdol.CellTemplates)()                       | Registry of cell template generators.                            |

### *class* nbdol.CellTemplates

Bases: [`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)

Registry of cell template generators.

Templates are functions that take metadata and yield cell dicts.

### Examples

```pycon
>>> templates = CellTemplates()
>>> def my_template(meta):
...     yield nbformat.v4.new_markdown_cell(f"# {meta['title']}")
>>> templates.register('intro', my_template)
>>> cells = list(templates['intro']({'title': 'Test'}))
```

#### register(name, template_func)

Register a template function.

* **Parameters:**
  * **name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Name for the template
  * **template_func** ([`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)) – Function that takes metadata and yields cells
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### Examples

```pycon
>>> templates = CellTemplates()
>>> templates.register('intro', lambda m: [])
```

### *class* nbdol.Notebook(cells=None, `*`, path=None)

Bases: [`MutableSequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableSequence)

A Jupyter notebook represented as a mutable sequence of cells.

Wraps nbformat.NotebookNode and provides a list-like interface to cells.

### Examples

```pycon
>>> nb = Notebook()
>>> nb.append_markdown("# Title")
>>> nb.append_code("x = 42")
>>> len(nb)
2
```

#### append_code(code)

Append a code cell.

### Examples

```pycon
>>> nb = Notebook()
>>> nb.append_code("x = 42")
>>> nb[-1]['cell_type']
'code'
```

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### append_markdown(content)

Append a markdown cell.

### Examples

```pycon
>>> nb = Notebook()
>>> nb.append_markdown("# Title")
>>> nb[-1]['cell_type']
'markdown'
```

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *property* cells *: [list](https://docs.python.org/3/builtins/stdtypes.html#list)*

Direct access to cells list (for advanced usage).

#### extend_from_template(template_func, metadata)

Add cells from a template function using metadata.

* **Parameters:**
  * **template_func** ([`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)], [`Iterator`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterator)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]]) – Function that takes metadata and yields cell dicts
  * **metadata** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Metadata to pass to template function
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### Examples

```pycon
>>> def my_template(meta):
...     yield nbformat.v4.new_markdown_cell(f"# {meta['title']}")
>>> nb = Notebook()
>>> nb.extend_from_template(my_template, {'title': 'Test'})
>>> len(nb)
1
```

#### *classmethod* from_file(path)

Load notebook from file.

### Examples

```pycon
>>> nb = Notebook.from_file('analysis.ipynb')
```

* **Return type:**
  [`Notebook`](_autosummary/nbdol.base.html.md#nbdol.base.Notebook)

#### insert(index, value)

Insert cell at index.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *property* metadata *: [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)*

Access notebook metadata.

#### save(path=None)

Save notebook to file.

* **Parameters:**
  **path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Path to save to. If None, uses self._path from loading/previous save.
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### Examples

```pycon
>>> nb = Notebook()
>>> nb.append_markdown("# Test")
>>> nb.save('output.ipynb')
```

#### to_dict()

Export as notebook JSON structure.

### Examples

```pycon
>>> nb = Notebook()
>>> d = nb.to_dict()
>>> d['nbformat']
4
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### *class* nbdol.NotebookStore(root_path='.', `*`, extension='.ipynb')

Bases: [`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)

File-based notebook storage with dict-like interface.

Provides a mapping abstraction over a directory of notebook files.

### Examples

```pycon
>>> store = NotebookStore('notebooks/')
>>> nb = Notebook()
>>> store['analysis'] = nb
>>> 'analysis' in store
True
```

### nbdol.code_cell(code)

Create a code cell dict.

### Examples

```pycon
>>> cell = code_cell("x = 42")
>>> cell['cell_type']
'code'
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### nbdol.markdown_cell(content)

Create a markdown cell dict.

### Examples

```pycon
>>> cell = markdown_cell("# Title")
>>> cell['cell_type']
'markdown'
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### nbdol.notebook_from_metadata(metadata, `*`, templates=None, template_sequence=None)

Create notebook from metadata dict using template sequence.

* **Parameters:**
  * **metadata** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Metadata dict with notebook parameters
  * **templates** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`CellTemplates`](_autosummary/nbdol.base.html.md#nbdol.base.CellTemplates)]) – CellTemplates instance to use. If None, uses default templates.
  * **template_sequence** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – Sequence of template names to apply
* **Return type:**
  [`Notebook`](_autosummary/nbdol.base.html.md#nbdol.base.Notebook)
* **Returns:**
  Populated Notebook instance

### Examples

```pycon
>>> nb = notebook_from_metadata(
...     {'title': 'Bitcoin', 'src': 'http://...'},
...     template_sequence=['intro', 'setup']
... )
```

### nbdol.populate_notebook(metadata, `*`, template_sequence=('intro', 'setup', 'load', 'explore'), templates=None, output_path=None, n_viz_cells=0)

Higher-level function to create and optionally save populated notebook.

* **Parameters:**
  * **metadata** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)) – Metadata mapping with notebook parameters
  * **template_sequence** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Sequence of template names to apply
  * **templates** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`CellTemplates`](_autosummary/nbdol.base.html.md#nbdol.base.CellTemplates)]) – CellTemplates instance to use
  * **output_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Optional path to save notebook
  * **n_viz_cells** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of empty visualization cells to add at end
* **Return type:**
  [`Notebook`](_autosummary/nbdol.base.html.md#nbdol.base.Notebook)
* **Returns:**
  Populated Notebook instance

### Examples

```pycon
>>> nb = populate_notebook(
...     {'title': 'Bitcoin'},
...     output_path='bitcoin.ipynb'
... )
```

### Modules

| [`base`](_autosummary/nbdol.base.html.md#module-nbdol.base)                       | Base classes for notebook manipulation using built-in protocols.   |
|-----------------------------------------------------------------------------------------------|--------------------------------------------------------------------|
| [`nbdol_migration`](_autosummary/nbdol.nbdol_migration.html.md#module-nbdol.nbdol_migration) | Example of migrating from old notebook_gen.py to nbdol.            |
| [`tools`](_autosummary/nbdol.tools.html.md#module-nbdol.tools)                     | Utility helpers built on top of nbdol primitives.                  |
| [`util`](_autosummary/nbdol.util.html.md#module-nbdol.util)                       | Utility functions for notebook generation and manipulation.        |


# _autosummary/nbdol.base.html.md

# nbdol.base

Base classes for notebook manipulation using built-in protocols.

This module provides the core abstractions for working with Jupyter notebooks
as native Python data structures.

### Functions

| [`code_cell`](_autosummary/nbdol.base.html.md#nbdol.base.code_cell)(code)                             | Create a code cell dict.                                                |
|----------------------------------------------------------------------------------------------|-------------------------------------------------------------------------|
| [`create_notebook`](_autosummary/nbdol.base.html.md#nbdol.base.create_notebook)(metadata, \*[, ...])        | Higher-level function to create and optionally save populated notebook. |
| [`markdown_cell`](_autosummary/nbdol.base.html.md#nbdol.base.markdown_cell)(content)                      | Create a markdown cell dict.                                            |
| [`notebook_from_metadata`](_autosummary/nbdol.base.html.md#nbdol.base.notebook_from_metadata)(metadata, \*[, ...]) | Create notebook from metadata dict using template sequence.             |
| [`populate_notebook`](_autosummary/nbdol.base.html.md#nbdol.base.populate_notebook)(metadata, \*[, ...])      | Higher-level function to create and optionally save populated notebook. |

### Classes

| [`CellTemplates`](_autosummary/nbdol.base.html.md#nbdol.base.CellTemplates)()                       | Registry of cell template generators.                          |
|----------------------------------------------------------------------------------------|----------------------------------------------------------------|
| [`Notebook`](_autosummary/nbdol.base.html.md#nbdol.base.Notebook)([cells, path])               | A Jupyter notebook represented as a mutable sequence of cells. |
| [`NotebookStore`](_autosummary/nbdol.base.html.md#nbdol.base.NotebookStore)([root_path, extension]) | File-based notebook storage with dict-like interface.          |

### *class* nbdol.base.CellTemplates

Bases: [`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)

Registry of cell template generators.

Templates are functions that take metadata and yield cell dicts.

### Examples

```pycon
>>> templates = CellTemplates()
>>> def my_template(meta):
...     yield nbformat.v4.new_markdown_cell(f"# {meta['title']}")
>>> templates.register('intro', my_template)
>>> cells = list(templates['intro']({'title': 'Test'}))
```

#### register(name, template_func)

Register a template function.

* **Parameters:**
  * **name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Name for the template
  * **template_func** ([`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)) – Function that takes metadata and yields cells
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### Examples

```pycon
>>> templates = CellTemplates()
>>> templates.register('intro', lambda m: [])
```

### *class* nbdol.base.Notebook(cells=None, `*`, path=None)

Bases: [`MutableSequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableSequence)

A Jupyter notebook represented as a mutable sequence of cells.

Wraps nbformat.NotebookNode and provides a list-like interface to cells.

### Examples

```pycon
>>> nb = Notebook()
>>> nb.append_markdown("# Title")
>>> nb.append_code("x = 42")
>>> len(nb)
2
```

#### append_code(code)

Append a code cell.

### Examples

```pycon
>>> nb = Notebook()
>>> nb.append_code("x = 42")
>>> nb[-1]['cell_type']
'code'
```

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### append_markdown(content)

Append a markdown cell.

### Examples

```pycon
>>> nb = Notebook()
>>> nb.append_markdown("# Title")
>>> nb[-1]['cell_type']
'markdown'
```

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *property* cells *: [list](https://docs.python.org/3/builtins/stdtypes.html#list)*

Direct access to cells list (for advanced usage).

#### extend_from_template(template_func, metadata)

Add cells from a template function using metadata.

* **Parameters:**
  * **template_func** ([`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)], [`Iterator`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterator)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]]) – Function that takes metadata and yields cell dicts
  * **metadata** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Metadata to pass to template function
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### Examples

```pycon
>>> def my_template(meta):
...     yield nbformat.v4.new_markdown_cell(f"# {meta['title']}")
>>> nb = Notebook()
>>> nb.extend_from_template(my_template, {'title': 'Test'})
>>> len(nb)
1
```

#### *classmethod* from_file(path)

Load notebook from file.

### Examples

```pycon
>>> nb = Notebook.from_file('analysis.ipynb')
```

* **Return type:**
  [`Notebook`](_autosummary/nbdol.base.html.md#nbdol.base.Notebook)

#### insert(index, value)

Insert cell at index.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

#### *property* metadata *: [dict](https://docs.python.org/3/builtins/stdtypes.html#dict)*

Access notebook metadata.

#### save(path=None)

Save notebook to file.

* **Parameters:**
  **path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Path to save to. If None, uses self._path from loading/previous save.
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### Examples

```pycon
>>> nb = Notebook()
>>> nb.append_markdown("# Test")
>>> nb.save('output.ipynb')
```

#### to_dict()

Export as notebook JSON structure.

### Examples

```pycon
>>> nb = Notebook()
>>> d = nb.to_dict()
>>> d['nbformat']
4
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### *class* nbdol.base.NotebookStore(root_path='.', `*`, extension='.ipynb')

Bases: [`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)

File-based notebook storage with dict-like interface.

Provides a mapping abstraction over a directory of notebook files.

### Examples

```pycon
>>> store = NotebookStore('notebooks/')
>>> nb = Notebook()
>>> store['analysis'] = nb
>>> 'analysis' in store
True
```

### nbdol.base.code_cell(code)

Create a code cell dict.

### Examples

```pycon
>>> cell = code_cell("x = 42")
>>> cell['cell_type']
'code'
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### nbdol.base.create_notebook(metadata, `*`, template_sequence=('intro', 'setup', 'load', 'explore'), templates=None, output_path=None, n_viz_cells=0)

Higher-level function to create and optionally save populated notebook.

* **Parameters:**
  * **metadata** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)) – Metadata mapping with notebook parameters
  * **template_sequence** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Sequence of template names to apply
  * **templates** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`CellTemplates`](_autosummary/nbdol.base.html.md#nbdol.base.CellTemplates)]) – CellTemplates instance to use
  * **output_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Optional path to save notebook
  * **n_viz_cells** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of empty visualization cells to add at end
* **Return type:**
  [`Notebook`](_autosummary/nbdol.base.html.md#nbdol.base.Notebook)
* **Returns:**
  Populated Notebook instance

### Examples

```pycon
>>> nb = populate_notebook(
...     {'title': 'Bitcoin'},
...     output_path='bitcoin.ipynb'
... )
```

### nbdol.base.markdown_cell(content)

Create a markdown cell dict.

### Examples

```pycon
>>> cell = markdown_cell("# Title")
>>> cell['cell_type']
'markdown'
```

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### nbdol.base.notebook_from_metadata(metadata, `*`, templates=None, template_sequence=None)

Create notebook from metadata dict using template sequence.

* **Parameters:**
  * **metadata** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)) – Metadata dict with notebook parameters
  * **templates** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`CellTemplates`](_autosummary/nbdol.base.html.md#nbdol.base.CellTemplates)]) – CellTemplates instance to use. If None, uses default templates.
  * **template_sequence** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – Sequence of template names to apply
* **Return type:**
  [`Notebook`](_autosummary/nbdol.base.html.md#nbdol.base.Notebook)
* **Returns:**
  Populated Notebook instance

### Examples

```pycon
>>> nb = notebook_from_metadata(
...     {'title': 'Bitcoin', 'src': 'http://...'},
...     template_sequence=['intro', 'setup']
... )
```

### nbdol.base.populate_notebook(metadata, `*`, template_sequence=('intro', 'setup', 'load', 'explore'), templates=None, output_path=None, n_viz_cells=0)

Higher-level function to create and optionally save populated notebook.

* **Parameters:**
  * **metadata** ([`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)) – Metadata mapping with notebook parameters
  * **template_sequence** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Sequence of template names to apply
  * **templates** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`CellTemplates`](_autosummary/nbdol.base.html.md#nbdol.base.CellTemplates)]) – CellTemplates instance to use
  * **output_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Optional path to save notebook
  * **n_viz_cells** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of empty visualization cells to add at end
* **Return type:**
  [`Notebook`](_autosummary/nbdol.base.html.md#nbdol.base.Notebook)
* **Returns:**
  Populated Notebook instance

### Examples

```pycon
>>> nb = populate_notebook(
...     {'title': 'Bitcoin'},
...     output_path='bitcoin.ipynb'
... )
```


# _autosummary/nbdol.nbdol_migration.html.md

# nbdol.nbdol_migration

Example of migrating from old notebook_gen.py to nbdol.

This shows how to refactor the original NotebookParams-based approach
to use the new nbdol module with built-in protocols.

### Functions

| [`add_section_to_existing_notebooks`](_autosummary/nbdol.nbdol_migration.html.md#nbdol.nbdol_migration.add_section_to_existing_notebooks)(store, ...)     | Add a new section to existing notebooks in a store.      |
|----------------------------------------------------------------------------------------------------|----------------------------------------------------------|
| [`create_custom_analysis_notebook`](_autosummary/nbdol.nbdol_migration.html.md#nbdol.nbdol_migration.create_custom_analysis_notebook)(dataset_key, ...) | Create notebook with custom analysis section.            |
| [`create_notebook`](_autosummary/nbdol.nbdol_migration.html.md#nbdol.nbdol_migration.create_notebook)(metadata, \*[, output_path, ...]) | Generate a Jupyter notebook from metadata using nbdol.   |
| [`generate_notebooks_from_cosmodata`](_autosummary/nbdol.nbdol_migration.html.md#nbdol.nbdol_migration.generate_notebooks_from_cosmodata)(metas, \*)      | Generate notebooks for multiple datasets from cosmodata. |

### nbdol.nbdol_migration.add_section_to_existing_notebooks(store, section_title, section_code, `*`, notebook_keys=None)

Add a new section to existing notebooks in a store.

* **Parameters:**
  * **store** ([`NotebookStore`](_autosummary/nbdol.base.html.md#nbdol.base.NotebookStore)) – NotebookStore instance
  * **section_title** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Title for the new section
  * **section_code** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Code to add in the new section
  * **notebook_keys** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – Optional list of specific notebooks to modify
* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### Examples

```pycon
>>> store = NotebookStore('notebooks/')
>>> add_section_to_existing_notebooks(
...     store,
...     "## Statistical Analysis",
...     "df.describe()"
... )
```

### nbdol.nbdol_migration.create_custom_analysis_notebook(dataset_key, metas, custom_analysis_code, `*`, output_path=None)

Create notebook with custom analysis section.

### Examples

```pycon
>>> nb = create_custom_analysis_notebook(
...     'bitcoin',
...     metas,
...     custom_analysis_code='df.plot()'
... )
```

* **Return type:**
  [`Notebook`](_autosummary/nbdol.base.html.md#nbdol.base.Notebook)

### nbdol.nbdol_migration.create_notebook(metadata, `*`, output_path=None, n_viz_cells=5)

Generate a Jupyter notebook from metadata using nbdol.

* **Parameters:**
  * **metadata** ([`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]) – Mapping describing the notebook. Provide at least ‘src’,
    ‘target_filename’, and either ‘title’/’description’ or their legacy
    aliases ‘dataset_name’/’dataset_description’.
  * **output_path** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Optional path to save the notebook.
  * **n_viz_cells** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of empty visualization cells to create.
* **Return type:**
  [`Notebook`](_autosummary/nbdol.base.html.md#nbdol.base.Notebook)
* **Returns:**
  Notebook instance (can be further modified)

### Examples

```pycon
>>> metadata = {
...     'title': 'Test Dataset',
...     'description': 'A test dataset',
...     'src': 'https://example.com/data.csv',
...     'target_filename': 'data.csv',
... }
>>> nb = create_notebook(metadata)
>>> isinstance(nb, Notebook)
True
```

### nbdol.nbdol_migration.generate_notebooks_from_cosmodata(metas, `*`, output_dir='notebooks/', dataset_keys=None)

Generate notebooks for multiple datasets from cosmodata.

* **Parameters:**
  * **metas** – cosmodata.metas mapping object
  * **output_dir** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Directory to save notebooks
  * **dataset_keys** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – Optional list of specific dataset keys to generate.
    If None, generates for all datasets.
* **Return type:**
  [`NotebookStore`](_autosummary/nbdol.base.html.md#nbdol.base.NotebookStore)
* **Returns:**
  NotebookStore containing all generated notebooks

### Examples

```pycon
>>> from cosmodata import metas
>>> store = generate_notebooks_from_cosmodata(
...     metas,
...     dataset_keys=['bitcoin', 'weather']
... )
>>> 'bitcoin' in store
True
```


# _autosummary/nbdol.tools.html.md

# nbdol.tools

Utility helpers built on top of nbdol primitives.

### Functions

| [`process_notebook`](_autosummary/nbdol.tools.html.md#nbdol.tools.process_notebook)(notebook_path, \*, ...[, output])   | Apply a cell processor to each cell that matches `cell_filter`.   |
|-------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------|

### nbdol.tools.process_notebook(notebook_path, `*`, cell_filter, cell_processor, output=False)

Apply a cell processor to each cell that matches `cell_filter`.

* **Parameters:**
  * **notebook_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Path to the notebook file to process.
  * **cell_filter** ([`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)], [`int`](https://docs.python.org/3/builtins/functions.html#int)], [`bool`](https://docs.python.org/3/builtins/functions.html#bool)]) – Callable invoked with `(cell, index)` to decide if the
    cell should be processed.
  * **cell_processor** ([`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)], [`int`](https://docs.python.org/3/builtins/functions.html#int)], [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]]) – Callable invoked with `(cell, index)` to transform the
    cell. It may mutate the input cell in place (return `None`) or
    return a replacement cell as a dict/NotebookNode.
  * **output** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`bool`](https://docs.python.org/3/builtins/functions.html#bool), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – 

    Controls how the processed notebook is emitted.
    * `False` (default) returns the in-memory `Notebook`.
    * `True` saves back to `notebook_path`.
    * `str`/`Path` saves to the provided location.
* **Return type:**
  [`Notebook`](_autosummary/nbdol.base.html.md#nbdol.base.Notebook)
* **Returns:**
  The processed `Notebook` instance. It is always returned so callers
  can continue chaining transformations regardless of `output`.

### nbdol.tools.remove_tracebacks(notebook_path, \*, cell_filter=<function \_has_error_output>, cell_processor=<function \_clear_error_outputs>, output=False)

Remove error outputs (tracebacks) from a notebook.

* **Parameters:**
  * **notebook_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Path to the notebook file to process.
  * **output** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`bool`](https://docs.python.org/3/builtins/functions.html#bool), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – See `process_notebook` for behaviour.
* **Return type:**
  [`Notebook`](_autosummary/nbdol.base.html.md#nbdol.base.Notebook)
* **Returns:**
  The processed Notebook instance.


# _autosummary/nbdol.util.html.md

# nbdol.util

Utility functions for notebook generation and manipulation.

This module provides convenience functions for creating notebooks from metadata
and working with templates.


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-23 20:23 UTC** from commit edee681 on branch main, for **nbdol 0.0.3** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | edee6818a9663310e003af18adbef24b8a088f32 |
| Branch              | main                                     |
| Tags at this commit | 0.0.3                                    |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/nbdol      |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/nbdol                                                              |
| Run          | 51429597230                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 7eebe4ce42369fcc0abdc66cf0190de142e8bf3f (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme sphinxawesome_theme) |
| accent        | #933527                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.0.3, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/nbdol && cd nbdol
git checkout edee6818a9663310e003af18adbef24b8a088f32
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).


