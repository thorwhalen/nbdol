# nbdol.base

Base classes for notebook manipulation using built-in protocols.

This module provides the core abstractions for working with Jupyter notebooks
as native Python data structures.

### Functions

| [`code_cell`](#nbdol.base.code_cell)(code)                             | Create a code cell dict.                                                |
|----------------------------------------------------------------------------------------------|-------------------------------------------------------------------------|
| [`create_notebook`](#nbdol.base.create_notebook)(metadata, \*[, ...])        | Higher-level function to create and optionally save populated notebook. |
| [`markdown_cell`](#nbdol.base.markdown_cell)(content)                      | Create a markdown cell dict.                                            |
| [`notebook_from_metadata`](#nbdol.base.notebook_from_metadata)(metadata, \*[, ...]) | Create notebook from metadata dict using template sequence.             |
| [`populate_notebook`](#nbdol.base.populate_notebook)(metadata, \*[, ...])      | Higher-level function to create and optionally save populated notebook. |

### Classes

| [`CellTemplates`](#nbdol.base.CellTemplates)()                       | Registry of cell template generators.                          |
|----------------------------------------------------------------------------------------|----------------------------------------------------------------|
| [`Notebook`](#nbdol.base.Notebook)([cells, path])               | A Jupyter notebook represented as a mutable sequence of cells. |
| [`NotebookStore`](#nbdol.base.NotebookStore)([root_path, extension]) | File-based notebook storage with dict-like interface.          |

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
  [`Notebook`](#nbdol.base.Notebook)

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
  * **templates** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`CellTemplates`](#nbdol.base.CellTemplates)]) – CellTemplates instance to use
  * **output_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Optional path to save notebook
  * **n_viz_cells** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of empty visualization cells to add at end
* **Return type:**
  [`Notebook`](#nbdol.base.Notebook)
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
  * **templates** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`CellTemplates`](#nbdol.base.CellTemplates)]) – CellTemplates instance to use. If None, uses default templates.
  * **template_sequence** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – Sequence of template names to apply
* **Return type:**
  [`Notebook`](#nbdol.base.Notebook)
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
  * **templates** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`CellTemplates`](#nbdol.base.CellTemplates)]) – CellTemplates instance to use
  * **output_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`None`](https://docs.python.org/3/builtins/constants.html#None)]) – Optional path to save notebook
  * **n_viz_cells** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of empty visualization cells to add at end
* **Return type:**
  [`Notebook`](#nbdol.base.Notebook)
* **Returns:**
  Populated Notebook instance

### Examples

```pycon
>>> nb = populate_notebook(
...     {'title': 'Bitcoin'},
...     output_path='bitcoin.ipynb'
... )
```
