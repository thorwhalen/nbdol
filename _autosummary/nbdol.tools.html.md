# nbdol.tools

Utility helpers built on top of nbdol primitives.

### Functions

| [`process_notebook`](#nbdol.tools.process_notebook)(notebook_path, \*, ...[, output])   | Apply a cell processor to each cell that matches `cell_filter`.   |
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
  [`Notebook`](nbdol.base.html.md#nbdol.base.Notebook)
* **Returns:**
  The processed `Notebook` instance. It is always returned so callers
  can continue chaining transformations regardless of `output`.

### nbdol.tools.remove_tracebacks(notebook_path, \*, cell_filter=<function \_has_error_output>, cell_processor=<function \_clear_error_outputs>, output=False)

Remove error outputs (tracebacks) from a notebook.

* **Parameters:**
  * **notebook_path** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Path to the notebook file to process.
  * **output** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`bool`](https://docs.python.org/3/builtins/functions.html#bool), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – See `process_notebook` for behaviour.
* **Return type:**
  [`Notebook`](nbdol.base.html.md#nbdol.base.Notebook)
* **Returns:**
  The processed Notebook instance.
