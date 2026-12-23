# nbdol.nbdol_migration

Example of migrating from old notebook_gen.py to nbdol.

This shows how to refactor the original NotebookParams-based approach
to use the new nbdol module with built-in protocols.

### Functions

| [`add_section_to_existing_notebooks`](#nbdol.nbdol_migration.add_section_to_existing_notebooks)(store, ...)     | Add a new section to existing notebooks in a store.      |
|----------------------------------------------------------------------------------------------------|----------------------------------------------------------|
| [`create_custom_analysis_notebook`](#nbdol.nbdol_migration.create_custom_analysis_notebook)(dataset_key, ...) | Create notebook with custom analysis section.            |
| [`create_notebook`](#nbdol.nbdol_migration.create_notebook)(metadata, \*[, output_path, ...]) | Generate a Jupyter notebook from metadata using nbdol.   |
| [`generate_notebooks_from_cosmodata`](#nbdol.nbdol_migration.generate_notebooks_from_cosmodata)(metas, \*)      | Generate notebooks for multiple datasets from cosmodata. |

### nbdol.nbdol_migration.add_section_to_existing_notebooks(store, section_title, section_code, `*`, notebook_keys=None)

Add a new section to existing notebooks in a store.

* **Parameters:**
  * **store** ([`NotebookStore`](nbdol.base.html.md#nbdol.base.NotebookStore)) – NotebookStore instance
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
  [`Notebook`](nbdol.base.html.md#nbdol.base.Notebook)

### nbdol.nbdol_migration.create_notebook(metadata, `*`, output_path=None, n_viz_cells=5)

Generate a Jupyter notebook from metadata using nbdol.

* **Parameters:**
  * **metadata** ([`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]) – Mapping describing the notebook. Provide at least ‘src’,
    ‘target_filename’, and either ‘title’/’description’ or their legacy
    aliases ‘dataset_name’/’dataset_description’.
  * **output_path** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Optional path to save the notebook.
  * **n_viz_cells** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Number of empty visualization cells to create.
* **Return type:**
  [`Notebook`](nbdol.base.html.md#nbdol.base.Notebook)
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
  [`NotebookStore`](nbdol.base.html.md#nbdol.base.NotebookStore)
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
