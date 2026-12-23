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
