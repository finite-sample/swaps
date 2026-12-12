# Do individual covariate corrections add up?

If you correct ten predicted measurements one at a time, can you add those ten coefficient changes to predict what happens when you correct all ten together? This study checks that shortcut against direct regression refits in two public datasets.

| Change after correcting all paired rows | Housing income coefficient | Reddit incivility coefficient |
| --- | ---: | ---: |
| Joint refit | +0.00054 | −0.23159 |
| Sum of one-row corrections | +0.00249 | −0.15550 |

The housing shortcut predicts 4.6 times the actual change, although the coefficient itself barely moves. On Reddit, the shortcut misses about a third of the change in comment-score points. These comparisons describe the observations with verified measurements in each archive.

[Read the paper](ms/main.pdf) · [Results by correction budget](output/summary.csv) · [Data sources and checksums](data/sources.json)

## Reproduce

Install Python 3.11 or later, uv, R with Matrix, SparseM and e1071, curl, and LaTeX with BibTeX. From the project root, run

```sh
uv sync --extra dev
uv run make check
uv run make paper
```

R reads the original housing data and reproduces the Reddit authors’ classifier. Python fits the regressions, samples 200 correction orders per dataset, and writes the tables and figures to `output/`. To compile the paper from the committed results alone, run `make manuscript`.
