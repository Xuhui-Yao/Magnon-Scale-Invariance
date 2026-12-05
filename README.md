# Magnon dynamics

- `src/fig2.ipynb`, `fig3.ipynb`, `fig4.ipynb`: simulation, export, and plotting.
- `src/*.py`: shared functions.
- `parameters/`: simulation parameters.
- `data/`: processed plotting data (NPZ and CSV).

## Usage

Use Python 3.12. From this directory:

```sh
python -m pip install -r requirements.txt jupyterlab
python -m jupyter lab
```

Open a notebook, set `ACTION` in the settings cell, and run all cells in order.

| ACTION | Operation |
|---|---|
| `plot` | Plot supplied data (default). |
| `run` | Run simulations. |
| `export` | Export saved simulations and plot. |
| `all` | Run, export, and plot. |

## Output

- `generated/figN/`: simulation results.
- `output/recomputed-data/figN/`: exported plotting data.
- `output/figN/`: PDF and PNG figures.

Existing matching results are reused. Set `RESULTS_ROOT` to a new directory for a fresh run. To plot a previous export, use `ACTION='plot'` and `DATA_ROOT = ROOT/'output/recomputed-data'`.
