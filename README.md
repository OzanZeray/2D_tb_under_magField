# 2D tight-binding solver under a magnetic field

Two parallel versions of the solver live in this repository:

## [`v1/`](v1/) — shipped baseline

Interactive PyQt5 GUI that lets you draw a shape on a pixel grid, builds the
tight-binding Hamiltonian with Peierls phases for a chosen Landau gauge, and
solves for the lowest eigenpairs with `scipy.sparse.linalg.eigsh`.

Features: drawing (pencil / flood-fill / fill-outside / adjustable brush),
three gauges (`landau_x`, `landau_y`, `symmetric`), threaded solve,
|ψ|² / Re / Im / arg heatmaps, always-on spectrum plot, Gaussian-broadened
DoS, 94 unit tests. This is the version pushed at commit `b508dc8` and
should be considered frozen going forward.

```bash
cd v1
pip install -r requirements.txt
python main.py
pytest -q
```

## [`v2/`](v2/) — gate tool + optimized canvas

Adds a third drawing tool ("Gate") that paints a finite on-site potential
(meV) onto pixels as a semi-transparent red/blue overlay. Also switches the
canvas to a cached `QImage` renderer so painting large grids stays smooth.
107 tests passing.

```bash
cd v2
pip install -r requirements.txt
python main.py
```

## [`v3/`](v3/) — work in progress

Seeded as a byte-identical copy of `v2/`. New features will be developed
here without affecting v2.

```bash
cd v3
pip install -r requirements.txt
python main.py
```

See each subdirectory's own README for details.
