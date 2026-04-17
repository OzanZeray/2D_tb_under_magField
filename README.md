# 2D tight-binding solver under a magnetic field — GUI

Interactive Qt app that

1. lets you **draw a shape** on a pixel grid (the black region is an infinite wall),
2. builds the tight-binding Hamiltonian on the white (allowed) region with **Peierls phases** for a chosen Landau gauge,
3. solves `H ψ = E ψ` for the lowest *k* eigenpairs, and
4. shows the eigenvalues, `|ψ_n|²` heatmaps, the spectrum `E(n)`, and the density of states.

## Install

```bash
pip install -r requirements.txt
```

Requires Python 3.10+.

## Run

```bash
python main.py
```

A dialog asks for grid size (`Nx × Ny`) and pixel spacing `a` (nm), then the main window opens:

- **Left** — results panel: heatmap (top), spectrum + DoS side-by-side (middle), eigenvalue list (bottom).
- **Middle** — drawing canvas. Left-drag paints walls; right-drag erases. Tool toggle for flood-fill, plus a **Fill outside** button. Adjustable brush size.
- **Right** — controls: gauge (`landau_x`, `landau_y`, `symmetric`), B (Tesla), pixel spacing `a` (nm), effective mass `m*/m_e`, number of eigenstates, **Solve**.

## Physics

- `H = (1/2m*) (p − eA)² + V(x, y)` with `V = 0` on allowed pixels and walls removed from the basis.
- Finite-difference / tight-binding: on-site `4t`, hopping `−t exp(i θ_ij)`, `t = ℏ² / (2 m* a²)`.
- Flux per plaquette `α = e B a² / h` — all three gauges give the same plaquette flux (tested).
- Sparse Hermitian eigenproblem solved via `scipy.sparse.linalg.eigsh` shift-invert.

## Tests

```bash
pytest -q
```

94 tests covering: Hermiticity, gauge-invariance of the spectrum, box-limit at `B = 0`, ground-state lift by B field, flood-fill / fill-exterior correctness, DoS integral and peak structure.

## Layout

```
src/
├── config.py                    # UI presets and defaults
├── gui/
│   ├── app.py                   # MainWindow + threaded solve worker
│   ├── grid_setup_dialog.py
│   ├── draw_canvas.py           # Pencil / Fill tools, brush size
│   ├── control_panel.py
│   └── results_view.py          # Heatmap + spectrum + DoS
├── model/grid_model.py          # Nx × Ny + boolean mask + flood-fill
├── physics/
│   ├── gauges.py                # Peierls phase formulas
│   ├── hamiltonian.py           # Vectorised sparse assembly
│   ├── solver.py                # eigsh wrapper + reshape onto grid
│   └── dos.py                   # Gaussian-broadened DoS
└── utils/constants.py
```
