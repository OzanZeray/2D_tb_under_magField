# 2D Nanostructure under B-field — GUI Solver Plan

A Python GUI that lets the user (1) pick a pixel grid, (2) draw a shape that defines an infinite-wall potential region, (3) choose a Landau gauge and field strength, and (4) solve the 2D Schrödinger equation on the unmasked region, then visualize eigenvalues and eigenstates.

---

## 1. Physics summary (what the code actually computes)

**Hamiltonian** (symmetric, single particle, effective mass m*):

    H = (1/2m*) (p − eA)^2 + V(x, y)

with `V(x, y) = 0` on the allowed pixels and `V = ∞` on the user-drawn pixels (enforced by *removing* those sites from the basis — cleaner and numerically stable than assigning a huge number).

**Magnetic field** is uniform, `B = B ẑ`. Three gauge choices will be supported:

| Name          | Vector potential A        | Peierls phase on bond (i→j) |
|---------------|---------------------------|------------------------------|
| `landau_x`    | `A = (0, Bx, 0)`          | `exp(+i·2π(φ/φ₀)·(x/a))` on +y hop; none on ±x |
| `landau_y`    | `A = (−By, 0, 0)`         | `exp(−i·2π(φ/φ₀)·(y/a))` on +x hop; none on ±y |
| `symmetric`   | `A = (−By/2, Bx/2, 0)`    | Half-phase on both ±x and ±y hops |

where `a` = pixel spacing, `φ = B·a²` = flux per plaquette, `φ₀ = h/e` = flux quantum, and the dimensionless parameter we actually expose in the GUI is **α = φ/φ₀**.

**Discretization** (finite-difference / tight-binding form):

- On-site energy: `4t` on every allowed pixel, with `t = ℏ²/(2 m* a²)`.
- Hopping: `−t · exp(i·θ_ij)` between nearest neighbours, where `θ_ij` is the Peierls phase from the chosen gauge.
- The Hamiltonian is a sparse Hermitian matrix of size `N × N`, where `N` = number of allowed pixels. No-wall boundaries are automatic: drawn pixels are simply absent from the basis.

**Eigenproblem**: `H ψ = E ψ`, solved via `scipy.sparse.linalg.eigsh` for the lowest *k* eigenpairs (`sigma=0`, shift-invert mode for interior eigenvalues if requested).

---

## 2. Module layout

```
2D nanostructure under B field solving GUI/
├── main.py                        # launches the GUI
├── requirements.txt
├── PLAN.md
├── src/
│   ├── __init__.py
│   ├── config.py                  # default parameters, units, colour maps
│   ├── gui/
│   │   ├── __init__.py
│   │   ├── app.py                 # top-level QMainWindow / Tk root
│   │   ├── grid_setup_dialog.py   # modal to pick Nx × Ny (5×10, 20×60, custom)
│   │   ├── draw_canvas.py         # pixel drawing widget (click/drag toggles cells)
│   │   ├── control_panel.py       # gauge, α (flux), m*, #eigenstates, solve btn
│   │   └── results_view.py        # eigenvalue list + heatmap of |ψ|², phase
│   ├── physics/
│   │   ├── __init__.py
│   │   ├── gauges.py              # returns Peierls phase function for a gauge
│   │   ├── hamiltonian.py         # build sparse H from mask + gauge + α
│   │   └── solver.py              # wraps scipy.sparse.linalg.eigsh
│   ├── model/
│   │   ├── __init__.py
│   │   └── grid_model.py          # Nx, Ny, mask (bool array), site↔index map
│   └── utils/
│       ├── __init__.py
│       ├── constants.py           # ℏ, e, h, conversions
│       └── plotting.py            # matplotlib helpers for embedded canvases
└── tests/
    ├── test_gauges.py             # phase sums around plaquette == 2π·α
    ├── test_hamiltonian.py        # Hermiticity; gauge invariance of spectrum
    ├── test_solver.py             # particle-in-a-box limit (B=0, rectangle)
    └── test_landau_levels.py      # large-sample spectrum → E_n ≈ ℏω_c(n+½)
```

### Module responsibilities (one-liners)

- **`model.grid_model.GridModel`** — owns `Nx`, `Ny`, `a` (pixel spacing), and a `mask: np.ndarray[bool]` (True = wall). Builds `site_to_index` and `index_to_site` maps on demand.
- **`physics.gauges`** — pure functions `phase_x(i, j, α)` and `phase_y(i, j, α)` per gauge. Selected via a string key.
- **`physics.hamiltonian.build_hamiltonian(grid, gauge, alpha)`** — returns a `scipy.sparse.csr_matrix` of the site-basis Hamiltonian in units of `t`.
- **`physics.solver.solve(H, k=10, which='SA')`** — returns `(eigvals, eigvecs)`. `eigvecs` reshaped back onto the grid (NaN on walls) for plotting.
- **`gui.draw_canvas.DrawCanvas`** — paints the grid, toggles pixels on click/drag, exposes the current mask.
- **`gui.control_panel.ControlPanel`** — emits a signal with `{gauge, alpha, n_eigen, m_star, a}` when **Solve** is pressed.
- **`gui.results_view.ResultsView`** — shows a list of eigenvalues; clicking one renders the corresponding `|ψ|²` (and optional phase) on an embedded matplotlib canvas.

---

## 3. GUI design

**Framework**: **PyQt5** (preferred — better embedded matplotlib, cleaner layouts than Tkinter). Fall back to Tkinter only if PyQt5 is unavailable.

**Flow**:

1. **Startup dialog** (`grid_setup_dialog`): user picks from presets (5×10, 10×20, 20×60, 40×40) or enters custom `Nx`, `Ny`. Optional: physical pixel spacing `a` in nm (default 1 nm).
2. **Main window** with three panes:
   - *Left*: `DrawCanvas` (pixels toggle black/white on left-click-drag; right-click-drag erases). Buttons: **Clear**, **Invert**, **Load/Save mask (.npy)**.
   - *Right-top*: `ControlPanel` — gauge dropdown (`landau_x | landau_y | symmetric`), `α` slider+spinbox (0.0–1.0, step 0.01), number of eigenstates (default 10), effective-mass spinbox (default 0.067 m_e for GaAs), **Solve** button.
   - *Right-bottom*: `ResultsView` — eigenvalue list (meV), embedded matplotlib figure showing `|ψ|²` on the grid with walls rendered as solid black.
3. **Status bar**: shows `N_sites`, matrix NNZ, solve time.

**Responsiveness**: `Solve` runs in a `QThread` so the UI stays alive on big grids.

---

## 4. Key numerical details

- **Basis reduction**: enumerate only allowed pixels → compact index. Typical N ≤ 2400 for a 40×60 grid; `eigsh` with `k=10` is near-instant.
- **Hopping assembly**: iterate over allowed sites, for each check `+x` and `+y` neighbours; if also allowed, append two Hermitian-conjugate entries. Build with `(data, (row, col))` triplets then `coo_matrix(...).tocsr()`.
- **Energy units**: internally in units of `t`. Convert to meV for display: `t_meV = ℏ² / (2 m* a²) · 1000 / e`.
- **Sanity checks** (asserted in tests):
  - `H` is Hermitian to `1e-12`.
  - Plaquette phase product equals `exp(i·2π·α)` for every gauge (gauge invariance check).
  - At `α = 0` on a clean rectangle, spectrum matches `E_{nx,ny} = (ℏ²π²/2m*)(nx²/Lx² + ny²/Ly²)`.
  - At large clean samples with `α > 0`, low-lying spectrum collapses to Landau levels `E_n ≈ ℏω_c(n+½)`.

---

## 5. Implementation phases

### Phase 1 — Core physics (no GUI)
- [ ] `GridModel` + mask handling.
- [ ] `gauges` module for all three gauges.
- [ ] `hamiltonian.build_hamiltonian` with Peierls phases.
- [ ] `solver.solve` wrapper.
- [ ] Tests: Hermiticity, plaquette flux, B=0 box spectrum, Landau-level limit.

### Phase 2 — Minimal GUI
- [ ] Grid-size dialog.
- [ ] `DrawCanvas` with click/drag painting, clear/invert.
- [ ] `ControlPanel` with gauge + α + n_eigen + Solve.
- [ ] `ResultsView` with eigenvalue list + `|ψ|²` plot.

### Phase 3 — Polish
- [ ] Save/load masks (`.npy`), save results (`.npz`).
- [ ] Threaded solve with progress indicator.
- [ ] Phase plot (argument of ψ) as an optional overlay.
- [ ] Zoom/pan on the result canvas; colour-bar toggle.
- [ ] Export figures (PNG) and eigenvalue table (CSV).

### Phase 4 — Nice-to-haves (optional)
- [ ] Custom potential layer (not just infinite walls).
- [ ] Spin-orbit coupling (Rashba) toggle.
- [ ] Animate `|ψ_n(t)|²` evolution of a chosen initial state.

---

## 6. Dependencies

```
numpy
scipy
matplotlib
PyQt5
pytest        # dev only
```

Python 3.10+.

---

## 7. Locked-in decisions

1. **GUI toolkit**: PyQt5 (default).
2. **Units**: energies displayed in **meV**. Requires user to provide pixel spacing `a` (nm) and effective mass `m*` (in units of `m_e`).
3. **Material / m\***: no hard default — user sets `m*` and `a` in the control panel every session (spinboxes pre-filled with placeholder values like `0.067` and `1.0` for convenience, but no assumption baked into the physics layer).
4. **Flux input**: user enters **B in Tesla**. The code computes `α = e·B·a² / h` and shows it next to the B field spinbox for transparency.
5. **Drawing semantics**: left-click-drag paints a **wall** (black = forbidden region, `V = ∞`). Right-click-drag erases (restores allowed pixel).

### Implications for the control panel

```
┌────────────────────────────────┐
│ Gauge:   [landau_x ▾]          │
│ B (T):   [ 1.00 ]  α = 0.0024  │
│ a (nm):  [ 1.00 ]              │
│ m*/m_e:  [ 0.067]              │
│ # eigenstates: [ 10 ]          │
│        [ Solve ]               │
└────────────────────────────────┘
```
