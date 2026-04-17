"""Default parameters and UI presets."""

# Grid presets shown in the startup dialog: (Nx, Ny)
GRID_PRESETS = [
    (5, 10),
    (10, 20),
    (20, 40),
    (20, 60),
    (40, 40),
    (40, 60),
]

# Default physical parameters (placeholder values; user is expected to set them)
DEFAULT_A_NM = 1.0              # pixel spacing in nm
DEFAULT_M_STAR = 0.067          # m* / m_e  (GaAs-like placeholder)
DEFAULT_B_TESLA = 1.0
DEFAULT_N_EIGEN = 10
DEFAULT_GAUGE = "landau_x"

# Allowed gauge names
GAUGES = ("landau_x", "landau_y", "symmetric")

# Display
DEFAULT_PIXEL_PX = 18           # pixel rendering size on the draw canvas
WALL_COLOUR = "#000000"
EMPTY_COLOUR = "#ffffff"
GRID_LINE_COLOUR = "#c8c8c8"
