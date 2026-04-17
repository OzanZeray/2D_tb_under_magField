"""Physical constants in SI units, plus convenient derived quantities."""

import math

# Fundamental constants (CODATA 2018)
HBAR = 1.054_571_817e-34      # J s
H_PLANCK = 6.626_070_15e-34   # J s
E_CHARGE = 1.602_176_634e-19  # C
M_E = 9.109_383_7015e-31      # kg

# Unit conversions
J_PER_EV = E_CHARGE            # 1 eV in Joules
J_PER_MEV = E_CHARGE * 1.0e-3  # 1 meV in Joules
NM = 1.0e-9                    # 1 nm in meters
TESLA = 1.0                    # SI


def hopping_energy_joule(m_star_ratio: float, a_meters: float) -> float:
    """t = hbar^2 / (2 m* a^2), in Joules."""
    m = m_star_ratio * M_E
    return (HBAR ** 2) / (2.0 * m * a_meters ** 2)


def hopping_energy_meV(m_star_ratio: float, a_nm: float) -> float:
    """Hopping amplitude t in meV, given m* in units of m_e and a in nm."""
    t_J = hopping_energy_joule(m_star_ratio, a_nm * NM)
    return t_J / J_PER_MEV


def flux_quantum_alpha(B_tesla: float, a_nm: float) -> float:
    """alpha = phi / phi_0 = e * B * a^2 / h (dimensionless flux per plaquette)."""
    a_m = a_nm * NM
    return E_CHARGE * B_tesla * a_m * a_m / H_PLANCK


def cyclotron_energy_meV(m_star_ratio: float, B_tesla: float) -> float:
    """hbar * omega_c in meV, with omega_c = eB / m*."""
    m = m_star_ratio * M_E
    omega_c = E_CHARGE * B_tesla / m
    return HBAR * omega_c / J_PER_MEV


def magnetic_length_nm(B_tesla: float) -> float:
    """Magnetic length l_B = sqrt(hbar / (eB)) in nm."""
    if B_tesla <= 0:
        return math.inf
    lB = math.sqrt(HBAR / (E_CHARGE * B_tesla))
    return lB / NM
