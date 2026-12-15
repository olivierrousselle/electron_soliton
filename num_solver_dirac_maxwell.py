#!/usr/bin/env python3
"""
===============================================================================
Numerical Exploration of Opposite-Chirality Hopf-Fibration Solitons in Eq. (10)
"The electron as a self-confined soliton in a non-linear relativistic field framework"
===============================================================================

Purpose:
  Systematically searches the full relativistic parameter space
      omega_tilde in (-0.75, +0.92),   eta / eta_bulk(omega_tilde) in [0, 0.90]
  of the coupled non-linear Dirac-Maxwell system at rest (Eq. 10):
      [i hbar c gamma^mu D_mu - m_0 c^2
       - (lambda + lambda' j_{5 nu} j_5^nu) j_{5 mu} gamma^mu gamma^5] psi = 0
      partial_mu F^{mu nu} = -mu_0 e c psi_bar gamma^nu psi

  in the J_z = +hbar/2 stationary axisymmetric spherical-spinor sector:
      psi(r, theta, phi, t) = [f(r), 0, i g(r) cos(theta), i g(r) sin(theta) e^{i phi}]^T e^{-i omega t}

  specifically targeting solutions where:
    1. Local chiral velocities satisfy |v_R(r)| = |v_L(r)| = c identically everywhere.
    2. Poloidal reversal occurs inside the soliton: |g(r)| crosses |f(r)| upward at a
       critical equatorial radius rho_0 > 0, creating a pure toroidal lightlike ring
           v_R(rho_0, 0) = v_L(rho_0, 0) = +c e_phi
       surrounded by CLOSED nested toroidal surfaces on which j_R and j_L co-rotate
       toroidally while counter-winding poloidally (opposite-chirality Hopf-like fibration).
    3. The solution is localized (exponential decay), has finite POSITIVE rest energy
       (0 < E_tilde < 1, calibrated to E_tot = m_e c^2 = 0.5110 MeV and Q = 1),
       and is tested against ALL THREE stability criteria:
         - Energetic binding      : 0 < E_tilde = E_tot / (m_0 c^2) < 1
         - Vakhitov-Kolokolov (VK): dQ_hat / d omega_tilde < 0
         - 3D radial Derrick      : d^2 E / d sigma^2 |_{sigma=1} > 0

Outputs generated automatically:
  1. fig_hopf_phase_diagram.pdf / .png
       2D map over (omega_tilde, eta/eta_bulk) showing the Hopf reversal boundary
       max(g/f) = 1, the bound positive-energy region 0 < E_tilde < 1, Derrick stability,
       Vakhitov-Kolokolov stability, and any triply-stable Hopf overlap.
  2. fig_hopf_soliton_profiles.pdf / .png
       Exact profiles f(r), g(r), g(r)/f(r) crossing 1 at rho_0, equatorial axial velocity
       reversal v_{R,z}(rho, 0)/c = -v_{L,z}(rho, 0)/c, and Derrick radial stability E(sigma).
  3. fig_hopf_streamlines_3d.pdf / .png
       Direct RK4 integration of the actual 3D chiral streamlines of j_R and j_L (speed c)
       from the converged numerical Dirac-Maxwell profiles (meridional poloidal loops + 3D tori).
  4. hopf_soliton_report.txt
       Complete numerical summary table and stability diagnostics ready for analysis.


===============================================================================
"""

from __future__ import annotations

import math
import sys
import traceback
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib

# Non-interactive backend for reliable script / notebook export
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (ensures 3D projection support)


# =============================================================================
# 1. PHYSICAL CONSTANTS (CODATA 2022, SI UNITS)
# =============================================================================
HBAR = 1.054571817e-34        # [J s]
C_LIGHT = 2.99792458e8        # [m/s]
M_E = 9.1093837139e-31        # [kg]
ALPHA = 1.0 / 137.035999177   # Fine-structure constant
MEV_TO_J = 1.602176634e-13    # [J / MeV]

HBAR_C = HBAR * C_LIGHT                       # [J m]
M_E_C2_MEV = (M_E * C_LIGHT**2) / MEV_TO_J    # 0.51099895 MeV
LAMBDA_BAR_C = HBAR / (M_E * C_LIGHT)         # hbar / (m_e c) = 3.86159e-13 m
R_C = 0.5 * LAMBDA_BAR_C                      # hbar / (2 m_e c) = 1.93080e-13 m


# =============================================================================
# 2. DATA CONTAINER FOR CONVERGED SOLUTIONS
# =============================================================================
@dataclass
class HopfSolitonSolution:
    """Stores a converged rest-frame solution of Eq. (10) and its Hopf diagnostics."""
    omega: float
    eta: float
    eta_frac: float
    f0: float
    q_hat: float
    lambda_tilde: float
    lambda_prime_tilde: float
    lambda_si: float
    lambda_prime_si: float
    m0_mev: float
    e_direct: float
    e_onshell: float
    e_mass: float
    e_kin: float
    e_elec: float
    e_mag: float
    e_lambda: float
    e_lambda_prime: float
    virial_residual: float
    derrick_d2: float
    mu_tilde: float
    g_factor: float
    r_rms_bare: float
    r_rms_rc: float
    r_max_jphi_rc: float
    max_g_over_f: float
    rho0_bare: Optional[float]      # Inner critical radius where g/f crosses 1 upward
    rho1_bare: Optional[float]      # Outer radius where g/f drops back below 1 (None if global Hopf)
    rho0_rc: Optional[float]        # Critical Hopf ring radius in units of r_c
    hopf_winding_local: Optional[float]  # Linearized winding ratio q_Hopf = Delta_phi / (2 pi) near rho_0
    max_speed_err: float            # Max | |v_{R,L}|/c - 1 | across grid
    vk_slope: Optional[float]       # dQ_hat / d omega_tilde (< 0 stable)
    r_grid: np.ndarray
    f_norm: np.ndarray
    g_norm: np.ndarray
    phi_arr: np.ndarray
    a_arr: np.ndarray

    @property
    def is_positive_energy(self) -> bool:
        return math.isfinite(self.e_direct) and self.e_direct > 0.0

    @property
    def is_bound(self) -> bool:
        return self.is_positive_energy and self.e_direct < 1.0

    @property
    def is_vk_stable(self) -> bool:
        return self.vk_slope is not None and math.isfinite(self.vk_slope) and self.vk_slope < 0.0

    @property
    def is_derrick_stable(self) -> bool:
        return math.isfinite(self.derrick_d2) and self.derrick_d2 > 0.0

    @property
    def has_hopf_reversal(self) -> bool:
        return self.rho0_bare is not None and self.max_g_over_f > 1.0

    @property
    def is_global_hopf(self) -> bool:
        return self.has_hopf_reversal and self.rho1_bare is None

    @property
    def is_triply_stable(self) -> bool:
        return self.is_bound and self.is_vk_stable and self.is_derrick_stable

    @property
    def is_triply_stable_hopf(self) -> bool:
        return self.is_triply_stable and self.has_hopf_reversal


# =============================================================================
# 3. EXACT ANGULAR FIERZ AVERAGES & ANALYTICAL BOUNDS
# =============================================================================
def eval_nl_potentials(f: float, g: float, eta: float) -> Tuple[float, float]:
    """
    Scaled axial-vector non-linear potentials (N_f, N_g) from exact angular Fierz averages:
        <-j_{5 mu} j_5^mu>_Omega   = f^4 - (2/3) f^2 g^2 + g^4
        <(j_{5 mu} j_5^mu)^2>_Omega = f^8 - (4/3) f^6 g^2 + (58/15) f^4 g^4
                                      - (4/3) f^2 g^6 + g^8
    """
    f2 = f * f
    g2 = g * g
    f4 = f2 * f2
    g4 = g2 * g2
    nf = (f2 - g2 / 3.0) - eta * (
        f4 * f2 - f4 * g2 + (29.0 / 15.0) * f2 * g4 - (g4 * g2) / 3.0
    )
    ng = (g2 - f2 / 3.0) - eta * (
        g4 * g2 - g4 * f2 + (29.0 / 15.0) * g2 * f4 - (f4 * f2) / 3.0
    )
    return nf, ng


def eval_rho_s2_avg(f: np.ndarray, g: np.ndarray) -> np.ndarray:
    f2 = f * f
    g2 = g * g
    return f2 * f2 - (2.0 / 3.0) * f2 * g2 + g2 * g2


def eval_rho_s4_avg(f: np.ndarray, g: np.ndarray) -> np.ndarray:
    f2 = f * f
    g2 = g * g
    f4 = f2 * f2
    g4 = g2 * g2
    return (
        f4 * f4
        - (4.0 / 3.0) * f4 * f2 * g2
        + (58.0 / 15.0) * f4 * g4
        - (4.0 / 3.0) * f2 * g4 * g2
        + g4 * g4
    )


def get_eta_bulk(omega: float, phi0: float = 0.0) -> float:
    """
    Exact 3D bulk-saturation (flat-top) upper bound on eta for any omega in (-1, 1):
        eta_bulk = 2 / (27 c_0^2),   with c_0 = 1 - omega + phi(0) > 0.
    """
    c0 = max(1e-5, 1.0 - omega + phi0)
    return 2.0 / (27.0 * c0 * c0)


def find_shooting_roots(omega: float, eta: float, phi0: float) -> Tuple[bool, float, Optional[float]]:
    """
    Computes the positive roots of u - eta u^3 = 1 - omega + phi(0) (with u = f_hat(0)^2)
    defining the admissible shooting interval [f_min, f_max] for any omega in (-1, 1).
    """
    c0 = max(1e-6, 1.0 - omega + phi0)
    if eta <= 1e-13:
        return True, math.sqrt(c0), None

    u_peak = 1.0 / math.sqrt(3.0 * eta)
    h_peak = (2.0 / 3.0) * u_peak
    if c0 >= h_peak * 0.9999995:
        return False, 0.0, 0.0

    # Lower root in (0, u_peak)
    lo, hi = 0.0, u_peak
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mid - eta * mid**3 < c0:
            lo = mid
        else:
            hi = mid
    u_min = 0.5 * (lo + hi)

    # Upper root in (u_peak, 1/sqrt(eta))
    lo, hi = u_peak, 1.0 / math.sqrt(eta)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mid - eta * mid**3 > c0:
            lo = mid
        else:
            hi = mid
    u_max = 0.5 * (lo + hi)

    return True, math.sqrt(u_min), math.sqrt(u_max)


# =============================================================================
# 4. ROBUST RK4 SHOOTING INTEGRATOR (VALID ACROSS FULL omega in (-1, +1))
# =============================================================================
def integrate_rk4_shot(
    f0: float,
    omega: float,
    eta: float,
    r_grid: np.ndarray,
    dr: float,
    phi_arr: np.ndarray,
    a_arr: np.ndarray,
    store_arrays: bool = False,
) -> Tuple[str, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Integrates the scaled radial Dirac ODEs from x = 0 to x = r_max using an exact
    O(x^2) Taylor start at x = 0 followed by 4th-order Runge-Kutta (RK4).

    Universal classification valid for BOTH omega > 0 and omega <= 0 (including dimpled cores):
      - 'overshoot'  : f crosses 0 first (growing mode with f -> -inf, g -> +inf)
      - 'undershoot' : g crosses 0 first (growing mode with f -> +inf, g -> -inf)
      - 'blowup'     : nonlinear divergence before either component crosses 0
      - 'bounded'    : both f > 0 and g > 0 remain finite across the grid
    """
    n_steps = len(r_grid) - 1
    f_arr = np.zeros(n_steps + 1, dtype=np.float64) if store_arrays else None
    g_arr = np.zeros(n_steps + 1, dtype=np.float64) if store_arrays else None

    f = f0
    g = 0.0
    if store_arrays:
        f_arr[0] = f
        g_arr[0] = g

    phi0 = float(phi_arr[0])
    a_slope0 = float(a_arr[1] / dr)
    nf0, ng0 = eval_nl_potentials(f0, 0.0, eta)
    g_slope0 = ((omega - 1.0 - phi0 + nf0) * f0) / 3.0
    f_curv0 = -(omega + 1.0 - phi0 + ng0) * g_slope0 + (2.0 / 3.0) * a_slope0 * f0

    f = f0 + 0.5 * f_curv0 * dr * dr
    g = g_slope0 * dr
    if store_arrays:
        f_arr[1] = f
        g_arr[1] = g

    if g <= 0.0:
        return "undershoot", f_arr, g_arr
    if f <= 0.0:
        return "overshoot", f_arr, g_arr

    blowup_lim = max(1e3, 1e2 * f0)

    for i in range(1, n_steps):
        r = float(r_grid[i])

        # Stage k1
        p1 = float(phi_arr[i])
        a1 = float(a_arr[i])
        nf1, ng1 = eval_nl_potentials(f, g, eta)
        k1f = -(omega + 1.0 - p1 + ng1) * g + (2.0 / 3.0) * a1 * f
        k1g = -(2.0 / r) * g + (omega - 1.0 - p1 + nf1) * f - (2.0 / 3.0) * a1 * g

        # Stage k2
        rm = r + 0.5 * dr
        pm = 0.5 * (p1 + float(phi_arr[i + 1]))
        am = 0.5 * (a1 + float(a_arr[i + 1]))
        fm = f + 0.5 * dr * k1f
        gm = g + 0.5 * dr * k1g
        nf2, ng2 = eval_nl_potentials(fm, gm, eta)
        k2f = -(omega + 1.0 - pm + ng2) * gm + (2.0 / 3.0) * am * fm
        k2g = -(2.0 / rm) * gm + (omega - 1.0 - pm + nf2) * fm - (2.0 / 3.0) * am * gm

        # Stage k3
        fm3 = f + 0.5 * dr * k2f
        gm3 = g + 0.5 * dr * k2g
        nf3, ng3 = eval_nl_potentials(fm3, gm3, eta)
        k3f = -(omega + 1.0 - pm + ng3) * gm3 + (2.0 / 3.0) * am * fm3
        k3g = -(2.0 / rm) * gm3 + (omega - 1.0 - pm + nf3) * fm3 - (2.0 / 3.0) * am * gm3

        # Stage k4
        r4 = float(r_grid[i + 1])
        p4 = float(phi_arr[i + 1])
        a4 = float(a_arr[i + 1])
        f4 = f + dr * k3f
        g4 = g + dr * k3g
        nf4, ng4 = eval_nl_potentials(f4, g4, eta)
        k4f = -(omega + 1.0 - p4 + ng4) * g4 + (2.0 / 3.0) * a4 * f4
        k4g = -(2.0 / r4) * g4 + (omega - 1.0 - p4 + nf4) * f4 - (2.0 / 3.0) * a4 * g4

        f_next = f + (dr / 6.0) * (k1f + 2.0 * k2f + 2.0 * k3f + k4f)
        g_next = g + (dr / 6.0) * (k1g + 2.0 * k2g + 2.0 * k3g + k4g)

        if not (math.isfinite(f_next) and math.isfinite(g_next)):
            if f_next < 0.0 or f < 0.0:
                return "overshoot", f_arr, g_arr
            if g_next < 0.0 or g < 0.0:
                return "undershoot", f_arr, g_arr
            return "blowup", f_arr, g_arr

        f = f_next
        g = g_next
        if store_arrays:
            f_arr[i + 1] = f
            g_arr[i + 1] = g

        if f <= 0.0:
            return "overshoot", f_arr, g_arr
        if g <= 0.0:
            return "undershoot", f_arr, g_arr
        if abs(f) > blowup_lim or abs(g) > blowup_lim:
            return "blowup", f_arr, g_arr

    return "bounded", f_arr, g_arr


def compute_maxwell_potentials(
    r_grid: np.ndarray,
    dr: float,
    f_norm: np.ndarray,
    g_norm: np.ndarray,
    use_maxwell: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact l=0 electrostatic and l=1 magnetostatic Maxwell integrals."""
    n_pts = len(r_grid)
    phi = np.zeros(n_pts, dtype=np.float64)
    a = np.zeros(n_pts, dtype=np.float64)
    if not use_maxwell:
        return phi, a

    j0 = f_norm * f_norm + g_norm * g_norm
    fg = f_norm * g_norm

    r2_j0 = (r_grid**2) * j0
    r3_fg = (r_grid**3) * fg
    q_enc = np.zeros(n_pts, dtype=np.float64)
    m_enc = np.zeros(n_pts, dtype=np.float64)
    q_enc[1:] = np.cumsum(2.0 * math.pi * dr * (r2_j0[:-1] + r2_j0[1:]))
    m_enc[1:] = np.cumsum(0.5 * dr * (r3_fg[:-1] + r3_fg[1:]))

    r1_j0 = r_grid * j0
    tail_phi = np.zeros(n_pts, dtype=np.float64)
    tail_a = np.zeros(n_pts, dtype=np.float64)
    tail_phi[:-1] = np.cumsum((2.0 * math.pi * dr * (r1_j0[:-1] + r1_j0[1:]))[::-1])[::-1]
    tail_a[:-1] = np.cumsum((0.5 * dr * (fg[:-1] + fg[1:]))[::-1])[::-1]

    phi[0] = ALPHA * tail_phi[0]
    a[0] = 0.0
    r_pos = r_grid[1:]
    phi[1:] = ALPHA * (q_enc[1:] / r_pos + tail_phi[1:])
    a[1:] = -(8.0 * math.pi * ALPHA / 3.0) * (m_enc[1:] / (r_pos**2) + r_pos * tail_a[1:])
    return phi, a


def simpson_weights(n_steps: int, dr: float) -> np.ndarray:
    if n_steps % 2 != 0:
        raise ValueError("n_steps must be even.")
    w = np.full(n_steps + 1, 2.0, dtype=np.float64)
    w[1::2] = 4.0
    w[0] = 1.0
    w[-1] = 1.0
    return w * (dr / 3.0)


# =============================================================================
# 5. MAIN SOLVER FOR ANY (omega, eta) WITH HOPF DIAGNOSTICS
# =============================================================================
def solve_soliton(
    omega: float,
    eta: float,
    use_maxwell: bool = True,
    n_steps: int = 2000,
    max_picard: int = 7,
    n_bisect: int = 54,
) -> Optional[HopfSolitonSolution]:
    """
    Finds the fundamental nodeless bound solution of Eq. (10) at (omega, eta)
    and computes all energetic, stability, and Hopf-fibration diagnostics.
    """
    if abs(omega) >= 0.995:
        return None
    if n_steps % 2 != 0:
        n_steps += 1

    kappa = math.sqrt(max(1e-8, 1.0 - omega * omega))
    r_max = min(85.0, max(28.0, 15.0 / kappa))
    dr = r_max / n_steps
    r_grid = np.linspace(0.0, r_max, n_steps + 1, dtype=np.float64)
    w_simp = simpson_weights(n_steps, dr)

    phi_arr = np.zeros(n_steps + 1, dtype=np.float64)
    a_arr = np.zeros(n_steps + 1, dtype=np.float64)

    n_iter = max_picard if use_maxwell else 1
    f0_sol = 0.0
    f_hat: Optional[np.ndarray] = None
    g_hat: Optional[np.ndarray] = None
    q_hat = 0.0

    for it in range(n_iter):
        valid, f_min, f_max = find_shooting_roots(omega, eta, float(phi_arr[0]))
        if not valid:
            return None

        # Build dense progressive probe list to locate a guaranteed (undershoot, overshoot) pair
        lo_seed = f_min * (1.0 + 1e-10)
        probes: List[float] = [lo_seed]
        if f_max is None:
            val = lo_seed
            for _ in range(70):
                val *= 1.15
                probes.append(val)
                if val > 500.0:
                    break
        else:
            span = f_max - f_min
            for mult in (1.02, 1.06, 1.12, 1.22, 1.38, 1.60, 1.90, 2.40):
                cand = f_min * mult
                if lo_seed < cand < f_max - 1e-7 * span:
                    probes.append(cand)
            for frac in np.linspace(0.05, 0.96, 22):
                probes.append(f_min + float(frac) * span)
            for k_exp in range(2, 14):
                probes.append(f_max - span * (10.0 ** (-k_exp)))
            probes = sorted(set(p for p in probes if lo_seed <= p < f_max))

        lo: Optional[float] = None
        hi: Optional[float] = None
        for cand in probes:
            status, _, _ = integrate_rk4_shot(cand, omega, eta, r_grid, dr, phi_arr, a_arr, False)
            if status == "undershoot":
                lo = cand
            elif status == "overshoot":
                if lo is not None:
                    hi = cand
                    break
                else:
                    # First probe already overshot; tighten near f_min
                    hi = cand
                    break
            elif status == "blowup":
                # Nonlinear blowup at excessive f0 (eta=0): stop upward scan
                break

        if lo is None or hi is None or hi <= lo:
            return None

        # Bisection on f_hat(0)
        for _ in range(n_bisect):
            mid = 0.5 * (lo + hi)
            status, _, _ = integrate_rk4_shot(mid, omega, eta, r_grid, dr, phi_arr, a_arr, False)
            if status == "overshoot":
                hi = mid
            elif status == "undershoot":
                lo = mid
            else:
                # Bounded or blowup: narrow from the high side
                hi = mid

        f0_sol = 0.5 * (lo + hi)
        _, f_hat, g_hat = integrate_rk4_shot(f0_sol, omega, eta, r_grid, dr, phi_arr, a_arr, True)
        if f_hat is None or g_hat is None:
            return None

        # Locate clean asymptotic matching point before growing-mode departure
        f_peak = float(np.max(np.abs(f_hat)))
        g_peak = float(np.max(np.abs(g_hat)))
        if not (f_peak > 0.0 and g_peak > 0.0 and math.isfinite(f_peak) and math.isfinite(g_peak)):
            return None

        idx_f_peak = int(np.argmax(f_hat))
        idx_g_peak = int(np.argmax(g_hat))
        start_check = max(25, idx_f_peak + 8, idx_g_peak + 8)

        r_cut_idx = n_steps
        for i in range(6, n_steps + 1):
            if f_hat[i] <= 0.0 or g_hat[i] <= 0.0:
                r_cut_idx = i - 1
                break
            if i >= start_check:
                if f_hat[i] < 0.03 * f_peak and f_hat[i] > f_hat[i - 1]:
                    r_cut_idx = i - 1
                    break
                if g_hat[i] < 0.03 * g_peak and g_hat[i] > g_hat[i - 1]:
                    r_cut_idx = i - 1
                    break

        if r_cut_idx < start_check:
            return None
        if r_cut_idx < n_steps and (f_hat[r_cut_idx] > 0.08 * f_peak and g_hat[r_cut_idx] > 0.08 * g_peak):
            return None

        # Exact asymptotic Dirac-Coulomb tail matching for x > x_cut
        if r_cut_idx < n_steps:
            xc = r_grid[r_cut_idx]
            fc = max(0.0, float(f_hat[r_cut_idx]))
            coul_exp = (ALPHA * omega / kappa) if use_maxwell else 0.0
            r_tail = r_grid[r_cut_idx + 1:]
            decay = ((xc / r_tail) ** (1.0 + coul_exp)) * np.exp(-kappa * (r_tail - xc))
            f_hat[r_cut_idx + 1:] = fc * decay
            eff_phi = (ALPHA / r_tail) if use_maxwell else 0.0
            denom = np.maximum(1e-6, omega + 1.0 - eff_phi)
            g_hat[r_cut_idx + 1:] = ((kappa + (1.0 + coul_exp) / r_tail) / denom) * f_hat[r_cut_idx + 1:]

        q_hat = float(np.sum(4.0 * math.pi * (r_grid**2) * (f_hat**2 + g_hat**2) * w_simp))
        if not (q_hat > 0.0 and math.isfinite(q_hat)):
            return None

        if use_maxwell and it < n_iter - 1:
            inv_sq = 1.0 / math.sqrt(q_hat)
            phi_new, a_new = compute_maxwell_potentials(r_grid, dr, f_hat * inv_sq, g_hat * inv_sq, True)
            max_diff = float(np.max(np.abs(phi_new - phi_arr)) + np.max(np.abs(a_new - a_arr)))
            phi_arr = 0.75 * phi_new + 0.25 * phi_arr
            a_arr = 0.75 * a_new + 0.25 * a_arr
            if max_diff < 1e-10 and it >= 2:
                phi_arr, a_arr = phi_new, a_new
                break

    assert f_hat is not None and g_hat is not None

    # Normalize to unit charge Q = 1
    lambda_tilde = q_hat
    lambda_prime_tilde = eta * (q_hat**3)
    inv_sq = 1.0 / math.sqrt(q_hat)
    f_norm = f_hat * inv_sq
    g_norm = g_hat * inv_sq
    phi_arr, a_arr = compute_maxwell_potentials(r_grid, dr, f_norm, g_norm, use_maxwell)

    # Observables via independent finite-difference Hamiltonian + virial verification
    vol_w = 4.0 * math.pi * (r_grid**2) * w_simp
    f2 = f_norm * f_norm
    g2 = g_norm * g_norm
    j0 = f2 + g2
    fg = f_norm * g_norm
    rs2 = eval_rho_s2_avg(f_norm, g_norm)
    rs4 = eval_rho_s4_avg(f_norm, g_norm)

    df_dx = np.gradient(f_norm, dr, edge_order=2)
    dg_dx = np.gradient(g_norm, dr, edge_order=2)
    two_g_over_x = np.zeros_like(g_norm)
    two_g_over_x[0] = 2.0 * dg_dx[0]
    two_g_over_x[1:] = 2.0 * g_norm[1:] / r_grid[1:]

    e_mass = float(np.sum(vol_w * (f2 - g2)))
    e_kin = float(np.sum(vol_w * (f_norm * (dg_dx + two_g_over_x) - g_norm * df_dx)))
    e_elec = float(0.5 * np.sum(vol_w * phi_arr * j0))
    e_mag = float(-(2.0 / 3.0) * np.sum(vol_w * a_arr * fg))
    e_lambda = float(-0.5 * lambda_tilde * np.sum(vol_w * rs2))
    e_lambda_prime = float(0.25 * lambda_prime_tilde * np.sum(vol_w * rs4))

    e_direct = e_mass + e_kin + e_elec - e_mag + e_lambda + e_lambda_prime
    e_onshell = omega - e_elec + e_mag - e_lambda - 3.0 * e_lambda_prime
    virial_residual = (e_kin + e_elec - e_mag) + 3.0 * e_lambda + 9.0 * e_lambda_prime
    derrick_d2 = 6.0 * (12.0 * e_lambda_prime - abs(e_lambda))

    mu_tilde = float((16.0 * math.pi / 3.0) * np.sum((r_grid**3) * fg * w_simp))
    r_rms_bare = math.sqrt(max(0.0, float(np.sum(vol_w * (r_grid**2) * j0))))
    r_max_jphi_bare = float(r_grid[int(np.argmax(2.0 * fg))])

    # ---- HOPF FIBRATION DIAGNOSTICS ----
    # Exact check of |v_R|/c = |v_L|/c = 1 at equatorial and 45-degree latitudes
    speed_eq = np.sqrt((2.0 * fg) ** 2 + (f2 - g2) ** 2) / np.maximum(1e-300, j0)
    c45 = 0.5  # sin^2(45) = cos^2(45) = 1/2
    speed_45 = np.sqrt(
        (2.0 * g2 * c45) ** 2 + (2.0 * fg * math.sqrt(c45)) ** 2 + (f2) ** 2
    ) / np.maximum(1e-300, j0)
    mask_sig = j0 > 1e-12 * np.max(j0)
    max_speed_err = float(
        max(np.max(np.abs(speed_eq[mask_sig] - 1.0)), np.max(np.abs(speed_45[mask_sig] - 1.0)))
    )

    # Check crossings of g(r) / f(r) = 1 where density is non-negligible
    mask_core = j0 > 1e-8 * np.max(j0)
    ratio = np.divide(g_norm, np.maximum(1e-300, f_norm))
    max_g_over_f = float(np.max(ratio[mask_core])) if np.any(mask_core) else 0.0

    rho0_bare: Optional[float] = None
    rho1_bare: Optional[float] = None
    hopf_winding_local: Optional[float] = None
    diff_gf = g_norm - f_norm

    for i in range(1, n_steps):
        if not mask_core[i]:
            continue
        if rho0_bare is None and diff_gf[i - 1] <= 0.0 and diff_gf[i] > 0.0:
            # Linear interpolation of exact crossing g(rho_0) = f(rho_0)
            frac = -diff_gf[i - 1] / (diff_gf[i] - diff_gf[i - 1])
            rho0_bare = float(r_grid[i - 1] + frac * dr)
            u0 = float(f_norm[i - 1] + frac * (f_norm[i] - f_norm[i - 1]))
            slope_diff = float((diff_gf[i] - diff_gf[i - 1]) / dr)
            if rho0_bare > 0.0 and slope_diff > 0.0 and u0 > 0.0:
                hopf_winding_local = math.sqrt(u0 / (rho0_bare * slope_diff))
        elif rho0_bare is not None and rho1_bare is None and diff_gf[i - 1] >= 0.0 and diff_gf[i] < 0.0:
            frac = diff_gf[i - 1] / (diff_gf[i - 1] - diff_gf[i])
            rho1_bare = float(r_grid[i - 1] + frac * dr)

    # Physical electron calibration (only meaningful if E_tot > 0)
    if e_direct > 0.0:
        m0_mev = M_E_C2_MEV / e_direct
        lambda_bar_0 = LAMBDA_BAR_C * e_direct
        lambda_si = lambda_tilde * HBAR_C * (lambda_bar_0**2)
        lambda_prime_si = lambda_prime_tilde * HBAR_C * (lambda_bar_0**8)
        g_factor = 2.0 * e_direct * mu_tilde
        r_rms_rc = 2.0 * e_direct * r_rms_bare
        r_max_jphi_rc = 2.0 * e_direct * r_max_jphi_bare
        rho0_rc = (2.0 * e_direct * rho0_bare) if rho0_bare is not None else None
    else:
        m0_mev = math.nan
        lambda_si = math.nan
        lambda_prime_si = math.nan
        g_factor = math.nan
        r_rms_rc = math.nan
        r_max_jphi_rc = math.nan
        rho0_rc = None

    eta_crit = get_eta_bulk(omega, float(phi_arr[0]))
    eta_frac = eta / eta_crit if eta_crit > 0.0 else 0.0

    return HopfSolitonSolution(
        omega=omega,
        eta=eta,
        eta_frac=eta_frac,
        f0=f0_sol,
        q_hat=q_hat,
        lambda_tilde=lambda_tilde,
        lambda_prime_tilde=lambda_prime_tilde,
        lambda_si=lambda_si,
        lambda_prime_si=lambda_prime_si,
        m0_mev=m0_mev,
        e_direct=e_direct,
        e_onshell=e_onshell,
        e_mass=e_mass,
        e_kin=e_kin,
        e_elec=e_elec,
        e_mag=e_mag,
        e_lambda=e_lambda,
        e_lambda_prime=e_lambda_prime,
        virial_residual=virial_residual,
        derrick_d2=derrick_d2,
        mu_tilde=mu_tilde,
        g_factor=g_factor,
        r_rms_bare=r_rms_bare,
        r_rms_rc=r_rms_rc,
        r_max_jphi_rc=r_max_jphi_rc,
        max_g_over_f=max_g_over_f,
        rho0_bare=rho0_bare,
        rho1_bare=rho1_bare,
        rho0_rc=rho0_rc,
        hopf_winding_local=hopf_winding_local,
        max_speed_err=max_speed_err,
        vk_slope=None,
        r_grid=r_grid,
        f_norm=f_norm,
        g_norm=g_norm,
        phi_arr=phi_arr,
        a_arr=a_arr,
    )


def attach_vk_slope(sol: HopfSolitonSolution, use_maxwell: bool = True, dw: float = 0.005) -> HopfSolitonSolution:
    """Computes the Vakhitov-Kolokolov slope dQ_hat / d omega_tilde at fixed eta."""
    s_m = solve_soliton(max(-0.95, sol.omega - dw), sol.eta, use_maxwell, n_steps=1400, max_picard=5, n_bisect=48)
    s_p = solve_soliton(min(0.975, sol.omega + dw), sol.eta, use_maxwell, n_steps=1400, max_picard=5, n_bisect=48)
    if s_m is not None and s_p is not None:
        sol.vk_slope = (s_p.q_hat - s_m.q_hat) / (s_p.omega - s_m.omega)
    elif s_p is not None and s_p.omega > sol.omega:
        sol.vk_slope = (s_p.q_hat - sol.q_hat) / (s_p.omega - sol.omega)
    elif s_m is not None and sol.omega > s_m.omega:
        sol.vk_slope = (sol.q_hat - s_m.q_hat) / (sol.omega - s_m.omega)
    return sol


# =============================================================================
# 6. 3D CHIRAL STREAMLINE INTEGRATOR (v_R AND v_L AT EXACT SPEED c)
# =============================================================================
def eval_chiral_velocity_xyz(
    x: float,
    y: float,
    z: float,
    sol: HopfSolitonSolution,
    chirality: int = +1,
) -> Tuple[float, float, float]:
    """
    Evaluates the exact local chiral velocity v_{R,L}(x, y, z) / c in Cartesian
    coordinates (positions in dimensionless units of x_bare = r / lambda_bar_0)
    directly from the converged numerical profiles f(r) and g(r).
      chirality = +1 -> v_R / c  (right-handed Hopf fibration)
      chirality = -1 -> v_L / c  (left-handed opposite-chirality Hopf fibration)
    """
    rho = math.hypot(x, y)
    r = math.hypot(rho, z)
    if rho < 1e-12 or r < 1e-12:
        return (0.0, 0.0, float(chirality))

    # Linear interpolation of numerical profiles f(r), g(r)
    dr = float(sol.r_grid[1] - sol.r_grid[0])
    idx_f = r / dr
    n_max = len(sol.r_grid) - 1
    if idx_f >= n_max:
        f_val = float(sol.f_norm[n_max])
        g_val = float(sol.g_norm[n_max])
    else:
        i = int(idx_f)
        t = idx_f - i
        f_val = float(sol.f_norm[i] + t * (sol.f_norm[i + 1] - sol.f_norm[i]))
        g_val = float(sol.g_norm[i] + t * (sol.g_norm[i + 1] - sol.g_norm[i]))

    f2 = f_val * f_val
    g2 = g_val * g_val
    j0 = f2 + g2
    if j0 <= 1e-300:
        return (0.0, 0.0, float(chirality))

    sin_th = rho / r
    cos_th = z / r
    v_rho = chirality * (2.0 * g2 * sin_th * cos_th) / j0
    v_phi = (2.0 * f_val * g_val * sin_th) / j0
    v_z = chirality * (f2 + g2 * (cos_th * cos_th - sin_th * sin_th)) / j0

    cos_ph = x / rho
    sin_ph = y / rho
    vx = v_rho * cos_ph - v_phi * sin_ph
    vy = v_rho * sin_ph + v_phi * cos_ph
    return (vx, vy, v_z)


def integrate_chiral_streamline(
    sol: HopfSolitonSolution,
    rho_seed: float,
    chirality: int = +1,
    ds: float = 0.025,
    max_steps: int = 8000,
    stop_after_one_poloidal_loop: bool = False,
) -> Tuple[np.ndarray, Optional[float], Optional[float]]:
    """
    Integrates a 3D streamline of v_R/c (+1) or v_L/c (-1) starting at (rho_seed, 0, 0)
    using 4th-order Runge-Kutta. Also measures exact poloidal loop closure error and
    the toroidal winding number q_Hopf = Delta_phi / (2 pi) over one poloidal period.
    """
    pts = [(rho_seed, 0.0, 0.0)]
    x, y, z = rho_seed, 0.0, 0.0
    phi_cum = 0.0
    prev_z = 0.0
    prev_rho = rho_seed
    half_crossings = 0
    closure_err: Optional[float] = None
    winding_q: Optional[float] = None
    r_escape = float(sol.r_grid[-1]) * 0.92

    for step in range(max_steps):
        k1 = eval_chiral_velocity_xyz(x, y, z, sol, chirality)
        k2 = eval_chiral_velocity_xyz(x + 0.5 * ds * k1[0], y + 0.5 * ds * k1[1], z + 0.5 * ds * k1[2], sol, chirality)
        k3 = eval_chiral_velocity_xyz(x + 0.5 * ds * k2[0], y + 0.5 * ds * k2[1], z + 0.5 * ds * k2[2], sol, chirality)
        k4 = eval_chiral_velocity_xyz(x + ds * k3[0], y + ds * k3[1], z + ds * k3[2], sol, chirality)

        xn = x + (ds / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        yn = y + (ds / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        zn = z + (ds / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])

        # Accumulate continuous toroidal angle dphi
        dphi = math.atan2(x * yn - y * xn, x * xn + y * yn)
        phi_cum += dphi

        rho_n = math.hypot(xn, yn)
        r_n = math.hypot(rho_n, zn)
        pts.append((xn, yn, zn))

        # Detect return crossing of equatorial plane z = 0 with same orientation as start
        if step > 10:
            crossed = (prev_z < 0.0 <= zn) if chirality == +1 else (prev_z > 0.0 >= zn)
            if crossed:
                half_crossings += 1
                frac = abs(prev_z) / max(1e-15, abs(zn - prev_z))
                rho_cross = prev_rho + frac * (rho_n - prev_rho)
                phi_cross = phi_cum - (1.0 - frac) * dphi
                if closure_err is None:
                    closure_err = abs(rho_cross - rho_seed) / max(1e-9, rho_seed)
                    winding_q = abs(phi_cross) / (2.0 * math.pi)
                if stop_after_one_poloidal_loop:
                    break

        x, y, z = xn, yn, zn
        prev_z = zn
        prev_rho = rho_n
        if r_n > r_escape:
            break

    return np.array(pts, dtype=np.float64), closure_err, winding_q


# =============================================================================
# 7. 2D PHASE-SPACE EXPLORATION OVER (omega_tilde, eta / eta_bulk)
# =============================================================================
def run_phase_space_scan() -> Dict[str, object]:
    """
    Scans the full relativistic parameter plane (omega_tilde, eta/eta_bulk) to map:
      - Existence of localized solutions,
      - Positive bound energy (0 < E_tilde < 1),
      - Hopf poloidal reversal (max(g/f) > 1),
      - Derrick radial stability (E''(1) > 0),
      - Vakhitov-Kolokolov stability (dQ_hat / d omega_tilde < 0).
    """
    omegas = np.array([
        -0.65, -0.55, -0.45, -0.35, -0.25, -0.18, -0.12, -0.06, -0.02,
        0.02, 0.08, 0.15, 0.22, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.88, 0.92
    ], dtype=np.float64)
    fracs = np.array([0.00, 0.12, 0.25, 0.38, 0.50, 0.62, 0.72, 0.80, 0.86, 0.91], dtype=np.float64)

    n_w = len(omegas)
    n_f = len(fracs)
    max_gf_grid = np.full((n_f, n_w), np.nan)
    e_grid = np.full((n_f, n_w), np.nan)
    gfac_grid = np.full((n_f, n_w), np.nan)
    derrick_grid = np.full((n_f, n_w), np.nan)
    qhat_grid = np.full((n_f, n_w), np.nan)
    eta_grid = np.full((n_f, n_w), np.nan)

    candidates: List[HopfSolitonSolution] = []

    print(f"  Scanning {n_w} x {n_f} = {n_w * n_f} points over omega in [{omegas[0]:.2f}, {omegas[-1]:.2f}]...")
    for iw, w in enumerate(omegas):
        eta_b = get_eta_bulk(float(w), 0.0)
        n_ok_w = 0
        n_hopf_w = 0
        for jf, fr in enumerate(fracs):
            eta = float(fr) * eta_b
            # Fast coarse solve (without Maxwell; EM shift is ~0.1%, restored in full-precision step)
            sol = solve_soliton(float(w), eta, use_maxwell=False, n_steps=420, max_picard=1, n_bisect=36)
            if sol is None:
                continue
            n_ok_w += 1
            max_gf_grid[jf, iw] = sol.max_g_over_f
            e_grid[jf, iw] = sol.e_direct
            gfac_grid[jf, iw] = sol.g_factor
            derrick_grid[jf, iw] = sol.derrick_d2
            qhat_grid[jf, iw] = sol.q_hat
            eta_grid[jf, iw] = eta
            if sol.has_hopf_reversal:
                n_hopf_w += 1
                candidates.append(sol)
        print(f"    omega = {w:+5.2f} : converged {n_ok_w:2d}/{n_f}, Hopf reversal (g/f > 1): {n_hopf_w:2d}")

    # Estimate Vakhitov-Kolokolov slope dQ/dw at fixed eta on the coarse grid by checking neighbor solves
    vk_grid = np.full((n_f, n_w), np.nan)
    for jf in range(n_f):
        for iw in range(n_w):
            if not math.isfinite(qhat_grid[jf, iw]):
                continue
            w = float(omegas[iw])
            eta = float(eta_grid[jf, iw])
            dw = 0.006
            s_m = solve_soliton(max(-0.92, w - dw), eta, use_maxwell=False, n_steps=380, max_picard=1, n_bisect=34)
            s_p = solve_soliton(min(0.96, w + dw), eta, use_maxwell=False, n_steps=380, max_picard=1, n_bisect=34)
            if s_m is not None and s_p is not None:
                vk_grid[jf, iw] = (s_p.q_hat - s_m.q_hat) / (s_p.omega - s_m.omega)
            elif s_p is not None:
                vk_grid[jf, iw] = (s_p.q_hat - qhat_grid[jf, iw]) / (s_p.omega - w)
            elif s_m is not None:
                vk_grid[jf, iw] = (qhat_grid[jf, iw] - s_m.q_hat) / (w - s_m.omega)

    return {
        "omegas": omegas,
        "fracs": fracs,
        "max_gf_grid": max_gf_grid,
        "e_grid": e_grid,
        "gfac_grid": gfac_grid,
        "derrick_grid": derrick_grid,
        "vk_grid": vk_grid,
        "qhat_grid": qhat_grid,
        "eta_grid": eta_grid,
        "candidates": candidates,
    }


def select_and_refine_best_hopf(scan: Dict[str, object]) -> Tuple[Optional[HopfSolitonSolution], List[Tuple[str, HopfSolitonSolution]]]:
    """
    Ranks all Hopf-fibration candidates (max(g/f) > 1) by physical viability:
      Tier 1: Positive bound energy (0 < E~ < 1) + VK stable + Derrick stable (3/3!)
      Tier 2: Positive bound energy (0 < E~ < 1) + Derrick stable (2/3)
      Tier 3: Positive bound energy (0 < E~ < 1) (1/3)
      Tier 4: Positive energy (E~ > 0)
      Tier 5: Any converged Hopf soliton (even if E~ <= 0, for complete scientific diagnosis)
    Then re-solves the best candidates at full publication accuracy WITH self-consistent Maxwell.
    """
    omegas = scan["omegas"]
    fracs = scan["fracs"]
    max_gf_grid = scan["max_gf_grid"]
    e_grid = scan["e_grid"]
    derrick_grid = scan["derrick_grid"]
    vk_grid = scan["vk_grid"]
    eta_grid = scan["eta_grid"]

    scored: List[Tuple[int, float, float, float]] = []
    for jf in range(len(fracs)):
        for iw in range(len(omegas)):
            mgf = float(max_gf_grid[jf, iw])
            ev = float(e_grid[jf, iw])
            dv = float(derrick_grid[jf, iw])
            vv = float(vk_grid[jf, iw])
            if not (math.isfinite(mgf) and mgf > 1.02 and math.isfinite(ev)):
                continue
            pos = ev > 0.0
            bnd = pos and ev < 1.0
            d_ok = math.isfinite(dv) and dv > 0.0
            vk_ok = math.isfinite(vv) and vv < 0.0

            if bnd and d_ok and vk_ok:
                tier = 1
                # Prefer strong clear Hopf reversal + highest g-factor (closest to 2)
                metric = -float(scan["gfac_grid"][jf, iw]) if math.isfinite(scan["gfac_grid"][jf, iw]) else 0.0
            elif bnd and d_ok:
                tier = 2
                metric = -ev
            elif bnd:
                tier = 3
                metric = -ev
            elif pos:
                tier = 4
                metric = abs(ev - 1.0)
            else:
                tier = 5
                metric = -ev
            scored.append((tier, metric, float(omegas[iw]), float(eta_grid[jf, iw])))

    scored.sort(key=lambda t: (t[0], t[1]))

    refined_list: List[Tuple[str, HopfSolitonSolution]] = []
    best_sol: Optional[HopfSolitonSolution] = None

    # Refine top distinct Hopf candidates with full self-consistent Maxwell + high resolution
    picked_w: List[float] = []
    for tier, _, w_cand, eta_cand in scored:
        if len(refined_list) >= 4:
            break
        if any(abs(w_cand - wp) < 0.04 for wp in picked_w) and len(refined_list) >= 1:
            continue
        sol = solve_soliton(w_cand, eta_cand, use_maxwell=True, n_steps=2400, max_picard=8, n_bisect=56)
        if sol is None or not sol.has_hopf_reversal:
            continue
        attach_vk_slope(sol, use_maxwell=True)
        picked_w.append(w_cand)
        tag = f"Hopf (w={sol.omega:+.2f}, eta/eb={sol.eta_frac:.2f})"
        refined_list.append((tag, sol))
        if best_sol is None:
            best_sol = sol

    # Also add the calibrated non-Hopf reference (omega = 0.900) for direct comparison
    ref_eta = 0.85 * get_eta_bulk(0.900, 0.005)
    ref_sol = solve_soliton(0.900, ref_eta, use_maxwell=True, n_steps=2400, max_picard=8, n_bisect=56)
    if ref_sol is not None:
        attach_vk_slope(ref_sol, use_maxwell=True)
        refined_list.append(("Ref. g~2 (no Hopf rev.)", ref_sol))

    return best_sol, refined_list


# =============================================================================
# 8. PUBLICATION-QUALITY VISUALIZATIONS
# =============================================================================
def configure_journal_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 10.5,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.6,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "axes.linewidth": 0.9,
        "lines.linewidth": 1.8,
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "mathtext.fontset": "cm",
    })


def plot_phase_diagram(scan: Dict[str, object], best_hopf: Optional[HopfSolitonSolution]) -> None:
    """Figure 1: 2D phase map of Hopf reversal max(g/f) > 1 vs stability & binding."""
    configure_journal_style()
    omegas = scan["omegas"]
    fracs = scan["fracs"]
    max_gf = scan["max_gf_grid"]
    e_grid = scan["e_grid"]
    d_grid = scan["derrick_grid"]
    vk_grid = scan["vk_grid"]

    W, F = np.meshgrid(omegas, fracs)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Panel (a): Heatmap of max(g/f) + Hopf threshold contour = 1.0 + E~ = 0 and E~ = 1
    mgf_clip = np.clip(max_gf, 0.0, 2.5)
    im = ax1.pcolormesh(W, F, mgf_clip, shading="nearest", cmap="magma", vmin=0.0, vmax=2.2)
    cbar = fig.colorbar(im, ax=ax1, pad=0.02)
    cbar.set_label(r"Peak relativistic ratio $\max(g/f)$")

    if np.nanmax(max_gf) > 1.0 and np.nanmin(max_gf) < 1.0:
        cs_h = ax1.contour(W, F, max_gf, levels=[1.0], colors=["#38bdf8"], linewidths=2.2)
        ax1.clabel(cs_h, fmt={1.0: "Hopf threshold (g/f=1)"}, fontsize=8.2)
    if np.nanmax(e_grid) > 0.0 and np.nanmin(e_grid) < 0.0:
        cs_e0 = ax1.contour(W, F, e_grid, levels=[0.0], colors=["#facc15"], linestyles="--", linewidths=1.6)
        ax1.clabel(cs_e0, fmt={0.0: r"$\tilde{E}=0$"}, fontsize=8.2)
    if np.nanmax(e_grid) > 1.0 and np.nanmin(e_grid) < 1.0:
        cs_e1 = ax1.contour(W, F, e_grid, levels=[1.0], colors=["#4ade80"], linestyles=":", linewidths=1.6)
        ax1.clabel(cs_e1, fmt={1.0: r"$\tilde{E}=1$"}, fontsize=8.2)

    if best_hopf is not None:
        ax1.plot([best_hopf.omega], [best_hopf.eta_frac], marker="*", markersize=11,
                 color="#38bdf8", markeredgecolor="black", markeredgewidth=0.8, zorder=10,
                 label="Best Hopf soliton")
        ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.88)

    ax1.axvline(0.0, color="white", linestyle=":", alpha=0.55, linewidth=0.9)
    ax1.set_xlabel(r"Dimensionless eigenfrequency $\tilde{\omega} = \hbar\omega / (m_0 c^2)$")
    ax1.set_ylabel(r"Saturation fraction $\eta / \eta_{\mathrm{bulk}}(\tilde{\omega})$")
    ax1.set_title(r"(a) Hopf poloidal-reversal domain ($\max(g/f) > 1$)")

    # Panel (b): Classification map (0=none, 1=unphysical/unbound, 2=bound+Hopf, 3=triply-stable non-Hopf, 4=triply-stable Hopf!)
    cls = np.zeros_like(e_grid)
    for jf in range(len(fracs)):
        for iw in range(len(omegas)):
            ev = e_grid[jf, iw]
            mg = max_gf[jf, iw]
            dv = d_grid[jf, iw]
            vv = vk_grid[jf, iw]
            if not math.isfinite(ev):
                cls[jf, iw] = 0
                continue
            pos_bnd = (0.0 < ev < 1.0)
            d_ok = math.isfinite(dv) and dv > 0.0
            vk_ok = math.isfinite(vv) and vv < 0.0
            hopf = math.isfinite(mg) and mg > 1.0

            if pos_bnd and d_ok and vk_ok and hopf:
                cls[jf, iw] = 5  # Gold: Triply-stable HOPF!
            elif pos_bnd and d_ok and hopf:
                cls[jf, iw] = 4  # Cyan: Bound + Derrick + Hopf (VK unstable)
            elif pos_bnd and hopf:
                cls[jf, iw] = 3  # Blue: Bound + Hopf (Derrick unstable)
            elif pos_bnd and d_ok and vk_ok:
                cls[jf, iw] = 2  # Green: Triply-stable (open helices, g/f < 1)
            else:
                cls[jf, iw] = 1  # Gray: Other (unbound or E <= 0 or unstable)

    from matplotlib.colors import ListedColormap, BoundaryNorm
    cmap_cls = ListedColormap(["#0f172a", "#64748b", "#16a34a", "#3b82f6", "#06b6d4", "#f59e0b"])
    norm_cls = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5], cmap_cls.N)
    ax2.pcolormesh(W, F, cls, shading="nearest", cmap=cmap_cls, norm=norm_cls)

    if best_hopf is not None:
        ax2.plot([best_hopf.omega], [best_hopf.eta_frac], marker="*", markersize=11,
                 color="white", markeredgecolor="black", markeredgewidth=0.9, zorder=10)

    # Custom legend patches for classification map
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#f59e0b", label=r"Triply-stable Hopf (3/3 + $g/f>1$)"),
        Patch(facecolor="#06b6d4", label=r"Bound + Derrick + Hopf (VK instab.)"),
        Patch(facecolor="#3b82f6", label=r"Bound + Hopf (Derrick instab.)"),
        Patch(facecolor="#16a34a", label=r"Triply-stable non-Hopf ($g/f<1$)"),
        Patch(facecolor="#64748b", label=r"Unbound / $\tilde{E}\leq 0$ / partial"),
    ]
    ax2.axvline(0.0, color="white", linestyle=":", alpha=0.6, linewidth=0.9)
    ax2.set_xlabel(r"Dimensionless eigenfrequency $\tilde{\omega} = \hbar\omega / (m_0 c^2)$")
    ax2.set_ylabel(r"Saturation fraction $\eta / \eta_{\mathrm{bulk}}(\tilde{\omega})$")
    ax2.set_title(r"(b) Stability vs. Hopf-fibration phase map of Eq. (10)")
    ax2.legend(handles=legend_handles, loc="lower left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout()
    fig.savefig("fig_hopf_phase_diagram.pdf")
    fig.savefig("fig_hopf_phase_diagram.png")
    plt.close(fig)


def plot_hopf_soliton_profiles(sol: HopfSolitonSolution) -> None:
    """Figure 2: Profiles f, g, axial velocity reversal v_{R,z}/c at rho_0, and Derrick stability."""
    configure_journal_style()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 3.9))

    use_rc = sol.is_positive_energy
    scale_r = (2.0 * sol.e_direct) if use_rc else 1.0
    r_axis = sol.r_grid * scale_r
    r_label = r"Radial coordinate $r / r_c$" if use_rc else r"Dimensionless radius $x = r / \bar{\lambda}_0$"
    rho0_plot = (sol.rho0_bare * scale_r) if sol.rho0_bare is not None else None
    r_lim = min(float(r_axis[-1]), max(4.0, (sol.r_rms_bare * scale_r) * 3.2))
    mask = r_axis <= r_lim

    # Panel (a): Profiles f(r), g(r), scaled toroidal current, and Maxwell potential
    j_phi = 2.0 * sol.f_norm * sol.g_norm
    j_scale = max(1.0, round(0.45 * float(np.max(sol.f_norm)) / max(1e-12, float(np.max(j_phi)))))
    ax1.plot(r_axis[mask], sol.f_norm[mask], color="#005f99", label=r"$f(r)$ (upper)")
    ax1.plot(r_axis[mask], sol.g_norm[mask], color="#c0392b", linestyle="--", label=r"$g(r)$ (lower)")
    ax1.plot(r_axis[mask], j_scale * j_phi[mask], color="#d97706", linestyle="-.",
             label=rf"${int(j_scale)}\,j_\varphi(r,\pi/2)$")
    if rho0_plot is not None:
        ax1.axvline(rho0_plot, color="#0f766e", linestyle=":", linewidth=1.4,
                    label=rf"Hopf ring $\rho_0 = {rho0_plot:.2f}$")
    ax1.set_xlabel(r_label)
    ax1.set_ylabel(r"Normalized profiles")
    ax1.set_title(rf"(a) Profiles ($\tilde{{\omega}}={sol.omega:+.3f}$, $\max(g/f)={sol.max_g_over_f:.2f}$)")
    ax1.set_xlim(0.0, r_lim)
    ax1.set_ylim(0.0, None)
    ax1.grid(True, alpha=0.25, linewidth=0.6)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.0)

    # Panel (b): Equatorial chiral velocities v_{R,z}/c, v_{L,z}/c, and v_{R,phi}/c
    j0 = np.maximum(1e-300, sol.f_norm**2 + sol.g_norm**2)
    vr_z = (sol.f_norm**2 - sol.g_norm**2) / j0
    vl_z = -vr_z
    v_phi = (2.0 * sol.f_norm * sol.g_norm) / j0

    ax2.plot(r_axis[mask], vr_z[mask], color="#005f99", label=r"$v_{R,z}(\rho,0)/c$")
    ax2.plot(r_axis[mask], vl_z[mask], color="#c0392b", linestyle="--", label=r"$v_{L,z}(\rho,0)/c$")
    ax2.plot(r_axis[mask], v_phi[mask], color="#d97706", linestyle="-.", label=r"$v_{R,\varphi}/c = v_{L,\varphi}/c$")
    ax2.axhline(0.0, color="#64748b", linestyle=":", linewidth=0.9)
    if rho0_plot is not None:
        ax2.axvline(rho0_plot, color="#0f766e", linestyle=":", linewidth=1.4)
        ax2.plot([rho0_plot], [1.0], "o", color="#d97706", markersize=5.5, zorder=6)
        ax2.plot([rho0_plot], [0.0], "o", color="#0f766e", markersize=5.5, zorder=6)
    ax2.set_xlabel(r_label)
    ax2.set_ylabel(r"Equatorial chiral velocities (units $c$)")
    ax2.set_title(r"(b) Poloidal reversal at $\rho_0$ ($|\mathbf{v}_{R,L}| \equiv c$)")
    ax2.set_xlim(0.0, r_lim)
    ax2.set_ylim(-1.12, 1.12)
    ax2.grid(True, alpha=0.25, linewidth=0.6)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.0)

    # Panel (c): Derrick radial scaling E(sigma)
    sigma = np.linspace(0.45, 2.25, 300)
    k_tot = sol.e_kin + sol.e_elec - sol.e_mag
    e_with = sol.e_mass + k_tot / sigma + sol.e_lambda / (sigma**3) + sol.e_lambda_prime / (sigma**9)
    e_nosat = sol.e_mass + k_tot / sigma + sol.e_lambda / (sigma**3)
    norm_e = sol.e_direct if sol.e_direct > 0.05 else 1.0
    ylabel_e = r"$E(\sigma) / (m_e c^2)$" if sol.e_direct > 0.05 else r"$\tilde{E}(\sigma) = E(\sigma)/(m_0 c^2)$"

    ax3.plot(sigma, e_with / norm_e, color="#15803d" if sol.is_derrick_stable else "#d97706",
             label=r"With saturation ($\lambda' > 0$)")
    ax3.plot(sigma, e_nosat / norm_e, color="#c0392b", linestyle="--", label=r"Without saturation ($\lambda'=0$)")
    ax3.plot([1.0], [sol.e_direct / norm_e], "o",
             color="#15803d" if sol.is_derrick_stable else "#d97706", markersize=5.5, zorder=6)
    ax3.axhline(sol.e_direct / norm_e, color="#64748b", linestyle=":", linewidth=0.9)
    y_center = sol.e_direct / norm_e
    ax3.set_xlim(0.45, 2.25)
    ax3.set_ylim(y_center - 0.65, y_center + 0.85)
    ax3.set_xlabel(r"Radial scaling $\sigma = R / R_{\mathrm{eq}}$")
    ax3.set_ylabel(ylabel_e)
    stab_tag = "stable ($E''>0$)" if sol.is_derrick_stable else "saddle ($E''<0$)"
    ax3.set_title(rf"(c) Derrick stability: {stab_tag}")
    ax3.grid(True, alpha=0.25, linewidth=0.6)
    ax3.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.0)

    fig.tight_layout()
    fig.savefig("fig_hopf_soliton_profiles.pdf")
    fig.savefig("fig_hopf_soliton_profiles.png")
    plt.close(fig)


def plot_hopf_streamlines_3d(sol: HopfSolitonSolution) -> Tuple[Optional[float], Optional[float]]:
    """
    Figure 3: Directly integrates the 3D streamlines of v_R(r) and v_L(r) (speed c)
    from the converged numerical Dirac-Maxwell profiles f(r), g(r) to display the
    opposite-chirality closed Hopf-like toroidal fibrations inside the soliton.
    """
    assert sol.rho0_bare is not None
    configure_journal_style()

    rho0 = sol.rho0_bare
    use_rc = sol.is_positive_energy
    scale_r = (2.0 * sol.e_direct) if use_rc else 1.0
    unit_lbl = r"$r_c$" if use_rc else r"$\bar{\lambda}_0$"

    fig = plt.figure(figsize=(11.4, 4.8))
    ax_mer = fig.add_subplot(1, 2, 1)
    ax_3d = fig.add_subplot(1, 2, 2, projection="3d")

    # Seed nested toroidal surfaces around the critical equatorial ring rho_0
    seed_fracs = [0.55, 0.72, 0.86]
    colors_r = ["#0369a1", "#0284c7", "#38bdf8"]
    colors_l = ["#b91c1c", "#dc2626", "#f97316"]

    best_closure: Optional[float] = None
    best_winding: Optional[float] = None

    # ---- Panel (a): Meridional (rho, z) poloidal cross-section ----
    for idx, sf in enumerate(seed_fracs):
        rho_seed = sf * rho0
        pts_r, err_r, q_r = integrate_chiral_streamline(
            sol, rho_seed, chirality=+1, ds=0.018 * rho0, max_steps=6000, stop_after_one_poloidal_loop=True
        )
        pts_l, _, _ = integrate_chiral_streamline(
            sol, rho_seed, chirality=-1, ds=0.018 * rho0, max_steps=6000, stop_after_one_poloidal_loop=True
        )
        if idx == 1:
            best_closure, best_winding = err_r, q_r

        rho_r = np.hypot(pts_r[:, 0], pts_r[:, 1]) * scale_r
        z_r = pts_r[:, 2] * scale_r
        ax_mer.plot(rho_r, z_r, color=colors_r[idx], linewidth=1.7,
                    label=r"$\mathbf{j}_R$ (closed poloidal)" if idx == 1 else None)
        ax_mer.plot(-rho_r, z_r, color=colors_l[idx], linewidth=1.7, linestyle="--",
                    label=r"$\mathbf{j}_L$ (opposite poloidal)" if idx == 1 else None)

        # Direction arrows on the middle torus
        if idx == 1 and len(rho_r) > 40:
            k_a = len(rho_r) // 4
            ax_mer.annotate("", xy=(rho_r[k_a + 3], z_r[k_a + 3]), xytext=(rho_r[k_a], z_r[k_a]),
                            arrowprops=dict(arrowstyle="->", color=colors_r[idx], lw=1.8))
            rho_l = np.hypot(pts_l[:, 0], pts_l[:, 1]) * scale_r
            z_l = pts_l[:, 2] * scale_r
            k_b = len(rho_l) // 4
            ax_mer.annotate("", xy=(-rho_l[k_b + 3], z_l[k_b + 3]), xytext=(-rho_l[k_b], z_l[k_b]),
                            arrowprops=dict(arrowstyle="->", color=colors_l[idx], lw=1.8))

    # Central rectilinear Hopf fibers on rho = 0 (v_R = +c e_z, v_L = -c e_z)
    extent = 2.6 * rho0 * scale_r
    ax_mer.axvline(0.0, color="#475569", linestyle=":", linewidth=1.0)
    ax_mer.annotate("", xy=(0.06 * rho0 * scale_r, 0.75 * extent), xytext=(0.06 * rho0 * scale_r, -0.75 * extent),
                    arrowprops=dict(arrowstyle="->", color="#0284c7", lw=1.5))
    ax_mer.annotate("", xy=(-0.06 * rho0 * scale_r, -0.75 * extent), xytext=(-0.06 * rho0 * scale_r, 0.75 * extent),
                    arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.5))

    # Critical equatorial ring points (+rho_0, 0) and (-rho_0, 0)
    ax_mer.plot([rho0 * scale_r, -rho0 * scale_r], [0.0, 0.0], "o", color="#facc15",
                markeredgecolor="black", markersize=7.0, zorder=8,
                label=rf"Critical ring $\rho_0 = {rho0 * scale_r:.2f}$ {unit_lbl}")
    ax_mer.set_xlim(-extent, extent)
    ax_mer.set_ylim(-extent, extent)
    ax_mer.set_aspect("equal")
    ax_mer.set_xlabel(rf"Cylindrical $\pm\rho$ ({unit_lbl}): right $= \mathbf{{j}}_R$, left $= \mathbf{{j}}_L$")
    ax_mer.set_ylabel(rf"Spin axis $z$ ({unit_lbl})")
    ax_mer.set_title(r"(a) Closed poloidal loops of numerical $\mathbf{j}_R, \mathbf{j}_L$")
    ax_mer.grid(True, alpha=0.22, linewidth=0.6)
    ax_mer.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.0)

    # ---- Panel (b): 3D Opposite-Chirality Hopf-like Streamlines ----
    # Integrate multi-turn streamlines on an inner and middle torus
    pts_3d_r, _, _ = integrate_chiral_streamline(
        sol, 0.72 * rho0, chirality=+1, ds=0.025 * rho0, max_steps=1600, stop_after_one_poloidal_loop=False
    )
    pts_3d_l, _, _ = integrate_chiral_streamline(
        sol, 0.72 * rho0, chirality=-1, ds=0.025 * rho0, max_steps=1600, stop_after_one_poloidal_loop=False
    )
    pts_3d_r *= scale_r
    pts_3d_l *= scale_r

    ax_3d.plot(pts_3d_r[:, 0], pts_3d_r[:, 1], pts_3d_r[:, 2],
               color="#0284c7", linewidth=1.35, alpha=0.92, label=r"$\mathbf{j}_R$ ($|\mathbf{v}_R|=c$)")
    ax_3d.plot(pts_3d_l[:, 0], pts_3d_l[:, 1], pts_3d_l[:, 2],
               color="#dc2626", linewidth=1.20, alpha=0.78, label=r"$\mathbf{j}_L$ ($|\mathbf{v}_L|=c$)")

    # Plot critical equatorial ring rho_0 (co-rotating lightlike circle v_R = v_L = +c e_phi)
    ang = np.linspace(0.0, 2.0 * math.pi, 200)
    ax_3d.plot(rho0 * scale_r * np.cos(ang), rho0 * scale_r * np.sin(ang), np.zeros_like(ang),
               color="#eab308", linewidth=2.4, label=r"Core ring $\rho_0$ ($v_{R,L}=+c\hat{e}_\varphi$)")

    # Central spin axis rho = 0
    z_ax = np.linspace(-0.85 * extent, 0.85 * extent, 20)
    ax_3d.plot(np.zeros_like(z_ax), np.zeros_like(z_ax), z_ax, color="#475569", linestyle=":", linewidth=1.2)

    lim3d = 0.92 * extent
    ax_3d.set_xlim(-lim3d, lim3d)
    ax_3d.set_ylim(-lim3d, lim3d)
    ax_3d.set_zlim(-lim3d, lim3d)
    ax_3d.set_xlabel(rf"$x$ ({unit_lbl})")
    ax_3d.set_ylabel(rf"$y$ ({unit_lbl})")
    ax_3d.set_zlabel(rf"$z$ ({unit_lbl})")
    ax_3d.view_init(elev=24, azim=38)
    q_txt = rf"$q_{{\mathrm{{Hopf}}}} = {best_winding:.2f}$" if best_winding is not None else ""
    ax_3d.set_title(rf"(b) 3D opposite-chirality Hopf tori ({q_txt})")
    ax_3d.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout()
    fig.savefig("fig_hopf_streamlines_3d.pdf")
    fig.savefig("fig_hopf_streamlines_3d.png")
    plt.close(fig)

    return best_closure, best_winding


# =============================================================================
# 9. REPORT EXPORT & MAIN EXECUTION
# =============================================================================
def write_report(
    best_hopf: Optional[HopfSolitonSolution],
    refined_list: List[Tuple[str, HopfSolitonSolution]],
    closure_err: Optional[float],
    winding_q: Optional[float],
    filename: str = "hopf_soliton_report.txt",
) -> str:
    """Writes a concise, transparent scientific report of all numerical findings."""
    lines: List[str] = []
    lines.append("=" * 84)
    lines.append(" NUMERICAL REPORT: OPPOSITE-CHIRALITY HOPF-FIBRATION SOLITONS IN EQ. (10)")
    lines.append("=" * 84)
    lines.append("")
    lines.append(
        f"{'Regime':28s} | {'w~':>6s} | {'eta':>9s} | {'E~':>7s} | {'g':>7s} | "
        f"{'max(g/f)':>8s} | {'rho0/rc':>7s} | {'VK':>3s} | {'Der':>3s} | {'3/3':>3s} | {'vir':>7s}"
    )
    lines.append("-" * 114)
    for label, s in refined_list:
        r0_str = f"{s.rho0_rc:7.2f}" if s.rho0_rc is not None else "   none"
        g_str = f"{s.g_factor:7.4f}" if math.isfinite(s.g_factor) else "    nan"
        vk_s = "YES" if s.is_vk_stable else " NO"
        dr_s = "YES" if s.is_derrick_stable else " NO"
        t3_s = "YES" if s.is_triply_stable else " NO"
        lines.append(
            f"{label:28s} | {s.omega:+6.3f} | {s.eta:9.2e} | {s.e_direct:+7.4f} | {g_str} | "
            f"{s.max_g_over_f:8.3f} | {r0_str} | {vk_s} | {dr_s} | {t3_s} | {abs(s.virial_residual):7.1e}"
        )

    lines.append("")
    if best_hopf is not None:
        lines.append("BEST HOPF-FIBRATION CANDIDATE (FULL RK4 + SELF-CONSISTENT MAXWELL):")
        lines.append(f"  omega_tilde           = {best_hopf.omega:+.5f}")
        lines.append(f"  eta = lam'/lam^3      = {best_hopf.eta:.4e}  (eta/eta_bulk = {best_hopf.eta_frac:.3f})")
        lines.append(f"  Localized & finite E  = YES (E_tilde = {best_hopf.e_direct:+.6f}, |E_dir - E_on| = {abs(best_hopf.e_direct - best_hopf.e_onshell):.2e})")
        lines.append(f"  Virial residual       = {abs(best_hopf.virial_residual):.2e}")
        lines.append(f"  Max | |v_R,L|/c - 1 | = {best_hopf.max_speed_err:.2e}  (EXACT speed c)")
        lines.append(f"  Peak ratio max(g/f)   = {best_hopf.max_g_over_f:.4f}  (> 1 => poloidal reversal confirmed!)")
        lines.append(f"  Hopf topology         = {'GLOBAL (r > rho_0 to inf)' if best_hopf.is_global_hopf else f'CORE SHELL (rho_0={best_hopf.rho0_bare:.3f} to rho_1={best_hopf.rho1_bare:.3f})'}")
        if best_hopf.rho0_rc is not None:
            lines.append(f"  Critical ring rho_0   = {best_hopf.rho0_rc:.3f} r_c  (r_rms = {best_hopf.r_rms_rc:.3f} r_c)")
        if best_hopf.hopf_winding_local is not None:
            lines.append(f"  Linearized q_Hopf     = {best_hopf.hopf_winding_local:.4f}  (ideal Villarceau = 1.0000)")
        if winding_q is not None and closure_err is not None:
            lines.append(f"  Integrated 3D torus   : q_Hopf = {winding_q:.4f}, poloidal closure error = {closure_err:.2e}")
        if best_hopf.is_positive_energy:
            lines.append(f"  Calibrated m_0 c^2    = {best_hopf.m0_mev:.4f} MeV  (for E_tot = m_e c^2 = 0.5110 MeV)")
            lines.append(f"  Physical lambda       = {best_hopf.lambda_si:.4e} J m^3")
            lines.append(f"  Physical lambda'      = {best_hopf.lambda_prime_si:.4e} J m^9")
            lines.append(f"  Gyromagnetic ratio g  = {best_hopf.g_factor:.4f}  (Dirac target = 2.0000)")
        lines.append(
            f"  Stability verdict     : Bound(0<E~<1)={best_hopf.is_bound}, "
            f"VK(dQ/dw={best_hopf.vk_slope if best_hopf.vk_slope is not None else float('nan'):+.2f}<0)={best_hopf.is_vk_stable}, "
            f"Derrick(E''={best_hopf.derrick_d2:+.3f}>0)={best_hopf.is_derrick_stable}"
        )
        lines.append(f"  TRIPLY STABLE + HOPF? : {'YES (3/3)' if best_hopf.is_triply_stable_hopf else 'NO (partial stability)'}")
    else:
        lines.append("NO HOPF-REVERSAL SOLUTION (max(g/f) > 1) FOUND IN THE SCANNED REGION.")

    report_text = "\n".join(lines)
    with open(filename, "w", encoding="utf-8") as fh:
        fh.write(report_text + "\n")
    return report_text


def main() -> int:
    print("=" * 84)
    print(" Exploring Eq. (10) for Stable Rest-Frame Opposite-Chirality Hopf-Fibration Solitons")
    print("=" * 84)

    try:
        print("\n[1/4] Running 2D relativistic phase-space scan (omega_tilde in [-0.65, +0.92])...")
        scan = run_phase_space_scan()

        print("\n[2/4] Refining best Hopf-fibration candidates at full resolution (RK4 + Maxwell)...")
        best_hopf, refined_list = select_and_refine_best_hopf(scan)

        print("\n[3/4] Generating phase diagram, profiles, and 3D chiral Hopf streamline plots...")
        plot_phase_diagram(scan, best_hopf)
        print("  -> Saved: fig_hopf_phase_diagram.pdf / .png")

        closure_err: Optional[float] = None
        winding_q: Optional[float] = None
        if best_hopf is not None:
            plot_hopf_soliton_profiles(best_hopf)
            print("  -> Saved: fig_hopf_soliton_profiles.pdf / .png")
            closure_err, winding_q = plot_hopf_streamlines_3d(best_hopf)
            print("  -> Saved: fig_hopf_streamlines_3d.pdf / .png")
        else:
            print("  [Warning] No Hopf-reversal candidate converged; skipping 3D streamline plot.")

        print("\n[4/4] Writing numerical report...")
        report_text = write_report(best_hopf, refined_list, closure_err, winding_q)
        print("  -> Saved: hopf_soliton_report.txt\n")
        print(report_text)
        return 0

    except Exception as exc:
        print(f"\n[ERROR] Hopf solver failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    main()
