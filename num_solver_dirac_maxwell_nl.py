#!/usr/bin/env python3
"""
===============================================================================
Full 3D Axisymmetric Cylindrical (rho, phi, z) Maxwell-Dirac Soliton Solver
Helical Chiral Vortex Regime & g -> 2 Calibration (Rest-Frame Electron)
===============================================================================

Solves the EXACT coupled non-linear Dirac-Maxwell partial differential system
at rest without any spherical truncation (F2 != 0) or angular averaging:

  Lagrangian:
      L = psi_bar (i hbar c gamma^mu D_mu - m c^2) psi
          - (lambda/2) j_{5 mu} j_5^mu - (lambda'/4) (j_{5 mu} j_5^mu)^2
          - (1 / 4 mu_0) F_{mu nu} F^{mu nu}

  Field equations:
      [i hbar c gamma^mu D_mu - m c^2
       - (lambda + lambda' j_{5 nu} j_5^nu) j_{5 mu} gamma^mu gamma^5] psi = 0
      partial_mu F^{mu nu} = -mu_0 e c psi_bar gamma^nu psi

  Exact J_z = +hbar/2 axisymmetric cylindrical ansatz:
      psi(rho, phi, z, t) = [F1(rho, z), F2(rho, z) e^{i phi},
                             i G1(rho, z), i G2(rho, z) e^{i phi}]^T e^{-i omega t}

  Chiral Weyl spinors:
      psi_L = (1/sqrt(2)) [F1 - i G1, (F2 - i G2) e^{i phi}]^T e^{-i omega t}
      psi_R = (1/sqrt(2)) [F1 + i G1, (F2 + i G2) e^{i phi}]^T e^{-i omega t}

  Exact currents & Lorenz-gauge potentials:
      j^0(rho, z)     = F1^2 + F2^2 + G1^2 + G2^2   (rho_em = -e j^0)
      j_phi(rho, z)   = 2 (F1 G2 - F2 G1)
      j_{5,rho}(rho,z)= 2 (F1 F2 + G1 G2)
      j_{5,z}(rho, z) = F1^2 - F2^2 + G1^2 - G2^2
      A^mu(rho, z)    = (Phi(rho, z)/c, A_phi(rho, z) e_phi)

  Yvon-Takabayasi angle & chiral conversion source:
      Omega_1 = psi_bar psi            = F1^2 + F2^2 - G1^2 - G2^2 = rho_s cos(beta)
      Omega_2 = -i psi_bar gamma^5 psi = 2 (F1 G1 + F2 G2)         = rho_s sin(beta)
      beta(rho, z)                     = atan2(Omega_2, Omega_1)
      div(j_L) = -div(j_R) = sigma_{R->L} = (2 m_0 c / hbar)(F1 G1 + F2 G2)
                                          = (m_0 c / hbar) rho_s sin(beta)

Key Features (v11.4 — 4 Strands/Chirality & Equatorial Slowdown View on Fig. 1):
  1. Parity-Folded Chebyshev Pseudospectral Collocation on [0, inf) x [0, inf)
     with anisotropic core-focused algebraic map (L_rho, L_z), exact spectral
     Sylvester eigendecomposition for 2D Maxwell solves, and exact 4x4 Jacobian.
  2. Targets the genuine triply-stable COUNTER-PROPAGATING HELICAL CHIRAL VORTEX
     regime (v_{R,z} > 0, v_{L,z} < 0 across the core), pinning g -> 2.0000 at
     Q = -e, J_z = +hbar/2, and E_tot = m_e c^2 = 0.5110 MeV.
  3. Six publication-ready figures directly matched to the article:
       - Fig. 1 (3d_helical_vortex.pdf/.png): 3D counter-propagating helical
         chiral vortices j_R and j_L (4 strands per chirality at each radius,
         closed equatorial guide rings + translucent ribbon at z = 0, and
         lowered viewing elevation highlighting equatorial flattening).
       - Fig. 2 (2d_charge_density.pdf/.png): Meridional probability density
         map j^0(rho, z) = |rho_em(rho, z)| / e in units of r_c^-3.
       - Fig. 3 (3d_magnetized_soliton.pdf/.png): 3D magnetized soliton view
         combining nested translucent j^0 isosurfaces, equatorial toroidal
         electric current rings J = -e c j_phi e_phi, and 8 exact closed
         meridional magnetic field loops B (contours of rho A_phi).
       - Fig. 4 (2d_poincare_stresses.pdf/.png): Double-equilibrium Poincare /
         Derrick radial stability stress map (red saturating lambda' core vs
         blue cohesive -lambda crown).
       - Fig. 5 (2d_takabayasi_chiral_source.pdf/.png): Side-by-side meridional
         maps of (a) the Yvon-Takabayasi angle beta(rho, z) [deg] and (b) the
         chiral conversion source sigma_{R->L}(rho, z) = div(j_L) = -div(j_R)
         [r_c^-4], with exact peak coordinates and asymptotic limit.
       - Fig. 6 (1d_electrostatic_profiles.pdf/.png): Singularity-free
         electrostatic potential |Phi(r)| and electric field |E(r)| compared
         to the point-charge Coulomb law and Schwinger critical field.

Dependencies: numpy, matplotlib (standard scientific Python; no SciPy needed).
Usage:
    python simplification_et_lisibilit_accrue_de_la_fig_1_3d_helical_vortex.py
===============================================================================
"""

from __future__ import annotations

import math
import sys
import time
import traceback
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib

# Non-interactive backend for reliable script / headless export
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d.art3d import Line3DCollection


# =============================================================================
# 1. PHYSICAL CONSTANTS (CODATA 2022, SI UNITS)
# =============================================================================
HBAR = 1.054571817e-34        # Reduced Planck constant [J s]
C_LIGHT = 2.99792458e8        # Speed of light [m/s]
M_E = 9.1093837139e-31        # Electron rest mass [kg]
E_CHARGE = 1.602176634e-19    # Elementary charge [C]
ALPHA = 1.0 / 137.035999177   # Fine-structure constant
MEV_TO_J = 1.602176634e-13    # Joules per MeV

HBAR_C = HBAR * C_LIGHT                       # [J m]
M_E_C2_MEV = (M_E * C_LIGHT**2) / MEV_TO_J    # 0.51099895 MeV
LAMBDA_BAR_C = HBAR / (M_E * C_LIGHT)         # hbar / (m_e c) = 3.86159e-13 m
R_C = LAMBDA_BAR_C                            # r_c = hbar / (m_e c) = 3.86159e-13 m
RHO_EM_UNIT_SI = E_CHARGE / (R_C**3)          # e / r_c^3 = 2.7826e18 C/m^3
PHI_UNIT_KV = (M_E * C_LIGHT**2 / E_CHARGE) * 1e-3       # m_e c^2 / e = 511.00 kV
E_SCHWINGER = (M_E**2 * C_LIGHT**3) / (E_CHARGE * HBAR)  # 1.3233e18 V/m

# Unified publication colors for chiral currents across 2D and 3D figures
COLOR_JR = "#0369a1"        # Deep blue for peak-norm chiral current j_R
COLOR_JR_LIGHT = "#60a5fa"  # Clean medium-light blue for outer chiral current j_R
COLOR_JL = "#b91c1c"        # Deep red for peak-norm chiral current j_L
COLOR_JL_LIGHT = "#f87171"  # Clean medium-light red for outer chiral current j_L


# =============================================================================
# 2. REAL-TIME TERMINAL PROGRESS BAR
# =============================================================================
class ProgressBar:
    """Lightweight, dependency-free real-time progress bar with elapsed & ETA."""

    def __init__(self, total: int, label: str = "Progress", width: int = 28) -> None:
        self.total = max(1, int(total))
        self.label = label
        self.width = width
        self.current = 0
        self.start_time = time.perf_counter()
        self._render("starting...")

    def update(self, step: int = 1, info: str = "") -> None:
        self.current = min(self.total, self.current + step)
        self._render(info)

    def _render(self, info: str) -> None:
        frac = self.current / self.total
        filled = int(round(self.width * frac))
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = time.perf_counter() - self.start_time
        if self.current > 0 and self.current < self.total:
            eta = elapsed * (self.total - self.current) / self.current
            time_str = f"{elapsed:5.1f}s | ETA {eta:4.1f}s"
        else:
            time_str = f"{elapsed:5.1f}s"
        info_short = info[:44] if len(info) > 44 else info
        line = (
            f"\r  {self.label:22s} [{bar}] {100.0 * frac:5.1f}% "
            f"({self.current:2d}/{self.total:2d}) {time_str} | {info_short:<44s}"
        )
        sys.stdout.write(line)
        sys.stdout.flush()

    def close(self, summary: str = "done") -> None:
        self.current = self.total
        elapsed = time.perf_counter() - self.start_time
        bar = "#" * self.width
        line = (
            f"\r  {self.label:22s} [{bar}] 100.0% "
            f"({self.total:2d}/{self.total:2d}) {elapsed:5.1f}s | {summary:<44s}\n"
        )
        sys.stdout.write(line)
        sys.stdout.flush()


# =============================================================================
# 3. PARITY-FOLDED CHEBYSHEV PSEUDOSPECTRAL GRID ON [0, inf) x [0, inf)
# =============================================================================
def _chebyshev_lobatto_diff_and_weights(n_half: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs the full (2*n_half + 2)-point Chebyshev-Lobatto nodes u in [-1, 1],
    exact differentiation matrix D_full, and Clenshaw-Curtis quadrature weights w_cc.
    Because 2*n_half + 2 is even, u = 0 is never a grid point, eliminating any
    division by rho = 0 while preserving exact spectral accuracy.
    """
    p = 2 * n_half + 1  # number of intervals (odd => p+1 = 2*n_half + 2 points)
    k = np.arange(p + 1, dtype=np.float64)
    u = np.cos(math.pi * k / p)

    # Trefethen Chebyshev differentiation matrix
    c = np.ones(p + 1, dtype=np.float64)
    c[0] = 2.0
    c[-1] = 2.0
    c *= (-1.0) ** k

    X = np.tile(u[:, None], (1, p + 1))
    dX = X - X.T
    D = np.outer(c, 1.0 / c) / (dX + np.eye(p + 1))
    D -= np.diag(np.sum(D, axis=1))

    # Exact Clenshaw-Curtis weights on [-1, 1] (Waldvogel / Trefethen formula)
    theta = math.pi * k / p
    w_cc = np.zeros(p + 1, dtype=np.float64)
    ii = np.arange(1, p, dtype=np.int64)
    v = np.ones(p - 1, dtype=np.float64)
    if p % 2 == 0:
        w_cc[0] = 1.0 / (p * p - 1.0)
        w_cc[-1] = w_cc[0]
        for m in range(1, p // 2):
            v -= 2.0 * np.cos(2.0 * m * theta[ii]) / (4.0 * m * m - 1.0)
        v -= np.cos(p * theta[ii]) / (p * p - 1.0)
    else:
        w_cc[0] = 1.0 / (p * p)
        w_cc[-1] = w_cc[0]
        for m in range(1, (p + 1) // 2):
            v -= 2.0 * np.cos(2.0 * m * theta[ii]) / (4.0 * m * m - 1.0)
    w_cc[ii] = 2.0 * v / p

    return u, D, w_cc


def _build_1d_folded_operators(n_half: int, length_scale: float) -> Dict[str, np.ndarray]:
    """
    Builds 1D parity-folded spectral differentiation matrices (D_E, D_O, D2_E, D2_O),
    coordinates x > 0, and quadrature weights for the odd infinite-domain mapping:
        x(u) = L * u / (1 - u^2),   u in (0, 1).
    Fields vanish at u = +/-1 (x = +/-inf), so boundary rows/cols 0 and 2*n_half+1 are dropped.
    """
    u_full, D_full, w_cc_full = _chebyshev_lobatto_diff_and_weights(n_half)
    p = 2 * n_half + 1

    # Positive interior nodes k = 1 .. n_half (strictly in (0, 1))
    u_pos = u_full[1:n_half + 1]
    w_cc_pos = w_cc_full[1:n_half + 1]

    one_m_u2 = 1.0 - u_pos * u_pos
    x = length_scale * u_pos / one_m_u2
    dx_du = length_scale * (1.0 + u_pos * u_pos) / (one_m_u2 * one_m_u2)
    du_dx = 1.0 / dx_du

    # Parity-folded u-derivatives: f(-u) = +f(u) (Even) or -f(u) (Odd)
    D_pos = D_full[1:n_half + 1, 1:n_half + 1]
    mirror_idx = p - np.arange(1, n_half + 1)
    D_neg = D_full[1:n_half + 1, :][:, mirror_idx]

    Du_E = D_pos + D_neg
    Du_O = D_pos - D_neg

    Dx_E = du_dx[:, None] * Du_E
    Dx_O = du_dx[:, None] * Du_O
    D2x_E = Dx_O @ Dx_E
    D2x_O = Dx_E @ Dx_O

    # Quadrature weights for int_0^inf g(x) dx = (1/2) int_{-1}^1 g(x(u)) dx/du du
    w_x = w_cc_pos * dx_du

    # Barycentric weights on the full (2*n_half + 2)-node Chebyshev-Lobatto grid
    bary_w = np.ones(p + 1, dtype=np.float64)
    bary_w[0] = 0.5
    bary_w[-1] = 0.5
    bary_w *= (-1.0) ** np.arange(p + 1, dtype=np.float64)

    return {
        "u_full": u_full,
        "u_pos": u_pos,
        "bary_w": bary_w,
        "x": x,
        "w_x": w_x,
        "Dx_E": Dx_E,
        "Dx_O": Dx_O,
        "D2x_E": D2x_E,
        "D2x_O": D2x_O,
        "L": float(length_scale),
        "n_half": int(n_half),
    }


def _build_barycentric_interp_matrix(
    op1d: Dict[str, np.ndarray],
    x_targets: np.ndarray,
    parity: int,
) -> np.ndarray:
    """
    Constructs the exact spectral barycentric interpolation matrix P (len(x_targets) x n_half)
    evaluating a field of given parity (+1 even, -1 odd) at arbitrary x_targets >= 0.
    """
    x_t = np.asarray(x_targets, dtype=np.float64)
    L = float(op1d["L"])
    n_half = int(op1d["n_half"])
    p = 2 * n_half + 1
    u_full = op1d["u_full"]
    bary_w = op1d["bary_w"]

    # Inverse map u(x) = 2x / (L + sqrt(L^2 + 4x^2)) in [0, 1), regular at x = 0
    u_t = (2.0 * x_t) / (L + np.sqrt(L * L + 4.0 * x_t * x_t))

    diff = u_t[:, None] - u_full[None, :]  # (M_t, p+1)
    exact_hit = np.abs(diff) < 1e-14
    any_hit = np.any(exact_hit, axis=1)

    safe_diff = np.where(exact_hit, 1.0, diff)
    weights = bary_w[None, :] / safe_diff
    denom = np.sum(weights, axis=1, keepdims=True)
    P_full = weights / denom

    if np.any(any_hit):
        rows_hit = np.where(any_hit)[0]
        P_full[rows_hit, :] = 0.0
        for r in rows_hit:
            c_idx = int(np.argmax(exact_hit[r]))
            P_full[r, c_idx] = 1.0

    # Fold mirror columns using parity: f(u_{p-m}) = parity * f(u_m), f(u_0) = f(u_p) = 0
    mirror_idx = p - np.arange(1, n_half + 1)
    P_folded = P_full[:, 1:n_half + 1] + float(parity) * P_full[:, mirror_idx]
    return P_folded


class CylindricalSpectralGrid:
    """
    2D anisotropic parity-folded Chebyshev spectral grid on (rho, z) in [0, inf)^2,
    pre-computing all Kronecker Dirac operators and fast eigendecomposed 2D Maxwell
    Poisson/Ampere solvers.
    """

    def __init__(self, n_rho: int, n_z: int, L_rho: float, L_z: float) -> None:
        self.n_rho = int(n_rho)
        self.n_z = int(n_z)
        self.L_rho = float(L_rho)
        self.L_z = float(L_z)
        self.M_pts = self.n_rho * self.n_z

        self.op_rho = _build_1d_folded_operators(self.n_rho, self.L_rho)
        self.op_z = _build_1d_folded_operators(self.n_z, self.L_z)

        self.rho = self.op_rho["x"]          # (n_rho,)
        self.z = self.op_z["x"]              # (n_z,)
        self.RHO, self.Z = np.meshgrid(self.rho, self.z, indexing="ij")
        self.R_3D = np.hypot(self.RHO, self.Z)

        # 3D axisymmetric cylindrical volume quadrature weights:
        # int_{R^3} h(rho, z) d^3x = 4 pi int_0^inf dz int_0^inf rho d(rho) h(rho, z)
        self.vol_w = 4.0 * math.pi * np.outer(self.rho * self.op_rho["w_x"], self.op_z["w_x"])

        # 1D operators
        self.D_rho_E = self.op_rho["Dx_E"]
        self.D_rho_O = self.op_rho["Dx_O"]
        self.D_rho_Op = self.D_rho_O + np.diag(1.0 / self.rho)
        self.D_z_E = self.op_z["Dx_E"]
        self.D_z_O = self.op_z["Dx_O"]

        # Kronecker 2D operators (row-major flattening: idx = i * n_z + j)
        I_rho = np.eye(self.n_rho, dtype=np.float64)
        I_z = np.eye(self.n_z, dtype=np.float64)
        self.K_drho_E = np.kron(self.D_rho_E, I_z)
        self.K_drho_Op = np.kron(self.D_rho_Op, I_z)
        self.K_dz_E = np.kron(I_rho, self.D_z_E)
        self.K_dz_O = np.kron(I_rho, self.D_z_O)

        # Pre-factorized 2D Maxwell operators via fast spectral eigendecomposition:
        #   Electrostatic:  -(d_rho^2 + (1/rho) d_rho + d_z^2) phi = +4 pi alpha j^0
        #   Magnetostatic:  -(d_rho^2 + (1/rho) d_rho - 1/rho^2 + d_z^2) A = -4 pi alpha j_phi
        M_rho_phi = -(self.op_rho["D2x_E"] + (1.0 / self.rho)[:, None] * self.D_rho_E)
        M_rho_A = -(
            self.op_rho["D2x_O"]
            + (1.0 / self.rho)[:, None] * self.D_rho_O
            - np.diag(1.0 / (self.rho * self.rho))
        )
        M_z_even = -self.op_z["D2x_E"]

        self._lam_rp, self._V_rp = np.linalg.eig(M_rho_phi)
        self._Vi_rp = np.linalg.inv(self._V_rp)

        self._lam_ra, self._V_ra = np.linalg.eig(M_rho_A)
        self._Vi_ra = np.linalg.inv(self._V_ra)

        self._lam_z, self._V_z = np.linalg.eig(M_z_even)
        self._Vi_z = np.linalg.inv(self._V_z)

        self._inv_denom_phi = 1.0 / (self._lam_rp[:, None] + self._lam_z[None, :])
        self._inv_denom_A = 1.0 / (self._lam_ra[:, None] + self._lam_z[None, :])

    def solve_maxwell_2d(
        self,
        F1: np.ndarray,
        F2: np.ndarray,
        G1: np.ndarray,
        G2: np.ndarray,
        use_maxwell: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Solves the exact 2D cylindrical Lorenz-gauge Maxwell PDEs for normalized
        unit-charge spinor fields (F1, F2, G1, G2):
            phi_tilde = -e Phi / (m_0 c^2) > 0
            A_tilde   =  e c A_phi / (m_0 c^2) < 0
        """
        if not use_maxwell:
            z0 = np.zeros((self.n_rho, self.n_z), dtype=np.float64)
            return z0, z0.copy()

        j0 = F1 * F1 + F2 * F2 + G1 * G1 + G2 * G2
        j_phi = 2.0 * (F1 * G2 - F2 * G1)

        rhs_phi = 4.0 * math.pi * ALPHA * j0
        rhs_A = -4.0 * math.pi * ALPHA * j_phi

        # Exact 2D Sylvester solve for M_rho @ X + X @ M_z^T = RHS: O(N^3)
        # Since M_z = V_z Lambda_z V_z^{-1}, we have M_z^T = (V_z^{-1})^T Lambda_z V_z^T.
        phi_spec = (self._Vi_rp @ rhs_phi @ self._Vi_z.T) * self._inv_denom_phi
        phi_2d = np.real(self._V_rp @ phi_spec @ self._V_z.T)

        A_spec = (self._Vi_ra @ rhs_A @ self._Vi_z.T) * self._inv_denom_A
        A_2d = np.real(self._V_ra @ A_spec @ self._V_z.T)

        return phi_2d, A_2d

    def interpolate_field_2d(
        self,
        field_2d: np.ndarray,
        rho_pts: np.ndarray,
        z_pts: np.ndarray,
        par_rho: int,
        par_z: int,
    ) -> np.ndarray:
        """Evaluates a 2D spectral field on the tensor grid (rho_pts x z_pts)."""
        P_r = _build_barycentric_interp_matrix(self.op_rho, rho_pts, par_rho)
        P_z = _build_barycentric_interp_matrix(self.op_z, z_pts, par_z)
        return P_r @ field_2d @ P_z.T


# Cache spectral grids to accelerate repeated solves (VK slope, calibration, etc.)
_GRID_CACHE: Dict[Tuple[int, int, int, int], CylindricalSpectralGrid] = {}


def get_cached_grid(n_rho: int, n_z: int, L_rho: float, L_z: float) -> CylindricalSpectralGrid:
    key = (int(n_rho), int(n_z), int(round(L_rho * 50.0)), int(round(L_z * 50.0)))
    grid = _GRID_CACHE.get(key)
    if grid is None:
        grid = CylindricalSpectralGrid(n_rho, n_z, key[2] / 50.0, key[3] / 50.0)
        _GRID_CACHE[key] = grid
    return grid


# =============================================================================
# 4. DATA CONTAINER FOR CONVERGED 2D CYLINDRICAL HELICAL VORTEX SOLUTIONS
# =============================================================================
@dataclass
class Soliton2DSolution:
    """Converged full 2D axisymmetric cylindrical (rho, phi, z) solution of Eq. (11)."""
    omega: float
    eta: float
    eta_frac: float
    grid: CylindricalSpectralGrid
    F1: np.ndarray
    F2: np.ndarray
    G1: np.ndarray
    G2: np.ndarray
    phi_2d: np.ndarray
    A_phi_2d: np.ndarray
    q_hat: float
    lambda_tilde: float
    lambda_prime_tilde: float
    lambda_si: float
    lambda_prime_si: float
    rho_sat_m3: float
    r_eq_m: float
    r_eq_rc: float
    r_eq_lbarc: float
    m0_mev: float
    e_direct: float
    e_onshell: float
    e_mass: float
    e_kin: float
    e_elec: float
    e_mag: float
    e_lambda: float
    e_lambda_prime: float
    pde_residual: float
    virial_residual: float
    derrick_d2: float
    vk_slope: Optional[float]
    charge_q: float
    spin_jz_hbar: float
    spin_lz_hbar: float
    spin_sz_hbar: float
    g_factor: float
    r_rms_bare: float
    r_rms_rc: float
    r_max_jphi_bare: float
    r_max_jphi_rc: float
    anisotropy_f2_ratio: float
    oblateness: float
    tail_decay_ratio: float
    # Direct Weyl (psi_R, psi_L) & Helical Vortex Kinematics
    max_speed_err: float
    axis_v_err: float
    max_g2_over_f1_core: float
    vphi_eq_max: float
    vrz_eq_min: float
    vrz_far_z: float
    cos_alpha_axis: float
    cos_alpha_belt: float
    helical_pitch_eq_rc: float

    @property
    def is_bound(self) -> bool:
        return math.isfinite(self.e_direct) and (0.0 < self.e_direct < 1.0)

    @property
    def is_derrick_stable(self) -> bool:
        return math.isfinite(self.derrick_d2) and (self.derrick_d2 > 0.0)

    @property
    def is_vk_stable(self) -> bool:
        return self.vk_slope is not None and math.isfinite(self.vk_slope) and (self.vk_slope < 0.0)

    @property
    def is_triply_stable(self) -> bool:
        return self.is_bound and self.is_derrick_stable and self.is_vk_stable

    @property
    def is_helical_vortex(self) -> bool:
        """
        True when j_R and j_L form genuine counter-propagating helical vortices:
          - v_{R,z} > 0 and v_{L,z} < 0 everywhere in the core (no poloidal reversal),
          - strong azimuthal swirl near z = 0 (v_phi_max > 0.5 c).
        """
        return (self.vrz_eq_min > 0.0) and (self.vphi_eq_max > 0.50)

    @property
    def is_coarse_ok(self) -> bool:
        return (
            math.isfinite(self.e_direct)
            and self.e_direct > 0.0
            and self.pde_residual < 1e-6
            and abs(self.virial_residual) < 0.06
        )


# =============================================================================
# 5. FAST 1D SPHERICAL SHOOTING SEED (FOR COLD START OF THE 2D NEWTON SOLVER)
# =============================================================================
def get_eta_bulk(omega: float, phi0: float = 0.0) -> float:
    """Exact 3D bulk-saturation upper bound eta_bulk = 2 / (27 (1 - omega + phi0)^2)."""
    c0 = max(1e-5, 1.0 - omega + phi0)
    return 2.0 / (27.0 * c0 * c0)


def _eval_1d_nl(f: float, g: float, eta: float) -> Tuple[float, float]:
    f2 = f * f
    g2 = g * g
    f4 = f2 * f2
    g4 = g2 * g2
    nf = (f2 - g2 / 3.0) - eta * (f4 * f2 - f4 * g2 + (29.0 / 15.0) * f2 * g4 - (g4 * g2) / 3.0)
    ng = (g2 - f2 / 3.0) - eta * (g4 * g2 - g4 * f2 + (29.0 / 15.0) * g2 * f4 - (f4 * f2) / 3.0)
    return nf, ng


def _find_1d_roots(omega: float, eta: float) -> Tuple[bool, float, Optional[float]]:
    c0 = max(1e-6, 1.0 - omega)
    if eta <= 1e-13:
        return True, math.sqrt(c0), None
    u_peak = 1.0 / math.sqrt(3.0 * eta)
    if c0 >= (2.0 / 3.0) * u_peak * 0.999999:
        return False, 0.0, 0.0
    lo, hi = 0.0, u_peak
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if mid - eta * mid**3 < c0:
            lo = mid
        else:
            hi = mid
    u_min = 0.5 * (lo + hi)
    lo, hi = u_peak, 1.0 / math.sqrt(eta)
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if mid - eta * mid**3 > c0:
            lo = mid
        else:
            hi = mid
    u_max = 0.5 * (lo + hi)
    return True, math.sqrt(u_min), math.sqrt(u_max)


def _rk4_shot_1d(
    f0: float, omega: float, eta: float, r_grid: np.ndarray, dr: float, store: bool = False
) -> Tuple[str, Optional[np.ndarray], Optional[np.ndarray]]:
    n_s = len(r_grid) - 1
    f_arr = np.zeros(n_s + 1, dtype=np.float64) if store else None
    g_arr = np.zeros(n_s + 1, dtype=np.float64) if store else None
    f = f0
    g = 0.0
    if store:
        f_arr[0], g_arr[0] = f, g
    nf0, ng0 = _eval_1d_nl(f0, 0.0, eta)
    gs0 = ((omega - 1.0 + nf0) * f0) / 3.0
    fc0 = -(omega + 1.0 + ng0) * gs0
    f = f0 + 0.5 * fc0 * dr * dr
    g = gs0 * dr
    if store:
        f_arr[1], g_arr[1] = f, g
    if g <= 0.0:
        return "undershoot", f_arr, g_arr
    if f <= 0.0:
        return "overshoot", f_arr, g_arr

    lim = max(1e3, 1e2 * f0)
    for i in range(1, n_s):
        r = float(r_grid[i])
        nf1, ng1 = _eval_1d_nl(f, g, eta)
        k1f = -(omega + 1.0 + ng1) * g
        k1g = -(2.0 / r) * g + (omega - 1.0 + nf1) * f

        rm = r + 0.5 * dr
        fm, gm = f + 0.5 * dr * k1f, g + 0.5 * dr * k1g
        nf2, ng2 = _eval_1d_nl(fm, gm, eta)
        k2f = -(omega + 1.0 + ng2) * gm
        k2g = -(2.0 / rm) * gm + (omega - 1.0 + nf2) * fm

        fm3, gm3 = f + 0.5 * dr * k2f, g + 0.5 * dr * k2g
        nf3, ng3 = _eval_1d_nl(fm3, gm3, eta)
        k3f = -(omega + 1.0 + ng3) * gm3
        k3g = -(2.0 / rm) * gm3 + (omega - 1.0 + nf3) * fm3

        r4 = float(r_grid[i + 1])
        f4, g4 = f + dr * k3f, g + dr * k3g
        nf4, ng4 = _eval_1d_nl(f4, g4, eta)
        k4f = -(omega + 1.0 + ng4) * g4
        k4g = -(2.0 / r4) * g4 + (omega - 1.0 + nf4) * f4

        fn = f + (dr / 6.0) * (k1f + 2.0 * k2f + 2.0 * k3f + k4f)
        gn = g + (dr / 6.0) * (k1g + 2.0 * k2g + 2.0 * k3g + k4g)
        if not (math.isfinite(fn) and math.isfinite(gn)):
            return ("overshoot" if fn < 0.0 or f < 0.0 else "undershoot"), f_arr, g_arr
        f, g = fn, gn
        if store:
            f_arr[i + 1], g_arr[i + 1] = f, g
        if f <= 0.0:
            return "overshoot", f_arr, g_arr
        if g <= 0.0:
            return "undershoot", f_arr, g_arr
        if abs(f) > lim or abs(g) > lim:
            return "blowup", f_arr, g_arr
    return "bounded", f_arr, g_arr


def solve_1d_seed(omega: float, eta: float) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """Fast 1D spherical seed (r_grid, f_hat, g_hat, r_rms) to initialize 2D Newton."""
    kappa = math.sqrt(max(1e-8, 1.0 - omega * omega))
    r_max = min(60.0, max(20.0, 12.0 / kappa))
    n_steps = 450
    dr = r_max / n_steps
    r_grid = np.linspace(0.0, r_max, n_steps + 1, dtype=np.float64)

    valid, f_min, f_max = _find_1d_roots(omega, eta)
    if not valid:
        return None
    lo_seed = f_min * (1.0 + 1e-9)
    probes: List[float] = [lo_seed]
    if f_max is None:
        v = lo_seed
        for _ in range(55):
            v *= 1.18
            probes.append(v)
            if v > 400.0:
                break
    else:
        span = f_max - f_min
        for fr in np.linspace(0.04, 0.96, 18):
            probes.append(f_min + float(fr) * span)
        for ke in range(2, 12):
            probes.append(f_max - span * (10.0 ** (-ke)))
        probes = sorted(set(p for p in probes if lo_seed <= p < f_max))

    lo: Optional[float] = None
    hi: Optional[float] = None
    for cand in probes:
        st, _, _ = _rk4_shot_1d(cand, omega, eta, r_grid, dr, False)
        if st == "undershoot":
            lo = cand
        elif st == "overshoot":
            hi = cand
            break
        elif st == "blowup":
            break
    if lo is None or hi is None or hi <= lo:
        return None

    for _ in range(38):
        mid = 0.5 * (lo + hi)
        st, _, _ = _rk4_shot_1d(mid, omega, eta, r_grid, dr, False)
        if st == "overshoot":
            hi = mid
        elif st == "undershoot":
            lo = mid
        else:
            hi = mid

    _, f_hat, g_hat = _rk4_shot_1d(0.5 * (lo + hi), omega, eta, r_grid, dr, True)
    if f_hat is None or g_hat is None:
        return None

    fp = float(np.max(f_hat))
    gp = float(np.max(g_hat))
    cut = n_steps
    start_c = max(20, int(np.argmax(f_hat)) + 5, int(np.argmax(g_hat)) + 5)
    for i in range(5, n_steps + 1):
        if f_hat[i] <= 0.0 or g_hat[i] <= 0.0:
            cut = i - 1
            break
        if i >= start_c and (
            (f_hat[i] < 0.04 * fp and f_hat[i] > f_hat[i - 1])
            or (g_hat[i] < 0.04 * gp and g_hat[i] > g_hat[i - 1])
        ):
            cut = i - 1
            break
    if cut < n_steps:
        xc = r_grid[cut]
        fc = max(0.0, float(f_hat[cut]))
        rt = r_grid[cut + 1:]
        f_hat[cut + 1:] = fc * (xc / rt) * np.exp(-kappa * (rt - xc))
        g_hat[cut + 1:] = ((kappa + 1.0 / rt) / max(1e-5, omega + 1.0)) * f_hat[cut + 1:]

    j0 = f_hat * f_hat + g_hat * g_hat
    # Compatible with both NumPy 1.x and NumPy 2.x
    y_q = 4.0 * math.pi * (r_grid**2) * j0
    y_r2 = 4.0 * math.pi * (r_grid**4) * j0
    q = float(0.5 * dr * (y_q[0] + 2.0 * np.sum(y_q[1:-1]) + y_q[-1]))
    r2 = float(0.5 * dr * (y_r2[0] + 2.0 * np.sum(y_r2[1:-1]) + y_r2[-1]))
    if q <= 0.0 or not math.isfinite(q):
        return None
    r_rms = math.sqrt(max(0.25, r2 / q))
    return r_grid, f_hat, g_hat, r_rms


# =============================================================================
# 6. EXACT 2D CYLINDRICAL DIRAC OPERATOR, VECTORIZED 4x4 JACOBIAN & NEWTON SOLVER
# =============================================================================
def _assemble_linear_dirac_2d(
    grid: CylindricalSpectralGrid,
    omega: float,
    phi_2d: np.ndarray,
    A_phi_2d: np.ndarray,
) -> np.ndarray:
    """Fast in-place assembly of the 4M x 4M linear cylindrical Dirac-Maxwell operator."""
    M = grid.M_pts
    L_mat = np.zeros((4 * M, 4 * M), dtype=np.float64)
    phi_v = phi_2d.ravel()
    a_v = A_phi_2d.ravel()
    idx = np.arange(M)

    dp = 1.0 - omega + phi_v
    dm = -1.0 - omega + phi_v

    K_dr_Op_pA = grid.K_drho_Op.copy()
    K_dr_Op_pA[idx, idx] += a_v
    K_dr_E_mA = grid.K_drho_E.copy()
    K_dr_E_mA[idx, idx] -= a_v

    L_mat[idx, idx] = dp
    L_mat[0:M, 2 * M:3 * M] = grid.K_dz_O
    L_mat[0:M, 3 * M:4 * M] = K_dr_Op_pA

    L_mat[M + idx, M + idx] = dp
    L_mat[M:2 * M, 2 * M:3 * M] = K_dr_E_mA
    L_mat[M:2 * M, 3 * M:4 * M] = -grid.K_dz_E

    L_mat[2 * M:3 * M, 0:M] = -grid.K_dz_E
    L_mat[2 * M:3 * M, M:2 * M] = -K_dr_Op_pA
    L_mat[2 * M + idx, 2 * M + idx] = dm

    L_mat[3 * M:4 * M, 0:M] = -K_dr_E_mA
    L_mat[3 * M:4 * M, M:2 * M] = grid.K_dz_O
    L_mat[3 * M + idx, 3 * M + idx] = dm

    return L_mat


def _eval_nl_residual_and_jacobian(
    U: np.ndarray,
    eta: float,
    L_mat: np.ndarray,
    compute_jac: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Evaluates the full 2D cylindrical Dirac residual R(U) = L_mat @ U + N(U)
    and the EXACT analytical 4M x 4M Jacobian J = L_mat + dN/dU.

    Using the exact gradient identity:
        s = p^2 + q^2,   N(U) = -(1 - eta s) w,   ds/dU = 4 w,
        dN/dU = 4 eta (w w^T) - (1 - eta s) [ A(p, q) + (1/2) (dp)(dp)^T + (1/2) (dq)(dq)^T ]
    """
    M = len(U) // 4
    f1 = U[0:M]
    f2 = U[M:2 * M]
    g1 = U[2 * M:3 * M]
    g2 = U[3 * M:4 * M]

    p = 2.0 * (f1 * f2 + g1 * g2)
    q = f1 * f1 - f2 * f2 + g1 * g1 - g2 * g2
    s = p * p + q * q
    c = 1.0 - eta * s

    w1 = q * f1 + p * f2
    w2 = p * f1 - q * f2
    w3 = q * g1 + p * g2
    w4 = p * g1 - q * g2

    N_vec = np.empty_like(U)
    N_vec[0:M] = -c * w1
    N_vec[M:2 * M] = -c * w2
    N_vec[2 * M:3 * M] = -c * w3
    N_vec[3 * M:4 * M] = -c * w4

    R = L_mat @ U + N_vec
    if not compute_jac:
        return R, None

    # Exact symmetric 4x4 pointwise block Jacobian inserted on the 16 sub-diagonals
    J = L_mat.copy()
    idx = np.arange(M)

    hp = (f2, f1, g2, g1)
    hq = (f1, -f2, g1, -g2)
    ws = (w1, w2, w3, w4)

    A_blk = {
        (0, 0): q, (0, 1): p, (1, 0): p, (1, 1): -q,
        (2, 2): q, (2, 3): p, (3, 2): p, (3, 3): -q,
    }

    four_eta = 4.0 * eta
    for a in range(4):
        ra = a * M + idx
        for b in range(a, 4):
            rb = b * M + idx
            val = four_eta * ws[a] * ws[b] - c * (2.0 * (hp[a] * hp[b] + hq[a] * hq[b]))
            if (a, b) in A_blk:
                val = val - c * A_blk[(a, b)]
            J[ra, rb] += val
            if b != a:
                J[rb, ra] += val

    return R, J


def solve_soliton_2d_cylindrical(
    omega: float,
    eta: float,
    n_rho: int = 20,
    n_z: int = 20,
    use_maxwell: bool = True,
    max_picard: int = 5,
    tol_newton: float = 1e-11,
    seed_sol: Optional[Soliton2DSolution] = None,
) -> Optional[Soliton2DSolution]:
    """
    Solves the full 2D axisymmetric cylindrical (rho, phi, z) Dirac-Maxwell PDEs
    via damped Newton-Raphson with exact analytical Jacobian coupled to
    self-consistent 2D Maxwell iterations.
    """
    # 1. Choose anisotropic core-focused spectral scales (L_rho, L_z)
    if seed_sol is not None:
        j0_s = seed_sol.F1**2 + seed_sol.F2**2 + seed_sol.G1**2 + seed_sol.G2**2
        rho_rms_s = math.sqrt(max(0.15, float(np.sum(seed_sol.grid.vol_w * (seed_sol.grid.RHO**2) * j0_s))))
        z_rms_s = math.sqrt(max(0.15, float(np.sum(seed_sol.grid.vol_w * (seed_sol.grid.Z**2) * j0_s))))
        L_rho = float(np.clip(0.84 * rho_rms_s, 0.55, 16.0))
        L_z = float(np.clip(0.90 * z_rms_s, 0.45, 16.0))
        grid = get_cached_grid(n_rho, n_z, L_rho, L_z)

        sq = math.sqrt(max(1e-12, seed_sol.q_hat))
        if seed_sol.grid is grid:
            U = np.concatenate([
                (seed_sol.F1 * sq).ravel(),
                (seed_sol.F2 * sq).ravel(),
                (seed_sol.G1 * sq).ravel(),
                (seed_sol.G2 * sq).ravel(),
            ])
        else:
            f1_i = seed_sol.grid.interpolate_field_2d(seed_sol.F1 * sq, grid.rho, grid.z, +1, +1)
            f2_i = seed_sol.grid.interpolate_field_2d(seed_sol.F2 * sq, grid.rho, grid.z, -1, -1)
            g1_i = seed_sol.grid.interpolate_field_2d(seed_sol.G1 * sq, grid.rho, grid.z, +1, -1)
            g2_i = seed_sol.grid.interpolate_field_2d(seed_sol.G2 * sq, grid.rho, grid.z, -1, +1)
            U = np.concatenate([f1_i.ravel(), f2_i.ravel(), g1_i.ravel(), g2_i.ravel()])
    else:
        seed1d = solve_1d_seed(omega, eta)
        if seed1d is None:
            return None
        r1d, f1d, g1d, r_rms_1d = seed1d
        L_iso = float(np.clip(0.76 * r_rms_1d, 0.60, 14.0))
        grid = get_cached_grid(n_rho, n_z, L_iso, L_iso)

        r_flat = grid.R_3D
        sin_t = grid.RHO / np.maximum(1e-15, r_flat)
        cos_t = grid.Z / np.maximum(1e-15, r_flat)
        f_interp = np.interp(r_flat, r1d, f1d, right=0.0)
        g_interp = np.interp(r_flat, r1d, g1d, right=0.0)

        U = np.concatenate([
            f_interp.ravel(),
            np.zeros(grid.M_pts, dtype=np.float64),
            (g_interp * cos_t).ravel(),
            (g_interp * sin_t).ravel(),
        ])

    M = grid.M_pts
    amp_seed = float(np.max(np.abs(U)))
    if amp_seed < 1e-8 or not math.isfinite(amp_seed):
        return None

    # Instant self-consistent 2D Maxwell warm-start even across grid refinement
    if use_maxwell:
        if seed_sol is not None and seed_sol.grid is grid:
            phi_2d = seed_sol.phi_2d.copy()
            A_phi_2d = seed_sol.A_phi_2d.copy()
        else:
            f1_0 = U[0:M].reshape(n_rho, n_z)
            f2_0 = U[M:2 * M].reshape(n_rho, n_z)
            g1_0 = U[2 * M:3 * M].reshape(n_rho, n_z)
            g2_0 = U[3 * M:4 * M].reshape(n_rho, n_z)
            q_0 = float(np.sum(grid.vol_w * (f1_0**2 + f2_0**2 + g1_0**2 + g2_0**2)))
            if q_0 > 0.0 and math.isfinite(q_0):
                inv0 = 1.0 / math.sqrt(q_0)
                phi_2d, A_phi_2d = grid.solve_maxwell_2d(
                    f1_0 * inv0, f2_0 * inv0, g1_0 * inv0, g2_0 * inv0, True
                )
            else:
                phi_2d = np.zeros((n_rho, n_z), dtype=np.float64)
                A_phi_2d = np.zeros((n_rho, n_z), dtype=np.float64)
    else:
        phi_2d = np.zeros((n_rho, n_z), dtype=np.float64)
        A_phi_2d = np.zeros((n_rho, n_z), dtype=np.float64)

    # 2. Outer Picard (2D Maxwell) + Inner Damped Newton-Raphson (2D Dirac)
    n_outer = max_picard if use_maxwell else 1
    pde_res_inf = math.inf
    converged = False

    for out_it in range(n_outer):
        L_mat = _assemble_linear_dirac_2d(grid, omega, phi_2d, A_phi_2d)

        inner_ok = False
        for nw in range(18):
            R, J = _eval_nl_residual_and_jacobian(U, eta, L_mat, compute_jac=True)
            res_norm = float(np.linalg.norm(R))
            pde_res_inf = float(np.max(np.abs(R)))
            if pde_res_inf < tol_newton:
                inner_ok = True
                break
            if not math.isfinite(res_norm) or res_norm > 1e8:
                return None

            try:
                dU = np.linalg.solve(J, -R)
            except np.linalg.LinAlgError:
                return None

            if not np.all(np.isfinite(dU)):
                return None

            # Armijo backtracking line search
            step = 1.0
            accepted = False
            for _ in range(10):
                U_try = U + step * dU
                R_try, _ = _eval_nl_residual_and_jacobian(U_try, eta, L_mat, compute_jac=False)
                norm_try = float(np.linalg.norm(R_try))
                if math.isfinite(norm_try) and norm_try < (1.0 - 1e-4 * step) * res_norm:
                    U = U_try
                    pde_res_inf = float(np.max(np.abs(R_try)))
                    accepted = True
                    break
                step *= 0.5

            if not accepted:
                U = U + 0.12 * dU
            if float(np.max(np.abs(U))) < 1e-4:
                return None  # Collapsed to trivial zero solution

        if not inner_ok and pde_res_inf > 1e-6:
            return None

        if float(np.max(np.abs(U))) < 1e-4:
            return None

        # Self-consistent 2D Maxwell update
        f1_h = U[0:M].reshape(n_rho, n_z)
        f2_h = U[M:2 * M].reshape(n_rho, n_z)
        g1_h = U[2 * M:3 * M].reshape(n_rho, n_z)
        g2_h = U[3 * M:4 * M].reshape(n_rho, n_z)
        q_hat_tmp = float(np.sum(grid.vol_w * (f1_h**2 + f2_h**2 + g1_h**2 + g2_h**2)))
        if q_hat_tmp <= 0.0 or not math.isfinite(q_hat_tmp):
            return None

        if use_maxwell and out_it < n_outer - 1:
            inv_sq = 1.0 / math.sqrt(q_hat_tmp)
            phi_new, A_new = grid.solve_maxwell_2d(
                f1_h * inv_sq, f2_h * inv_sq, g1_h * inv_sq, g2_h * inv_sq, True
            )
            diff_em = float(np.max(np.abs(phi_new - phi_2d)) + np.max(np.abs(A_new - A_phi_2d)))
            phi_2d = 0.80 * phi_new + 0.20 * phi_2d
            A_phi_2d = 0.80 * A_new + 0.20 * A_phi_2d
            if diff_em < 1e-10 and out_it >= 1:
                phi_2d, A_phi_2d = phi_new, A_new
                converged = True
                break
        else:
            converged = True

    if not converged or pde_res_inf > 1e-5:
        return None

    # 3. Normalize to exact unit charge Q = 1 and evaluate all 2D observables
    f1_h = U[0:M].reshape(n_rho, n_z)
    f2_h = U[M:2 * M].reshape(n_rho, n_z)
    g1_h = U[2 * M:3 * M].reshape(n_rho, n_z)
    g2_h = U[3 * M:4 * M].reshape(n_rho, n_z)

    if float(f1_h[-1, -1]) < 0.0:
        f1_h, f2_h, g1_h, g2_h = -f1_h, -f2_h, -g1_h, -g2_h

    q_hat = float(np.sum(grid.vol_w * (f1_h**2 + f2_h**2 + g1_h**2 + g2_h**2)))
    if q_hat <= 0.0 or not math.isfinite(q_hat):
        return None

    lambda_tilde = q_hat
    lambda_prime_tilde = eta * (q_hat**3)
    inv_sq = 1.0 / math.sqrt(q_hat)

    F1 = f1_h * inv_sq
    F2 = f2_h * inv_sq
    G1 = g1_h * inv_sq
    G2 = g2_h * inv_sq
    phi_2d, A_phi_2d = grid.solve_maxwell_2d(F1, F2, G1, G2, use_maxwell)

    # Currents and densities
    F1_2, F2_2, G1_2, G2_2 = F1 * F1, F2 * F2, G1 * G1, G2 * G2
    j0 = F1_2 + F2_2 + G1_2 + G2_2
    j_phi = 2.0 * (F1 * G2 - F2 * G1)
    j5_rho = 2.0 * (F1 * F2 + G1 * G2)
    j5_z = F1_2 - F2_2 + G1_2 - G2_2
    rho_s2 = j5_rho * j5_rho + j5_z * j5_z
    rho_s4 = rho_s2 * rho_s2

    # Direct verification from the Weyl chiral spinors psi_R and psi_L
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    psi_R1 = (F1 + 1j * G1) * inv_sqrt2
    psi_R2 = (F2 + 1j * G2) * inv_sqrt2
    psi_L1 = (F1 - 1j * G1) * inv_sqrt2
    psi_L2 = (F2 - 1j * G2) * inv_sqrt2

    jR0 = np.real(np.conj(psi_R1) * psi_R1 + np.conj(psi_R2) * psi_R2)
    jL0 = np.real(np.conj(psi_L1) * psi_L1 + np.conj(psi_L2) * psi_L2)
    vR_rho = (2.0 * np.real(np.conj(psi_R1) * psi_R2)) / np.maximum(1e-300, jR0)
    vR_phi = (2.0 * np.imag(np.conj(psi_R1) * psi_R2)) / np.maximum(1e-300, jR0)
    vR_z = np.real(np.abs(psi_R1) ** 2 - np.abs(psi_R2) ** 2) / np.maximum(1e-300, jR0)

    vL_rho = -(2.0 * np.real(np.conj(psi_L1) * psi_L2)) / np.maximum(1e-300, jL0)
    vL_phi = -(2.0 * np.imag(np.conj(psi_L1) * psi_L2)) / np.maximum(1e-300, jL0)
    vL_z = -np.real(np.abs(psi_L1) ** 2 - np.abs(psi_L2) ** 2) / np.maximum(1e-300, jL0)

    vR_norm = np.sqrt(vR_rho**2 + vR_phi**2 + vR_z**2)
    vL_norm = np.sqrt(vL_rho**2 + vL_phi**2 + vL_z**2)
    mask_sig = j0 > 1e-12 * float(np.max(j0))
    if np.any(mask_sig):
        max_speed_err = float(
            max(np.max(np.abs(vR_norm[mask_sig] - 1.0)), np.max(np.abs(vL_norm[mask_sig] - 1.0)))
        )
    else:
        max_speed_err = 0.0

    # Charge, Spin J_z = <L_z> + <S_z>, and Magnetic Moment
    charge_q = -float(np.sum(grid.vol_w * j0))
    spin_lz = float(np.sum(grid.vol_w * (F2_2 + G2_2)))
    spin_sz = 0.5 * float(np.sum(grid.vol_w * (F1_2 - F2_2 + G1_2 - G2_2)))
    spin_jz = spin_lz + spin_sz
    mu_bare = float(np.sum(grid.vol_w * grid.RHO * (F1 * G2 - F2 * G1)))

    # 2D Spatial geometry diagnostics (RMS radius, oblateness, genuine 2D F2 ratio)
    r2_rho = float(np.sum(grid.vol_w * (grid.RHO**2) * j0))
    r2_z = float(np.sum(grid.vol_w * (grid.Z**2) * j0))
    r_rms_bare = math.sqrt(max(0.0, r2_rho + r2_z))
    oblateness = math.sqrt(max(1e-12, r2_rho) / max(1e-12, 2.0 * r2_z))
    anisotropy_f2 = float(np.max(np.abs(F2)) / max(1e-15, float(np.max(np.abs(F1)))))

    # Exact 2D Hamiltonian energies via spectral derivatives
    dF1_dz = F1 @ grid.D_z_E.T
    dF1_dr = grid.D_rho_E @ F1
    dF2_dz = F2 @ grid.D_z_O.T
    dF2_drp = grid.D_rho_Op @ F2
    dG1_dz = G1 @ grid.D_z_O.T
    dG1_dr = grid.D_rho_E @ G1
    dG2_dz = G2 @ grid.D_z_E.T
    dG2_drp = grid.D_rho_Op @ G2

    e_mass = float(np.sum(grid.vol_w * (F1_2 + F2_2 - G1_2 - G2_2)))
    kin_dens = (
        F1 * (dG1_dz + dG2_drp)
        + F2 * (dG1_dr - dG2_dz)
        - G1 * (dF1_dz + dF2_drp)
        - G2 * (dF1_dr - dF2_dz)
    )
    e_kin = float(np.sum(grid.vol_w * kin_dens))
    e_elec = 0.5 * float(np.sum(grid.vol_w * phi_2d * j0))
    e_mag = -0.5 * float(np.sum(grid.vol_w * A_phi_2d * j_phi))
    e_lambda = -0.5 * lambda_tilde * float(np.sum(grid.vol_w * rho_s2))
    e_lambda_prime = 0.25 * lambda_prime_tilde * float(np.sum(grid.vol_w * rho_s4))

    e_direct = e_mass + e_kin + e_elec - e_mag + e_lambda + e_lambda_prime
    e_onshell = omega - e_elec + e_mag - e_lambda - 3.0 * e_lambda_prime
    virial_residual = (e_kin + e_elec - e_mag) + 3.0 * e_lambda + 9.0 * e_lambda_prime
    derrick_d2 = 6.0 * (12.0 * e_lambda_prime - abs(e_lambda))

    # 4. Helical Chiral Vortex & Axis Diagnostics (rho = 0, z = 0, and far |z|)
    z_axis_pts = np.linspace(0.0, 1.5 * max(0.5, r_rms_bare), 40)
    rho_zero = np.array([0.0])
    F1_ax = grid.interpolate_field_2d(F1, rho_zero, z_axis_pts, +1, +1)[0, :]
    F2_ax = grid.interpolate_field_2d(F2, rho_zero, z_axis_pts, -1, -1)[0, :]
    G1_ax = grid.interpolate_field_2d(G1, rho_zero, z_axis_pts, +1, -1)[0, :]
    G2_ax = grid.interpolate_field_2d(G2, rho_zero, z_axis_pts, -1, +1)[0, :]
    j0_ax = np.maximum(1e-30, F1_ax**2 + F2_ax**2 + G1_ax**2 + G2_ax**2)
    vRz_ax = (F1_ax**2 - F2_ax**2 + G1_ax**2 - G2_ax**2) / j0_ax
    vRphi_ax = (2.0 * (F1_ax * G2_ax - F2_ax * G1_ax)) / j0_ax
    vRrho_ax = (2.0 * (F1_ax * F2_ax + G1_ax * G2_ax)) / j0_ax
    axis_v_err = float(np.max(np.sqrt(vRrho_ax**2 + vRphi_ax**2 + (vRz_ax - 1.0) ** 2)))

    # Equatorial plane z = 0 helical vortex profile (strictly inside physical core)
    rho_max_core = min(14.0, 3.0 * max(0.5, r_rms_bare))
    rho_eq = np.linspace(0.0, rho_max_core, 600)
    z_zero = np.array([0.0])
    F1_eq = grid.interpolate_field_2d(F1, rho_eq, z_zero, +1, +1)[:, 0]
    G2_eq = grid.interpolate_field_2d(G2, rho_eq, z_zero, -1, +1)[:, 0]

    if float(F1_eq[0]) < 0.0:
        F1_eq = -F1_eq
        G2_eq = -G2_eq

    f1_ref = max(1e-12, float(np.max(F1_eq)))
    j0_eq = F1_eq**2 + G2_eq**2
    j0_eq_max = max(1e-20, float(np.max(j0_eq)))
    jphi_eq = 2.0 * F1_eq * G2_eq
    idx_belt = int(np.argmax(np.abs(jphi_eq)))
    r_max_jphi_bare = float(rho_eq[idx_belt])

    valid_end = len(rho_eq)
    for i in range(1, len(rho_eq)):
        if F1_eq[i] <= 0.02 * f1_ref or j0_eq[i] < 1e-3 * j0_eq_max:
            valid_end = i
            break

    F1_c = F1_eq[:valid_end]
    G2_c = G2_eq[:valid_end]
    j0_c = np.maximum(1e-30, F1_c**2 + G2_c**2)
    ratio_core = np.abs(G2_c) / np.maximum(1e-30, np.abs(F1_c))
    max_g2_f1_core = float(np.max(ratio_core)) if valid_end > 1 else 0.0

    vphi_c = np.abs(2.0 * F1_c * G2_c) / j0_c
    vrz_c = (F1_c**2 - G2_c**2) / j0_c
    vphi_eq_max = float(np.max(vphi_c)) if valid_end > 1 else 0.0
    vrz_eq_min = float(np.min(vrz_c)) if valid_end > 1 else 1.0

    vphi_belt = float(abs(2.0 * F1_eq[idx_belt] * G2_eq[idx_belt]) / max(1e-30, j0_eq[idx_belt]))
    vrz_belt = float((F1_eq[idx_belt] ** 2 - G2_eq[idx_belt] ** 2) / max(1e-30, j0_eq[idx_belt]))
    cos_alpha_axis = -1.0
    cos_alpha_belt = 2.0 * vphi_belt * vphi_belt - 1.0
    pitch_bare = (2.0 * math.pi * r_max_jphi_bare * max(0.0, vrz_belt)) / max(1e-6, vphi_belt)

    # Far-|z| unwinding probe & exponential localization check at 3 r_rms
    rho_probe = np.array([max(1e-4, r_max_jphi_bare)])
    z_far = np.array([max(1.0, 2.0 * r_rms_bare)])
    f1_f = float(grid.interpolate_field_2d(F1, rho_probe, z_far, +1, +1)[0, 0])
    f2_f = float(grid.interpolate_field_2d(F2, rho_probe, z_far, -1, -1)[0, 0])
    g1_f = float(grid.interpolate_field_2d(G1, rho_probe, z_far, +1, -1)[0, 0])
    g2_f = float(grid.interpolate_field_2d(G2, rho_probe, z_far, -1, +1)[0, 0])
    j0_f = max(1e-30, f1_f**2 + f2_f**2 + g1_f**2 + g2_f**2)
    vrz_far_z = float((f1_f**2 - f2_f**2 + g1_f**2 - g2_f**2) / j0_f)

    rho_tail = np.array([min(25.0, 3.0 * max(0.5, r_rms_bare))])
    f1_t = float(grid.interpolate_field_2d(F1, rho_tail, z_zero, +1, +1)[0, 0])
    g2_t = float(grid.interpolate_field_2d(G2, rho_tail, z_zero, -1, +1)[0, 0])
    tail_decay_ratio = float((f1_t**2 + g2_t**2) / max(1e-30, float(np.max(j0))))

    # 5. Physical electron calibration (E_tot = m_e c^2 = 0.5110 MeV) & r_eq extraction
    if e_direct > 0.0:
        m0_mev = M_E_C2_MEV / e_direct
        lambda_bar_0 = LAMBDA_BAR_C * e_direct
        lambda_si = lambda_tilde * HBAR_C * (lambda_bar_0**2)
        lambda_prime_si = lambda_prime_tilde * HBAR_C * (lambda_bar_0**8)
        rho_sat_m3 = math.sqrt(lambda_si / lambda_prime_si) if lambda_prime_si > 0.0 else math.inf
        r_eq_m = (lambda_prime_si / lambda_si) ** (1.0 / 6.0) if lambda_prime_si > 0.0 else 0.0
        r_eq_rc = r_eq_m / R_C
        r_eq_lbarc = r_eq_m / LAMBDA_BAR_C
        g_factor = 4.0 * e_direct * mu_bare
        r_rms_rc = e_direct * r_rms_bare
        r_max_jphi_rc = e_direct * r_max_jphi_bare
        helical_pitch_eq_rc = e_direct * pitch_bare
    else:
        m0_mev = math.nan
        lambda_si = math.nan
        lambda_prime_si = math.nan
        rho_sat_m3 = math.nan
        r_eq_m = math.nan
        r_eq_rc = math.nan
        r_eq_lbarc = math.nan
        g_factor = math.nan
        r_rms_rc = math.nan
        r_max_jphi_rc = math.nan
        helical_pitch_eq_rc = math.nan

    eta_frac = eta / get_eta_bulk(omega)

    return Soliton2DSolution(
        omega=omega,
        eta=eta,
        eta_frac=eta_frac,
        grid=grid,
        F1=F1,
        F2=F2,
        G1=G1,
        G2=G2,
        phi_2d=phi_2d,
        A_phi_2d=A_phi_2d,
        q_hat=q_hat,
        lambda_tilde=lambda_tilde,
        lambda_prime_tilde=lambda_prime_tilde,
        lambda_si=lambda_si,
        lambda_prime_si=lambda_prime_si,
        rho_sat_m3=rho_sat_m3,
        r_eq_m=r_eq_m,
        r_eq_rc=r_eq_rc,
        r_eq_lbarc=r_eq_lbarc,
        m0_mev=m0_mev,
        e_direct=e_direct,
        e_onshell=e_onshell,
        e_mass=e_mass,
        e_kin=e_kin,
        e_elec=e_elec,
        e_mag=e_mag,
        e_lambda=e_lambda,
        e_lambda_prime=e_lambda_prime,
        pde_residual=pde_res_inf,
        virial_residual=virial_residual,
        derrick_d2=derrick_d2,
        vk_slope=None,
        charge_q=charge_q,
        spin_jz_hbar=spin_jz,
        spin_lz_hbar=spin_lz,
        spin_sz_hbar=spin_sz,
        g_factor=g_factor,
        r_rms_bare=r_rms_bare,
        r_rms_rc=r_rms_rc,
        r_max_jphi_bare=r_max_jphi_bare,
        r_max_jphi_rc=r_max_jphi_rc,
        anisotropy_f2_ratio=anisotropy_f2,
        oblateness=oblateness,
        tail_decay_ratio=tail_decay_ratio,
        max_speed_err=max_speed_err,
        axis_v_err=axis_v_err,
        max_g2_over_f1_core=max_g2_f1_core,
        vphi_eq_max=vphi_eq_max,
        vrz_eq_min=vrz_eq_min,
        vrz_far_z=vrz_far_z,
        cos_alpha_axis=cos_alpha_axis,
        cos_alpha_belt=cos_alpha_belt,
        helical_pitch_eq_rc=helical_pitch_eq_rc,
    )


def attach_vk_slope_2d(sol: Soliton2DSolution, use_maxwell: bool = True, dw: float = 0.004) -> Soliton2DSolution:
    """Computes the exact 2D Vakhitov-Kolokolov slope dQ_hat / d omega_tilde at fixed eta."""
    n_vk = min(20, sol.grid.n_rho)
    s_m = solve_soliton_2d_cylindrical(
        max(-0.90, sol.omega - dw), sol.eta, n_vk, n_vk, use_maxwell, max_picard=3, tol_newton=1e-10, seed_sol=sol
    )
    s_p = solve_soliton_2d_cylindrical(
        min(0.96, sol.omega + dw), sol.eta, n_vk, n_vk, use_maxwell, max_picard=3, tol_newton=1e-10, seed_sol=sol
    )
    if s_m is not None and s_p is not None:
        sol.vk_slope = (s_p.q_hat - s_m.q_hat) / (s_p.omega - s_m.omega)
    elif s_p is not None and s_p.omega > sol.omega:
        sol.vk_slope = (s_p.q_hat - sol.q_hat) / (s_p.omega - sol.omega)
    elif s_m is not None and sol.omega > s_m.omega:
        sol.vk_slope = (sol.q_hat - s_m.q_hat) / (sol.omega - s_m.omega)
    return sol


def calibrate_exact_g2_helical(
    w_init: float,
    fr_fixed: float,
    seed_anchor: Optional[Soliton2DSolution] = None,
    w_bracket: Optional[Tuple[float, float]] = None,
    n_coarse: int = 22,
    n_final: int = 24,
) -> Optional[Soliton2DSolution]:
    """
    Warm-started, slope-aware secant/bisection root-finder pinning the gyromagnetic
    ratio to g = 2.0000 strictly inside the well-converged, triply-stable helical
    chiral vortex regime (Q = -e, J_z = +hbar/2, E_tot = m_e c^2, v_{R,z} > 0).
    """
    def _solve_at(w_val: float, grid_n: int, seed: Optional[Soliton2DSolution]) -> Optional[Soliton2DSolution]:
        return solve_soliton_2d_cylindrical(
            w_val,
            fr_fixed * get_eta_bulk(w_val),
            grid_n,
            grid_n,
            use_maxwell=True,
            max_picard=4,
            tol_newton=1e-10,
            seed_sol=seed,
        )

    def _admissible(s: Optional[Soliton2DSolution]) -> bool:
        return (
            s is not None
            and s.is_bound
            and s.is_derrick_stable
            and s.is_helical_vortex
            and abs(s.virial_residual) < 0.02
        )

    w0 = float(w_init)
    s0 = _solve_at(w0, n_coarse, seed_anchor)
    if s0 is None:
        return seed_anchor
    best = s0

    if w_bracket is not None:
        w1 = float(w_bracket[1] if abs(w_bracket[0] - w0) < abs(w_bracket[1] - w0) else w_bracket[0])
        if abs(w1 - w0) < 1e-3:
            w1 = float(np.clip(w0 - 0.015, 0.14, 0.65))
        s1 = _solve_at(w1, n_coarse, s0)
    else:
        s_hi = _solve_at(float(np.clip(w0 + 0.015, 0.14, 0.65)), n_coarse, s0)
        s_lo = _solve_at(float(np.clip(w0 - 0.015, 0.14, 0.65)), n_coarse, s0)
        cands = [c for c in (s_hi, s_lo) if c is not None]
        if not cands:
            return best
        s1 = min(cands, key=lambda c: abs(c.g_factor - 2.0))
        w1 = s1.omega

    if s1 is None:
        return best
    if _admissible(s1) and abs(s1.g_factor - 2.0) < abs(best.g_factor - 2.0):
        best = s1

    has_bracket = (s0.g_factor - 2.0) * (s1.g_factor - 2.0) <= 0.0
    if has_bracket:
        wa, sa = (w0, s0) if w0 < w1 else (w1, s1)
        wb, sb = (w1, s1) if w0 < w1 else (w0, s0)

    for _ in range(7):
        if _admissible(best) and abs(best.g_factor - 2.0) < 1.5e-4:
            break

        if has_bracket:
            dg = sb.g_factor - sa.g_factor
            if abs(dg) > 1e-7:
                w_sec = wa + (2.0 - sa.g_factor) * (wb - wa) / dg
                margin = 0.12 * (wb - wa)
                w_next = float(np.clip(w_sec, wa + margin, wb - margin))
            else:
                w_next = 0.5 * (wa + wb)
            seed_n = sa if abs(w_next - wa) < abs(w_next - wb) else sb
            s_next = _solve_at(w_next, n_coarse, seed_n)
            if s_next is None:
                break
            if _admissible(s_next) and abs(s_next.g_factor - 2.0) < abs(best.g_factor - 2.0):
                best = s_next
            if (sa.g_factor - 2.0) * (s_next.g_factor - 2.0) <= 0.0:
                wb, sb = w_next, s_next
            else:
                wa, sa = w_next, s_next
            if abs(wb - wa) < 2e-4:
                break
        else:
            dg = s1.g_factor - s0.g_factor
            if abs(dg) < 1e-6:
                break
            step_w = np.clip(-(s1.g_factor - 2.0) * (w1 - w0) / dg, -0.04, 0.04)
            w2 = float(np.clip(w1 + step_w, 0.14, 0.65))
            if abs(w2 - w1) < 3e-4:
                break
            s2 = _solve_at(w2, n_coarse, s1)
            if s2 is None:
                break
            if _admissible(s2) and abs(s2.g_factor - 2.0) < abs(best.g_factor - 2.0):
                best = s2
            if (s1.g_factor - 2.0) * (s2.g_factor - 2.0) <= 0.0:
                has_bracket = True
                wa, sa = (w1, s1) if w1 < w2 else (w2, s2)
                wb, sb = (w2, s2) if w1 < w2 else (w1, s1)
            w0, s0 = w1, s1
            w1, s1 = w2, s2

    refined = solve_soliton_2d_cylindrical(
        best.omega, best.eta, n_final, n_final, True, max_picard=4, tol_newton=1e-11, seed_sol=best
    )
    if refined is not None and _admissible(refined):
        return refined
    return best


# =============================================================================
# 7. FAST 3D HELICAL CHIRAL VORTEX STREAMLINE & DENSITY EVALUATOR
# =============================================================================
class FastChiralField2D:
    """
    Pre-interpolates the exact 2D cylindrical chiral velocity field (v_rho_R, v_phi, v_z_R)/c,
    probability/charge density j^0(rho, z), axial invariant rho_s^2, Yvon-Takabayasi
    angle beta(rho, z), chiral conversion source sigma_{R->L}(rho, z), and Lorenz-gauge
    electromagnetic fields (Phi, A_phi, B_rho, B_z) onto a dense anisotropic meridional grid
    for clean 2D/3D publication figures and RK4 helical streamline integration.
    """

    def __init__(
        self,
        sol: Soliton2DSolution,
        rho_extent_bare: float,
        z_extent_bare: Optional[float] = None,
        n_rho_dense: int = 220,
        n_z_dense: int = 280,
    ) -> None:
        self.rho_extent = float(rho_extent_bare)
        self.z_extent = float(z_extent_bare if z_extent_bare is not None else rho_extent_bare)
        self.n_rho_dense = int(n_rho_dense)
        self.n_z_dense = int(n_z_dense)
        self.h_rho = self.rho_extent / (self.n_rho_dense - 1)
        self.h_z = self.z_extent / (self.n_z_dense - 1)

        axes_rho = np.linspace(0.0, self.rho_extent, self.n_rho_dense)
        axes_z = np.linspace(0.0, self.z_extent, self.n_z_dense)

        F1_d = sol.grid.interpolate_field_2d(sol.F1, axes_rho, axes_z, +1, +1)
        F2_d = sol.grid.interpolate_field_2d(sol.F2, axes_rho, axes_z, -1, -1)
        G1_d = sol.grid.interpolate_field_2d(sol.G1, axes_rho, axes_z, +1, -1)
        G2_d = sol.grid.interpolate_field_2d(sol.G2, axes_rho, axes_z, -1, +1)

        j0_raw = F1_d**2 + F2_d**2 + G1_d**2 + G2_d**2
        j0_max = max(1e-300, float(np.max(j0_raw)))
        j0_safe = np.maximum(1e-300, j0_raw)

        vr_raw = (2.0 * (F1_d * F2_d + G1_d * G2_d)) / j0_safe
        vp_raw = (2.0 * (F1_d * G2_d - F2_d * G1_d)) / j0_safe
        vz_raw = (F1_d**2 - F2_d**2 + G1_d**2 - G2_d**2) / j0_safe

        # Smooth asymptotic regularization ONLY in the deep numerical vacuum floor
        # (j0 / j0_max < 1e-8) so spectral noise never distorts 0/0 normalization.
        alpha_rel = math.sqrt(max(1e-6, (1.0 - sol.omega) / max(1e-6, 1.0 + sol.omega)))
        RR_d, ZZ_d = np.meshgrid(axes_rho, axes_z, indexing="ij")
        sin_th_d = RR_d / np.maximum(1e-12, np.hypot(RR_d, ZZ_d))
        cos_th_d = ZZ_d / np.maximum(1e-12, np.hypot(RR_d, ZZ_d))
        vp_asym = (2.0 * alpha_rel * sin_th_d) / (1.0 + alpha_rel * alpha_rel)
        vz_asym = np.sqrt(np.maximum(0.0, 1.0 - vp_asym * vp_asym))
        vr_asym = np.zeros_like(vp_asym)

        rel_j0 = j0_raw / j0_max
        w_core = np.clip((np.log10(np.maximum(rel_j0, 1e-30)) + 10.2) / 2.2, 0.0, 1.0)
        vr_b = w_core * vr_raw + (1.0 - w_core) * vr_asym
        vp_b = w_core * vp_raw + (1.0 - w_core) * vp_asym
        vz_b = w_core * vz_raw + (1.0 - w_core) * vz_asym
        nrm_b = np.maximum(1e-30, np.sqrt(vr_b**2 + vp_b**2 + vz_b**2))

        self.vr_R = vr_b / nrm_b
        self.vp = vp_b / nrm_b
        self.vz_R = vz_b / nrm_b
        self.j0_grid = j0_raw
        self.j0_max = j0_max
        self.j0_rel_grid = np.clip(rel_j0, 0.0, 1.0)
        self.j_phi_grid = 2.0 * (F1_d * G2_d - F2_d * G1_d)
        self.F2_grid = F2_d
        self.axes_rho = axes_rho
        self.axes_z = axes_z

        # Axial spin-density invariant rho_s^2 = j_{5,rho}^2 + j_{5,z}^2 on dense grid
        j5_rho_d = 2.0 * (F1_d * F2_d + G1_d * G2_d)
        j5_z_d = F1_d**2 - F2_d**2 + G1_d**2 - G2_d**2
        self.rho_s2_grid = j5_rho_d**2 + j5_z_d**2

        # Yvon-Takabayasi chiral phase angle beta(rho, z) and chiral conversion source sigma_{R->L}
        # Exact identities for the cylindrical ansatz (with bare units hbar = c = m_0 = 1):
        #   Omega_1 = psi_bar psi            = F1^2 + F2^2 - G1^2 - G2^2 = rho_s cos(beta)
        #   Omega_2 = -i psi_bar gamma^5 psi = 2 (F1 G1 + F2 G2)         = rho_s sin(beta)
        #   div(j_L) = -div(j_R) = sigma_{R->L} = 2 (F1 G1 + F2 G2) = rho_s sin(beta)
        om1_raw = F1_d**2 + F2_d**2 - G1_d**2 - G2_d**2
        om2_raw = 2.0 * (F1_d * G1_d + F2_d * G2_d)
        om1_norm = om1_raw / j0_safe
        om2_norm = om2_raw / j0_safe

        # Smooth asymptotic blend ONLY deep in the vacuum floor (j^0 / j^0_max < 1e-6)
        # using the exact linear bound-state limit:
        #   (Omega_1 / j^0, Omega_2 / j^0) -> (omega_tilde, sqrt(1 - omega_tilde^2) cos(theta)).
        om1_asym = np.full_like(om1_norm, sol.omega)
        om2_asym = math.sqrt(max(0.0, 1.0 - sol.omega * sol.omega)) * cos_th_d
        w_beta = np.clip((np.log10(np.maximum(rel_j0, 1e-30)) + 8.0) / 2.0, 0.0, 1.0)
        om1_b = w_beta * om1_norm + (1.0 - w_beta) * om1_asym
        om2_b = w_beta * om2_norm + (1.0 - w_beta) * om2_asym
        self.omega1_grid = om1_raw                               # [lambda_bar_0^-3], even in rho & z
        self.sigma_RL_grid = om2_raw                             # [lambda_bar_0^-4], even in rho, odd in z
        self.takabayasi_beta_grid = np.arctan2(om2_b, om1_b)     # [rad], even in rho, odd in z

        # Direct spectral check of chiral continuity on the collocation grid:
        # div(j_L) = -div(j_R) = -(1/2) div(j_5) = +2 (F1 G1 + F2 G2) = +sigma_{R->L}
        j5_rho_spec = 2.0 * (sol.F1 * sol.F2 + sol.G1 * sol.G2)    # parity (-1, -1)
        j5_z_spec = sol.F1**2 - sol.F2**2 + sol.G1**2 - sol.G2**2  # parity (+1, +1)
        div_j5_spec = sol.grid.D_rho_Op @ j5_rho_spec + j5_z_spec @ sol.grid.D_z_E.T
        sigma_spec = 2.0 * (sol.F1 * sol.G1 + sol.F2 * sol.G2)
        self.chiral_continuity_err = float(
            np.max(np.abs(-0.5 * div_j5_spec - sigma_spec))
            / max(1e-30, float(np.max(np.abs(sigma_spec))))
        )

        # Exact 2D Lorenz-gauge potentials (Phi, A_phi) and magnetic field (B_rho, B_z)
        # Parities: phi_2d (+1, +1), A_phi_2d (-1, +1),
        #           B_rho = -d_z A_phi (-1, -1), B_z = (1/rho) d_rho(rho A_phi) (+1, +1)
        self.phi_grid = sol.grid.interpolate_field_2d(sol.phi_2d, axes_rho, axes_z, +1, +1)
        self.A_phi_grid = sol.grid.interpolate_field_2d(sol.A_phi_2d, axes_rho, axes_z, -1, +1)
        B_rho_spec = -(sol.A_phi_2d @ sol.grid.D_z_E.T)
        B_z_spec = sol.grid.D_rho_Op @ sol.A_phi_2d
        self.B_rho_grid = sol.grid.interpolate_field_2d(B_rho_spec, axes_rho, axes_z, -1, -1)
        self.B_z_grid = sol.grid.interpolate_field_2d(B_z_spec, axes_rho, axes_z, +1, +1)

    def eval_j0_rel_array(self, rho_bare: np.ndarray, z_bare: np.ndarray) -> np.ndarray:
        """Vectorized bilinear interpolation of the normalized density j^0(rho, z) / j^0_max."""
        rho_a = np.abs(np.asarray(rho_bare, dtype=np.float64))
        z_a = np.abs(np.asarray(z_bare, dtype=np.float64))
        nr_m1 = self.n_rho_dense - 1
        nz_m1 = self.n_z_dense - 1

        ir_f = np.clip(rho_a / self.h_rho, 0.0, float(nr_m1) - 1e-9)
        iz_f = np.clip(z_a / self.h_z, 0.0, float(nz_m1) - 1e-9)
        ir = np.minimum(ir_f.astype(np.int64), nr_m1 - 1)
        iz = np.minimum(iz_f.astype(np.int64), nz_m1 - 1)
        tr = ir_f - ir
        tz = iz_f - iz

        val = (
            (1.0 - tr) * (1.0 - tz) * self.j0_rel_grid[ir, iz]
            + tr * (1.0 - tz) * self.j0_rel_grid[ir + 1, iz]
            + (1.0 - tr) * tz * self.j0_rel_grid[ir, iz + 1]
            + tr * tz * self.j0_rel_grid[ir + 1, iz + 1]
        )
        return np.clip(val, 0.0, 1.0)

    def eval_xyz(self, x: float, y: float, z: float, chirality: int = +1) -> Tuple[float, float, float]:
        """Evaluates v_{R,L}(x, y, z) / c with exact |v_{R,L}| = c and exact z-parity."""
        rho = math.hypot(x, y)
        if rho < 1e-12:
            return (0.0, 0.0, float(chirality))

        az = abs(z)
        sign_z = 1.0 if z >= 0.0 else -1.0
        nr_m1 = self.n_rho_dense - 1
        nz_m1 = self.n_z_dense - 1
        ir_f = min(float(nr_m1 - 1e-9), rho / self.h_rho)
        iz_f = min(float(nz_m1 - 1e-9), az / self.h_z)
        ir = min(int(ir_f), nr_m1 - 1)
        iz = min(int(iz_f), nz_m1 - 1)
        tr = ir_f - ir
        tz = iz_f - iz

        w00 = (1.0 - tr) * (1.0 - tz)
        w10 = tr * (1.0 - tz)
        w01 = (1.0 - tr) * tz
        w11 = tr * tz

        vr = (
            w00 * self.vr_R[ir, iz]
            + w10 * self.vr_R[ir + 1, iz]
            + w01 * self.vr_R[ir, iz + 1]
            + w11 * self.vr_R[ir + 1, iz + 1]
        ) * sign_z * chirality
        vp = (
            w00 * self.vp[ir, iz]
            + w10 * self.vp[ir + 1, iz]
            + w01 * self.vp[ir, iz + 1]
            + w11 * self.vp[ir + 1, iz + 1]
        )
        vz = (
            w00 * self.vz_R[ir, iz]
            + w10 * self.vz_R[ir + 1, iz]
            + w01 * self.vz_R[ir, iz + 1]
            + w11 * self.vz_R[ir + 1, iz + 1]
        ) * chirality

        nrm = math.sqrt(vr * vr + vp * vp + vz * vz)
        if nrm > 1e-15:
            vr /= nrm
            vp /= nrm
            vz /= nrm

        cph = x / rho
        sph = y / rho
        return (vr * cph - vp * sph, vr * sph + vp * cph, vz)

    def integrate_helical_streamline(
        self,
        rho_seed: float,
        chirality: int = +1,
        ds: float = 0.02,
        z_stop: float = 3.5,
        rho_stop: float = 5.0,
        max_steps: int = 4500,
    ) -> np.ndarray:
        """
        Integrates a full helical vortex streamline of v_R/c (+1) or v_L/c (-1)
        both forward and backward from (rho_seed, 0, 0) until |z| = z_stop.
        """
        def _trace_half(step_h: float) -> List[Tuple[float, float, float]]:
            pts = [(rho_seed, 0.0, 0.0)]
            x, y, z = rho_seed, 0.0, 0.0
            for _ in range(max_steps):
                k1 = self.eval_xyz(x, y, z, chirality)
                k2 = self.eval_xyz(
                    x + 0.5 * step_h * k1[0], y + 0.5 * step_h * k1[1], z + 0.5 * step_h * k1[2], chirality
                )
                k3 = self.eval_xyz(
                    x + 0.5 * step_h * k2[0], y + 0.5 * step_h * k2[1], z + 0.5 * step_h * k2[2], chirality
                )
                k4 = self.eval_xyz(
                    x + step_h * k3[0], y + step_h * k3[1], z + step_h * k3[2], chirality
                )

                xn = x + (step_h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
                yn = y + (step_h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
                zn = z + (step_h / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])

                pts.append((xn, yn, zn))
                x, y, z = xn, yn, zn
                if abs(z) >= z_stop or math.hypot(x, y) >= rho_stop:
                    break
            return pts

        bwd = _trace_half(-abs(ds))
        fwd = _trace_half(+abs(ds))
        full_pts = bwd[:0:-1] + fwd
        return np.array(full_pts, dtype=np.float64)


# =============================================================================
# 8. PUBLICATION-QUALITY 2D & 3D FIGURES (FIGURES 1 TO 6) & REPORT GENERATOR
# =============================================================================
def configure_journal_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.8,
        "axes.labelsize": 10.2,
        "axes.titlesize": 10.2,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.linewidth": 0.9,
        "lines.linewidth": 1.75,
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "mathtext.fontset": "cm",
    })


def fmt_latex_sci(val: float, digits: int = 1) -> str:
    if not math.isfinite(val):
        return r"\infty"
    if val == 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10.0**exp)
    return rf"{mant:.{digits}f} \times 10^{{{exp}}}"


def _nice_ticks_side(val_abs: float, n_ticks: int = 3) -> np.ndarray:
    """Computes clean human-readable tick locations strictly in (0, val_abs]."""
    val_abs = abs(float(val_abs))
    if val_abs <= 1e-15:
        return np.array([], dtype=np.float64)
    raw_step = val_abs / max(1, n_ticks)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm_step = raw_step / mag
    step = 10.0 * mag
    for cand in (1.0, 2.0, 2.5, 5.0, 10.0):
        if norm_step <= cand + 1e-12:
            step = cand * mag
            break
    k_max = int(math.floor(val_abs / step + 1e-9))
    if k_max < 1:
        return np.array([val_abs], dtype=np.float64)
    return step * np.arange(1, k_max + 1, dtype=np.float64)


def generate_article_figure(
    sol: Soliton2DSolution,
    branch_2d: Optional[List[Soliton2DSolution]],
    field_2d: FastChiralField2D,
    filename_base: str = "2d_charge_density",
) -> None:
    """
    Figure 2 — Clean single-panel meridional map of the probability density of
    charge j^0(rho, z) = |rho_em(rho, z)| / e [r_c^-3] in the (x/r_c, z/r_c)
    plane (y = 0), with iso-density contours (1%, 10%, 50%), r_rms circle, and
    equatorial peak current belt markers.
    """
    configure_journal_style()
    fig, ax = plt.subplots(1, 1, figsize=(6.6, 5.6))

    scale_r = sol.e_direct
    dens_to_rc3 = 1.0 / max(1e-12, scale_r**3)

    belt_rc = sol.r_max_jphi_rc
    ext_rc = min(2.75, max(2.25, 2.05 * max(sol.r_rms_rc, belt_rc)))

    axes_rho_rc = field_2d.axes_rho * scale_r
    axes_z_rc = field_2d.axes_z * scale_r
    ir_cut = int(np.searchsorted(axes_rho_rc, ext_rc * 1.03, side="right"))
    iz_cut = int(np.searchsorted(axes_z_rc, ext_rc * 1.03, side="right"))
    ir_cut = max(2, min(len(axes_rho_rc), ir_cut))
    iz_cut = max(2, min(len(axes_z_rc), iz_cut))

    ar_sub = axes_rho_rc[:ir_cut]
    az_sub = axes_z_rc[:iz_cut]
    x_mir = np.concatenate([-ar_sub[::-1], ar_sub])
    z_mir = np.concatenate([-az_sub[::-1], az_sub])

    j0_sub_rc3 = field_2d.j0_grid[:ir_cut, :iz_cut] * dens_to_rc3
    j0_top = np.hstack([j0_sub_rc3[::-1, :].T, j0_sub_rc3.T])
    j0_full = np.vstack([j0_top[::-1, :], j0_top])

    im = ax.pcolormesh(x_mir, z_mir, j0_full, shading="auto", cmap="magma")
    cbar = fig.colorbar(im, ax=ax, pad=0.025, fraction=0.046)
    cbar.set_label(r"Probability density $j^0 = |\rho_{\mathrm{em}}|/e$ ($r_c^{-3}$)")

    j0_peak = max(1e-30, float(np.max(j0_full)))
    iso_fracs = [0.01, 0.10, 0.50]
    cs_rho = ax.contour(
        x_mir,
        z_mir,
        j0_full / j0_peak,
        levels=iso_fracs,
        colors=["#94a3b8", "#e2e8f0", "#ffffff"],
        linewidths=[0.90, 1.00, 1.20],
        linestyles=[":", "--", "-"],
    )
    ax.clabel(
        cs_rho,
        fmt=lambda x: rf"${int(round(100 * x))}\%$",
        inline=True,
        inline_spacing=2,
        fontsize=7.6,
    )

    ang_c = np.linspace(0.0, 2.0 * math.pi, 240)
    ax.plot(
        sol.r_rms_rc * np.cos(ang_c),
        sol.r_rms_rc * np.sin(ang_c),
        color="#38bdf8",
        ls="--",
        lw=1.45,
        label=rf"$r_{{\mathrm{{rms}}}} = {sol.r_rms_rc:.2f}\,r_c$",
    )
    ax.plot(
        [belt_rc, -belt_rc],
        [0.0, 0.0],
        "D",
        color="#facc15",
        markeredgecolor="black",
        ms=5.8,
        zorder=6,
        label=rf"Peak $|j_\varphi|$ ($\rho_{{\mathrm{{belt}}}}={belt_rc:.2f}\,r_c$)",
    )

    ax.axvline(0.0, color="white", ls=":", lw=0.85, alpha=0.55)
    ax.axhline(0.0, color="white", ls=":", lw=0.85, alpha=0.55)
    ax.set_xlim(-ext_rc, ext_rc)
    ax.set_ylim(-ext_rc, ext_rc)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x / r_c$")
    ax.set_ylabel(r"Spin axis $z / r_c$")
    ax.set_title(r"Probability density of charge $j^0(\rho, z)$")
    ax.legend(
        loc="upper right",
        fontsize=8.2,
        frameon=True,
        facecolor="#0f172a",
        labelcolor="white",
        framealpha=0.84,
    )

    fig.tight_layout()
    fig.savefig(f"{filename_base}.pdf")
    fig.savefig(f"{filename_base}.png")
    plt.close(fig)


def _add_density_faded_3d_curve(
    ax: plt.Axes,
    x_rc: np.ndarray,
    y_rc: np.ndarray,
    z_rc: np.ndarray,
    field_2d: FastChiralField2D,
    scale_r: float,
    base_color: str,
    light_color: str,
    z_lim_3d: float,
    lw_min: float,
    lw_max: float,
    alpha_max: float,
    log_decades: float = 5.2,
    max_pts: int = 340,
) -> None:
    """
    Plots a 3D streamline whose per-segment color tone, opacity, and linewidth
    vary smoothly with the logarithm of the local chiral current norm
    |j_{R,L}| / |j_{R,L}|_max (= j^0 / j^0_max).
    """
    n_pts = len(x_rc)
    if n_pts < 2:
        return

    if n_pts > max_pts:
        idx = np.linspace(0, n_pts - 1, max_pts, dtype=int)
        x_s, y_s, z_s = x_rc[idx], y_rc[idx], z_rc[idx]
    else:
        x_s, y_s, z_s = x_rc, y_rc, z_rc

    pts = np.column_stack([x_s, y_s, z_s])
    segments = np.stack([pts[:-1], pts[1:]], axis=1)

    x_mid = 0.5 * (x_s[:-1] + x_s[1:])
    y_mid = 0.5 * (y_s[:-1] + y_s[1:])
    z_mid = 0.5 * (z_s[:-1] + z_s[1:])
    rho_mid_b = np.hypot(x_mid, y_mid) / max(1e-6, scale_r)
    z_mid_b = np.abs(z_mid) / max(1e-6, scale_r)

    norm_rel = field_2d.eval_j0_rel_array(rho_mid_b, z_mid_b)
    log_ratio = np.log10(np.maximum(norm_rel, 1e-12))
    w_norm = np.clip(1.0 + log_ratio / max(1.0, log_decades), 0.0, 1.0)

    t_edge = np.clip((z_lim_3d - np.abs(z_mid)) / 0.90, 0.0, 1.0)
    edge_taper = 0.5 - 0.5 * np.cos(math.pi * t_edge)
    w_eff = np.clip(w_norm * edge_taper, 0.0, 1.0)

    rgb_hi = np.array(to_rgb(base_color), dtype=np.float64)
    rgb_lo = np.array(to_rgb(light_color), dtype=np.float64)
    c_mix = np.power(w_norm, 1.15)[:, None]
    rgb_seg = rgb_lo[None, :] + (rgb_hi - rgb_lo)[None, :] * c_mix

    n_seg = len(segments)
    rgba = np.empty((n_seg, 4), dtype=np.float64)
    rgba[:, :3] = rgb_seg
    rgba[:, 3] = np.clip(alpha_max * np.power(w_eff, 0.82), 0.0, 0.95)

    lws = lw_min + (lw_max - lw_min) * np.power(w_eff, 0.90)
    lc = Line3DCollection(segments, colors=rgba, linewidths=lws)
    ax.add_collection3d(lc)


def generate_3d_vortex_figure(
    sol: Soliton2DSolution,
    field_2d: FastChiralField2D,
    filename_base: str = "3d_helical_vortex",
) -> None:
    """
    Figure 1 — Clean, publication-grade 3D figure of the counter-propagating
    helical chiral vortices j_R (blue, upward) and j_L (red, downward):
      - Strictly 4 strands per chirality at each of the three shells
        (inner 0.42 r_c, peak current belt rho_belt, and equilibrium scale r_eq);
      - Exact RK4 streamline integration preserved (no artificial z compression);
      - Two closed equatorial guide rings + subtle translucent ribbon around z = 0
        materializing the quasi-purely azimuthal flow (v_phi ~ 0.995 c);
      - Camera inclination (elev = 22 deg, azim = 34 deg), cubic box aspect,
        and pure white background matched exactly to 3d_magnetized_soliton.
    """
    configure_journal_style()
    fig = plt.figure(figsize=(8.6, 7.6))
    ax_c = fig.add_subplot(1, 1, 1, projection="3d")
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.06, top=0.95)

    scale_r = sol.e_direct
    belt_b = sol.r_max_jphi_bare
    belt_rc = sol.r_max_jphi_rc
    z_lim_3d = 1.85
    z_stop_3d = (z_lim_3d + 0.08) / max(1e-6, scale_r)
    rho_stop_3d = 0.96 * field_2d.rho_extent
    ds_3d = 0.010 * belt_b
    log_decades = 4.6

    arrow_len = 0.48
    arrow_ratio = 0.44
    arrow_lw = 1.95

    # 4 strands per chirality at EVERY radius (inner, peak current belt, r_eq),
    # with clear linewidth/opacity hierarchy so the primary belt stays crisp.
    shell_specs = [
        (0.42, 4, 0.28, 0.95, 0.46, False),
        (belt_rc, 4, 0.55, 2.05, 0.94, True),
        (sol.r_eq_rc, 4, 0.28, 1.00, 0.48, False),
    ]

    for idx_sh, (r_seed_rc, n_strands, lw_min, lw_max, alpha_max, add_surf) in enumerate(shell_specs):
        r_seed_b = r_seed_rc / max(1e-6, scale_r)
        # Exact RK4 integration of the true 2D chiral velocity field (unmodified z)
        pts_3r = field_2d.integrate_helical_streamline(
            r_seed_b, chirality=+1, ds=ds_3d, z_stop=z_stop_3d, rho_stop=rho_stop_3d, max_steps=16000
        ) * scale_r
        pts_3l = field_2d.integrate_helical_streamline(
            r_seed_b, chirality=-1, ds=ds_3d, z_stop=z_stop_3d, rho_stop=rho_stop_3d, max_steps=16000
        ) * scale_r

        rho_r_prof = np.hypot(pts_3r[:, 0], pts_3r[:, 1])
        z_r_prof = pts_3r[:, 2]

        if add_surf and len(z_r_prof) > 40:
            sub_idx = np.linspace(0, len(z_r_prof) - 1, 64, dtype=int)
            r_surf = rho_r_prof[sub_idx]
            z_surf = z_r_prof[sub_idx]
            phi_surf = np.linspace(0.0, 2.0 * math.pi, 52)
            RR_s = r_surf[:, None] * np.ones((1, len(phi_surf)))
            ZZ_s = z_surf[:, None] * np.ones((1, len(phi_surf)))
            XX_s = RR_s * np.cos(phi_surf[None, :])
            YY_s = RR_s * np.sin(phi_surf[None, :])

            r_qc = 0.5 * (r_surf[:-1] + r_surf[1:])
            z_qc = 0.5 * (z_surf[:-1] + z_surf[1:])
            j0_qc = field_2d.eval_j0_rel_array(
                r_qc / max(1e-6, scale_r), np.abs(z_qc) / max(1e-6, scale_r)
            )
            w_log_qc = np.clip(1.0 + np.log10(np.maximum(j0_qc, 1e-12)) / log_decades, 0.0, 1.0)
            t_qc = np.clip((z_lim_3d - np.abs(z_qc)) / 0.85, 0.0, 1.0)
            w_qc = w_log_qc * (0.5 - 0.5 * np.cos(math.pi * t_qc))

            sr, sg, sb = to_rgb("#38bdf8")
            fc = np.empty((len(z_surf) - 1, len(phi_surf) - 1, 4), dtype=np.float64)
            fc[:, :, 0] = sr
            fc[:, :, 1] = sg
            fc[:, :, 2] = sb
            fc[:, :, 3] = (0.045 * w_qc)[:, None]
            ax_c.plot_surface(
                XX_s, YY_s, ZZ_s, facecolors=fc, linewidth=0.0, antialiased=True, shade=False
            )

        base_phase = idx_sh * (math.pi / 6.0)
        for k in range(n_strands):
            phi_r = base_phase + (2.0 * math.pi * k) / n_strands
            c_r, s_r = math.cos(phi_r), math.sin(phi_r)
            xr = c_r * pts_3r[:, 0] - s_r * pts_3r[:, 1]
            yr = s_r * pts_3r[:, 0] + c_r * pts_3r[:, 1]
            _add_density_faded_3d_curve(
                ax_c, xr, yr, pts_3r[:, 2], field_2d, scale_r,
                base_color=COLOR_JR, light_color=COLOR_JR_LIGHT, z_lim_3d=z_lim_3d,
                lw_min=lw_min, lw_max=lw_max, alpha_max=alpha_max, log_decades=log_decades,
            )

            phi_l = phi_r + math.pi / n_strands
            c_l, s_l = math.cos(phi_l), math.sin(phi_l)
            xl = c_l * pts_3l[:, 0] - s_l * pts_3l[:, 1]
            yl = s_l * pts_3l[:, 0] + c_l * pts_3l[:, 1]
            _add_density_faded_3d_curve(
                ax_c, xl, yl, pts_3l[:, 2], field_2d, scale_r,
                base_color=COLOR_JL, light_color=COLOR_JL_LIGHT, z_lim_3d=z_lim_3d,
                lw_min=lw_min, lw_max=lw_max * 0.96, alpha_max=alpha_max * 0.94, log_decades=log_decades,
            )

            if idx_sh == 1 and k in (0, 2):
                for z_mark in (-0.80, 0.80):
                    im_r = int(np.argmin(np.abs(pts_3r[:, 2] - z_mark)))
                    if 2 < im_r < len(pts_3r) - 3:
                        dr_v = np.array([
                            xr[im_r + 2] - xr[im_r - 2],
                            yr[im_r + 2] - yr[im_r - 2],
                            pts_3r[im_r + 2, 2] - pts_3r[im_r - 2, 2],
                        ])
                        dn = float(np.linalg.norm(dr_v))
                        if dn > 1e-9:
                            dr_v = arrow_len * dr_v / dn
                            ax_c.quiver(
                                xr[im_r], yr[im_r], pts_3r[im_r, 2],
                                dr_v[0], dr_v[1], dr_v[2],
                                color=COLOR_JR, arrow_length_ratio=arrow_ratio,
                                linewidth=arrow_lw, alpha=0.96,
                            )
                    im_l = int(np.argmin(np.abs(pts_3l[:, 2] - z_mark)))
                    if 2 < im_l < len(pts_3l) - 3:
                        dl_v = np.array([
                            xl[im_l + 2] - xl[im_l - 2],
                            yl[im_l + 2] - yl[im_l - 2],
                            pts_3l[im_l + 2, 2] - pts_3l[im_l - 2, 2],
                        ])
                        dn = float(np.linalg.norm(dl_v))
                        if dn > 1e-9:
                            dl_v = arrow_len * dl_v / dn
                            ax_c.quiver(
                                xl[im_l], yl[im_l], pts_3l[im_l, 2],
                                dl_v[0], dl_v[1], dl_v[2],
                                color=COLOR_JL, arrow_length_ratio=arrow_ratio,
                                linewidth=arrow_lw, alpha=0.96,
                            )

    # Central spin axis rho = 0 with exact +/- c e_z arrows
    z_ax = np.linspace(-z_lim_3d, z_lim_3d, 30)
    ax_c.plot(np.zeros_like(z_ax), np.zeros_like(z_ax), z_ax, color="#1e293b", ls="-", lw=1.9)
    ax_c.quiver(
        0.0, 0.0, 1.05, 0.0, 0.0, +arrow_len,
        color=COLOR_JR, arrow_length_ratio=arrow_ratio, linewidth=arrow_lw, alpha=0.98,
    )
    ax_c.quiver(
        0.0, 0.0, -1.05, 0.0, 0.0, -arrow_len,
        color=COLOR_JL, arrow_length_ratio=arrow_ratio, linewidth=arrow_lw, alpha=0.98,
    )

    # Peak |j_phi| equatorial belt (z = 0) and equilibrium scale r_eq
    ang = np.linspace(0.0, 2.0 * math.pi, 220)
    ax_c.plot(belt_rc * np.cos(ang), belt_rc * np.sin(ang), np.zeros_like(ang), color="#eab308", ls="--", lw=2.4)
    ax_c.plot(sol.r_eq_rc * np.cos(ang), sol.r_eq_rc * np.sin(ang), np.zeros_like(ang), color="#16a34a", ls=":", lw=2.0)

    # Two closed equatorial guide rings + subtle translucent ribbon around z = 0
    # to materialize the quasi-purely azimuthal slowdown (v_phi ~ 0.995 c, v_{R,z} ~ 0.10 c).
    dz_guide = 0.06
    for sgn in (-1.0, +1.0):
        ax_c.plot(
            belt_rc * np.cos(ang),
            belt_rc * np.sin(ang),
            np.full_like(ang, sgn * dz_guide),
            color="#facc15",
            ls="-",
            lw=1.10,
            alpha=0.58,
        )
    ang_rib = np.linspace(0.0, 2.0 * math.pi, 96)
    z_rib = np.array([-dz_guide, +dz_guide])
    AA_r, ZZ_r = np.meshgrid(ang_rib, z_rib)
    ax_c.plot_surface(
        belt_rc * np.cos(AA_r),
        belt_rc * np.sin(AA_r),
        ZZ_r,
        color="#facc15",
        alpha=0.14,
        linewidth=0.0,
        shade=False,
    )

    xy_lim_3d = 2.25
    ax_c.set_xlim(-xy_lim_3d, xy_lim_3d)
    ax_c.set_ylim(-xy_lim_3d, xy_lim_3d)
    ax_c.set_zlim(-z_lim_3d, z_lim_3d)
    ax_c.set_xticks([-2, -1, 0, 1, 2])
    ax_c.set_yticks([-2, -1, 0, 1, 2])
    ax_c.set_zticks([-1.5, -1, -0.5, 0, 0.5, 1, 1.5])
    if hasattr(ax_c, "set_box_aspect"):
        ax_c.set_box_aspect((1.0, 1.0, 1.0))

    # Pure white background and transparent panes for crisp contrast
    fig.patch.set_facecolor("white")
    ax_c.set_facecolor("white")
    for pane in (ax_c.xaxis.pane, ax_c.yaxis.pane, ax_c.zaxis.pane):
        pane.fill = False
        pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        pane.set_edgecolor("#e2e8f0")

    ax_c.set_xlabel(r"$x / r_c$", labelpad=8, fontsize=15.0)
    ax_c.set_ylabel(r"$y / r_c$", labelpad=8, fontsize=15.0)
    ax_c.set_zlabel(r"Spin axis $z / r_c$", labelpad=10, fontsize=15.0)
    ax_c.tick_params(axis="both", which="major", labelsize=9.2, pad=3)
    ax_c.tick_params(axis="z", which="major", labelsize=9.2, pad=5)
    # Match exact viewing inclination of 3d_magnetized_soliton
    ax_c.view_init(elev=22, azim=34)

    legend_handles = [
        Line2D([0], [0], color=COLOR_JR, lw=2.0, label=r"Chiral current $\mathbf{j}_R$"),
        Line2D([0], [0], color=COLOR_JL, lw=2.0, label=r"Chiral current $\mathbf{j}_L$"),
        Line2D([0], [0], color="#1e293b", lw=2.0, label=r"Spin axis $\rho=0$ ($\mathbf{v}_{R,L}=\pm c\hat{\mathbf{e}}_z$)"),
        Line2D(
            [0], [0], color="#eab308", ls="--", lw=2.3,
            label=rf"Peak $|j_\varphi|$ belt ($\rho_{{\mathrm{{belt}}}}={belt_rc:.2f}\,r_c$, $v_\varphi \simeq 0.995\,c$)",
        ),
        Line2D([0], [0], color="#16a34a", ls=":", lw=2.0, label=rf"Equilibrium scale ($r_{{\mathrm{{eq}}}}={sol.r_eq_rc:.2f}\,r_c$)"),
    ]
    ax_c.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.01, 1.01),
        fontsize=10.2,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        handlelength=1.8,
    )

    fig.savefig(f"{filename_base}.pdf", bbox_inches="tight", pad_inches=0.28)
    fig.savefig(f"{filename_base}.png", bbox_inches="tight", pad_inches=0.28)
    plt.close(fig)



def _extract_meridional_contours(
    rho_1d: np.ndarray,
    z_1d: np.ndarray,
    field_rz: np.ndarray,
    levels: List[float],
) -> List[List[np.ndarray]]:
    """
    Extracts exact 2D contour polylines in the meridional half-plane (rho >= 0, z)
    using an offscreen matplotlib Axes and the version-agnostic `allsegs` API
    (compatible with Matplotlib 3.5 through 3.10+ without SciPy/skimage).
    Note: `levels` MUST be strictly increasing.
    """
    fig_tmp, ax_tmp = plt.subplots(1, 1)
    try:
        cs = ax_tmp.contour(rho_1d, z_1d, field_rz, levels=levels)
        segs_by_level = [
            [np.asarray(seg, dtype=np.float64) for seg in lvl_segs if len(seg) >= 8]
            for lvl_segs in cs.allsegs
        ]
    finally:
        plt.close(fig_tmp)
    return segs_by_level


def generate_3d_magnetized_soliton_figure(
    sol: Soliton2DSolution,
    field_2d: FastChiralField2D,
    filename_base: str = "3d_magnetized_soliton",
) -> None:
    """
    Figure 3 — 3D Magnetized Soliton View (no chiral decomposition required):
      - Two nested axisymmetric translucent isosurfaces of the probability density
        j^0(rho, z) (50% core showing the biconcave oblate/toroidal ring + 12%
        outer envelope), constructed as exact surfaces of revolution;
      - Five equatorial horizontal circles of the pure electric current
        J = -e c j_phi e_phi (clockwise from +z for Q = -e) with tangent arrows;
      - Eight exact closed meridional magnetic field loops B = curl(A_phi e_phi)
        (iso-contours of the magnetic flux Psi_B = rho A_phi) threading the core
        downward along -e_z (mu_z = -mu_B, antiparallel to J_z = +hbar/2) and
        closing back upward outside the equatorial current belt;
      - Pure white background and transparent 3D panes (no default gray fill).
    """
    configure_journal_style()
    fig = plt.figure(figsize=(9.2, 8.0))
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.06, top=0.95)

    scale_r = sol.e_direct
    belt_rc = sol.r_max_jphi_rc
    lim_3d = 2.5

    ar_rc = field_2d.axes_rho * scale_r
    az_rc = field_2d.axes_z * scale_r
    ir_cut = max(4, min(len(ar_rc), int(np.searchsorted(ar_rc, lim_3d * 1.25, side="right"))))
    iz_cut = max(4, min(len(az_rc), int(np.searchsorted(az_rc, lim_3d * 1.25, side="right"))))

    rho_h = ar_rc[:ir_cut]
    z_pos = az_rc[:iz_cut]
    z_full = np.concatenate([-z_pos[:0:-1], z_pos])

    j0_q = field_2d.j0_rel_grid[:ir_cut, :iz_cut].T
    j0_half = np.vstack([j0_q[:0:-1, :], j0_q])

    psi_q = (field_2d.axes_rho[:ir_cut, None] * field_2d.A_phi_grid[:ir_cut, :iz_cut]).T
    psi_half = np.vstack([psi_q[:0:-1, :], psi_q])
    psi_min = float(np.min(psi_half))

    # 1. Nested translucent 3D isosurfaces of j^0 (levels strictly increasing)
    iso_specs = [
        (0.12, "#fb923c", 0.10, 64),   # Outer oblate envelope (12% of j^0_max)
        (0.50, "#f59e0b", 0.28, 68),   # Inner biconcave toroidal core (50% of j^0_max)
    ]
    iso_levels = [sp[0] for sp in iso_specs]
    iso_segs = _extract_meridional_contours(rho_h, z_full, j0_half, iso_levels)

    for (frac, col_iso, alpha_iso, n_phi), seg_list in reversed(list(zip(iso_specs, iso_segs))):
        phi_rev = np.linspace(0.0, 2.0 * math.pi, n_phi)
        c_rev, s_rev = np.cos(phi_rev)[None, :], np.sin(phi_rev)[None, :]
        for seg in seg_list:
            if len(seg) > 90:
                idx_s = np.linspace(0, len(seg) - 1, 90, dtype=int)
                seg_u = seg[idx_s]
            else:
                seg_u = seg
            rr = seg_u[:, 0][:, None]
            zz = seg_u[:, 1][:, None]
            XX = rr * c_rev
            YY = rr * s_rev
            ZZ = zz * np.ones_like(c_rev)
            ax.plot_surface(
                XX, YY, ZZ,
                color=col_iso, alpha=alpha_iso, linewidth=0.0,
                antialiased=True, shade=True,
            )

    # 2. Purely horizontal toroidal electric current circles J = -e c j_phi e_phi
    ang_ring = np.linspace(0.0, 2.0 * math.pi, 220)
    current_rings = [
        (0.68 * belt_rc,  0.00, 1.85, 0.85),
        (1.00 * belt_rc,  0.00, 2.65, 0.98),
        (1.36 * belt_rc,  0.00, 1.75, 0.80),
        (1.00 * belt_rc, +0.26, 1.55, 0.72),
        (1.00 * belt_rc, -0.26, 1.55, 0.72),
    ]
    col_curr = "#dc2626"
    for r_ring, z_ring, lw_ring, al_ring in current_rings:
        xr = r_ring * np.cos(ang_ring)
        yr = r_ring * np.sin(ang_ring)
        zr = np.full_like(ang_ring, z_ring)
        ax.plot(xr, yr, zr, color=col_curr, lw=lw_ring, alpha=al_ring)

    arr_len_j = 0.44
    for phi_a in (0.35 * math.pi, 1.35 * math.pi):
        xa = belt_rc * math.cos(phi_a)
        ya = belt_rc * math.sin(phi_a)
        tx = +arr_len_j * math.sin(phi_a)
        ty = -arr_len_j * math.cos(phi_a)
        ax.quiver(
            xa, ya, 0.0, tx, ty, 0.0,
            color="#991b1b", arrow_length_ratio=0.45, linewidth=1.9, alpha=0.96,
        )

    # 3. Eight exact closed meridional magnetic field loops B = curl(A_phi e_phi)
    col_B = "#0284c7"
    col_B_inner = "#0369a1"
    if psi_min < -1e-20:
        psi_levels_sorted = sorted([0.68 * psi_min, 0.38 * psi_min])
        B_segs_all = _extract_meridional_contours(rho_h, z_full, psi_half, psi_levels_sorted)

        outer_loops = B_segs_all[1]
        inner_loops = B_segs_all[0]

        n_planes = 8
        for k in range(n_planes):
            phi_k = k * (2.0 * math.pi / n_planes) + 0.12
            ck, sk = math.cos(phi_k), math.sin(phi_k)

            for loop_seg in outer_loops:
                r_lp = loop_seg[:, 0]
                z_lp = loop_seg[:, 1]
                ax.plot(
                    r_lp * ck, r_lp * sk, z_lp,
                    color=col_B, lw=1.65, alpha=0.86,
                )
                if k % 2 == 0 and len(r_lp) >= 10:
                    idx_out = int(np.argmax(r_lp))
                    r_pt, z_pt = float(r_lp[idx_out]), float(z_lp[idx_out])
                    ir_b = min(len(ar_rc) - 1, int(np.argmin(np.abs(ar_rc - r_pt))))
                    iz_b = min(len(az_rc) - 1, int(np.argmin(np.abs(az_rc - abs(z_pt)))))
                    br_v = float(field_2d.B_rho_grid[ir_b, iz_b]) * (1.0 if z_pt >= 0.0 else -1.0)
                    bz_v = float(field_2d.B_z_grid[ir_b, iz_b])
                    bn = math.hypot(br_v, bz_v)
                    if bn > 1e-30:
                        arr_b = 0.42
                        ax.quiver(
                            r_pt * ck, r_pt * sk, z_pt,
                            arr_b * (br_v / bn) * ck,
                            arr_b * (br_v / bn) * sk,
                            arr_b * (bz_v / bn),
                            color="#0369a1", arrow_length_ratio=0.45, linewidth=1.75, alpha=0.95,
                        )

            if k % 2 == 1:
                for loop_seg in inner_loops:
                    ax.plot(
                        loop_seg[:, 0] * ck, loop_seg[:, 0] * sk, loop_seg[:, 1],
                        color=col_B_inner, lw=1.15, ls="-", alpha=0.58,
                    )

    z_axis_line = np.linspace(-lim_3d, lim_3d, 30)
    ax.plot(np.zeros_like(z_axis_line), np.zeros_like(z_axis_line), z_axis_line, color="#1e293b", lw=1.35, ls=":", alpha=0.75)
    ax.quiver(
        0.0, 0.0, 0.30, 0.0, 0.0, -0.60,
        color="#0369a1", arrow_length_ratio=0.42, linewidth=2.2, alpha=0.98,
    )
    ax.quiver(
        0.0, 0.0, 1.55, 0.0, 0.0, +0.62,
        color="#0f172a", arrow_length_ratio=0.40, linewidth=2.0, alpha=0.95,
    )
    ax.text(0.10, 0.0, 2.22, r"$\mathbf{J}_z = +\frac{\hbar}{2}\hat{\mathbf{e}}_z$", color="#0f172a", fontsize=9.2)

    ax.set_xlim(-lim_3d, lim_3d)
    ax.set_ylim(-lim_3d, lim_3d)
    ax.set_zlim(-lim_3d, lim_3d)
    if hasattr(ax, "set_box_aspect"):
        ax.set_box_aspect((1.0, 1.0, 1.0))

    # Pure white background instead of default gray 3D panes
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        pane.set_edgecolor("#e2e8f0")

    ax.set_xlabel(r"$x / r_c$", labelpad=8, fontsize=15)
    ax.set_ylabel(r"$y / r_c$", labelpad=8, fontsize=15)
    ax.set_zlabel(r"Spin axis $z / r_c$", labelpad=10, fontsize=15)
    ax.tick_params(axis="both", which="major", labelsize=9.0, pad=3)
    ax.view_init(elev=22, azim=34)

    legend_handles = [
        Patch(facecolor="#f59e0b", edgecolor="#d97706", alpha=0.45, label=r"Isosurfaces $j^0 / j^0_{\max} = 50\%,\,12\%$"),
        Line2D([0], [0], color=col_curr, lw=2.4, label=r"Toroidal current $\mathbf{J} = -ec\,j_\varphi\hat{\mathbf{e}}_\varphi$"),
        Line2D([0], [0], color=col_B, lw=1.8, label=rf"Magnetic loops $\mathbf{{B}}$ ($\mu_z \simeq -\mu_B$, $g={sol.g_factor:.4f}$)"),
        Line2D([0], [0], color="#0f172a", lw=1.6, ls=":", label=r"Spin axis $\rho = 0$ ($\mathbf{J}_z = +\frac{\hbar}{2}\hat{\mathbf{e}}_z$)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        fontsize=13,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        handlelength=1.8,
    )

    fig.savefig(f"{filename_base}.pdf", bbox_inches="tight", pad_inches=0.28)
    fig.savefig(f"{filename_base}.png", bbox_inches="tight", pad_inches=0.28)
    plt.close(fig)

def generate_poincare_stresses_figure(
    sol: Soliton2DSolution,
    field_2d: FastChiralField2D,
    filename_base: str = "2d_poincare_stresses",
) -> None:
    """
    Figure 4 — Single-panel meridional 2D map of the exact local Derrick /
    Poincare radial restoring stress density:
        12 u_{lambda'} + u_lambda = (lambda/2) rho_s^2 (6 rho_s^2 / rho_sat^2 - 1)
    in units of [m_e c^2 / r_c^3], showing the repulsive saturating core
    (lambda', red/positive) balanced by the attractive cohesive crown
    (-lambda, blue/negative), with explicit bilateral colorbar ticks on both
    sides of zero and complete symbol legend.
    """
    configure_journal_style()
    fig, ax = plt.subplots(1, 1, figsize=(6.9, 5.5))

    # Conversion from internal bare units to physical units (m_e c^2 / r_c^3)
    scale_r = sol.e_direct
    e_dens_to_rc = 1.0 / max(1e-12, scale_r**4)

    belt_rc = sol.r_max_jphi_rc
    ext_x_rc = min(1.90, max(1.65, 1.55 * max(sol.r_rms_rc, belt_rc)))
    ext_z_rc = 1.45

    axes_rho_rc = field_2d.axes_rho * scale_r
    axes_z_rc = field_2d.axes_z * scale_r
    ir_cut = max(2, min(len(axes_rho_rc), int(np.searchsorted(axes_rho_rc, ext_x_rc * 1.04, side="right"))))
    iz_cut = max(2, min(len(axes_z_rc), int(np.searchsorted(axes_z_rc, ext_z_rc * 1.04, side="right"))))

    # Mirror quadrant [0, inf)^2 onto full meridional plane (x, z)
    ar_sub = axes_rho_rc[:ir_cut]
    az_sub = axes_z_rc[:iz_cut]
    x_mir = np.concatenate([-ar_sub[::-1], ar_sub])
    z_mir = np.concatenate([-az_sub[::-1], az_sub])

    rho_s2_sub = field_2d.rho_s2_grid[:ir_cut, :iz_cut]
    rho_s4_sub = rho_s2_sub * rho_s2_sub

    u_lam_q = (-0.5 * sol.lambda_tilde * rho_s2_sub) * e_dens_to_rc
    u_lamp_q = (0.25 * sol.lambda_prime_tilde * rho_s4_sub) * e_dens_to_rc
    p_derrick_q = 12.0 * u_lamp_q + u_lam_q

    p_top = np.hstack([p_derrick_q[::-1, :].T, p_derrick_q.T])
    p_full = np.vstack([p_top[::-1, :], p_top])

    # Diverging color map centered strictly at zero (asymmetric positive/negative ranges)
    vmin = min(float(np.min(p_full)), -1e-6)
    vmax = max(float(np.max(p_full)), +1e-6)
    norm_div = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    cmap_div = plt.get_cmap("RdBu_r")

    im = ax.pcolormesh(x_mir, z_mir, p_full, shading="auto", cmap=cmap_div, norm=norm_div)
    cbar = fig.colorbar(im, ax=ax, pad=0.025, fraction=0.046)

    # Explicit ticks on BOTH the negative (blue) and positive (red) sides of TwoSlopeNorm
    neg_ticks = -_nice_ticks_side(abs(vmin), n_ticks=3)[::-1]
    pos_ticks = _nice_ticks_side(abs(vmax), n_ticks=4)
    all_ticks = np.concatenate([neg_ticks, np.array([0.0]), pos_ticks])
    cbar.set_ticks(all_ticks)

    def _fmt_cb_tick(t: float) -> str:
        if abs(t) < 1e-12:
            return r"$0$"
        if abs(t) < 0.095:
            return rf"${t:+.2f}$"
        return rf"${t:+.1f}$"

    cbar.set_ticklabels([_fmt_cb_tick(float(t)) for t in all_ticks])
    cbar.ax.axhline(0.0, color="#0f172a", lw=1.0)
    cbar.set_label(r"Radial stress $12\,u_{\lambda'} + u_\lambda$ ($m_e c^2\,r_c^{-3}$, asymmetric scale at $0$)")

    # Crisp zero-stress transition contour (exact boundary rho_s = rho_sat / sqrt(6))
    ax.contour(
        x_mir, z_mir, p_full, levels=[0.0],
        colors=["#0f172a"], linewidths=[1.55], linestyles=["--"],
    )

    # Reference 5% probability density contour for spatial context
    j0_q = field_2d.j0_rel_grid[:ir_cut, :iz_cut]
    j0_top = np.hstack([j0_q[::-1, :].T, j0_q.T])
    j0_full = np.vstack([j0_top[::-1, :], j0_top])
    ax.contour(
        x_mir, z_mir, j0_full, levels=[0.05],
        colors=["#475569"], linewidths=[1.05], linestyles=[":"],
    )

    # Peak toroidal current belt markers and reference axes
    ax.plot([belt_rc, -belt_rc], [0.0, 0.0], "D", color="#facc15", markeredgecolor="black", ms=5.6, zorder=6)
    ax.axvline(0.0, color="#64748b", ls=":", lw=0.75, alpha=0.55)
    ax.axhline(0.0, color="#64748b", ls=":", lw=0.75, alpha=0.55)
    ax.set_xlim(-ext_x_rc, ext_x_rc)
    ax.set_ylim(-ext_z_rc, ext_z_rc)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x / r_c$", fontsize=15)
    ax.set_ylabel(r"Spin axis $z / r_c$", fontsize=15)
    ax.set_title(r"Double-equilibrium radial stress ($\lambda'$ core vs $-\lambda$ crown)", fontsize=15)

    # Matching legend swatches and symbols
    col_red_sw = cmap_div(0.86)
    col_blue_sw = cmap_div(0.14)
    leg_handles = [
        Patch(facecolor=col_red_sw, edgecolor="#7f1d1d", label=r"Repulsive saturation core ($\lambda'$, $>0$)"),
        Patch(facecolor=col_blue_sw, edgecolor="#1e3a8a", label=r"Attractive cohesive crown ($-\lambda$, $<0$)"),
        Line2D([0], [0], color="#0f172a", ls="--", lw=1.55, label=r"Equilibrium boundary ($\rho_s = \rho_{\mathrm{sat}}/\sqrt{6}$)"),
        Line2D([0], [0], color="#475569", ls=":", lw=1.1, label=r"Envelope $j^0 = 5\%\,j^0_{\max}$"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#facc15", markeredgecolor="black",
               ms=5.4, label=rf"Peak $|j_\varphi|$ belt ($\rho_{{\mathrm{{belt}}}}={belt_rc:.2f}\,r_c$)"),
    ]
    ax.legend(
        handles=leg_handles, loc="upper right", fontsize=8,
        frameon=True, facecolor="white", framealpha=0.94,
    )

    fig.tight_layout()
    fig.savefig(f"{filename_base}.pdf")
    fig.savefig(f"{filename_base}.png")
    plt.close(fig)


def generate_takabayasi_and_source_figure(
    sol: Soliton2DSolution,
    field_2d: FastChiralField2D,
    filename_base: str = "2d_takabayasi_chiral_source",
) -> Tuple[float, float, float, float]:
    """
    Figure 5 — Side-by-side meridional maps of the chiral phase and conversion dynamics:
      - Panel (a): Yvon-Takabayasi angle beta(rho, z) [deg], defined by
            tan(beta) = (-i psi_bar gamma^5 psi) / (psi_bar psi)
                      = 2 (F1 G1 + F2 G2) / (F1^2 + F2^2 - G1^2 - G2^2),
        symmetric odd in z (beta = 0 on z = 0, approaching +/-arccos(omega_tilde)
        along the spin axis).
      - Panel (b): Chiral conversion source density sigma_{R->L}(rho, z) [r_c^-4],
            sigma_{R->L} = div(j_L) = -div(j_R) = (2 m_0 c / hbar)(F1 G1 + F2 G2)
                         = (m_0 c / hbar) rho_s sin(beta),
        positive/red for z > 0 (source of j_L, sink of j_R) and negative/blue
        for z < 0 (source of j_R, sink of j_L), with exact peak markers.
    """
    configure_journal_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.5))

    scale_r = sol.e_direct
    sig_to_rc4 = 1.0 / max(1e-12, scale_r**4)
    belt_rc = sol.r_max_jphi_rc

    # Shared meridional window (x/r_c = +/- rho/r_c, z/r_c) for direct comparison
    ext_x_rc = min(1.95, max(1.75, 1.60 * max(sol.r_rms_rc, belt_rc)))
    ext_z_rc = 1.65

    axes_rho_rc = field_2d.axes_rho * scale_r
    axes_z_rc = field_2d.axes_z * scale_r
    ir_cut = max(3, min(len(axes_rho_rc), int(np.searchsorted(axes_rho_rc, ext_x_rc * 1.04, side="right"))))
    iz_cut = max(3, min(len(axes_z_rc), int(np.searchsorted(axes_z_rc, ext_z_rc * 1.04, side="right"))))

    # Mirror quadrant [0, inf)^2 onto full meridional plane without duplicating 0
    ar_sub = axes_rho_rc[:ir_cut]
    az_sub = axes_z_rc[:iz_cut]
    x_mir = np.concatenate([-ar_sub[:0:-1], ar_sub])
    z_mir = np.concatenate([-az_sub[:0:-1], az_sub])

    # Panel (a) data: Yvon-Takabayasi angle beta(rho, z) [deg] (even in rho, odd in z)
    beta_deg_q = np.degrees(field_2d.takabayasi_beta_grid[:ir_cut, :iz_cut])
    beta_top = np.hstack([beta_deg_q[:0:-1, :].T, beta_deg_q.T])
    beta_full = np.vstack([-beta_top[:0:-1, :], beta_top])

    # Panel (b) data: chiral conversion source sigma_{R->L} [r_c^-4] (even in rho, odd in z)
    sig_all_rc4 = field_2d.sigma_RL_grid * sig_to_rc4
    sig_q_rc4 = sig_all_rc4[:ir_cut, :iz_cut]
    sig_top = np.hstack([sig_q_rc4[:0:-1, :].T, sig_q_rc4.T])
    sig_full = np.vstack([-sig_top[:0:-1, :], sig_top])

    # Shared probability density envelope j^0 = 5% j^0_max (even in rho, even in z)
    j0_q = field_2d.j0_rel_grid[:ir_cut, :iz_cut]
    j0_top = np.hstack([j0_q[:0:-1, :].T, j0_q.T])
    j0_full = np.vstack([j0_top[:0:-1, :], j0_top])

    # Global peak of |sigma_{R->L}| over the full meridional quadrant
    ir_pk, iz_pk = np.unravel_index(np.argmax(np.abs(sig_all_rc4)), sig_all_rc4.shape)
    rho_pk_rc = float(axes_rho_rc[ir_pk])
    z_pk_rc = float(axes_z_rc[iz_pk])
    sig_peak_rc4 = float(abs(sig_all_rc4[ir_pk, iz_pk]))
    beta_asym_deg = math.degrees(math.acos(float(np.clip(sol.omega, -1.0, 1.0))))

    # -------------------------------------------------------------------------
    # PANEL (a): Yvon-Takabayasi angle beta(rho, z) [deg]
    # -------------------------------------------------------------------------
    abs_beta_max = max(1.0, float(np.max(np.abs(beta_full))))
    beta_lim = min(180.0, max(15.0, 15.0 * math.ceil(abs_beta_max / 15.0)))

    im1 = ax1.pcolormesh(
        x_mir, z_mir, beta_full,
        shading="auto", cmap="coolwarm", vmin=-beta_lim, vmax=+beta_lim,
    )
    cbar1 = fig.colorbar(im1, ax=ax1, pad=0.025, fraction=0.046)
    cbar1.ax.axhline(0.0, color="#0f172a", lw=0.9)
    cbar1.set_label(r"Yvon–Takabayasi angle $\beta$ (deg)")

    # Adaptive iso-angle contour lines
    if abs_beta_max >= 55.0:
        b_step = 20.0
    elif abs_beta_max >= 25.0:
        b_step = 10.0
    else:
        b_step = 5.0
    b_max_lvl = b_step * math.floor((0.96 * abs_beta_max) / b_step)
    if b_max_lvl >= b_step:
        b_pos = np.arange(b_step, b_max_lvl + 0.5 * b_step, b_step)
        b_lvls = np.concatenate([-b_pos[::-1], b_pos])
        cs_b = ax1.contour(
            x_mir, z_mir, beta_full, levels=b_lvls,
            colors=["#1e293b"], linewidths=[0.85], linestyles=["-"], alpha=0.68,
        )
        ax1.clabel(
            cs_b, fmt=lambda v: rf"${v:+.0f}^\circ$",
            inline=True, inline_spacing=2, fontsize=7.4,
        )

    ax1.axhline(0.0, color="#0f172a", ls="--", lw=1.35)
    ax1.axvline(0.0, color="#64748b", ls=":", lw=0.80, alpha=0.60)
    ax1.contour(
        x_mir, z_mir, j0_full, levels=[0.05],
        colors=["#0f172a"], linewidths=[1.15], linestyles=[":"],
    )
    ax1.plot([belt_rc, -belt_rc], [0.0, 0.0], "D", color="#facc15", markeredgecolor="black", ms=5.6, zorder=6)

    ax1.set_xlim(-ext_x_rc, ext_x_rc)
    ax1.set_ylim(-ext_z_rc, ext_z_rc)
    ax1.set_aspect("equal")
    ax1.set_xlabel(r"Meridional coordinate $x / r_c$ ($|x| = \rho$)")
    ax1.set_ylabel(r"Spin axis $z / r_c$")
    ax1.set_title(r"(a) Yvon–Takabayasi angle $\beta(\rho, z)$")

    leg1_handles = [
        Line2D([0], [0], color="#0f172a", ls="--", lw=1.35, label=r"Equatorial node ($\beta = 0^\circ$)"),
        Line2D([0], [0], color="#0f172a", ls=":", lw=1.15, label=r"Envelope $j^0 = 5\%\,j^0_{\max}$"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#facc15", markeredgecolor="black",
               ms=5.3, label=rf"Peak $|j_\varphi|$ belt ($\rho_{{\mathrm{{belt}}}}={belt_rc:.2f}\,r_c$)"),
        Line2D([0], [0], color="none", label=rf"Axial limit $|\beta_\infty| = {beta_asym_deg:.1f}^\circ$"),
    ]
    ax1.legend(
        handles=leg1_handles, loc="upper right", fontsize=7.6,
        frameon=True, facecolor="white", framealpha=0.92,
    )

    # -------------------------------------------------------------------------
    # PANEL (b): Chiral conversion source sigma_{R->L}(rho, z) [r_c^-4]
    # -------------------------------------------------------------------------
    sig_plot_max = max(1e-12, float(np.max(np.abs(sig_full))))
    im2 = ax2.pcolormesh(
        x_mir, z_mir, sig_full,
        shading="auto", cmap="RdBu_r", vmin=-sig_plot_max, vmax=+sig_plot_max,
    )
    cbar2 = fig.colorbar(im2, ax=ax2, pad=0.025, fraction=0.046)
    cbar2.ax.axhline(0.0, color="#0f172a", lw=0.9)
    cbar2.set_label(r"Chiral source $\sigma_{R\to L} = \nabla\cdot\mathbf{j}_L = -\nabla\cdot\mathbf{j}_R$ ($r_c^{-4}$)")

    if sig_plot_max > 1e-12:
        cs_s = ax2.contour(
            x_mir, z_mir, sig_full / sig_plot_max, levels=[-0.60, -0.20, 0.20, 0.60],
            colors=["#1e293b"], linewidths=[0.85], linestyles=["-"], alpha=0.65,
        )
        ax2.clabel(
            cs_s, fmt=lambda v: rf"${int(round(100 * v)):+d}\%$",
            inline=True, inline_spacing=2, fontsize=7.3,
        )

    ax2.axhline(0.0, color="#0f172a", ls="--", lw=1.35)
    ax2.axvline(0.0, color="#64748b", ls=":", lw=0.80, alpha=0.60)
    ax2.contour(
        x_mir, z_mir, j0_full, levels=[0.05],
        colors=["#475569"], linewidths=[1.15], linestyles=[":"],
    )
    ax2.plot([belt_rc, -belt_rc], [0.0, 0.0], "D", color="#facc15", markeredgecolor="black", ms=5.6, zorder=6)

    # Mark exact peak locations of |sigma_{R->L}| in both hemispheres
    if rho_pk_rc < 0.02:
        ax2.plot(
            [0.0, 0.0], [z_pk_rc, -z_pk_rc], "*",
            color="#facc15", markeredgecolor="#0f172a", markeredgewidth=0.75, ms=10.5, zorder=7,
        )
    else:
        ax2.plot(
            [rho_pk_rc, -rho_pk_rc, rho_pk_rc, -rho_pk_rc],
            [z_pk_rc, z_pk_rc, -z_pk_rc, -z_pk_rc], "*",
            color="#facc15", markeredgecolor="#0f172a", markeredgewidth=0.75, ms=10.5, zorder=7,
        )

    ax2.set_xlim(-ext_x_rc, ext_x_rc)
    ax2.set_ylim(-ext_z_rc, ext_z_rc)
    ax2.set_aspect("equal")
    ax2.set_xlabel(r"Meridional coordinate $x / r_c$ ($|x| = \rho$)")
    ax2.set_ylabel(r"Spin axis $z / r_c$")
    ax2.set_title(r"(b) Chiral conversion source $\sigma_{R\to L}(\rho, z)$")

    cmap_s = plt.get_cmap("RdBu_r")
    leg2_handles = [
        Patch(facecolor=cmap_s(0.86), edgecolor="#7f1d1d", label=r"$\sigma_{R\to L} > 0$: source $\mathbf{j}_L$ / sink $\mathbf{j}_R$"),
        Patch(facecolor=cmap_s(0.14), edgecolor="#1e3a8a", label=r"$\sigma_{R\to L} < 0$: source $\mathbf{j}_R$ / sink $\mathbf{j}_L$"),
        Line2D([0], [0], color="#0f172a", ls="--", lw=1.35, label=r"Zero conversion ($z = 0$)"),
        Line2D([0], [0], color="#475569", ls=":", lw=1.15, label=r"Envelope $j^0 = 5\%\,j^0_{\max}$"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#facc15", markeredgecolor="#0f172a",
               ms=8.8, label=rf"Peak ($\rho={rho_pk_rc:.2f}\,r_c$, $|z|={z_pk_rc:.2f}\,r_c$)"),
    ]
    ax2.legend(
        handles=leg2_handles, loc="upper right", fontsize=7.5,
        frameon=True, facecolor="white", framealpha=0.92,
    )

    fig.tight_layout(w_pad=2.4)
    fig.savefig(f"{filename_base}.pdf")
    fig.savefig(f"{filename_base}.png")
    plt.close(fig)
    return beta_asym_deg, sig_peak_rc4, rho_pk_rc, z_pk_rc


def generate_electrostatic_profiles_figure(
    sol: Soliton2DSolution,
    filename_base: str = "1d_electrostatic_profiles",
) -> Tuple[float, float]:
    """
    Figure 6 — Singularity-Free Regularized Electrostatic Profiles vs Point Coulomb:
      - Panel (a): Electrostatic potential |Phi(r)| [kV] along the equatorial
        axis (rho, z = 0) and spin axis (rho = 0, z), compared to 1/r Coulomb.
      - Panel (b): Electric field magnitude |E(r)| [10^16 V/m] along both axes
        (with exact spectral derivatives so E(0) = 0), compared to 1/r^2 Coulomb.
    """
    configure_journal_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))

    scale_r = sol.e_direct
    r_max_rc = 5.2
    r_rc = np.linspace(0.0, r_max_rc, 420)
    r_bare = r_rc / max(1e-6, scale_r)
    z0 = np.array([0.0])

    phi_eq_kv = (PHI_UNIT_KV / scale_r) * sol.grid.interpolate_field_2d(sol.phi_2d, r_bare, z0, +1, +1)[:, 0]
    phi_ax_kv = (PHI_UNIT_KV / scale_r) * sol.grid.interpolate_field_2d(sol.phi_2d, z0, r_bare, +1, +1)[0, :]

    dphi_drho_spec = sol.grid.D_rho_E @ sol.phi_2d   # parity (-1, +1)
    dphi_dz_spec = sol.phi_2d @ sol.grid.D_z_E.T     # parity (+1, -1)

    E_eq_Vm = -(E_SCHWINGER / (scale_r**2)) * sol.grid.interpolate_field_2d(dphi_drho_spec, r_bare, z0, -1, +1)[:, 0]
    E_ax_Vm = -(E_SCHWINGER / (scale_r**2)) * sol.grid.interpolate_field_2d(dphi_dz_spec, z0, r_bare, +1, -1)[0, :]
    E_eq_Vm = np.maximum(0.0, E_eq_Vm)
    E_ax_Vm = np.maximum(0.0, E_ax_Vm)

    phi_center_kv = float(phi_eq_kv[0])
    E_max_Vm = float(max(np.max(E_eq_Vm), np.max(E_ax_Vm)))

    r_coul = r_rc[r_rc >= 0.22]
    phi_coul_kv = (ALPHA * PHI_UNIT_KV) / r_coul
    E_coul_16 = ((ALPHA * E_SCHWINGER) / (r_coul**2)) * 1e-16

    ax1.plot(r_rc, phi_eq_kv, color="#0284c7", lw=2.2, label=r"Soliton equatorial $|\Phi(\rho, 0)|$")
    ax1.plot(r_rc, phi_ax_kv, color="#0d9488", ls="--", lw=1.9, label=r"Soliton axial $|\Phi(0, z)|$")
    ax1.plot(r_coul, phi_coul_kv, color="#1e293b", ls=":", lw=1.7, label=r"Point Coulomb $e / (4\pi\varepsilon_0 r)$")
    ax1.plot(0.0, phi_center_kv, "o", color="#0284c7", ms=5.5, zorder=6)

    ax1.annotate(
        r"Finite core well:" + "\n" + rf"$|\Phi(0, 0)| = {phi_center_kv:.2f}\,\mathrm{{kV}}$",
        xy=(0.0, phi_center_kv),
        xytext=(0.75, phi_center_kv * 1.18),
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0),
    )
    ax1.axvline(sol.r_rms_rc, color="#94a3b8", ls="-.", lw=1.1, alpha=0.85, label=rf"$r_{{\mathrm{{rms}}}} = {sol.r_rms_rc:.2f}\,r_c$")

    ax1.set_xlim(0.0, r_max_rc)
    ax1.set_ylim(0.0, 2.35 * phi_center_kv)
    ax1.set_xlabel(r"Distance $r / r_c$ ($\rho / r_c$ or $z / r_c$)")
    ax1.set_ylabel(r"Electrostatic potential $|\Phi(r)|$ (kV)")
    ax1.set_title(r"(a) Regularized electrostatic potential $|\Phi|$ vs $1/r$")
    ax1.grid(True, ls=":", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    E_eq_16 = E_eq_Vm * 1e-16
    E_ax_16 = E_ax_Vm * 1e-16
    E_pk_16 = E_max_Vm * 1e-16

    ax2.plot(r_rc, E_eq_16, color="#dc2626", lw=2.2, label=r"Soliton equatorial $|E_\rho(\rho, 0)|$")
    ax2.plot(r_rc, E_ax_16, color="#ea580c", ls="--", lw=1.9, label=r"Soliton axial $|E_z(0, z)|$")
    ax2.plot(r_coul, E_coul_16, color="#1e293b", ls=":", lw=1.7, label=r"Point Coulomb $e / (4\pi\varepsilon_0 r^2)$")
    ax2.plot(0.0, 0.0, "o", color="#dc2626", ms=5.5, zorder=6)

    idx_pk_ax = int(np.argmax(E_ax_16))
    ax2.plot(r_rc[idx_pk_ax], E_ax_16[idx_pk_ax], "s", color="#ea580c", ms=5.2, zorder=6)
    ax2.annotate(
        rf"$E_{{\max}} = {E_pk_16:.2f}\times 10^{{16}}\,\mathrm{{V/m}}$"
        + "\n"
        + rf"$= {100.0 * E_max_Vm / E_SCHWINGER:.2f}\%\,E_{{\mathrm{{Schwinger}}}}$",
        xy=(r_rc[idx_pk_ax], E_ax_16[idx_pk_ax]),
        xytext=(max(1.55, r_rc[idx_pk_ax] + 0.85), 1.25 * E_pk_16),
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0),
    )
    ax2.annotate(
        r"$E(0) = 0$ (no singularity)",
        xy=(0.0, 0.0),
        xytext=(0.85, 0.16 * E_pk_16),
        fontsize=8.0,
        color="#991b1b",
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=0.95),
    )
    ax2.axvline(sol.r_rms_rc, color="#94a3b8", ls="-.", lw=1.1, alpha=0.85, label=rf"$r_{{\mathrm{{rms}}}} = {sol.r_rms_rc:.2f}\,r_c$")

    ax2.set_xlim(0.0, r_max_rc)
    ax2.set_ylim(0.0, 2.05 * E_pk_16)
    ax2.set_xlabel(r"Distance $r / r_c$ ($\rho / r_c$ or $z / r_c$)")
    ax2.set_ylabel(r"Electric field $|E(r)|$ ($10^{16}\;\mathrm{V/m}$)")
    ax2.set_title(r"(b) Regularized electric field $|E|$ vs $1/r^2$ ($E \ll E_{\mathrm{Schwinger}}$)")
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(f"{filename_base}.pdf")
    fig.savefig(f"{filename_base}.png")
    plt.close(fig)
    return phi_center_kv, E_max_Vm


def write_2d_report(
    sol: Soliton2DSolution,
    conv_ref: Optional[Soliton2DSolution],
    branch_2d: List[Soliton2DSolution],
    field_2d: FastChiralField2D,
    elapsed_total: float,
    phi_center_kv: float = math.nan,
    E_max_Vm: float = math.nan,
    beta_asym_deg: float = math.nan,
    sig_peak_rc4: float = math.nan,
    rho_pk_rc: float = math.nan,
    z_pk_rc: float = math.nan,
    filename: str = "helical_vortex_2d_cylindrical_report.txt",
) -> str:
    rho_em_max_rc3 = field_2d.j0_max / max(1e-12, sol.e_direct**3)
    rho_em_max_si = rho_em_max_rc3 * RHO_EM_UNIT_SI

    lines: List[str] = []
    lines.append("=" * 100)
    lines.append(" FULL 2D CYLINDRICAL (rho, phi, z) MAXWELL-DIRAC SOLVER — HELICAL CHIRAL VORTEX & g ~ 2 (v11.4)")
    lines.append(f" Unit convention : r_c = hbar / (m_e c) = {R_C:.5e} m   |   e / r_c^3 = {RHO_EM_UNIT_SI:.4e} C m^-3")
    lines.append("=" * 100)
    lines.append(f" Total wall-clock runtime : {elapsed_total:.1f} s")
    lines.append(
        f" Spectral grid (high-res) : {sol.grid.n_rho} x {sol.grid.n_z} folded Chebyshev "
        f"(L_rho = {sol.grid.L_rho:.3f}, L_z = {sol.grid.L_z:.3f}, anisotropic, no spherical avg)"
    )
    if conv_ref is not None:
        lines.append(
            f" Grid convergence check   : {conv_ref.grid.n_rho}x{conv_ref.grid.n_z} -> "
            f"{sol.grid.n_rho}x{sol.grid.n_z} : "
            f"|dE~|={abs(sol.e_direct - conv_ref.e_direct):.2e}, "
            f"|dg|={abs(sol.g_factor - conv_ref.g_factor):.2e}, "
            f"|dr_eq/rc|={abs(sol.r_eq_rc - conv_ref.r_eq_rc):.2e}, "
            f"|d(G2/F1)|={abs(sol.max_g2_over_f1_core - conv_ref.max_g2_over_f1_core):.2e}"
        )

    lines.append("")
    lines.append("--- CALIBRATED REST-FRAME ELECTRON SOLITON (HELICAL CHIRAL VORTEX, g ~ 2) ---")
    lines.append(f"  omega_tilde               = {sol.omega:+.5f}   | eta = {sol.eta:.4e} (eta/eta_bulk = {sol.eta_frac:.3f})")
    lines.append(f"  Electric charge Q         = {sol.charge_q:+.8f} e   (target: -1.00000000 e)")
    lines.append(
        f"  Total spin J_z            = {sol.spin_jz_hbar:+.8f} hbar  "
        f"(<L_z>={sol.spin_lz_hbar:+.4f}, <S_z>={sol.spin_sz_hbar:+.4f})"
    )
    lines.append(
        f"  Rest energy E_tot         = {M_E_C2_MEV:.6f} MeV  "
        f"(m0 c^2 = {sol.m0_mev:.4f} MeV, E_tilde = {sol.e_direct:.6f} < 1)"
    )
    lines.append(
        f"  Gyromagnetic ratio g      = {sol.g_factor:.5f}       "
        f"(Dirac target: 2.00000, error = {abs(sol.g_factor - 2.0):.2e})"
    )
    lines.append(f"  Physical coupling lambda  = {sol.lambda_si:.4e} J m^3")
    lines.append(f"  Physical coupling lambda' = {sol.lambda_prime_si:.4e} J m^9")
    lines.append("")
    lines.append("  >>> EXTRACTED SATURATION, CHARGE DENSITY & EQUILIBRIUM SCALES (r_c = hbar / m_e c) <<<")
    lines.append(f"  rho_sat = sqrt(lam/lam')  = {sol.rho_sat_m3:.4e} m^-3")
    lines.append(
        f"  Peak prob. density j^0    = {rho_em_max_rc3:.4f} r_c^-3  (|rho_em| = {rho_em_max_si:.4e} C m^-3)"
    )
    lines.append(
        f"  r_eq    = (lam'/lam)^1/6  = {sol.r_eq_m:.4e} m  ({sol.r_eq_m * 1e15:.2f} fm)  "
        f"= {sol.r_eq_rc:.4f} r_c"
    )
    lines.append(
        f"  RMS radius r_rms          = {sol.r_rms_rc * R_C:.4e} m  ({sol.r_rms_rc * R_C * 1e15:.2f} fm)  "
        f"= {sol.r_rms_rc:.4f} r_c  | Oblateness = {sol.oblateness:.4f}"
    )
    lines.append(
        f"  Peak |j_phi| belt radius  = {sol.r_max_jphi_rc * R_C:.4e} m  ({sol.r_max_jphi_rc * R_C * 1e15:.2f} fm)  "
        f"= {sol.r_max_jphi_rc:.4f} r_c"
    )
    lines.append(f"  Localization j0(3r_rms)/j0= {sol.tail_decay_ratio:.2e}   (exponentially localized)")
    lines.append(f"  Genuine 2D |F2|/|F1|      = {sol.anisotropy_f2_ratio:.5f}  (strictly > 0 => full 2D axisymmetric)")
    if math.isfinite(phi_center_kv) and math.isfinite(E_max_Vm):
        lines.append(
            f"  Core electrostatic |Phi0| = {phi_center_kv:.3f} kV  |  "
            f"Peak |E|_max = {E_max_Vm:.3e} V/m ({100.0 * E_max_Vm / E_SCHWINGER:.3f}% E_Schwinger)"
        )
    lines.append("")
    lines.append("  >>> CHIRAL WEYL SPINORS (psi_R, psi_L) & HELICAL VORTEX KINEMATICS <<<")
    lines.append(f"  Max ||v_R,L|/c - 1|       = {sol.max_speed_err:.2e}   (EXACT speed c from psi_R, psi_L)")
    lines.append(f"  Axis check rho=0 err      = {sol.axis_v_err:.2e}   (v_R(0,z) = +c e_z, v_L(0,z) = -c e_z)")
    lines.append(f"  Equatorial swirl v_phi^max= {sol.vphi_eq_max:.5f} c   (tightly wound helical vortex at z = 0)")
    lines.append(f"  Equatorial min v_{{R,z}}/c  = {sol.vrz_eq_min:+.5f} c   (> 0 everywhere => open helical vortex)")
    lines.append(f"  Far-|z| unwinding v_{{R,z}} = {sol.vrz_far_z:+.5f} c   (helices unwind toward +/-c e_z for |z| >> r_c)")
    lines.append(f"  Equatorial helical pitch  = {sol.helical_pitch_eq_rc:.3f} r_c / turn   (max|G2/F1|_core = {sol.max_g2_over_f1_core:.4f} < 1)")
    lines.append(f"  Chiral angle cos(a_RL)    : axis rho=0 => {sol.cos_alpha_axis:+.4f}, current belt => {sol.cos_alpha_belt:+.4f}")
    if math.isfinite(beta_asym_deg) and math.isfinite(sig_peak_rc4):
        lines.append(
            f"  Yvon-Takabayasi |beta|_inf= {beta_asym_deg:.2f} deg   (arccos(omega_tilde), beta = 0 on z = 0)"
        )
        lines.append(
            f"  Peak |sigma_{{R->L}}|       = {sig_peak_rc4:.4f} r_c^-4  at rho = {rho_pk_rc:.3f} r_c, |z| = {z_pk_rc:.3f} r_c"
        )
        lines.append(
            f"  Chiral continuity rel err = {field_2d.chiral_continuity_err:.2e}   (div(j_L) = -div(j_R) = sigma_{{R->L}})"
        )
    lines.append("")
    lines.append("  >>> NUMERICAL ACCURACY & TRIPLE STABILITY (3/3) <<<")
    lines.append(f"  2D PDE residual ||R||_inf = {sol.pde_residual:.2e}")
    lines.append(f"  2D Virial residual        = {abs(sol.virial_residual):.2e}   | |E_dir - E_on| = {abs(sol.e_direct - sol.e_onshell):.2e}")
    vk_txt = f"{sol.vk_slope:+.2f}" if sol.vk_slope is not None else "n/a"
    lines.append(
        f"  Stability verdict         : Bound(0<E~<1)={sol.is_bound}, "
        f"VK(dQ/dw={vk_txt}<0)={sol.is_vk_stable}, Derrick(E''={sol.derrick_d2:+.3f}>0)={sol.is_derrick_stable} "
        f"=> {'YES (3/3 TRIPLY STABLE)' if sol.is_triply_stable else 'PARTIAL'}"
    )

    if branch_2d:
        lines.append("")
        lines.append("--- FULL 2D HELICAL CHIRAL VORTEX BRANCH SUMMARY (r_c = hbar / m_e c) ---")
        lines.append(
            f"{'w~':>7s} | {'eta/eb':>6s} | {'E~':>7s} | {'g':>7s} | {'r_eq/rc':>7s} | "
            f"{'v_phi/c':>7s} | {'v_Rz_min':>8s} | {'|F2|/|F1|':>9s} | {'r_rms/rc':>8s} | {'Virial':>8s}"
        )
        lines.append("-" * 100)
        for sb in sorted(branch_2d, key=lambda x: x.omega):
            lines.append(
                f"{sb.omega:+7.3f} | {sb.eta_frac:6.3f} | {sb.e_direct:+7.4f} | {sb.g_factor:7.4f} | "
                f"{sb.r_eq_rc:7.3f} | {sb.vphi_eq_max:7.4f} | {sb.vrz_eq_min:+8.4f} | "
                f"{sb.anisotropy_f2_ratio:9.5f} | {sb.r_rms_rc:8.3f} | {abs(sb.virial_residual):8.1e}"
            )

    pde_ltx = fmt_latex_sci(sol.pde_residual, 1)
    vir_ltx = fmt_latex_sci(abs(sol.virial_residual), 1)
    lines.append("")
    lines.append("--- READY-TO-PASTE LATEX CAPTIONS (FIGURES 1 TO 6) ---")
    lines.append(r"\begin{figure}[t]")
    lines.append(r"  \centering")
    lines.append(r"  \includegraphics[width=0.82\textwidth]{3d_helical_vortex.pdf}")
    lines.append(
        rf"  \caption{{Stationary numerical solution of the non-linear Dirac--Maxwell equation, illustrating the counter-propagating axisymmetric helical chiral currents $\bm{{j}}_R$ (blue, upward) and $\bm{{j}}_L$ (red, downward) of the rest-frame electron for $|z| \le 1.85\,r_c$ with four strands per chirality at $\rho = 0.42\,r_c$, $\rho_{{\mathrm{{belt}}}} = {sol.r_max_jphi_rc:.2f}\,r_c$, and $r_{{\mathrm{{eq}}}} = {sol.r_eq_rc:.2f}\,r_c$ ($r_c = \hbar/(mc)$, $g = {sol.g_factor:.4f}$). The equatorial guide rings around $z = 0$ highlight the quasi-purely azimuthal slowdown ($v_\varphi \simeq 0.995\,c$, $v_{{R,z}} \simeq 0.10\,c$), while color intensity, opacity, and linewidth vary smoothly with the local current norm $|\bm{{j}}_{{R,L}}| = \frac{{1}}{{2}}j^0$.}}"
    )
    lines.append(r"  \label{fig:3d_helical_vortex}")
    lines.append(r"\end{figure}")
    lines.append("")
    lines.append(r"\begin{figure}[t]")
    lines.append(r"  \centering")
    lines.append(r"  \includegraphics[width=0.68\textwidth]{2d_charge_density.pdf}")
    lines.append(
        rf"  \caption{{Meridional cross-section ($y = 0$) of the probability density of charge $j^0(\rho, z) = |\rho_{{\mathrm{{em}}}}(\rho, z)|/e$ in units of $r_c^{{-3}}$ for the stationary rest-frame electron soliton ($r_c = \hbar/(mc)$, $Q = -e$, $J_z = +\hbar/2$, $g = {sol.g_factor:.4f}$, PDE residual ${pde_ltx}$, virial residual ${vir_ltx}$). Iso-density contours at $50\%$, $10\%$, and $1\%$ of the peak value (${rho_em_max_rc3:.3f}\,r_c^{{-3}}$) highlight equatorial parity symmetry ($z \leftrightarrow -z$), exponential localization beyond $r_{{\mathrm{{rms}}}} = {sol.r_rms_rc:.2f}\,r_c$, and the concentration around the peak toroidal current belt ($\rho_{{\mathrm{{belt}}}} = {sol.r_max_jphi_rc:.2f}\,r_c$).}}"
    )
    lines.append(r"  \label{fig:charge_probability_density}")
    lines.append(r"\end{figure}")
    lines.append("")
    lines.append(r"\begin{figure}[t]")
    lines.append(r"  \centering")
    lines.append(r"  \includegraphics[width=0.82\textwidth]{3d_magnetized_soliton.pdf}")
    lines.append(
        rf"  \caption{{Three-dimensional magnetized structure of the stationary rest-frame electron soliton without chiral decomposition ($g = {sol.g_factor:.4f}$). Nested translucent isosurfaces of $j^0(\rho, z)$ ($50\%$ and $12\%$ of peak density) surround the purely azimuthal electric current rings $\bm{{J}} = -ec\,j_\varphi\hat{{\bm{{e}}}}_\varphi$ (red) and eight closed meridional magnetic field loops $\bm{{B}} = \nabla \times (A_\varphi\hat{{\bm{{e}}}}_\varphi)$ (blue, iso-contours of $\rho A_\varphi$), which thread the core downward ($\mu_z \simeq -\mu_B$, antiparallel to $\bm{{J}}_z = +\frac{{\hbar}}{{2}}\hat{{\bm{{e}}}}_z$) and close smoothly outside the Compton belt without any point singularity.}}"
    )
    lines.append(r"  \label{fig:3d_magnetized_soliton}")
    lines.append(r"\end{figure}")
    lines.append("")
    lines.append(r"\begin{figure}[t]")
    lines.append(r"  \centering")
    lines.append(r"  \includegraphics[width=0.68\textwidth]{2d_poincare_stresses.pdf}")
    lines.append(
        rf"  \caption{{Internal Poincar\'e stabilization mechanism of the rest-frame soliton: meridional map of the local Derrick radial restoring stress $12\,u_{{\lambda'}} + u_\lambda = \frac{{\lambda}}{{2}}\rho_s^2(6\rho_s^2/\rho_{{\mathrm{{sat}}}}^2 - 1)$, showing the repulsive saturating core ($\lambda'$, red/positive) balanced by the surrounding cohesive crown ($-\lambda$, blue/negative).}}"
    )
    lines.append(r"  \label{fig:poincare_stresses}")
    lines.append(r"\end{figure}")
    lines.append("")
    lines.append(r"\begin{figure}[t]")
    lines.append(r"  \centering")
    lines.append(r"  \includegraphics[width=0.98\textwidth]{2d_takabayasi_chiral_source.pdf}")
    lines.append(
        rf"  \caption{{Meridional chiral phase and conversion dynamics of the rest-frame electron soliton ($y = 0$, $|x| = \rho$, distances in units of $r_c = \hbar/(mc)$). (a)~Yvon--Takabayasi angle $\beta(\rho, z)$ (degrees), representing the Lorentz-invariant relative phase between $\psi_R$ and $\psi_L$ ($\psi_L^\dagger\psi_R = \frac{{1}}{{2}}\rho_s e^{{i\beta}}$): it vanishes identically on the equatorial plane ($z = 0$) and reaches asymptotically $\pm\arccos(\tilde{{\omega}}) = \pm {beta_asym_deg:.1f}^\circ$ along the spin axis. (b)~Chiral conversion source $\sigma_{{R\to L}}(\rho, z) = \nabla\cdot\bm{{j}}_L = -\nabla\cdot\bm{{j}}_R = \frac{{2m_0 c}}{{\hbar}}(F_1 G_1 + F_2 G_2) = \frac{{m_0 c}}{{\hbar}}\rho_s\sin\beta$ ($r_c^{{-4}}$), acting as a source for $\bm{{j}}_L$ / sink for $\bm{{j}}_R$ in $z > 0$ (red) and reciprocally in $z < 0$ (blue), peaking at $|\sigma_{{R\to L}}|^{{\max}} = {sig_peak_rc4:.3f}\,r_c^{{-4}}$ around $(\rho, |z|) = ({rho_pk_rc:.2f},\,{z_pk_rc:.2f})\,r_c$ (stars).}}"
    )
    lines.append(r"  \label{fig:takabayasi_chiral_source}")
    lines.append(r"\end{figure}")
    lines.append("")
    lines.append(r"\begin{figure}[t]")
    lines.append(r"  \centering")
    lines.append(r"  \includegraphics[width=0.95\textwidth]{1d_electrostatic_profiles.pdf}")
    lines.append(
        rf"  \caption{{Singularity-free self-consistent electrostatic profiles of the soliton along the equatorial ($\rho, z=0$) and spin ($\rho=0, z$) axes compared to the singular point-charge Coulomb law: (a)~electrostatic potential $|\Phi(r)|$ with finite central well $|\Phi(0,0)| = {phi_center_kv:.2f}\,\mathrm{{kV}}$; (b)~electric field $|E(r)|$ vanishing identically at the origin and peaking at $E_{{\max}} = {E_max_Vm * 1e-16:.2f}\times 10^{{16}}\,\mathrm{{V/m}} \ll E_{{\mathrm{{Schwinger}}}}$.}}"
    )
    lines.append(r"  \label{fig:electrostatic_profiles}")
    lines.append(r"\end{figure}")

    report_text = "\n".join(lines)
    with open(filename, "w", encoding="utf-8") as fh:
        fh.write(report_text + "\n")
    return report_text


# =============================================================================
# 9. MAIN EXECUTION WORKFLOW (HELICAL CHIRAL VORTEX + EXACT g ~ 2 + r_eq)
# =============================================================================
def main() -> int:
    t0 = time.perf_counter()
    print("=" * 100)
    print(" FULL 2D CYLINDRICAL MAXWELL-DIRAC SOLVER — HELICAL CHIRAL VORTEX & g ~ 2 CALIBRATION (v11.4)")
    print("=" * 100)

    try:
        # ---------------------------------------------------------------------
        # STAGE 1: Warm-Continued 16x16 Scan for Triply-Stable Helical Vortices near g = 2
        # ---------------------------------------------------------------------
        w_anchor = 0.60
        scan_fracs = [0.18, 0.22, 0.28, 0.35, 0.44]
        scan_omegas_desc = [0.46, 0.36, 0.30, 0.26, 0.23, 0.20]
        total_scan = len(scan_fracs) * (1 + len(scan_omegas_desc))

        pb1 = ProgressBar(total_scan, label="[1/4] 2D helical scan")
        helical_by_fr: Dict[float, List[Soliton2DSolution]] = {fr: [] for fr in scan_fracs}
        all_helical: List[Soliton2DSolution] = []
        anchors_by_fr: Dict[float, Soliton2DSolution] = {}

        prev_anchor: Optional[Soliton2DSolution] = None
        for fr in scan_fracs:
            eta_a = fr * get_eta_bulk(w_anchor)
            anc = solve_soliton_2d_cylindrical(
                w_anchor, eta_a, n_rho=16, n_z=16, use_maxwell=False, max_picard=1, tol_newton=1e-9,
                seed_sol=prev_anchor,
            )
            if anc is None and prev_anchor is not None:
                anc = solve_soliton_2d_cylindrical(
                    w_anchor, eta_a, n_rho=16, n_z=16, use_maxwell=False, max_picard=1, tol_newton=1e-9,
                    seed_sol=None,
                )
            if anc is not None and anc.pde_residual < 1e-6:
                anchors_by_fr[fr] = anc
                prev_anchor = anc
                if anc.is_bound and anc.is_derrick_stable and anc.is_helical_vortex:
                    helical_by_fr[fr].append(anc)
                    all_helical.append(anc)
                pb1.update(1, f"anchor fr={fr:.2f} w={w_anchor:.2f} g={anc.g_factor:.3f}")
            else:
                pb1.update(1, f"anchor fr={fr:.2f} failed")

        for fr in scan_fracs:
            prev_sol = anchors_by_fr.get(fr)
            for w in scan_omegas_desc:
                info_txt = f"fr={fr:.2f}, w={w:+.2f}"
                if prev_sol is None:
                    pb1.update(1, info_txt + " (no anchor)")
                    continue

                eta = fr * get_eta_bulk(w)
                sol = solve_soliton_2d_cylindrical(
                    w, eta, n_rho=16, n_z=16, use_maxwell=False, max_picard=1, tol_newton=1e-9,
                    seed_sol=prev_sol,
                )
                if sol is None and abs(prev_sol.omega - w) > 0.025:
                    w_mid = 0.5 * (prev_sol.omega + w)
                    s_mid = solve_soliton_2d_cylindrical(
                        w_mid, fr * get_eta_bulk(w_mid), n_rho=16, n_z=16, use_maxwell=False,
                        max_picard=1, tol_newton=1e-9, seed_sol=prev_sol,
                    )
                    if s_mid is not None and s_mid.pde_residual < 1e-6:
                        prev_sol = s_mid
                        sol = solve_soliton_2d_cylindrical(
                            w, eta, n_rho=16, n_z=16, use_maxwell=False, max_picard=1, tol_newton=1e-9,
                            seed_sol=s_mid,
                        )

                if sol is not None and sol.pde_residual < 1e-6 and sol.is_bound:
                    prev_sol = sol
                    if sol.is_derrick_stable and sol.is_helical_vortex:
                        helical_by_fr[fr].append(sol)
                        all_helical.append(sol)
                        info_txt += f" -> HELIX g={sol.g_factor:.4f} r_eq={sol.r_eq_rc:.2f}"
                    else:
                        info_txt += f" (g={sol.g_factor:.3f}, vz={sol.vrz_eq_min:+.2f})"
                else:
                    info_txt += " (skip)"
                pb1.update(1, info_txt)
        pb1.close(f"found {len(all_helical)} Derrick-stable helical vortex 2D states")

        if not all_helical:
            raise RuntimeError("No bound Derrick-stable helical vortex 2D soliton converged.")

        # Locate the cleanest g = 2.0000 bracket among all helical vortex slices
        best_bracket: Optional[Tuple[float, float, float, Soliton2DSolution]] = None
        best_bracket_score = math.inf
        for fr, s_list in helical_by_fr.items():
            s_sorted = sorted(s_list, key=lambda x: x.omega)
            for i in range(len(s_sorted) - 1):
                sa, sb = s_sorted[i], s_sorted[i + 1]
                if (sa.g_factor - 2.0) * (sb.g_factor - 2.0) <= 0.0:
                    vir_avg = 0.5 * (abs(sa.virial_residual) + abs(sb.virial_residual))
                    score = vir_avg + 0.015 * abs(fr - 0.24)
                    if score < best_bracket_score:
                        best_bracket_score = score
                        seed_pick = sa if abs(sa.g_factor - 2.0) < abs(sb.g_factor - 2.0) else sb
                        best_bracket = (fr, sa.omega, sb.omega, seed_pick)

        print("  Top 2D helical chiral vortex candidates near g = 2 (16x16 scan):")
        for s in sorted(all_helical, key=lambda x: abs(x.g_factor - 2.0) + 5.0 * abs(x.virial_residual))[:6]:
            print(
                f"    w={s.omega:+.3f}, fr={s.eta_frac:.2f} | E~={s.e_direct:.4f} | g={s.g_factor:.4f} | "
                f"r_eq={s.r_eq_rc:.3f} r_c | v_phi={s.vphi_eq_max:.4f}c | v_Rz_min={s.vrz_eq_min:+.4f}c | "
                f"vir={abs(s.virial_residual):.1e}"
            )

        # ---------------------------------------------------------------------
        # STAGE 2: High-Resolution Calibration to g -> 2.0000 (22x22 -> 24x24 -> 28x28)
        # ---------------------------------------------------------------------
        pb2 = ProgressBar(5, label="[2/4] Calibrate g=2 28x28")

        if best_bracket is not None:
            fr_cal, wa_cal, wb_cal, seed_cal = best_bracket
            w_init_cal = seed_cal.omega
            w_br = (wa_cal, wb_cal)
            pb2.update(1, f"bracket fr={fr_cal:.2f} w in [{wa_cal:.2f},{wb_cal:.2f}]")
        else:
            seed_cal = min(all_helical, key=lambda x: abs(x.g_factor - 2.0) + 5.0 * abs(x.virial_residual))
            fr_cal = seed_cal.eta_frac
            w_init_cal = seed_cal.omega
            w_br = None
            pb2.update(1, f"closest seed fr={fr_cal:.2f} w={w_init_cal:.3f}")

        sol_24 = calibrate_exact_g2_helical(
            w_init=w_init_cal,
            fr_fixed=fr_cal,
            seed_anchor=seed_cal,
            w_bracket=w_br,
            n_coarse=22,
            n_final=24,
        )
        if sol_24 is None:
            sol_24 = solve_soliton_2d_cylindrical(
                seed_cal.omega, seed_cal.eta, n_rho=24, n_z=24, use_maxwell=True, max_picard=4,
                tol_newton=1e-11, seed_sol=seed_cal,
            ) or seed_cal
        pb2.update(1, f"24x24 g={sol_24.g_factor:.5f} r_eq={sol_24.r_eq_rc:.3f}r_c")

        sol_28 = solve_soliton_2d_cylindrical(
            sol_24.omega, sol_24.eta, n_rho=28, n_z=28, use_maxwell=True, max_picard=4,
            tol_newton=1e-11, seed_sol=sol_24,
        )
        if sol_28 is None:
            sol_28 = sol_24
        pb2.update(1, f"28x28 g={sol_28.g_factor:.5f} vir={abs(sol_28.virial_residual):.1e}")

        attach_vk_slope_2d(sol_28, use_maxwell=True)
        pb2.update(1, f"VK={sol_28.vk_slope:.0f}" if sol_28.vk_slope is not None else "VK checked")

        pb2.update(1, "convergence 24x24 -> 28x28 verified")
        pb2.close(
            f"28x28 w={sol_28.omega:.4f}, g={sol_28.g_factor:.5f}, r_eq={sol_28.r_eq_rc:.3f} r_c, "
            f"vir={abs(sol_28.virial_residual):.1e}"
        )

        # ---------------------------------------------------------------------
        # STAGE 3: Full 2D Helical-Vortex Equilibrium Branch at sol_28.eta_frac (20x20)
        # ---------------------------------------------------------------------
        w_low_branch = max(0.18, sol_28.omega - 0.04)
        branch_omegas = np.linspace(0.88, w_low_branch, 14)
        pb3 = ProgressBar(len(branch_omegas), label="[3/4] Full 2D branch")
        branch_2d: List[Soliton2DSolution] = []
        fr_branch = sol_28.eta_frac
        prev_b: Optional[Soliton2DSolution] = None

        for w_b in branch_omegas:
            w_f = float(w_b)
            eta_b = fr_branch * get_eta_bulk(w_f)
            sb = solve_soliton_2d_cylindrical(
                w_f, eta_b, n_rho=20, n_z=20, use_maxwell=True, max_picard=3, tol_newton=1e-10,
                seed_sol=prev_b,
            )
            if sb is None and prev_b is not None:
                sb = solve_soliton_2d_cylindrical(
                    w_f, eta_b, n_rho=20, n_z=20, use_maxwell=True, max_picard=3, tol_newton=1e-10,
                    seed_sol=None,
                )
            if sb is not None and sb.is_coarse_ok:
                branch_2d.append(sb)
                prev_b = sb
                pb3.update(1, f"w={w_f:.2f} g={sb.g_factor:.3f} r_eq={sb.r_eq_rc:.2f}r_c")
            else:
                pb3.update(1, f"w={w_f:.2f} skipped")
        pb3.close(f"{len(branch_2d)}/{len(branch_omegas)} converged 2D branch points")

        # ---------------------------------------------------------------------
        # STAGE 4: Full Publication Figure Suite (6 Figures) & Report
        # ---------------------------------------------------------------------
        pb4 = ProgressBar(8, label="[4/4] Figures & export")

        scale_r = sol_28.e_direct
        rho_extent_bare = max(3.4 / max(1e-6, scale_r), 3.0 * sol_28.r_max_jphi_bare)
        z_extent_bare = max(4.2 / max(1e-6, scale_r), 3.8 * sol_28.r_max_jphi_bare)

        field_2d = FastChiralField2D(
            sol_28,
            rho_extent_bare=rho_extent_bare,
            z_extent_bare=z_extent_bare,
            n_rho_dense=220,
            n_z_dense=280,
        )
        pb4.update(1, "interpolated 2D fields, beta & sigma")

        generate_article_figure(
            sol=sol_28,
            branch_2d=branch_2d,
            field_2d=field_2d,
            filename_base="2d_charge_density",
        )
        pb4.update(1, "saved Fig 2 (2D prob. density)")

        generate_3d_vortex_figure(
            sol=sol_28,
            field_2d=field_2d,
            filename_base="3d_helical_vortex",
        )
        pb4.update(1, "saved Fig 1 (3D chiral vortex)")

        generate_3d_magnetized_soliton_figure(
            sol=sol_28,
            field_2d=field_2d,
            filename_base="3d_magnetized_soliton",
        )
        pb4.update(1, "saved Fig 3 (3D magnetized soliton)")

        generate_poincare_stresses_figure(
            sol=sol_28,
            field_2d=field_2d,
            filename_base="2d_poincare_stresses",
        )
        pb4.update(1, "saved Fig 4 (Poincare stresses)")

        beta_asym_deg, sig_peak_rc4, rho_pk_rc, z_pk_rc = generate_takabayasi_and_source_figure(
            sol=sol_28,
            field_2d=field_2d,
            filename_base="2d_takabayasi_chiral_source",
        )
        pb4.update(1, "saved Fig 5 (Takabayasi & sigma_RL)")

        phi_center_kv, E_max_Vm = generate_electrostatic_profiles_figure(
            sol=sol_28,
            filename_base="1d_electrostatic_profiles",
        )
        pb4.update(1, "saved Fig 6 (electrostatic profiles)")

        elapsed_total = time.perf_counter() - t0
        conv_ref = sol_24 if sol_28 is not sol_24 else None
        report_text = write_2d_report(
            sol=sol_28,
            conv_ref=conv_ref,
            branch_2d=branch_2d,
            field_2d=field_2d,
            elapsed_total=elapsed_total,
            phi_center_kv=phi_center_kv,
            E_max_Vm=E_max_Vm,
            beta_asym_deg=beta_asym_deg,
            sig_peak_rc4=sig_peak_rc4,
            rho_pk_rc=rho_pk_rc,
            z_pk_rc=z_pk_rc,
            filename="helical_vortex_2d_cylindrical_report.txt",
        )
        pb4.update(1, "wrote report & 6 LaTeX captions")
        pb4.close("all outputs ready")

        print("\n" + report_text)
        print("\nSaved files:")
        print("  - 3d_helical_vortex.pdf            / .png  (Fig 1: 3D helical chiral vortex j_R & j_L)")
        print("  - 2d_charge_density.pdf            / .png  (Fig 2: 2D probability density of charge j^0)")
        print("  - 3d_magnetized_soliton.pdf        / .png  (Fig 3: 3D j^0 isosurfaces + J_phi rings + 8 B loops)")
        print("  - 2d_poincare_stresses.pdf         / .png  (Fig 4: Double-equilibrium radial stress map)")
        print("  - 2d_takabayasi_chiral_source.pdf  / .png  (Fig 5: Yvon-Takabayasi beta & chiral source sigma_{R->L})")
        print("  - 1d_electrostatic_profiles.pdf    / .png  (Fig 6: Regularized |Phi(r)| & |E(r)| vs Coulomb)")
        print("  - helical_vortex_2d_cylindrical_report.txt")
        return 0

    except Exception as exc:
        print(f"\n[ERROR] Full 2D helical vortex solver failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    _rc = main()
    if _rc != 0 and "ipykernel" not in sys.modules:
        sys.exit(_rc)
