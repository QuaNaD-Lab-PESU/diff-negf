"""Semi-infinite x-invariant leads: principal layers, surface GFs, self-energies.

Lead model
----------
A lead is a semi-infinite repetition of identical principal layers, each one FV
cell thick (``dx_lead``), sharing the device's transverse mesh and transverse
boundary conditions. Its mass and potential may vary over the cross-section but
not along x.

Mismatched-interface correction
-------------------------------------------------------
The device/lead contact face coefficient ``tau_c`` is computed from the
device half-cell and lead half-cell (series resistance). The lead's internal
face coefficient is ``tau_LL``. The lead *surface* layer therefore has onsite
``h0 + Delta`` with ``Delta = diag(tau_c - tau_LL)/V_lead``. It is not a
periodic surface, and its Green's function is

    g_surface = (g_s^{-1} - Delta)^{-1} = (I - g_s Delta)^{-1} g_s,

where ``g_s`` is the periodic-lead surface Green's function. For a matched
uniform contact, ``Delta = 0``.

Orientation
-----------
:func:`surface_gf` takes ``alpha = H_{n, n+1}``, where layer ``n+1`` is *deeper*
in the lead. In global increasing-x ordering, with ``hop = H_{l, l+1}``, the right
lead uses ``alpha = hop`` and the left lead uses ``alpha = hop^H``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from ._fv_core import face_conductance, transverse_stiffness

Field2D = float | np.ndarray


@dataclass(frozen=True)
class LeadSpec:
    """Material/geometry description of one semi-infinite lead.

    Parameters
    ----------
    dx:
        Principal-layer (cell) length along x in nm.
    mx, my, mz:
        Relative effective masses; scalars or ``(Ny,Nz)`` arrays (x-invariant).
    potential:
        Lead band-edge potential in eV; scalar or ``(Ny,Nz)`` array.
    """

    dx: float
    mx: Field2D = 0.067
    my: Field2D = 0.067
    mz: Field2D = 0.067
    potential: Field2D = 0.0

    def __post_init__(self) -> None:
        if not (np.isfinite(self.dx) and self.dx > 0):
            raise ValueError("lead dx must be positive")

    def resolve(self, ny: int, nz: int) -> dict[str, np.ndarray]:
        out = {}
        for name in ("mx", "my", "mz", "potential"):
            arr = np.array(np.broadcast_to(np.asarray(getattr(self, name), dtype=np.float64), (ny, nz)))
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"lead {name} must be finite")
            if name != "potential" and np.any(arr <= 0):
                raise ValueError(f"lead {name} must be positive")
            out[name] = arr
        return out


@dataclass(frozen=True)
class LeadBlocks:
    """Normalised (volume-scaled) lead matrices for one side.

    ``h0``: periodic-layer onsite block (M x M), including the potential.
    ``hop``: ``H_{l,l+1}`` in increasing-x order (M x M).
    ``delta``: surface-layer onsite correction (length M, diagonal).
    ``w``: device-terminal-slice <-> lead-surface coupling (length M, diagonal).
    """

    side: str
    h0: np.ndarray
    hop: np.ndarray
    delta: np.ndarray
    w: np.ndarray
    tau_contact: np.ndarray
    tau_lead: np.ndarray
    volume_lead: np.ndarray

    @cached_property
    def scalar_hop(self) -> float | None:
        """``t`` if ``hop == -t I`` with real ``t > 0`` (uniform lead x-mass), else ``None``."""
        d = np.diag(self.hop)
        if np.allclose(self.hop, np.diag(d), rtol=0, atol=0) and np.allclose(d, d[0], rtol=1e-14, atol=0):
            t = -float(np.real(d[0]))
            return t if t > 0 and np.all(np.imag(d) == 0) else None
        return None

    @cached_property
    def diagonal_hop(self) -> np.ndarray | None:
        """``t`` (length M) if ``hop = -diag(t)`` with real ``t > 0`` (always true for
        orthogonal FV leads, uniform or not), else ``None``."""
        d = np.diag(self.hop)
        if np.count_nonzero(self.hop - np.diag(d)) == 0 and np.all(np.imag(d) == 0) and np.all(np.real(d) < 0):
            return -np.real(d).astype(np.float64)
        return None

    @cached_property
    def surface_modes(self) -> tuple[np.ndarray, np.ndarray]:
        """Eigen-decomposition ``h0 = V diag(eps) V^H`` (energy independent)."""
        eps, v = np.linalg.eigh(0.5 * (self.h0 + self.h0.conj().T))
        return eps, v

    @property
    def alpha(self) -> np.ndarray:
        """Decimation coupling ``H_{surface, deeper}`` for :func:`surface_gf`."""
        return self.hop.conj().T if self.side == "left" else self.hop


def build_lead_blocks(
    lead: LeadSpec,
    side: str,
    dy: np.ndarray,
    dz: np.ndarray,
    bc_y: str,
    bc_z: str,
    hbar2_over_2m0: float,
    tau_contact: np.ndarray,
    volume_device_terminal: np.ndarray,
) -> LeadBlocks:
    """Assemble normalised lead blocks consistent with the device FV basis.

    ``tau_contact`` and ``volume_device_terminal`` are flattened length-M vectors
    (``r = j + Ny*k``) from the device discretisation.
    """
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    ny, nz = dy.size, dz.size
    res = lead.resolve(ny, nz)
    gx, gy, gz = (hbar2_over_2m0 / res[k] for k in ("mx", "my", "mz"))

    def flat(a: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(a.T).reshape(-1)

    area = flat(dy[:, None] * dz[None, :])
    vol = flat(lead.dx * dy[:, None] * dz[None, :])
    tau_ll = face_conductance(area, lead.dx / 2, flat(gx), lead.dx / 2, flat(gx))

    k_perp = transverse_stiffness(lead.dx, dy, dz, gy, gz, bc_y, bc_z)
    inv_sqrt_v = 1.0 / np.sqrt(vol)
    h0 = inv_sqrt_v[:, None] * k_perp * inv_sqrt_v[None, :]
    h0 = h0 + np.diag(2.0 * tau_ll / vol + flat(res["potential"]))
    hop = np.diag(-tau_ll / vol)
    delta = (np.asarray(tau_contact) - tau_ll) / vol
    w = -np.asarray(tau_contact) / np.sqrt(np.asarray(volume_device_terminal) * vol)
    return LeadBlocks(side, h0, hop, delta, w, np.asarray(tau_contact), tau_ll, vol)


def surface_gf(
    z: complex,
    h0: np.ndarray,
    alpha: np.ndarray,
    *,
    tol: float = 1e-13,
    max_iter: int = 300,
) -> tuple[np.ndarray, dict[str, float]]:
    """Lopez Sancho-Rubio decimation for a periodic semi-infinite lead.

    ``alpha = H_{n,n+1}`` couples the surface layer to the next, deeper layer.
    Solves ``g = (z - h0 - alpha g alpha^H)^{-1}``. Requires ``Im z > 0``.

    Returns ``g`` and diagnostics: iteration count, decimation residual
    (relative coupling norm) and the surface-equation residual
    ``||g (z - h0 - alpha g alpha^H) - I||_F``.
    """
    if not np.imag(z) > 0:
        raise ValueError("retarded surface GF requires Im(z) > 0")
    h0 = np.asarray(h0, dtype=np.complex128)
    alpha = np.asarray(alpha, dtype=np.complex128)
    m = h0.shape[0]
    eye = np.eye(m, dtype=np.complex128)
    eps_s = h0.copy()
    eps = h0.copy()
    a = alpha.copy()
    b = alpha.conj().T.copy()
    residual = np.inf
    for it in range(1, max_iter + 1):  # noqa: B007 (iteration count reported)
        gb = np.linalg.solve(z * eye - eps, eye)
        agb = a @ gb @ b
        bga = b @ gb @ a
        eps_s = eps_s + agb
        eps = eps + agb + bga
        a, b = a @ gb @ a, b @ gb @ b
        residual = max(np.linalg.norm(a), np.linalg.norm(b)) / max(1.0, np.linalg.norm(eps))
        if residual <= tol:
            break
    else:
        raise RuntimeError(
            f"Sancho-Rubio not converged in {max_iter} iterations (residual {residual:.2e}); "
            "increase eta_lead or max_iter"
        )
    g = np.linalg.solve(z * eye - eps_s, eye)
    surf_res = np.linalg.norm(g @ (z * eye - h0 - alpha @ g @ alpha.conj().T) - eye)
    return g, {
        "iterations": float(it),
        "decimation_residual": float(residual),
        "surface_residual": float(surf_res),
    }


def surface_gf_modes(z: complex, eps: np.ndarray, v: np.ndarray, t: float) -> tuple[np.ndarray, dict[str, float]]:
    """Exact surface GF of a lead with ``hop = -t I`` via transverse modes.

    With ``h0 = V diag(eps) V^H`` every mode is an independent semi-infinite chain:
    ``g_nu = (z - eps_nu - t^2 g_nu)^{-1}``, i.e.
    ``g_nu = [w - sqrt(w^2 - 4 t^2)] / (2 t^2)`` with ``w = z - eps_nu``, taking the
    root with ``|t g_nu| <= 1`` (decaying or outgoing); on a tie (propagating,
    ``Im z -> 0``) the retarded root ``Im g_nu < 0`` is chosen.
    Returns ``g = V diag(g_nu) V^H`` and diagnostics.
    """
    w = z - eps.astype(np.complex128)
    root = np.sqrt(w * w - 4.0 * t * t)
    g1 = (w - root) / (2 * t * t)
    g2 = (w + root) / (2 * t * t)
    a1, a2 = np.abs(t * g1), np.abs(t * g2)
    tie = np.isclose(a1, a2, rtol=1e-12, atol=0)
    pick1 = np.where(tie, g1.imag <= g2.imag, a1 < a2)
    g_nu = np.where(pick1, g1, g2)
    g = (v * g_nu[None, :]) @ v.conj().T
    return g, {"iterations": 0.0, "decimation_residual": 0.0, "n_open_modes": float(np.sum(np.abs(w.real) < 2 * t))}


def surface_gf_diag_hop_retarded(
    energy: float, h0: np.ndarray, tvec: np.ndarray
) -> tuple[np.ndarray, dict[str, float]]:
    """Exact retarded surface GF ``g(E + i0+)`` of a periodic lead with ``hop = -diag(t)``, ``t > 0``.

    With ``S = diag(sqrt(t))`` and ``g~ = S g S``, the surface equation
    ``g = (E - h0 - T g T)^{-1}`` becomes ``g~ + g~^{-1} = -K``, ``K = S^{-1}(h0 - E)S^{-1}``
    (real symmetric). In the eigenbasis of ``K`` every mode is a unit-hopping chain:
    ``gamma^2 + kappa gamma + 1 = 0``. Branch (``E -> E + i0+`` shifts ``kappa`` by ``-i0+``):
    ``|kappa| > 2``: the real root with ``|gamma| < 1`` (evanescent); ``|kappa| < 2``: the root
    with ``Im gamma < 0`` (propagating, retarded). This handles a lead x-mass that varies over the
    cross-section, where :func:`surface_gf_modes` does not apply, using one real symmetric
    eigendecomposition per energy.
    """
    tvec = np.asarray(tvec, dtype=np.float64)
    s_inv = 1.0 / np.sqrt(tvec)
    h0r = 0.5 * (np.real(h0) + np.real(h0).T)
    k = s_inv[:, None] * (h0r - energy * np.eye(h0r.shape[0])) * s_inv[None, :]
    kappa, v = np.linalg.eigh(k)
    disc = kappa.astype(np.complex128) ** 2 - 4.0
    root = np.sqrt(disc)
    g1 = (-kappa + root) / 2
    g2 = (-kappa - root) / 2
    prop = np.abs(kappa) < 2.0
    pick_ev = np.where(np.abs(g1) < np.abs(g2), g1, g2)
    pick_pr = np.where(g1.imag < 0, g1, g2)
    gam = np.where(prop, pick_pr, pick_ev)
    gt = (v * gam[None, :]) @ v.T
    g = s_inv[:, None] * gt * s_inv[None, :]
    return g, {"iterations": 0.0, "decimation_residual": 0.0, "n_open_modes": float(np.sum(prop))}


@dataclass
class SelfEnergy:
    sigma: np.ndarray
    gamma: np.ndarray
    g_surface: np.ndarray
    info: dict[str, float] = field(default_factory=dict)


def contact_self_energy(
    blocks: LeadBlocks,
    energy: float,
    eta_lead: float,
    *,
    apply_surface_correction: bool = True,
    method: str = "auto",
    tol: float = 1e-13,
    max_iter: int = 300,
    residual_warn: float = 1e-8,
) -> SelfEnergy:
    """Retarded contact self-energy ``Sigma = W g_surface W^H`` in the device basis.

    ``apply_surface_correction=False`` reproduces the *uncorrected* periodic-surface
    formula. It exists only so a regression test can show why the correction is needed;
    do not use it for physics.

    ``method``: ``"sancho"`` (decimation, general), ``"modes"`` (exact mode-space
    closed form; requires ``hop = -t I``, i.e. uniform lead x-mass), ``"diagmodes"``
    (exact *retarded limit* ``E + i0+`` for any ``hop = -diag(t)``; ``eta_lead`` is not used
    except in the reported residual), or ``"auto"``: modes if ``hop = -t I``; else diagmodes if
    ``eta_lead < 1e-5`` and ``hop`` is diagonal positive; else sancho.
    """
    z = complex(energy, eta_lead)
    if method not in ("auto", "sancho", "modes", "diagmodes"):
        raise ValueError("method must be auto, sancho, modes or diagmodes")
    if method == "auto":
        if blocks.scalar_hop is not None:
            method = "modes"
        elif blocks.diagonal_hop is not None and eta_lead < 1e-5:
            method = "diagmodes"
        else:
            method = "sancho"
    use_modes = method == "modes"
    if method == "diagmodes":
        if blocks.diagonal_hop is None:
            raise ValueError("diagmodes requires hop = -diag(t) with t > 0")
        gs, info = surface_gf_diag_hop_retarded(energy, blocks.h0, blocks.diagonal_hop)
        e_real = complex(energy, 0.0)  # the method returns the E + i0+ limit
        info["surface_residual"] = float(
            np.linalg.norm(
                gs @ (e_real * np.eye(gs.shape[0]) - blocks.h0 - blocks.alpha @ gs @ blocks.alpha.conj().T)
                - np.eye(gs.shape[0])
            )
        )
        info["method_modes"] = 2.0
    elif use_modes:
        if blocks.scalar_hop is None:
            raise ValueError("mode-space lead GF requires hop = -t I (uniform lead x-mass)")
        eps, v = blocks.surface_modes
        gs, info = surface_gf_modes(z, eps, v, blocks.scalar_hop)
        info["surface_residual"] = float(
            np.linalg.norm(
                gs @ (z * np.eye(gs.shape[0]) - blocks.h0 - blocks.alpha @ gs @ blocks.alpha.conj().T)
                - np.eye(gs.shape[0])
            )
        )
        info["method_modes"] = 1.0
    else:
        gs, info = surface_gf(z, blocks.h0, blocks.alpha, tol=tol, max_iter=max_iter)
        info["method_modes"] = 0.0
    if apply_surface_correction and np.any(blocks.delta != 0.0):
        m = gs.shape[0]
        g_surf = np.linalg.solve(np.eye(m) - gs * blocks.delta[None, :], gs)
    else:
        g_surf = gs
    if info["surface_residual"] > residual_warn:
        warnings.warn(
            f"{blocks.side} lead surface-GF residual {info['surface_residual']:.1e} > {residual_warn:.0e} at "
            f"E={energy} eV (method={method}); Sancho-Rubio loses accuracy for "
            "large cross-sections (see the paper, Sec. 3.2)",
            RuntimeWarning,
            stacklevel=2,
        )
    sigma = blocks.w[:, None] * g_surf * blocks.w[None, :]
    gamma = 1j * (sigma - sigma.conj().T)
    gamma = 0.5 * (gamma + gamma.conj().T)
    ev = np.linalg.eigvalsh(gamma)
    info = dict(info)
    info["gamma_min_eig"] = float(ev.min())
    info["gamma_max_eig"] = float(ev.max())
    return SelfEnergy(sigma, gamma, g_surf, info)


def default_lead_for(mesh_dx_terminal: float, mass_rel=0.067, potential=0.0) -> LeadSpec:
    """Convenience: a lead matched to a terminal cell width and scalar mass."""
    m = np.broadcast_to(np.asarray(mass_rel, dtype=np.float64), (3,))
    return LeadSpec(float(mesh_dx_terminal), m[0], m[1], m[2], potential)


__all__ = [
    "LeadSpec",
    "LeadBlocks",
    "build_lead_blocks",
    "surface_gf",
    "contact_self_energy",
    "surface_gf_modes",
    "surface_gf_diag_hop_retarded",
    "SelfEnergy",
    "default_lead_for",
]
