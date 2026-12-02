"""Custom adjoints for differentiable FV-NEGF transport.

Gradient convention
-------------------
For a real loss L and a (complex) tensor Y, the cotangent is ``Ybar`` with
``dL = Re Tr(Ybar^H dY)``. This is exactly PyTorch's complex-gradient
convention. For a real input the returned gradient is ``Re(Ybar)``.

1. Mode-space lead surface GF (``ModeSurfaceGF``)
   Periodic lead with ``hop = -t I``: ``g^{-1} = z - h0 - t^2 g``. Differentiating,
   ``L(dg) := dg - t^2 g dg g = g dh0 g + 2 t dt g^3``. Reverse mode solves the adjoint
   Stein equation ``Y - t^2 g^H Y g^H = gbar`` in the eigenbasis of ``h0``
   (``Y'_{nu mu} = gbar'_{nu mu} / (1 - t^2 conj(g_nu g_mu))``), then
   ``h0bar = Re(g^H Y g^H)`` and ``tbar = 2 t Re Tr(Y^H g^3)``. This is exact, and it
   never differentiates ``eigh``, so degenerate transverse modes are harmless.
   The denominator vanishes only exactly at lead band edges.

2. RGF transmission (``RGFTransmission``), inputs ``(hd, b, sigma_l, sigma_r)``:
   ``A = z I - H - Sigma``, ``T = Tr[Gamma_L X Gamma_R X^H]``, ``X = G_{0,n-1}``,
   ``Gamma = i(Sigma - Sigma^H)``. Two backward methods:

   * ``"reverse"``: hand-written reverse sweep of the left-connected recursion
     (generalisation of the original prototype's adjoint). It stores ``g_i`` and the
     prefix products ``P_i``: 2 Nx blocks per energy.
   * ``"sensitivity"``: Green's-function sensitivity form (Gasparian–Christen–Büttiker)
     ``dT = 2 Re Tr[C dX] + Gamma terms`` with ``C = Gamma_R X^H Gamma_L`` and
     ``dX = sum_ij G_{0i} dA'_{ij} G_{j,n-1}``. It needs the first block row
     ``G_{0,i}`` (right-connected sweep) and the last block column ``G_{i,n-1}``
     (left-connected sweep plus backward recurrence); it stores 2 Nx blocks per energy.

   Both return cotangents for the diagonal blocks, the diagonal couplings and both
   self-energies. Lead/material parameters are then reached by ordinary autograd
   through the (local) assembly map.
"""

from __future__ import annotations

import numpy as np
import torch

__all__ = [
    "ModeSurfaceGF",
    "DiagHopSurfaceGF",
    "RGFTransmission",
    "surface_gf_modes_torch",
    "RGFTransmissionPattern",
    "self_energy_torch",
    "transmission_from_params",
]


# --------------------------------------------------------------------------- leads
class ModeSurfaceGF(torch.autograd.Function):
    """``g_s(z)`` for a periodic lead with ``hop = -t I``; batched over ``z`` (NE,)."""

    @staticmethod
    def forward(ctx, h0: torch.Tensor, t: torch.Tensor, z: torch.Tensor):
        hs = 0.5 * (h0 + h0.T)
        eps, v = torch.linalg.eigh(hs)
        vc = v.to(torch.complex128)
        w = z[:, None] - eps.to(torch.complex128)[None, :]  # (NE, M)
        tt = t.to(torch.complex128)
        root = torch.sqrt(w * w - 4.0 * tt * tt)
        g1 = (w - root) / (2 * tt * tt)
        g2 = (w + root) / (2 * tt * tt)
        a1, a2 = (tt * g1).abs(), (tt * g2).abs()
        tie = torch.isclose(a1, a2, rtol=1e-12, atol=0.0)
        pick1 = torch.where(tie, g1.imag <= g2.imag, a1 < a2)
        gnu = torch.where(pick1, g1, g2)  # (NE, M)
        g = (vc[None] * gnu[:, None, :]) @ vc.mH[None]
        ctx.save_for_backward(vc, gnu, t)
        return g

    @staticmethod
    def backward(ctx, gbar: torch.Tensor):
        vc, gnu, t = ctx.saved_tensors
        tt = t.to(torch.complex128)
        gb = vc.mH[None] @ gbar @ vc[None]  # eigenbasis
        cg = gnu.conj()
        y = gb / (1.0 - tt * tt * cg[:, :, None] * cg[:, None, :])
        # h0bar' = conj(g) Y' conj(g) (diagonal g in eigenbasis), summed over energies
        hb = (cg[:, :, None] * y * cg[:, None, :]).sum(0)
        h0bar = torch.real(vc @ hb @ vc.mH)
        h0bar = 0.5 * (h0bar + h0bar.T)  # forward used the symmetric part of h0
        tbar = (2.0 * t * torch.real(torch.einsum("evv,ev->", y.conj(), gnu**3))).to(t.dtype)
        return h0bar, tbar, None


class DiagHopSurfaceGF(torch.autograd.Function):
    """Retarded-limit ``g_s(E + i0+)`` of a periodic lead with ``hop = -diag(t)``, ``t > 0`` (any
    transverse x-mass profile), batched over real energies ``E`` (NE,).

    Forward: ``S = diag(sqrt t)``, ``K = S^-1 (h0 - E) S^-1 = V diag(kappa) V^T``,
    ``g = S^-1 V diag(gamma) V^T S^-1`` (branch as in ``leads.surface_gf_diag_hop_retarded``).
    Backward (implicit function theorem on ``g^-1 = E - h0 - T g T``): solve the adjoint Stein equation
    ``Y - T g^H Y g^H T = gbar``. With ``Z = S^-1 Y S^-1`` it becomes ``Z - g~^H Z g~^H = S^-1 gbar S^-1``,
    which is diagonal in V: ``Z'_{nu mu} = rhs'_{nu mu} / (1 - conj(gamma_nu gamma_mu))``. Then
    ``h0bar = Re(g^H Y g^H)`` and ``tbar_r = Re[(g T g Y^H g)_rr + (g Y^H g T g)_rr]``.
    """

    @staticmethod
    def forward(ctx, h0: torch.Tensor, t: torch.Tensor, energies: torch.Tensor):
        hs = 0.5 * (h0 + h0.T)
        s_inv = 1.0 / torch.sqrt(t)
        m = hs.shape[0]
        gs, vs, gams = [], [], []
        for e in energies.tolist():
            k = s_inv[:, None] * (hs - e * torch.eye(m, dtype=hs.dtype)) * s_inv[None, :]
            kappa, v = torch.linalg.eigh(k)
            root = torch.sqrt(kappa.to(torch.complex128) ** 2 - 4.0)
            g1 = (-kappa + root) / 2
            g2 = (-kappa - root) / 2
            prop = kappa.abs() < 2.0
            gam = torch.where(prop, torch.where(g1.imag < 0, g1, g2), torch.where(g1.abs() < g2.abs(), g1, g2))
            vc = v.to(torch.complex128)
            sc = s_inv.to(torch.complex128)
            gs.append(sc[:, None] * ((vc * gam[None, :]) @ vc.T) * sc[None, :])
            vs.append(v)
            gams.append(gam)
        g = torch.stack(gs)
        ctx.save_for_backward(g, torch.stack(vs), torch.stack(gams), t)
        return g

    @staticmethod
    def backward(ctx, gbar: torch.Tensor):
        g, vs, gams, t = ctx.saved_tensors
        sq = torch.sqrt(t).to(torch.complex128)
        s_inv = 1.0 / sq
        tc = t.to(torch.complex128)
        h0bar = torch.zeros(g.shape[-2:], dtype=torch.float64)
        tbar = torch.zeros_like(t)
        for e in range(g.shape[0]):
            v = vs[e].to(torch.complex128)
            gam = gams[e]
            rhs = v.T @ (s_inv[:, None] * gbar[e] * s_inv[None, :]) @ v
            zp = rhs / (1.0 - gam.conj()[:, None] * gam.conj()[None, :])
            y = sq[:, None] * (v @ zp @ v.T) * sq[None, :]
            ge = g[e]
            h0bar += torch.real(ge.mH @ y @ ge.mH)
            gtg = (ge * tc[None, :]) @ ge  # g T g
            yh = y.mH
            tbar += torch.real(torch.diagonal(gtg @ yh @ ge) + torch.diagonal(ge @ yh @ gtg))
        h0bar = 0.5 * (h0bar + h0bar.T)
        return h0bar, tbar, None


def surface_gf_modes_torch(h0: torch.Tensor, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    return ModeSurfaceGF.apply(h0, t, z)


def self_energy_torch(lead, energies: np.ndarray, eta_lead: float) -> torch.Tensor:
    """Differentiable ``Sigma = W (I - g_s Delta)^{-1} g_s W`` stacked over energies.

    Scalar ``lead.t`` (uniform lead x-mass): mode-space GF at ``E + i eta_lead``. Vector ``lead.t``
    (transverse-varying lead x-mass): exact retarded limit ``E + i0+`` (``eta_lead`` unused), consistent
    with ``leads.contact_self_energy(method="diagmodes")``.
    """
    if lead.t.ndim == 0:
        z = torch.as_tensor(np.asarray(energies) + 1j * eta_lead, dtype=torch.complex128)
        gs = surface_gf_modes_torch(lead.h0, lead.t, z)
    else:
        gs = DiagHopSurfaceGF.apply(lead.h0, lead.t, torch.as_tensor(np.asarray(energies), dtype=torch.float64))
    m = gs.shape[-1]
    eye = torch.eye(m, dtype=torch.complex128)
    g_surf = torch.linalg.solve(eye - gs * lead.delta.to(torch.complex128)[None, None, :], gs)
    wc = lead.w.to(torch.complex128)
    return wc[None, :, None] * g_surf * wc[None, None, :]


# ---------------------------------------------------------------------------- RGF
def _gamma(sig: torch.Tensor) -> torch.Tensor:
    g = 1j * (sig - sig.mH)
    return 0.5 * (g + g.mH)


def _make_d(hblock, nx, sig_l, sig_r, z):
    """Lazy ``D_i = z I - H_i`` (minus Sigma at the ends), batched over energies.

    ``hblock(i)`` returns the real dense ``(M, M)`` slice block; it is built on demand,
    so the dense slice operator is never stored for all slices.
    """
    m = sig_l.shape[-1]
    eye = torch.eye(m, dtype=torch.complex128)
    eye_b = eye.expand(z.shape[0], m, m)

    def d(i):
        out = z[:, None, None] * eye - hblock(i).to(torch.complex128)
        if i == 0:
            out = out - sig_l
        if i == nx - 1:
            out = out - sig_r
        return out

    return d, eye_b


def _d_blocks(hd, sig_l, sig_r, z):  # backwards-compatible helper (dense hd)
    return _make_d(lambda i: hd[i], hd.shape[0], sig_l, sig_r, z)


def _forward_left(d, bc, nx, eye, store: bool):
    """Left-connected sweep. Returns (X, q, gs, ps)."""
    gs, ps = [], []
    if nx == 1:
        q = torch.linalg.solve(d(0), eye)
        return q, q, gs, ps
    g = torch.linalg.solve(d(0), eye)
    p = g
    if store:
        gs.append(g)
        ps.append(p)
    for i in range(1, nx - 1):
        s = d(i) - bc[i - 1].conj()[:, None] * g * bc[i - 1][None, :]
        g = torch.linalg.solve(s, eye)
        p = (p * bc[i - 1]) @ g
        if store:
            gs.append(g)
            ps.append(p)
    r = d(nx - 1) - bc[nx - 2].conj()[:, None] * g * bc[nx - 2][None, :]
    q = torch.linalg.solve(r, eye)
    x = (p * bc[nx - 2]) @ q
    return x, q, gs, ps


def _bbar_from_schur(sbar, g, bvec):
    """Real cotangent of real ``b`` from ``S = D - diag(b) g diag(b)``."""
    e = sbar.conj() * g  # (NE, M, M)
    bv = bvec.to(torch.complex128)
    return -torch.real(e @ bv + e.transpose(-1, -2) @ bv).sum(0)


def _diag_prod(lm, wm):
    """``diag(L @ W)`` without forming the product: (NE, M)."""
    return (lm * wm.transpose(-1, -2)).sum(-1)


class _DenseSink:
    """Accumulates dense ``H̄d (Nx, M, M)`` (real)."""

    def __init__(self, nx, m):
        self.hdbar = torch.zeros((nx, m, m), dtype=torch.float64)

    def from_lw(self, i, lm, wm):  # H̄d_i += 2 Re[(L W)^T] summed over energies
        self.hdbar[i] += 2.0 * torch.real((lm @ wm).sum(0)).T

    def from_dbar(self, i, dbar):  # D = zI - H  ->  H̄d_i += -Re(D̄_i)
        self.hdbar[i] += -torch.real(dbar.sum(0))

    def result(self):
        return (self.hdbar,)


class _PatternSink:
    """Accumulates cotangents of the pattern values only: diag (Nx, M), off (Nx, F).

    For a pair value ``v`` with ``H[p,q] = H[q,p] = v``: ``v̄ = H̄[p,q] + H̄[q,p]``.
    Cost per slice is O(NE * F * M), with no M x M x M product beyond ``W = C F_i``.
    """

    def __init__(self, nx, m, p_idx, q_idx):
        self.p, self.q = p_idx, q_idx
        self.dbar = torch.zeros((nx, m), dtype=torch.float64)
        self.obar = torch.zeros((nx, p_idx.numel()), dtype=torch.float64)

    def from_lw(self, i, lm, wm):
        # H̄[a,c] = 2 Re sum_k L[c,k] W[k,a]
        self.dbar[i] += 2.0 * torch.real(_diag_prod(lm, wm).sum(0))
        if self.p.numel():
            lq = lm[:, self.q, :]  # (NE, F, M): rows q
            lp = lm[:, self.p, :]
            wp = wm[:, :, self.p]  # (NE, M, F): columns p
            wq = wm[:, :, self.q]
            val = torch.einsum("efk,ekf->ef", lq, wp) + torch.einsum("efk,ekf->ef", lp, wq)
            self.obar[i] += 2.0 * torch.real(val.sum(0))

    def from_dbar(self, i, dbar):
        ds = dbar.sum(0)
        self.dbar[i] += -torch.real(torch.diagonal(ds))
        if self.p.numel():
            self.obar[i] += -torch.real(ds[self.p, self.q] + ds[self.q, self.p])

    def result(self):
        return (self.dbar, self.obar)


def _gamma_terms(x, gl, gr, tb):
    """Cotangent contributions of Gamma_L/R (through Sigma) and Xbar."""
    tbc = tb.to(torch.complex128)[:, None, None]
    xbar = 2.0 * tbc * (gl @ x @ gr)  # Xbar = 2 Gamma_L X Gamma_R
    pl = x @ gr @ x.mH  # Hermitian
    pr = x.mH @ gl @ x
    return xbar, -2j * tbc * pl, -2j * tbc * pr  # 2 (i P)^H


#: Statistics of the most recent custom backward pass (for benchmarks/tests only).
LAST_BACKWARD_STATS: dict = {}


class _LeftStates:
    """Left-connected states ``(g_i, P_i)``, ``i = 0..n-2``, for the reverse adjoint.

    ``every=None`` stores all states (2(n-1) blocks). ``every=k`` stores only checkpoints at
    ``i % k == 0`` and recomputes one segment ``[a+1, a+k-1]`` at a time from the checkpoint
    ``a`` when the reverse sweep (decreasing ``i``) first requests a non-checkpoint index there.
    Peak storage is ``2*ceil((n-1)/k) + 2*(k-1)`` blocks; every segment is recomputed exactly
    once (≈ n - n/k extra solves). ``release(i)`` frees state ``i`` after the reverse step
    that consumed it.
    """

    def __init__(self, d, bc, nx, eye, every):
        if every is not None and every < 1:
            raise ValueError("checkpoint interval must be >= 1")
        self.d, self.bc, self.nx, self.eye = d, bc, nx, eye
        self.k = every
        self.ckpt: dict = {}
        self.cache: dict = {}
        self.n_solves = 0
        self.n_recomputed = 0
        self.max_live = 0
        g = self._solve(d(0))
        p = g
        self._keep(0, g, p)
        for i in range(1, nx - 1):
            g = self._solve(d(i) - bc[i - 1].conj()[:, None] * g * bc[i - 1][None, :])
            p = (p * bc[i - 1]) @ g
            self._keep(i, g, p)
        self.q = self._solve(d(nx - 1) - bc[nx - 2].conj()[:, None] * g * bc[nx - 2][None, :])
        self.x = (p * bc[nx - 2]) @ self.q

    def _solve(self, a):
        self.n_solves += 1
        return torch.linalg.solve(a, self.eye)

    def _keep(self, i, g, p):
        if self.k is None or i % self.k == 0:
            self.ckpt[i] = (g, p)
        self._track()

    def _track(self):
        self.max_live = max(self.max_live, len(self.ckpt) + len(self.cache))

    def get(self, i):
        if i in self.ckpt:
            return self.ckpt[i]
        if i in self.cache:
            return self.cache[i]
        a = (i // self.k) * self.k
        self.cache = {}  # previous segment fully consumed (reverse order)
        g, p = self.ckpt[a]
        for j in range(a + 1, min(a + self.k, self.nx - 1)):
            g = self._solve(self.d(j) - self.bc[j - 1].conj()[:, None] * g * self.bc[j - 1][None, :])
            p = (p * self.bc[j - 1]) @ g
            self.cache[j] = (g, p)
            self.n_recomputed += 1
            self._track()
        return self.cache[i]

    def release(self, i):
        self.ckpt.pop(i, None)
        self.cache.pop(i, None)


def _backward_reverse(d, nx, b, sig_l, sig_r, tb, sink, checkpoint=None):
    """Reverse sweep of the left-connected recursion.

    ``checkpoint=None`` stores all ``(g_i, P_i)`` (~2 Nx blocks); ``checkpoint=k`` stores
    every k-th state and recomputes segments (~2 Nx/k + 2k blocks, one extra partial sweep).
    Results are identical up to roundoff (same operations, same order).
    """
    bc = b.to(torch.complex128)
    eye = torch.eye(sig_l.shape[-1], dtype=torch.complex128).expand_as(sig_l)
    gl, gr = _gamma(sig_l), _gamma(sig_r)
    if nx == 1:
        q = torch.linalg.solve(d(0), eye)
        LAST_BACKWARD_STATS.update(
            method="reverse", n_solves=1, n_recomputed=0, max_live_states=0, checkpoint=checkpoint
        )
        xbar, slbar, srbar = _gamma_terms(q, gl, gr, tb)
        d0 = -q.mH @ xbar @ q.mH
        sink.from_dbar(0, d0)
        return torch.zeros_like(b), slbar - d0, srbar - d0
    st = _LeftStates(d, bc, nx, eye, checkpoint)
    x, q = st.x, st.q
    xbar, slbar, srbar = _gamma_terms(x, gl, gr, tb)
    bbar = torch.zeros_like(b)
    g_last, p_last = st.get(nx - 2)
    v = p_last * bc[nx - 2]
    vbar = xbar @ q.mH
    qbar = v.mH @ xbar
    pbar = vbar * bc[nx - 2].conj()
    bbar[nx - 2] += torch.real((p_last.conj() * vbar).sum((0, 1)))
    rbar = -q.mH @ qbar @ q.mH
    sink.from_dbar(nx - 1, rbar)
    srbar = srbar - rbar
    gbar = -(bc[nx - 2][:, None] * rbar * bc[nx - 2].conj()[None, :])
    bbar[nx - 2] += _bbar_from_schur(rbar, g_last, b[nx - 2])
    del g_last, p_last
    for i in range(nx - 2, 0, -1):
        g_i, _ = st.get(i)
        g_im1, p_im1 = st.get(i - 1)
        v = p_im1 * bc[i - 1]
        vbar = pbar @ g_i.mH
        gbar = gbar + v.mH @ pbar
        pbar = vbar * bc[i - 1].conj()
        bbar[i - 1] += torch.real((p_im1.conj() * vbar).sum((0, 1)))
        sbar = -g_i.mH @ gbar @ g_i.mH
        sink.from_dbar(i, sbar)
        gbar = -(bc[i - 1][:, None] * sbar * bc[i - 1].conj()[None, :])
        bbar[i - 1] += _bbar_from_schur(sbar, g_im1, b[i - 1])
        del g_i, g_im1, p_im1
        st.release(i)
    g0, _ = st.get(0)
    gbar = gbar + pbar  # P_0 = g_0
    d0 = -g0.mH @ gbar @ g0.mH
    sink.from_dbar(0, d0)
    LAST_BACKWARD_STATS.update(
        method="reverse",
        n_solves=st.n_solves,
        n_recomputed=st.n_recomputed,
        max_live_states=st.max_live,
        checkpoint=checkpoint,
    )
    return bbar, slbar - d0, srbar


def _backward_sensitivity(d, nx, b, sig_l, sig_r, tb, sink):
    """Green's-function sensitivity adjoint (first block row / last block column).

    Storage: last block column ``L_i = G_{i,n-1}`` (Nx blocks, computed in place over the
    left-connected g_i) + right-connected ``gR_i`` (Nx blocks, released as the first
    block row ``F_i = G_{0,i}`` is generated and consumed on the fly): about 2 Nx blocks.
    """
    bc = b.to(torch.complex128)
    eye = torch.eye(sig_l.shape[-1], dtype=torch.complex128).expand_as(sig_l)
    tbc = tb.to(torch.complex128)[:, None, None]
    lc = [None] * nx
    if nx > 1:
        g = torch.linalg.solve(d(0), eye)
        lc[0] = g
        for i in range(1, nx - 1):
            g = torch.linalg.solve(d(i) - bc[i - 1].conj()[:, None] * g * bc[i - 1][None, :], eye)
            lc[i] = g
        q = torch.linalg.solve(d(nx - 1) - bc[nx - 2].conj()[:, None] * g * bc[nx - 2][None, :], eye)
    else:
        q = torch.linalg.solve(d(0), eye)
    lc[nx - 1] = q
    for i in range(nx - 2, -1, -1):
        lc[i] = (lc[i] * bc[i]) @ lc[i + 1]  # in place: g_i -> G_{i,n-1}
    x = lc[0]
    gl, gr = _gamma(sig_l), _gamma(sig_r)
    cw = tbc * (gr @ x.mH @ gl)  # energy-weighted C

    gright = [None] * nx
    if nx > 1:
        g = torch.linalg.solve(d(nx - 1), eye)
        gright[nx - 1] = g
        for i in range(nx - 2, 0, -1):
            g = torch.linalg.solve(d(i) - bc[i][:, None] * g * bc[i].conj()[None, :], eye)
            gright[i] = g
        g00 = torch.linalg.solve(d(0) - bc[0][:, None] * g * bc[0].conj()[None, :], eye)
    else:
        g00 = q
    bbar = torch.zeros_like(b)
    f = g00
    w_prev = None
    for i in range(nx):
        if i > 0:
            f = (f * bc[i - 1]) @ gright[i]
            gright[i] = None
        w = cw @ f  # C F_i
        sink.from_lw(i, lc[i], w)
        if i > 0:
            # b̄_{i-1} = 2 Re diag(L_i C F_{i-1} + L_{i-1} C F_i)
            bbar[i - 1] = 2.0 * torch.real((_diag_prod(lc[i], w_prev) + _diag_prod(lc[i - 1], w)).sum(0))
            lc[i - 1] = None
        w_prev = w
    _, slg, srg = _gamma_terms(x, gl, gr, tb)
    slbar = 2.0 * (x @ cw @ g00).mH + slg
    srbar = 2.0 * (q @ cw @ x).mH + srg
    return bbar, slbar, srbar


def _transmission_forward(d, nx, b, sig_l, sig_r):
    eye = torch.eye(sig_l.shape[-1], dtype=torch.complex128).expand_as(sig_l)
    x, _, _, _ = _forward_left(d, b.to(torch.complex128), nx, eye, store=False)
    return torch.real(torch.einsum("eab,ebc,ecd,ead->e", _gamma(sig_l), x, _gamma(sig_r), x.conj()))


_BACKWARDS = {"reverse": _backward_reverse, "sensitivity": _backward_sensitivity}


def _check_method(method, checkpoint):
    if method not in _BACKWARDS:
        raise ValueError("method must be 'reverse' or 'sensitivity'")
    if checkpoint is not None and method != "reverse":
        raise ValueError("checkpointing is implemented for method='reverse' only")


def _resolve_checkpoint(checkpoint, nx):
    """``None`` (store all), an int interval ``k >= 1``, or ``"sqrt"`` (k = round(sqrt(Nx-1)))."""
    if checkpoint is None:
        return None
    if checkpoint == "sqrt":
        return max(1, int(round(np.sqrt(max(nx - 1, 1)))))
    k = int(checkpoint)
    if k < 1:
        raise ValueError("checkpoint interval must be >= 1")
    return k


def _run_backward(ctx, d, nx, b, sig_l, sig_r, tbar, sink):
    if ctx.method == "reverse":
        return _backward_reverse(d, nx, b, sig_l, sig_r, tbar, sink, checkpoint=ctx.checkpoint)
    out = _backward_sensitivity(d, nx, b, sig_l, sig_r, tbar, sink)
    LAST_BACKWARD_STATS.update(method="sensitivity", checkpoint=None)
    return out


class RGFTransmission(torch.autograd.Function):
    """``T(E)`` from dense ``(hd (Nx,M,M) real, b (Nx-1,M) real, sigma_l, sigma_r (NE,M,M))``."""

    @staticmethod
    def forward(ctx, hd, b, sig_l, sig_r, z, method: str, checkpoint=None):
        _check_method(method, checkpoint)
        d, _ = _make_d(lambda i: hd[i], hd.shape[0], sig_l, sig_r, z)
        ctx.save_for_backward(hd, b, sig_l, sig_r, z)
        ctx.method = method
        ctx.checkpoint = _resolve_checkpoint(checkpoint, hd.shape[0])
        return _transmission_forward(d, hd.shape[0], b, sig_l, sig_r)

    @staticmethod
    def backward(ctx, tbar):
        hd, b, sig_l, sig_r, z = ctx.saved_tensors
        nx, m, _ = hd.shape
        d, _ = _make_d(lambda i: hd[i], nx, sig_l, sig_r, z)
        sink = _DenseSink(nx, m)
        bbar, slbar, srbar = _run_backward(ctx, d, nx, b, sig_l, sig_r, tbar, sink)
        return sink.result()[0], bbar, slbar, srbar, None, None, None


class RGFTransmissionPattern(torch.autograd.Function):
    """Same as :class:`RGFTransmission` with slice blocks in pattern form
    ``(diag (Nx,M), off (Nx,F))`` and index tensors ``p_idx, q_idx``. Dense slice
    blocks are built on demand and never stored; cotangents are pattern-only."""

    @staticmethod
    def forward(ctx, diag, off, b, sig_l, sig_r, z, method: str, p_idx, q_idx, checkpoint=None):
        from .torch_assembly import pattern_to_dense

        _check_method(method, checkpoint)
        nx = diag.shape[0]
        ctx.checkpoint = _resolve_checkpoint(checkpoint, nx)

        def hblock(i):
            return pattern_to_dense(diag[i], off[i], p_idx, q_idx)

        d, _ = _make_d(hblock, nx, sig_l, sig_r, z)
        ctx.save_for_backward(diag, off, b, sig_l, sig_r, z, p_idx, q_idx)
        ctx.method = method
        return _transmission_forward(d, nx, b, sig_l, sig_r)

    @staticmethod
    def backward(ctx, tbar):
        from .torch_assembly import pattern_to_dense

        diag, off, b, sig_l, sig_r, z, p_idx, q_idx = ctx.saved_tensors
        nx, m = diag.shape

        def hblock(i):
            return pattern_to_dense(diag[i], off[i], p_idx, q_idx)

        d, _ = _make_d(hblock, nx, sig_l, sig_r, z)
        sink = _PatternSink(nx, m, p_idx, q_idx)
        bbar, slbar, srbar = _run_backward(ctx, d, nx, b, sig_l, sig_r, tbar, sink)
        dbar, obar = sink.result()
        return dbar, obar, bbar, slbar, srbar, None, None, None, None, None


def transmission_from_params(
    params,
    energies,
    *,
    eta_lead: float = 1e-8,
    eta_device: float = 0.0,
    method: str = "sensitivity",
    dense_blocks: bool = False,
    checkpoint=None,
) -> torch.Tensor:
    """Differentiable ``T(E)`` w.r.t. every tensor in an :class:`FVParams`.

    ``method``: ``"sensitivity"`` / ``"reverse"`` (custom adjoints) or ``"autograd"``
    (plain PyTorch through the RGF graph; reference). The custom adjoints use the
    pattern (sparse) assembly by default; ``dense_blocks=True`` selects the Stage-3
    dense-block variant (kept for comparison). ``checkpoint`` (``None``, an interval
    ``k``, or ``"sqrt"``) enables segment checkpointing of the ``"reverse"`` adjoint.
    """
    from .rgf import rgf_core
    from .torch_assembly import assemble

    if eta_device < 0 or not eta_lead > 0:
        raise ValueError("need eta_lead > 0 and eta_device >= 0")
    if method not in ("autograd", "reverse", "sensitivity"):
        raise ValueError("method must be sensitivity, reverse or autograd")
    if checkpoint is not None and method != "reverse":
        raise ValueError("checkpointing is implemented for method='reverse' only")
    energies = np.atleast_1d(np.asarray(energies, dtype=np.float64))
    sparse = method != "autograd" and not dense_blocks
    a = assemble(params, sparse=sparse)
    sl = self_energy_torch(a.left, energies, eta_lead)
    sr = self_energy_torch(a.right, energies, eta_lead)
    z = torch.as_tensor(energies + 1j * eta_device, dtype=torch.complex128)
    if method in ("reverse", "sensitivity"):
        if sparse:
            return RGFTransmissionPattern.apply(a.diag, a.off, a.b, sl, sr, z, method, a.p_idx, a.q_idx, checkpoint)
        return RGFTransmission.apply(a.hd, a.b, sl, sr, z, method, checkpoint)
    d, _ = _d_blocks(a.hd, sl, sr, z)
    x, _, _ = rgf_core(d, a.b.to(torch.complex128), a.hd.shape[0])
    return torch.real(torch.einsum("eab,ebc,ecd,ead->e", _gamma(sl), x, _gamma(sr), x.conj()))
