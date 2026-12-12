"""Muon for lookup tables: every table of a cartridge is one matrix ``[cells, out]``, orthogonalised on its own.

:class:`TableMuon` takes table parameters whose last two dimensions are ``[cells K, out d_out]`` (a ladder
cartridge's ``weights`` ``[G, tph, K, d_out]``; :meth:`LadderBase.table_matrix_view
<spiky.lutorch_ex.cartridges.ladder_base.LadderBase.table_matrix_view>` documents the layout) and updates each of
the ``G * tph`` tables with the Muon recipe (Keller Jordan's Muon, the single-GPU form of nanochat / modded-nanogpt):

* Nesterov momentum ``mu`` (0.95): ``buf <- lerp(buf, g, 1 - mu)``, ``u <- lerp(g, buf, mu)``;
* the orthogonal factor of ``u`` per table by ``ns_steps`` (5) Newton-Schulz steps of the quintic iteration
  ``(a, b, c) = (3.4445, -4.7750, 2.0315)`` in bfloat16, on ``X / (||X||_F + 1e-7)``, batched over the tables. A
  table is tall (``K > d_out``), so the iteration runs on its transpose ``[d_out, K]``: the Gram matrices are
  ``d_out x d_out`` (the small side);
* ``p <- p - lr * scale * O``, ``scale`` = ``max(1, K / d_out) ** 0.5`` by default, or the explicit ``scale``;
* no weight decay.

Zero rows: the iteration only mixes the ``d_out`` columns of a table (``X <- a X + (b A + c A^2) X`` acts on the
transposed ``[d_out, K]`` matrix from the left), so a cell whose row of ``u`` is zero gets an exactly zero row of
``O`` (bit-exact, also in bfloat16). ``zero_cell0`` (default True) sets the gradient row of cell 0 (never read by the
ladder) to exactly zero before the momentum. Rows that received no gradient this step keep moving while their
momentum is non-zero.

Row (visit) normalisation, ``visitnorm`` (default None: off, the plain recipe above, bit for bit): the gradient
row of cell ``c`` is a SUM over the reads of ``c`` in the step, so the hot cells dominate the orthogonalised update.
Before the momentum (after ``zero_cell0``), every row is rescaled:

* ``"count1"``: ``G_c / max(n_c, 1)`` (the mean gradient per visit);
* ``"count05"``: ``G_c / sqrt(max(n_c, 1))``;
* ``"rowrms"``: ``G_c / sqrt(v_c / (1 - beta^t) + eps)``, ``v_c = EMA_beta(mean_j G_cj^2)`` (Adafactor-like per-row
  second moment, ``rowrms_beta`` 0.95, ``rowrms_eps`` 1e-30; no counts).

``n_c`` = the number of (sample, step) terms of the step whose gradient reaches row ``c`` (all micro-batches), read
from the cartridge's visit counts (:meth:`LadderBase.take_visit_counts
<spiky.lutorch_ex.cartridges.ladder_base.LadderBase.take_visit_counts>`): :meth:`TableMuon.for_cartridges` switches
the cartridges' ``track_visits`` on and maps each table to its cartridge (or :meth:`TableMuon.set_visit_source`). A
row with ``n_c = 0`` is divided by 1: it keeps whatever gradient it has (none from the reads; a regulariser's, e.g.
the cell TV, unscaled). A zero row stays zero in every variant. NS is invariant to the overall scale of a table, not
to the row reweighting.

The table's dtype may be float32 or bfloat16 (the update is rounded once to it). The tensor is updated in place, the
cartridges' inference caches are invalidated by the optimizer-step epoch (``torch.optim`` step hook), as for any
other optimizer. :meth:`TableMuon._record` is a no-op hook called per parameter with ``(p, g, u, o, update)`` for
subclasses that want diagnostics.
"""
from __future__ import annotations

import torch

NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate orthogonal factor ``U V^T`` of ``G = U S V^T`` (singular values to ~[0.7, 1.2]), batched over the
    leading dimensions, in bfloat16 (the iteration runs on the wide orientation). Returns bfloat16."""
    if G.ndim < 2:
        raise ValueError(f"newton_schulz5 needs a matrix, got {tuple(G.shape)}")
    a, b, c = NS_COEFFS
    X = G.bfloat16()
    tall = G.size(-2) > G.size(-1)
    if tall:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if tall:
        X = X.mT
    return X


def _matrix_shape(p: torch.Tensor):
    K, d = p.shape[-2:]
    return (-1, K, d)


class TableMuon(torch.optim.Optimizer):
    """Muon per table; see the module docstring. Args: ``params`` (table tensors ``[..., K, d_out]``, contiguous),
    ``lr``, ``momentum``, ``nesterov``, ``ns_steps``, ``scale`` (None = ``max(1, K / d_out) ** 0.5``),
    ``zero_cell0``, ``visitnorm`` (None, ``"count1"``, ``"count05"``, ``"rowrms"``), ``rowrms_beta``,
    ``rowrms_eps``."""

    VISITNORMS = (None, "count1", "count05", "rowrms")

    def __init__(self, params, lr: float = 0.002, momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5,
                 scale=None, zero_cell0: bool = True, visitnorm=None, rowrms_beta: float = 0.95,
                 rowrms_eps: float = 1e-30):
        if visitnorm not in self.VISITNORMS:
            raise ValueError(f"TableMuon: visitnorm must be one of {self.VISITNORMS}, got {visitnorm!r}")
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, scale=scale,
                                      zero_cell0=zero_cell0, visitnorm=visitnorm, rowrms_beta=rowrms_beta,
                                      rowrms_eps=rowrms_eps))
        self._visit_src = {}
        for g in self.param_groups:
            for p in g["params"]:
                if p.ndim < 3:
                    raise ValueError(f"TableMuon takes tables [..., cells, out], got {tuple(p.shape)}")
                if not p.is_contiguous():
                    raise ValueError(f"TableMuon: table {tuple(p.shape)} is not contiguous")

    @classmethod
    def for_cartridges(cls, cartridges, **kw) -> "TableMuon":
        """A TableMuon over the table parameters of the given ladder cartridges (``table_matrix_view().param``)."""
        cartridges = list(cartridges)
        opt = cls([c.table_matrix_view().param for c in cartridges], **kw)
        if kw.get("visitnorm") in ("count1", "count05"):
            for c in cartridges:
                opt.set_visit_source(c.table_matrix_view().param, c)
        return opt

    def set_visit_source(self, p: torch.Tensor, cartridge) -> None:
        """Read the visit counts of table ``p`` from ``cartridge.take_visit_counts()`` (``[..., K]``, ``p``'s leading
        shape) at every step; switches ``cartridge.track_visits`` on."""
        cartridge.track_visits = True
        self._visit_src[p] = cartridge

    def _visit_scale(self, p, g, group):
        """The per-row factor ``[..., K, 1]`` of the row normalisation (float32), or None when off."""
        vn = group["visitnorm"]
        if vn is None:
            return None
        if vn == "rowrms":
            st = self.state[p]
            if "row_sq" not in st:
                st["row_sq"] = torch.zeros(g.shape[:-1], dtype=torch.float32, device=g.device)
                st["row_sq_steps"] = 0
            beta = group["rowrms_beta"]
            st["row_sq_steps"] += 1
            st["row_sq"].lerp_(g.float().square().mean(-1), 1 - beta)
            v = st["row_sq"] / (1 - beta ** st["row_sq_steps"])
            return (v + group["rowrms_eps"]).rsqrt().unsqueeze(-1)
        src = self._visit_src.get(p)
        if src is None:
            raise RuntimeError(f"TableMuon(visitnorm={vn!r}): no visit source for table {tuple(p.shape)} "
                               "(use for_cartridges or set_visit_source)")
        n = src.take_visit_counts().reshape(g.shape[:-1]).clamp_min(1).float()
        return (1.0 / n if vn == "count1" else n.rsqrt()).unsqueeze(-1)

    @staticmethod
    def shape_scale(p: torch.Tensor, scale=None) -> float:
        K, d = p.shape[-2:]
        return float(scale) if scale is not None else max(1.0, K / d) ** 0.5

    def _record(self, p, g, u, o, update) -> None:
        """Diagnostics hook for subclasses (called once per parameter and step, inside no_grad)."""

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            mu = group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if group["zero_cell0"]:
                    g = g.clone()
                    g[..., 0, :] = 0
                rs = self._visit_scale(p, g, group)
                if rs is not None:
                    g = (g.float() * rs).to(g.dtype)
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(g)
                buf = st["momentum_buffer"]
                buf.lerp_(g, 1 - mu)
                u = g.lerp(buf, mu) if group["nesterov"] else buf
                o = newton_schulz5(u.reshape(_matrix_shape(p)), group["ns_steps"]).reshape(p.shape)
                update = o.to(p.dtype) * (group["lr"] * self.shape_scale(p, group["scale"]))
                p.sub_(update)
                self._record(p, g, u, o, update)
        return loss
