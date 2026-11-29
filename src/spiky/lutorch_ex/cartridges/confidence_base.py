"""Shared scaffolding of the confidence family: its parameters, nothing that runs.

:class:`ConfidenceBase` adds to :class:`~spiky.lutorch_ex.cartridges.manifesto_base.ManifestoLUT` (tables, anchors,
addressing) the confidence score's options (margin function, normalisation, gate), its learned temperatures ``beta`` /
``gamma`` (with the sigmoid gate) and, at ``read_top_n = 2``, the blend temperature ``tau``, all stored
log-parametrised. The reference
(:class:`~spiky.lutorch_ex.cartridges.confidence.ConfidenceLUT`, and its quantised subclass) and the fused twin
(:class:`~spiky.lutorch_ex.cartridges.fused_confidence.FusedConfidenceLUT`) both build on it; neither inherits the
other's forward. The maths is in each of them.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from .manifesto_base import ManifestoLUT


#: The score's options, first value of each = the default. See :class:`ConfidenceBase`.
MARGIN_FN_VALUES: Tuple[str, ...] = ("abs", "relu", "relu2", "silu", "gelu", "square")
MARGIN_NORM_VALUES: Tuple[str, ...] = ("none", "popcount", "nap")
SCORE_GATE_VALUES: Tuple[str, ...] = ("sigmoid", "none")
GATE_BITS_VALUES: Tuple[str, ...] = ("all", "positive")
#: The legacy ``score_mode`` flag (experiment/conf-sumabs-16k) -> the options it is an alias of.
_SCORE_MODES = {"learned_margin": "sigmoid", "sum_abs_margins": "none"}


def _check_choice(name: str, value, allowed) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {list(allowed)}, got {value!r}")


class ConfidenceBase(ManifestoLUT):
    """Confidence-scored cartridge state; see the module docstring.

    Args (beyond the shared :class:`ManifestoLUT` ones):
        read_top_n: required, no default: 1 (single scored cell) or 2 (two-cell τ-blend). Every
            construction states the read width.
        margin_fn: the margin function m applied to the signed probe value u: ``"abs"`` (default, |u|), ``"relu"``,
            ``"relu2"`` (max(u,0)²), ``"silu"``, ``"gelu"`` (exact erf form), ``"square"`` (u²; its gate sees m = u²,
            i.e. logσ(β·u²), unlike the other functions whose gate sees |u|). All have m(0) = 0.
        margin_norm: the normalisation D of the margin sum: ``"none"`` (default, D = 1), ``"popcount"``
            (D = max(#{j : m(u_j) > 0}, 1)) or ``"nap"`` (D = nap).
        score_gate: ``"sigmoid"`` (default; G = exp(γ Σ logσ(β|u_j|)), learned β, γ) or ``"none"`` (G = 1; no β, γ are
            created).
        gate_bits: which probes enter the gate product (only with ``score_gate="sigmoid"``): ``"all"`` (default) or
            ``"positive"`` (only those with m(u_j) > 0). Stored as None when ``score_gate="none"``.
        beta_init / gamma_init: initial β, γ (stored log-parametrised; defaults (β,γ)=(2,1)). Only valid with the
            sigmoid gate.
        read_tau_init: initial τ (default 0.5). Only valid at read_top_n=2.
        read_tau_learnable: whether τ is a learned nn.Parameter (default True) or a frozen buffer. Only valid at
            read_top_n=2.
        learnable_score: whether β, γ are learned nn.Parameters (default True) or frozen buffers. Only valid with the
            sigmoid gate.
        score_mode: DEPRECATED alias of the pre-generalisation flag (experiment/conf-sumabs-16k): ``"learned_margin"`` =
            ``score_gate="sigmoid"``, ``"sum_abs_margins"`` = ``score_gate="none"`` (with the default
            ``margin_fn="abs"``). Combining it with a conflicting ``score_gate`` raises ValueError.

    The score of one table is ``s = A · G`` with ``A = Σ_j m(u_j) / D`` and ``G = exp(γ Σ_j logσ(β|u_j|))`` (1 without
    the gate); the defaults are the original
    ``s = (Σ_j|u_j|)·Π_j σ(β|u_j|)^γ``. Unknown option values raise ValueError.

    τ is the temperature of the two-cell blend σ(−2|u_j*|/τ); the read_top_n=1 read has no blend and no τ. Passing
    read_tau_init or read_tau_learnable with read_top_n=1 raises ValueError rather than being silently ignored.
    """

    _HAS_UNCERTAINTY_FUNC = False    # scored cells: no uncertainty_func= and no soft-sign temperatures

    def __init__(
        self,
        spec,
        *,
        read_top_n: int,
        margin_fn: str = "abs",
        margin_norm: str = "none",
        score_gate: Optional[str] = None,
        gate_bits: Optional[str] = None,
        beta_init: Optional[float] = None,
        gamma_init: Optional[float] = None,
        read_tau_init: Optional[float] = None,
        read_tau_learnable: Optional[bool] = None,
        learnable_score: Optional[bool] = None,
        score_mode: Optional[str] = None,
        **kw,
    ):
        super().__init__(spec, **kw)
        if read_top_n not in (1, 2):
            raise ValueError(f"read_top_n must be 1 or 2, got {read_top_n}")
        _check_choice("margin_fn", margin_fn, MARGIN_FN_VALUES)
        _check_choice("margin_norm", margin_norm, MARGIN_NORM_VALUES)
        if score_mode is not None:
            _check_choice("score_mode", score_mode, tuple(_SCORE_MODES))
            if score_gate is not None and score_gate != _SCORE_MODES[score_mode]:
                raise ValueError(f"score_mode={score_mode!r} means score_gate={_SCORE_MODES[score_mode]!r}, which "
                                 f"conflicts with score_gate={score_gate!r}; drop the deprecated score_mode")
            score_gate = _SCORE_MODES[score_mode]
        score_gate = "sigmoid" if score_gate is None else score_gate
        _check_choice("score_gate", score_gate, SCORE_GATE_VALUES)
        if score_gate == "none":
            # As for τ at read_top_n=1: an argument that has no effect is an error, not silently dropped.
            given_score = {k: v for k, v in (("gate_bits", gate_bits), ("beta_init", beta_init),
                                             ("gamma_init", gamma_init), ("learnable_score", learnable_score))
                           if v is not None}
            if given_score:
                args = ", ".join(f"{k}={v!r}" for k, v in given_score.items())
                raise ValueError(
                    f"{type(self).__name__}: {args} given with score_gate='none', where it has no effect. β and γ "
                    f"are the sigmoid gate's temperatures and gate_bits selects its probes; without the gate none of "
                    f"them exists (no confidence_log_beta / confidence_log_gamma is created). Pass "
                    f"score_gate='sigmoid' if you meant the gate, or drop the argument.")
            gate_bits = None
        else:
            gate_bits = "all" if gate_bits is None else gate_bits
            _check_choice("gate_bits", gate_bits, GATE_BITS_VALUES)
        beta_init = 2.0 if beta_init is None else beta_init
        gamma_init = 1.0 if gamma_init is None else gamma_init
        learnable_score = True if learnable_score is None else learnable_score
        self.margin_fn, self.margin_norm = margin_fn, margin_norm
        self.score_gate, self.gate_bits = score_gate, gate_bits
        # None = not given: the τ arguments exist only for the two-cell blend, so giving either at n=1 is a mistake (it
        # used to be accepted and dropped without a word).
        given = {k: v for k, v in (("read_tau_init", read_tau_init), ("read_tau_learnable", read_tau_learnable))
                 if v is not None}
        if read_top_n == 1 and given:
            args = ", ".join(f"{k}={v!r}" for k, v in given.items())
            raise ValueError(
                f"{type(self).__name__}: {args} given with read_top_n=1, where it has no effect. τ is the temperature "
                f"of the two-cell blend σ(-2|u_j*|/τ) between a table's cell and its least-confident neighbour; the "
                f"read_top_n=1 read takes one cell per table, has no blend and therefore no τ (no log_read_tau is "
                f"created). Pass read_top_n=2 if you meant the τ-blend read, or drop "
                f"{'these arguments' if len(given) > 1 else 'the argument'} for the single-cell read.")
        read_tau_init = 0.5 if read_tau_init is None else read_tau_init
        read_tau_learnable = True if read_tau_learnable is None else read_tau_learnable
        if not (beta_init > 0 and gamma_init > 0 and read_tau_init > 0):
            raise ValueError(
                f"beta_init, gamma_init, read_tau_init must be > 0, got "
                f"({beta_init}, {gamma_init}, {read_tau_init})"
            )
        self.read_top_n = int(read_top_n)

        # Learned margin-score temperatures, log-parametrised so β, γ stay positive (none without the gate).
        lb, lg = math.log(float(beta_init)), math.log(float(gamma_init))
        if score_gate == "none":
            pass
        elif learnable_score:
            self.confidence_log_beta = nn.Parameter(torch.tensor(lb))
            self.confidence_log_gamma = nn.Parameter(torch.tensor(lg))
        else:
            self.register_buffer("confidence_log_beta", torch.tensor(lb))
            self.register_buffer("confidence_log_gamma", torch.tensor(lg))

        # Two-cell blend temperature τ (only for read_top_n == 2).
        if self.read_top_n == 2:
            lt = math.log(float(read_tau_init))
            if read_tau_learnable:
                self.log_read_tau = nn.Parameter(torch.tensor(lt))
            else:
                self.register_buffer("log_read_tau", torch.tensor(lt))

    @property
    def score_mode(self) -> Optional[str]:
        """The legacy flag's name for this score (``"learned_margin"`` for the default, ``"sum_abs_margins"`` for
        ``margin_fn="abs", margin_norm="none", score_gate="none"``), None for any other combination."""
        if self.margin_fn == "abs" and self.margin_norm == "none":
            return {"sigmoid": "learned_margin", "none": "sum_abs_margins"}[self.score_gate] \
                if self.score_gate == "none" or self.gate_bits == "all" else None
        return None

    def extra_repr(self) -> str:
        return (f"margin_fn={self.margin_fn!r}, margin_norm={self.margin_norm!r}, score_gate={self.score_gate!r}, "
                f"gate_bits={self.gate_bits!r}, read_top_n={self.read_top_n}")
