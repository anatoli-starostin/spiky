"""lutorch_ex — a multi-head lookup-table (LUT) layer library.

A cartridge-based lookup-table feed-forward layer. The pieces:

* :class:`LUTSpec` — the immutable geometry (heads / tables / anchor pairs / widths).
* :class:`MultiHeadLUT` — the cartridge contract (an ABC + the shape contract).
* cartridges — swappable lookup-math strategies, e.g. :class:`ManifestoHardLUT` and its
  soft-forward sibling :class:`ManifestoSoftLUT` (both built on :class:`ManifestoLUT`).
* :class:`ProjectionMHL` — a compress/decompress bottleneck around any cartridge.
"""
from .cartridges import (
    ConfidenceLUT,
    QuantisedConfidenceLUT,
    FusedQuantisedConfidenceLUT,
    DeployedQuantisedConfidenceLUT,
    FusedConfidenceLUT,
    FusedManifestoHardLUT,
    FusedManifestoSoftLUT,
    LadderLUT,
    FusedLadderLUT,
    DeployedLadderLUT,
    LadderKnobs,
    ManifestoHardLUT,
    ManifestoLUT,
    ManifestoSoftLUT,
    cell_tv_penalty,
    rational_uncertainty,
)
from .cartridges.ladder_base import TableMatrixView, invalidate_table_caches, optimizer_steps
from .optim import TableMuon
from .lut_base import MultiHeadLUT
from .lut_spec import LUTSpec
from .projection import ProjectionMHL, SupportsDecompressBake
from .deploy import (
    SupportsDeploymentExport,
    export_deployment,
    load_deployment,
)

__all__ = [
    "LUTSpec",
    "MultiHeadLUT",
    "ManifestoLUT",
    "ManifestoHardLUT",
    "ManifestoSoftLUT",
    "FusedManifestoHardLUT",
    "FusedManifestoSoftLUT",
    "ConfidenceLUT",
    "FusedConfidenceLUT",
    "QuantisedConfidenceLUT",
    "FusedQuantisedConfidenceLUT",
    "cell_tv_penalty",
    "ProjectionMHL",
    "SupportsDecompressBake",
    "rational_uncertainty",
    "export_deployment",
    "load_deployment",
    "DeployedQuantisedConfidenceLUT",
    "LadderLUT",
    "FusedLadderLUT",
    "DeployedLadderLUT",
    "LadderKnobs",
    "SupportsDeploymentExport",
    "TableMatrixView",
    "TableMuon",
    "invalidate_table_caches",
    "optimizer_steps",
]
