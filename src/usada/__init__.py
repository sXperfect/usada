"""USADA: Multi-scale 3D chromatin reconstruction from Hi-C contact maps."""

from usada.config import ContactData, ReconstructionResult, StageResult, USADAConfig
from usada.hilbert import generate_hilbert_curve
from usada.io import estimate_snr_cutoff_mb, load_cooler_contacts
from usada.solver import (
    USADASolver,
    fit_stage1_coarse,
    fit_stage2_mid,
    fit_stage3_fine,
    resolve_device,
)

__version__ = "0.1.0"

__all__ = [
    "ContactData",
    "ReconstructionResult",
    "StageResult",
    "USADAConfig",
    "USADASolver",
    "__version__",
    "estimate_snr_cutoff_mb",
    "fit_stage1_coarse",
    "fit_stage2_mid",
    "fit_stage3_fine",
    "generate_hilbert_curve",
    "load_cooler_contacts",
    "resolve_device",
]
