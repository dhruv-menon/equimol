"""Domain adapters for converting molecular/protein objects into tensors."""

from .molecule import MolecularGraphTensors, MoleculeAdapter
from .protein import (
    BACKBONE_ATOMS,
    ProteinAtomTensors,
    ProteinBackboneAdapter,
    ProteinBackboneTensors,
    structure_to_backbone,
)

__all__ = [
    "BACKBONE_ATOMS",
    "MolecularGraphTensors",
    "MoleculeAdapter",
    "ProteinAtomTensors",
    "ProteinBackboneAdapter",
    "ProteinBackboneTensors",
    "structure_to_backbone",
]
