# --------------------------------------------------------
#  █▀▀▀▀ ▄▀▀▀▄ █   █ ▀█▀ █▄ ▄█ ▄▀▀▀▄ █
#  █▀▀▀  █ ▀▄▀ █   █  █  █ ▀ █ █   █ █
#  ▀▀▀▀▀  ▀▀ ▀  ▀▀▀  ▀▀▀ ▀   ▀  ▀▀▀  ▀▀▀▀▀
#
# equimol: equivariant graph neural networks for molecules and proteins
# Author: Dhruv Menon
#
# Apache License 2.0. See LICENSE in the repo root.
# Copyright (c) 2026 Dhruv Menon
# --------------------------------------------------------

"""Geometric data objects."""

from .atlas import (
    ARCHIVE,
    ATLAS_API,
    AtlasTarget,
    EQUILIBRATION_PS,
    NUM_REPLICATES,
    download_target,
    load_target,
    load_test_set,
    read_replicates,
    test_targets,
)
from .cath import (
    BACKBONE_CODES,
    BACKBONE_ELEMENTS,
    CATHBackbones,
    CHAIN_SET,
    CHAIN_SET_SPLITS,
    RESIDUE_LETTERS,
    SPLIT,
    parse_chain,
    read_chain_set,
    read_splits,
)
from .md17 import (
    KCAL_MOL_TO_MEV,
    MD17_MOLECULES,
    compute_energy_stats,
    load_rmd17,
    prepare_md17_batch,
    read_rmd17_split,
    split_rmd17,
)
from .qm9 import (
    QM9_TARGETS,
    build_radial_basis,
    compute_target_stats,
    get_qm9_target_index,
    load_qm9,
    prepare_qm9_batch,
    split_qm9,
)
from .protein import (
    ProteinBackboneBatchConfig,
    build_protein_backbone_graph,
    prepare_protein_backbone_batch,
)
from .types import GeometricBatch

__all__ = [
    "ARCHIVE",
    "BACKBONE_CODES",
    "BACKBONE_ELEMENTS",
    "CATHBackbones",
    "CHAIN_SET",
    "CHAIN_SET_SPLITS",
    "RESIDUE_LETTERS",
    "SPLIT",
    "ATLAS_API",
    "AtlasTarget",
    "download_target",
    "EQUILIBRATION_PS",
    "GeometricBatch",
    "KCAL_MOL_TO_MEV",
    "MD17_MOLECULES",
    "QM9_TARGETS",
    "build_protein_backbone_graph",
    "build_radial_basis",
    "compute_energy_stats",
    "compute_target_stats",
    "get_qm9_target_index",
    "load_qm9",
    "load_rmd17",
    "load_target",
    "parse_chain",
    "read_chain_set",
    "read_splits",
    "load_test_set",
    "prepare_md17_batch",
    "prepare_protein_backbone_batch",
    "NUM_REPLICATES",
    "prepare_qm9_batch",
    "ProteinBackboneBatchConfig",
    "read_replicates",
    "read_rmd17_split",
    "split_qm9",
    "split_rmd17",
    "test_targets",
]
