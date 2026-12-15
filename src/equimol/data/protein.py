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

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

from equimol.adapters.protein import ProteinBackboneAdapter
from equimol.data.types import GeometricBatch
from equimol.graphs import backbone_atom_bond_graph
from equimol.graphs import radius_graph
from equimol.structure import RESIDUE_TYPES

ProteinGraphType = Literal["backbone", "radius", "backbone_radius"]


@dataclass(frozen=True)
class ProteinBackboneBatchConfig:
    """Configuration for atom-major protein backbone batch preparation."""

    graph: ProteinGraphType = "backbone_radius"
    radius: float = 8.0
    num_atom_types: int = 4
    num_residue_types: int = len(RESIDUE_TYPES)
    use_residue_types: bool = False
    use_residue_index: bool = True
    use_edge_type: bool = True
    use_radial_basis: bool = True


def prepare_protein_backbone_batch(
    data,
    config: ProteinBackboneBatchConfig | None = None,
    radial_basis = None,
) -> GeometricBatch:
    """Prepare a full-backbone protein diffusion batch.

    Shapes:
        - data.coordinates: [R, 4, 3], one residue's N, CA, C, O
        - data.atom_mask: [R, 4]; data.residue_types, data.residue_index, data.batch: [R]; any
          of them may be None
        - returned GeometricBatch: h [4R, F], x [4R, 3], edge_index [2, E], edge_attr [E, A] or
          None, batch [4R], mask [4R]

    Node features are the atom-type one-hot, plus a residue-type one-hot and the residue's
    normalised position along the chain when ``config`` asks for them. Edges come from
    ``build_protein_backbone_graph``; with ``config.use_edge_type`` each edge carries two flags
    saying whether the covalent graph, the radius graph, or both produced it.
    """
    config = config or ProteinBackboneBatchConfig()
    protein_atom_tensor = ProteinBackboneAdapter().to_atom_tensors(data)
    x = protein_atom_tensor.coordinates
    batch = protein_atom_tensor.batch
    mask = protein_atom_tensor.atom_mask

    # Node features: atom type, optional residue type, optional residue index.
    atom_types = protein_atom_tensor.atom_types
    atom_one_hot = F.one_hot(atom_types, num_classes=config.num_atom_types).float()
    features = [atom_one_hot]

    atom_to_residue = protein_atom_tensor.atom_to_residue

    residue_types = protein_atom_tensor.residue_types
    if config.use_residue_types and residue_types is not None:
        residue_types_atom = residue_types[atom_to_residue]
        residue_one_hot = F.one_hot(
            residue_types_atom,
            num_classes=config.num_residue_types,
        ).float()
        features.append(residue_one_hot)

    residue_index = protein_atom_tensor.residue_index
    if config.use_residue_index and residue_index is not None:
        residue_index_atom = residue_index[atom_to_residue]
        pos = residue_index_atom.float()
        pos = pos / pos.max().clamp_min(1.0)
        features.append(pos.unsqueeze(-1))

    h = torch.cat(features, dim=-1)

    edge_index, edge_attr = build_protein_backbone_graph(
        x,
        batch,
        config=config,
        radial_basis=radial_basis,
    )

    return GeometricBatch(
        h=h,
        x=x,
        edge_index=edge_index,
        batch=batch,
        edge_attr=edge_attr,
        mask=mask,
    )


def build_protein_backbone_graph(
    x: torch.Tensor,
    batch: torch.Tensor,
    config: ProteinBackboneBatchConfig | None = None,
    radial_basis = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Build protein backbone edges and edge features from coordinates.

    Shapes:
        x:          [4R, 3] atom-major coordinates (N, CA, C, O per residue)
        batch:      [4R]
        edge_index: [2, E]
        edge_attr:  [E, A] or None

    Diffusion usage:
        Radius edges and radial features depend on coordinates. During
        training and sampling, call this with the noisy coordinates x_t, not
        the clean x_0; otherwise the model receives the clean distance matrix
        as an input feature.
    """
    config = config or ProteinBackboneBatchConfig()
    num_nodes = x.shape[0]

    if config.graph not in ("backbone", "radius", "backbone_radius"):
        raise ValueError(f"Unsupported protein graph type: {config.graph}")

    # Build edges per protein to avoid covalent/radius links across graphs.
    edge_parts = []
    backbone_codes = []
    radius_codes = []
    for graph_id in batch.unique(sorted=True).tolist():
        atom_ids = torch.nonzero(batch == graph_id, as_tuple=False).flatten()
        if atom_ids.numel() == 0:
            continue

        if config.graph in ("backbone", "backbone_radius"):
            if atom_ids.numel() % 4 != 0:
                raise ValueError("Protein backbone atom count must be divisible by 4")
            local_backbone = backbone_atom_bond_graph(
                int(atom_ids.numel() // 4),
                directed=True,
                device=x.device,
            )
            global_backbone = atom_ids[local_backbone]
            edge_parts.append(global_backbone)
            backbone_codes.append(global_backbone[0] * num_nodes + global_backbone[1])

        if config.graph in ("radius", "backbone_radius"):
            local_radius = radius_graph(
                x[atom_ids],
                radius=config.radius,
                loop=False,
            )
            global_radius = atom_ids[local_radius]
            edge_parts.append(global_radius)
            radius_codes.append(global_radius[0] * num_nodes + global_radius[1])

    edge_index = (
        torch.cat(edge_parts, dim=1)
        if edge_parts
        else torch.empty((2, 0), dtype=torch.long, device=x.device)
    )
    edge_index = torch.unique(edge_index, dim=1)

    edge_attr_parts = []
    if config.use_radial_basis and radial_basis is not None:
        edge_attr_parts.append(radial_basis(x=x, edge_index=edge_index))

    if config.use_edge_type:
        edge_codes = edge_index[0] * num_nodes + edge_index[1]
        is_backbone = torch.zeros_like(edge_codes, dtype=torch.bool)
        is_radius = torch.zeros_like(edge_codes, dtype=torch.bool)
        if backbone_codes:
            is_backbone = torch.isin(edge_codes, torch.cat(backbone_codes))
        if radius_codes:
            is_radius = torch.isin(edge_codes, torch.cat(radius_codes))
        edge_attr_parts.append(torch.stack([is_backbone, is_radius], dim=-1).to(x.dtype))

    edge_attr = torch.cat(edge_attr_parts, dim=-1) if edge_attr_parts else None

    return edge_index, edge_attr
