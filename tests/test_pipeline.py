"""Tests for equimol.pipeline.GraphPipeline: StructureBatch -> GraphBatch.

Contract:
    GraphPipeline(builder, node_featurizers, edge_featurizers=None)
    - node_dim / edge_dim: summed out_dim of the featurizers (edge_dim 0 if none)
    - forward(structures) -> GraphBatch with h [N, node_dim], x = structures.pos, edge_index
      from the builder, edge_attr [E, edge_dim] or None, batch and num_graphs from structures
    - every component is registered, so parameters and buffers follow .to() and state_dict()
"""

import pytest
import torch

from equimol.graphs import GraphBatch
from equimol.io import load_pdb
from equimol.pipeline import (
    DistanceRBF,
    GraphPipeline,
    KNNBuilder,
    NodeFeaturizer,
    RadiusBuilder,
    ResidueTypeOneHot,
    SequenceSeparation,
)
from equimol.structure import ATOM_NAMES, Structure, StructureBatch

pytestmark = pytest.mark.pipeline

CA = ATOM_NAMES.index("CA")


def _ca_chain(n: int, spacing: float = 3.8, residue_type=None) -> Structure:
    """A straight Cα chain along x, residues 0..n-1 in one chain."""
    return Structure(
        pos=torch.stack([torch.arange(n, dtype=torch.float32) * spacing, torch.zeros(n), torch.zeros(n)], dim=1),
        z=torch.full((n,), 6),
        atom_name=torch.full((n,), CA),
        residue_index=torch.arange(n),
        residue_type=torch.tensor(residue_type if residue_type is not None else [0] * n),
        chain_id=torch.zeros(n, dtype=torch.long),
    )


class _Constant(NodeFeaturizer):
    """A node featurizer of a given width, filled with a given value."""

    def __init__(self, width: int, value: float) -> None:
        super().__init__()
        self.width, self.value = width, value

    @property
    def out_dim(self) -> int:
        return self.width

    def forward(self, structures: StructureBatch) -> torch.Tensor:
        return torch.full((structures.num_atoms, self.width), self.value, dtype=structures.pos.dtype)


def _pipeline() -> GraphPipeline:
    return GraphPipeline(KNNBuilder(2), [ResidueTypeOneHot()], [SequenceSeparation(), DistanceRBF(8, 20.0)])


def test_pipeline_builds_a_graph_batch():
    structures = StructureBatch.from_structures([_ca_chain(5), _ca_chain(3)])
    graph = _pipeline()(structures)
    assert isinstance(graph, GraphBatch)
    assert graph.h.shape == (8, 21)
    assert graph.x is structures.pos
    assert graph.batch is structures.batch
    assert graph.num_graphs == 2
    assert isinstance(graph.num_graphs, int)
    assert graph.edge_attr.shape == (graph.num_edges, 10)
    assert torch.equal(graph.edge_index, KNNBuilder(2)(structures))


def test_pipeline_dims_sum_the_featurizers():
    pipeline = _pipeline()
    assert pipeline.node_dim == 21
    assert pipeline.edge_dim == 2 + 8


def test_pipeline_concatenates_node_features_in_order_along_the_feature_axis():
    pipeline = GraphPipeline(KNNBuilder(1), [_Constant(2, 1.0), _Constant(3, 7.0)])
    graph = pipeline(StructureBatch.from_structures([_ca_chain(4)]))
    assert pipeline.node_dim == 5
    assert graph.h.shape == (4, 5)
    assert torch.equal(graph.h[0], torch.tensor([1.0, 1.0, 7.0, 7.0, 7.0]))


def test_pipeline_concatenates_edge_features_in_order():
    structures = StructureBatch.from_structures([_ca_chain(4)])
    pipeline = GraphPipeline(KNNBuilder(1), [ResidueTypeOneHot()], [SequenceSeparation(), DistanceRBF(4, 20.0)])
    graph = pipeline(structures)
    assert torch.equal(graph.edge_attr[:, :2], SequenceSeparation()(structures, graph.edge_index))
    assert torch.equal(graph.edge_attr[:, 2:], DistanceRBF(4, 20.0)(structures, graph.edge_index))


def test_pipeline_without_edge_featurizers_has_no_edge_attr():
    pipeline = GraphPipeline(RadiusBuilder(5.0), [ResidueTypeOneHot()])
    graph = pipeline(StructureBatch.from_structures([_ca_chain(3)]))
    assert pipeline.edge_dim == 0
    assert graph.edge_attr is None


def test_pipeline_counts_trailing_empty_structures():
    empty = Structure(
        pos=torch.zeros(0, 3),
        z=torch.zeros(0, dtype=torch.long),
        atom_name=torch.zeros(0, dtype=torch.long),
        residue_index=torch.zeros(0, dtype=torch.long),
        residue_type=torch.zeros(0, dtype=torch.long),
        chain_id=torch.zeros(0, dtype=torch.long),
    )
    graph = _pipeline()(StructureBatch.from_structures([_ca_chain(3), empty]))
    assert graph.num_graphs == 2


def test_pipeline_rebuilds_the_graph_from_new_positions():
    structures = StructureBatch.from_structures([_ca_chain(4)])
    pipeline = GraphPipeline(RadiusBuilder(4.0), [ResidueTypeOneHot()], [DistanceRBF(8, 4.0)])
    before = pipeline(structures)
    after = pipeline(structures.with_pos(structures.pos * 0.5))  # compress the chain: more neighbours
    assert after.num_edges > before.num_edges
    assert after.x is not before.x


def test_pipeline_rejects_empty_node_featurizers():
    with pytest.raises(ValueError, match="node featurizer"):
        GraphPipeline(KNNBuilder(2), [])


def test_pipeline_registers_every_component():
    pipeline = _pipeline()
    assert set(dict(pipeline.named_children())) == {"builder", "node_featurizers", "edge_featurizers"}
    assert "edge_featurizers.1.rbf.centers" in pipeline.state_dict()


_ACCELERATOR = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None


@pytest.mark.skipif(_ACCELERATOR is None, reason="needs a CUDA or MPS device")
def test_pipeline_runs_on_an_accelerator():
    pipeline = _pipeline().to(_ACCELERATOR)
    graph = pipeline(StructureBatch.from_structures([_ca_chain(5)]).to(_ACCELERATOR))
    assert graph.h.device.type == graph.edge_attr.device.type == _ACCELERATOR


def test_pipeline_from_a_pdb_file(tmp_path):
    lines = [
        f"ATOM  {i + 1:5d}  CA  {res} A{i + 1:4d}    {3.8 * i:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C"
        for i, res in enumerate(["GLY", "ALA", "TRP", "LYS", "SER", "VAL"])
    ]
    path = tmp_path / "ca.pdb"
    path.write_text("\n".join(lines) + "\nEND\n")
    structures = StructureBatch.from_structures([load_pdb(path).ca_only()] * 2)
    graph = _pipeline()(structures)
    assert graph.h.shape == (12, 21)
    assert graph.num_graphs == 2
    assert bool((graph.batch[graph.edge_index[0]] == graph.batch[graph.edge_index[1]]).all())
