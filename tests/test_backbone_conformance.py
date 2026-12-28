"""The contract every registered backbone must meet.

Every name in ``equimol.backbones.available()`` is run through every test here. To add a
backbone, register it and add a small config to CONFIGS; ``test_every_backbone_has_a_config``
fails until you do.

Contract (equimol.backbones.base):
    forward(GraphBatch) -> BackboneOutput with
        scalars [N, scalar_dim], invariant
        vectors [N, vector_dim, 3] iff vector_dim > 0, rotating with the input
        pos     [N, 3] iff updates_positions, moving rigidly with the input
        irreps  [N, Irreps(irreps_out).dim] iff irreps_out is set
    Reflections are tested only for symmetry == "E3".
"""

import pytest
import torch

from equimol.backbones import Backbone, BackboneOutput, available, build
from equimol.graphs import GraphBatch
from equimol.pipeline import DistanceRBF, GraphPipeline, KNNBuilder, ResidueTypeOneHot, SequenceSeparation
from equimol.structure import ATOM_NAMES, Structure, StructureBatch

pytestmark = [pytest.mark.backbones, pytest.mark.equivariance]

DTYPE = torch.float64
IN_DIM = 6
EDGE_DIM = 3
SIZES = (6, 5)  # nodes per graph in the test batch

# Small configs: these tests check the contract, not accuracy.
CONFIGS: dict[str, dict] = {
    "egnn": {"hidden_dim": 16, "num_layers": 2, "message_dim": 16},
    "nequip-e3": {"hidden_dim": 16, "num_layers": 2},
    "painn": {"hidden_dim": 16, "num_layers": 2},
    "painn2": {"hidden_dim": 16, "num_layers": 2},
}


def _config(name: str) -> dict:
    return {"in_dim": IN_DIM, "edge_dim": EDGE_DIM, **CONFIGS[name]}


def _model(name: str) -> Backbone:
    torch.manual_seed(0)
    return build(name, **_config(name)).to(DTYPE).eval()


def _rotation(seed: int, proper: bool = True) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=DTYPE))
    q[:, 0] *= torch.sign(torch.linalg.det(q)) * (1 if proper else -1)
    return q


def _graph(seed: int = 0, edge_dim: int = EDGE_DIM) -> GraphBatch:
    """Two fully connected graphs with random invariant features."""
    g = torch.Generator().manual_seed(seed)
    n = sum(SIZES)
    batch = torch.repeat_interleave(torch.arange(len(SIZES)), torch.tensor(SIZES))
    src, dst = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    keep = (batch[src] == batch[dst]) & (src != dst)
    edge_index = torch.stack([src[keep], dst[keep]])
    return GraphBatch(
        h=torch.randn(n, IN_DIM, generator=g, dtype=DTYPE),
        x=3.0 * torch.randn(n, 3, generator=g, dtype=DTYPE),
        edge_index=edge_index,
        batch=batch,
        num_graphs=len(SIZES),
        edge_attr=torch.randn(edge_index.shape[1], edge_dim, generator=g, dtype=DTYPE) if edge_dim else None,
    )


def _moved(graph: GraphBatch, rotation: torch.Tensor, shift: torch.Tensor) -> GraphBatch:
    return GraphBatch(
        h=graph.h,
        x=graph.x @ rotation.mT + shift,
        edge_index=graph.edge_index,
        batch=graph.batch,
        num_graphs=graph.num_graphs,
        edge_attr=graph.edge_attr,
    )


def _irreps_dim(irreps: str) -> int:
    from e3nn import o3

    return o3.Irreps(irreps).dim


SHIFT = torch.tensor([1.5, -2.0, 0.5], dtype=DTYPE)
NAMES = available()


def test_every_backbone_has_a_config():
    missing = sorted(set(available()) - set(CONFIGS))
    assert not missing, f"add a test config to CONFIGS for: {missing}"


def test_configs_are_for_registered_backbones():
    stale = sorted(set(CONFIGS) - set(available()))
    assert not stale, f"CONFIGS has entries for unregistered backbones: {stale}"


# --- shapes and declared capabilities -----------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_output_matches_declared_capabilities(name):
    model = _model(name)
    graph = _graph()
    out = model(graph)
    n = graph.num_nodes

    assert isinstance(out, BackboneOutput)
    assert out.scalars.shape == (n, model.scalar_dim)
    if model.vector_dim:
        assert out.vectors is not None and out.vectors.shape == (n, model.vector_dim, 3)
    else:
        assert out.vectors is None
    assert (out.pos is not None) == model.updates_positions
    if model.irreps_out is None:
        assert out.irreps is None
    else:
        assert out.irreps is not None and out.irreps.shape == (n, _irreps_dim(model.irreps_out))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_output_dtype_follows_the_model(name, dtype):
    model = _model(name).to(dtype)
    graph = _graph()
    graph = GraphBatch(
        h=graph.h.to(dtype),
        x=graph.x.to(dtype),
        edge_index=graph.edge_index,
        batch=graph.batch,
        num_graphs=graph.num_graphs,
        edge_attr=graph.edge_attr.to(dtype),
    )
    out = model(graph)
    for field in (out.scalars, out.vectors, out.pos, out.irreps):
        assert field is None or field.dtype == dtype


@pytest.mark.parametrize("name", NAMES)
def test_runs_without_edge_features(name):
    model = build(name, **{**_config(name), "edge_dim": 0}).to(DTYPE)
    out = model(_graph(edge_dim=0))
    assert out.scalars.shape[0] == sum(SIZES)


@pytest.mark.parametrize("name", NAMES)
def test_gradients_reach_inputs(name):
    model = _model(name)
    graph = _graph()
    h = graph.h.clone().requires_grad_()
    x = graph.x.clone().requires_grad_()
    out = model(GraphBatch(h, x, graph.edge_index, graph.batch, graph.num_graphs, graph.edge_attr))
    out.scalars.square().sum().backward()
    assert h.grad is not None and h.grad.abs().sum() > 0
    assert x.grad is not None and torch.isfinite(x.grad).all()


# --- symmetry -----------------------------------------------------------------------------------


def _check_moved_output(model, graph, rotation, shift):
    out = model(graph)
    moved = model(_moved(graph, rotation, shift))
    torch.testing.assert_close(moved.scalars, out.scalars)
    if out.vectors is not None:
        torch.testing.assert_close(moved.vectors, out.vectors @ rotation.mT)
    if out.pos is not None:
        torch.testing.assert_close(moved.pos, out.pos @ rotation.mT + shift)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("seed", [1, 2])
def test_rotation_and_translation(name, seed):
    _check_moved_output(_model(name), _graph(), _rotation(seed), SHIFT)


@pytest.mark.parametrize("name", NAMES)
def test_reflection_for_e3_backbones(name):
    model = _model(name)
    if model.symmetry != "E3":
        pytest.skip(f"{name} is {model.symmetry}: mirror images may differ")
    _check_moved_output(model, _graph(), _rotation(3, proper=False), SHIFT)


@pytest.mark.parametrize("name", NAMES)
def test_permutation(name):
    model = _model(name)
    graph = _graph()
    # Permute within each graph so `batch` stays non-decreasing.
    g = torch.Generator().manual_seed(4)
    offsets = [0, SIZES[0]]
    perm = torch.cat([off + torch.randperm(size, generator=g) for off, size in zip(offsets, SIZES)])
    inverse = torch.empty_like(perm)
    inverse[perm] = torch.arange(len(perm))
    permuted = GraphBatch(
        h=graph.h[perm],
        x=graph.x[perm],
        edge_index=inverse[graph.edge_index],
        batch=graph.batch[perm],
        num_graphs=graph.num_graphs,
        edge_attr=graph.edge_attr,
    )
    out, out_p = model(graph), model(permuted)
    torch.testing.assert_close(out_p.scalars, out.scalars[perm])
    for a, b in [(out_p.vectors, out.vectors), (out_p.pos, out.pos), (out_p.irreps, out.irreps)]:
        if b is not None:
            torch.testing.assert_close(a, b[perm])


# --- batching -----------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_batched_equals_separate(name):
    model = _model(name)
    graph = _graph()
    out = model(graph)
    start = 0
    for k, size in enumerate(SIZES):
        nodes = slice(start, start + size)
        edges = graph.batch[graph.edge_index[0]] == k
        single = GraphBatch(
            h=graph.h[nodes],
            x=graph.x[nodes],
            edge_index=graph.edge_index[:, edges] - start,
            batch=torch.zeros(size, dtype=torch.long),
            num_graphs=1,
            edge_attr=graph.edge_attr[edges],
        )
        alone = model(single)
        torch.testing.assert_close(alone.scalars, out.scalars[nodes])
        if out.pos is not None:
            torch.testing.assert_close(alone.pos, out.pos[nodes])
        if out.vectors is not None:
            torch.testing.assert_close(alone.vectors, out.vectors[nodes])
        start += size


# --- proteins -----------------------------------------------------------------------------------


def _protein_graph() -> GraphBatch:
    ca = ATOM_NAMES.index("CA")

    def chain(n: int, seed: int) -> Structure:
        g = torch.Generator().manual_seed(seed)
        steps = torch.nn.functional.normalize(torch.randn(n, 3, generator=g, dtype=DTYPE), dim=-1) * 3.8
        return Structure(
            pos=steps.cumsum(0),
            z=torch.full((n,), 6),
            atom_name=torch.full((n,), ca),
            residue_index=torch.arange(n),
            residue_type=torch.randint(0, 20, (n,), generator=g),
            chain_id=torch.zeros(n, dtype=torch.long),
        )

    pipeline = GraphPipeline(KNNBuilder(4), [ResidueTypeOneHot()], [SequenceSeparation(), DistanceRBF(8, 10.0)])
    return pipeline(StructureBatch.from_structures([chain(12, 0), chain(9, 1)]))


@pytest.mark.parametrize("name", NAMES)
def test_runs_on_a_protein_graph_from_the_pipeline(name):
    graph = _protein_graph()
    model = build(name, **{**CONFIGS[name], "in_dim": graph.h.shape[1], "edge_dim": graph.edge_attr.shape[1]})
    out = model.to(DTYPE)(graph)
    assert out.scalars.shape == (graph.num_nodes, model.scalar_dim)
    assert torch.isfinite(out.scalars).all()
