"""Tests for equimol.models.BackboneDenoiser, the model BackboneDiffusionTask trains.

Contract these tests assume:

    denoiser = BackboneDenoiser(backbone, time_dim=32)
    eps_hat = denoiser(graph, t)          # [N, 3] predicted noise, NOT updated positions

    - t is [num_graphs], one timestep per protein, gathered to nodes through graph.batch.
    - The timestep embedding lives in the denoiser, so its weights are in .parameters().
    - The prediction is the backbone's coordinate displacement (pos - x), which rotates with
      the structure and is unchanged by translating it.
    - The backbone sees graph.h widened by time_dim, so build it with
      in_dim = pipeline.node_dim + time_dim.
"""

from __future__ import annotations

import pytest
import torch

from equimol.backbones import build
from equimol.backbones.base import Backbone, BackboneOutput
from equimol.backbones.egnn import EGNN
from equimol.graphs.batch import GraphBatch
from equimol.models import BackboneDenoiser

pytestmark = pytest.mark.denoiser

FEATURE_DIM = 5
TIME_DIM = 8
NUM_GRAPHS = 2
NODES_PER_GRAPH = 4
NUM_NODES = NUM_GRAPHS * NODES_PER_GRAPH


def make_graph(seed: int = 0, node_mask: torch.Tensor | None = None) -> GraphBatch:
    """Two fully connected graphs of four nodes each."""
    generator = torch.Generator().manual_seed(seed)
    batch = torch.arange(NUM_GRAPHS).repeat_interleave(NODES_PER_GRAPH)
    pairs = [
        (i, j)
        for i in range(NUM_NODES)
        for j in range(NUM_NODES)
        if i != j and batch[i] == batch[j]
    ]
    return GraphBatch(
        h=torch.randn(NUM_NODES, FEATURE_DIM, generator=generator),
        x=torch.randn(NUM_NODES, 3, generator=generator),
        edge_index=torch.tensor(pairs, dtype=torch.long).T,
        batch=batch,
        num_graphs=NUM_GRAPHS,
        node_mask=node_mask,
    )


def make_denoiser(*, time_dim: int = TIME_DIM, num_layers: int = 2, seed: int = 0) -> BackboneDenoiser:
    torch.manual_seed(seed)
    backbone = EGNN(in_dim=FEATURE_DIM + time_dim, hidden_dim=16, num_layers=num_layers, message_dim=16)
    return BackboneDenoiser(backbone, time_dim=time_dim)


class Displacement(Backbone):
    """Moves every node by a fixed offset, so the displacement the denoiser reads is known."""

    symmetry = "E3"

    def __init__(self, offset: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("offset", offset)

    @property
    def scalar_dim(self) -> int:
        return 1

    @property
    def updates_positions(self) -> bool:
        return True

    def forward(self, graph: GraphBatch) -> BackboneOutput:
        return BackboneOutput(scalars=graph.h[:, :1], pos=graph.x + self.offset)


class Recorder(Backbone):
    """Keeps the node features it was handed, to see what the time conditioning appended."""

    symmetry = "E3"

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[torch.Tensor] = []

    @property
    def scalar_dim(self) -> int:
        return 1

    @property
    def updates_positions(self) -> bool:
        return True

    def forward(self, graph: GraphBatch) -> BackboneOutput:
        self.seen.append(graph.h.detach().clone())
        return BackboneOutput(scalars=graph.h[:, :1], pos=graph.x)


class PositionLess(Backbone):
    """A backbone that leaves pos as None, e.g. an EGNN with update_coords off."""

    symmetry = "E3"

    @property
    def scalar_dim(self) -> int:
        return 1

    @property
    def updates_positions(self) -> bool:
        return False

    def forward(self, graph: GraphBatch) -> BackboneOutput:
        return BackboneOutput(scalars=graph.h[:, :1], pos=None)


# ----- what it returns ------------------------------------------------------------------


def test_it_returns_one_noise_vector_per_node():
    eps_hat = make_denoiser()(make_graph(), torch.zeros(NUM_GRAPHS, dtype=torch.long))

    assert isinstance(eps_hat, torch.Tensor)
    assert eps_hat.shape == (NUM_NODES, 3)
    assert bool(torch.isfinite(eps_hat).all())


def test_painn_vector_readout_is_equivariant_and_trainable():
    from dataclasses import replace

    backbone = build("painn", in_dim=FEATURE_DIM + TIME_DIM, hidden_dim=8, num_layers=2)
    denoiser = BackboneDenoiser(backbone, time_dim=TIME_DIM)
    graph = make_graph()
    timesteps = torch.tensor([3, 11])
    rotate = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    prediction = denoiser(graph, timesteps)
    rotated = denoiser(replace(graph, x=graph.x @ rotate.mT + 2), timesteps)

    assert prediction.shape == (NUM_NODES, 3)
    assert prediction.abs().sum() > 0
    torch.testing.assert_close(rotated, prediction @ rotate.mT)
    prediction.square().sum().backward()
    grad = denoiser.vector_readout.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_the_prediction_is_the_displacement_not_the_new_position():
    """BackboneOutput.pos is updated positions; reading it as eps would smuggle in x_t."""
    offset = torch.tensor([0.5, -2.0, 3.0])
    denoiser = BackboneDenoiser(Displacement(offset), time_dim=TIME_DIM)
    graph = make_graph()

    eps_hat = denoiser(graph, torch.zeros(NUM_GRAPHS, dtype=torch.long))

    assert torch.allclose(eps_hat, offset.expand(NUM_NODES, 3))
    assert not torch.allclose(eps_hat, graph.x + offset)


def test_a_backbone_that_does_not_move_nodes_predicts_no_noise():
    denoiser = BackboneDenoiser(Recorder(), time_dim=TIME_DIM)

    eps_hat = denoiser(make_graph(), torch.zeros(NUM_GRAPHS, dtype=torch.long))

    assert torch.allclose(eps_hat, torch.zeros(NUM_NODES, 3))


# ----- the timestep channel --------------------------------------------------------------


def test_the_timestep_changes_the_prediction():
    """The whole point of the channel: a denoiser must behave differently at different noise levels."""
    denoiser = make_denoiser()
    graph = make_graph()

    early = denoiser(graph, torch.zeros(NUM_GRAPHS, dtype=torch.long))
    late = denoiser(graph, torch.full((NUM_GRAPHS,), 500))

    assert not torch.allclose(early, late, atol=1e-6)


def test_the_timestep_features_are_appended_to_the_node_features():
    backbone = Recorder()
    denoiser = BackboneDenoiser(backbone, time_dim=TIME_DIM)
    graph = make_graph()

    denoiser(graph, torch.zeros(NUM_GRAPHS, dtype=torch.long))

    seen = backbone.seen[0]
    assert seen.shape == (NUM_NODES, FEATURE_DIM + TIME_DIM)
    assert torch.equal(seen[:, :FEATURE_DIM], graph.h)  # the graph's own features, untouched


def test_every_node_of_a_protein_is_told_the_same_timestep():
    """All 4R atoms sit at one noise level; a per-node level is a state no sampler produces."""
    backbone = Recorder()
    denoiser = BackboneDenoiser(backbone, time_dim=TIME_DIM)

    denoiser(make_graph(), torch.tensor([3, 17]))

    appended = backbone.seen[0][:, FEATURE_DIM:]
    first, second = appended[:NODES_PER_GRAPH], appended[NODES_PER_GRAPH:]
    assert torch.equal(first, first[:1].expand_as(first))
    assert torch.equal(second, second[:1].expand_as(second))
    assert not torch.allclose(first[0], second[0])  # different t, different features


def test_two_graphs_at_the_same_timestep_get_the_same_features():
    backbone = Recorder()
    denoiser = BackboneDenoiser(backbone, time_dim=TIME_DIM)

    denoiser(make_graph(), torch.tensor([9, 9]))

    appended = backbone.seen[0][:, FEATURE_DIM:]
    assert torch.allclose(appended[0], appended[NODES_PER_GRAPH])


def test_the_timestep_embedding_is_part_of_the_model():
    """In a featurizer its weights would sit outside the optimizer and the checkpoint."""
    denoiser = make_denoiser()

    names = [name for name, _ in denoiser.named_parameters()]

    assert any(name.startswith("time_embedding") for name in names)
    assert any(key.startswith("time_embedding") for key in denoiser.state_dict())


def test_the_timestep_embedding_is_trained_by_the_gradient():
    denoiser = make_denoiser()

    eps_hat = denoiser(make_graph(), torch.full((NUM_GRAPHS,), 7))
    eps_hat.square().sum().backward()

    time_grads = [p.grad for p in denoiser.time_embedding.parameters()]
    assert all(grad is not None for grad in time_grads)
    assert any(bool((grad.abs() > 0).any()) for grad in time_grads)
    assert any(p.grad is not None for p in denoiser.backbone.parameters())


@pytest.mark.parametrize("t", [torch.zeros(NUM_GRAPHS + 1, dtype=torch.long), torch.zeros(1, dtype=torch.long)])
def test_it_rejects_a_timestep_that_is_not_one_per_graph(t):
    with pytest.raises(ValueError, match="one timestep per graph"):
        make_denoiser()(make_graph(), t)


def test_it_rejects_a_timestep_of_the_wrong_rank():
    with pytest.raises(ValueError, match=r"t with shape"):
        make_denoiser()(make_graph(), torch.zeros(NUM_GRAPHS, 1, dtype=torch.long))


# ----- symmetry --------------------------------------------------------------------------


def _rotation(angle: float = 0.7) -> torch.Tensor:
    c, s = torch.cos(torch.tensor(angle)), torch.sin(torch.tensor(angle))
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_the_predicted_noise_rotates_with_the_structure():
    """eps is a coordinate-space quantity, so the prediction must be equivariant."""
    denoiser = make_denoiser()
    graph = make_graph()
    t = torch.full((NUM_GRAPHS,), 11)
    rotation = _rotation()

    from dataclasses import replace

    plain = denoiser(graph, t)
    rotated = denoiser(replace(graph, x=graph.x @ rotation.T), t)

    assert torch.allclose(rotated, plain @ rotation.T, atol=1e-5)


def test_the_predicted_noise_ignores_a_translation():
    """The forward process adds noise to centred coordinates, so eps carries no translation."""
    denoiser = make_denoiser()
    graph = make_graph()
    t = torch.full((NUM_GRAPHS,), 11)

    from dataclasses import replace

    plain = denoiser(graph, t)
    shifted = denoiser(replace(graph, x=graph.x + torch.tensor([10.0, -4.0, 2.5])), t)

    assert torch.allclose(shifted, plain, atol=1e-5)


# ----- construction ------------------------------------------------------------------------


def test_it_refuses_a_backbone_that_does_not_update_positions():
    """There would be no displacement to read a prediction from."""
    with pytest.raises(ValueError, match="update positions"):
        BackboneDenoiser(PositionLess(), time_dim=TIME_DIM)


def test_an_egnn_with_coordinate_updates_off_is_refused():
    backbone = EGNN(in_dim=FEATURE_DIM + TIME_DIM, hidden_dim=16, num_layers=1, update_coords=False)

    with pytest.raises(ValueError, match="update positions"):
        BackboneDenoiser(backbone, time_dim=TIME_DIM)


@pytest.mark.parametrize("time_dim", [0, -4])
def test_it_refuses_a_non_positive_time_dim(time_dim):
    with pytest.raises(ValueError, match="time_dim"):
        BackboneDenoiser(Recorder(), time_dim=time_dim)


def test_the_backbone_must_be_built_with_room_for_the_timestep():
    """A backbone sized for the bare features cannot take the widened h."""
    backbone = EGNN(in_dim=FEATURE_DIM, hidden_dim=16, num_layers=1)
    denoiser = BackboneDenoiser(backbone, time_dim=TIME_DIM)

    with pytest.raises(RuntimeError):
        denoiser(make_graph(), torch.zeros(NUM_GRAPHS, dtype=torch.long))


def test_it_carries_a_node_mask_through_to_the_backbone():
    mask = torch.ones(NUM_NODES, dtype=torch.bool)
    mask[3] = False
    backbone = Recorder()
    denoiser = BackboneDenoiser(backbone, time_dim=TIME_DIM)

    eps_hat = denoiser(make_graph(node_mask=mask), torch.zeros(NUM_GRAPHS, dtype=torch.long))

    assert eps_hat.shape == (NUM_NODES, 3)


# ----- the task it plugs into ----------------------------------------------------------------


def test_the_task_can_train_it_end_to_end():
    """The loss must reach both the backbone's and the timestep embedding's weights."""
    from equimol.diffusion import cosine_beta_schedule
    from equimol.pipeline import DistanceRBF, GraphPipeline, KNNBuilder, ResidueTypeOneHot
    from equimol.structure import ATOM_NAMES, Structure, StructureBatch
    from equimol.tasks import BackboneDiffusionTask

    def protein(residues: int) -> Structure:
        atoms = residues * 4
        codes = torch.tensor([ATOM_NAMES.index(name) for name in ("N", "CA", "C", "O")])
        return Structure(
            pos=3.0 * torch.randn(atoms, 3),
            z=torch.tensor([7, 6, 6, 8]).repeat(residues),
            atom_name=codes.repeat(residues),
            residue_index=torch.arange(residues).repeat_interleave(4),
            residue_type=torch.zeros(atoms, dtype=torch.long),
            chain_id=torch.zeros(atoms, dtype=torch.long),
            node_mask=torch.ones(atoms, dtype=torch.bool),
        )

    torch.manual_seed(0)
    batch = StructureBatch.from_structures([protein(4), protein(3)])
    pipeline = GraphPipeline(
        builder=KNNBuilder(k=4),
        node_featurizers=[ResidueTypeOneHot()],
        edge_featurizers=[DistanceRBF(num_basis=6, cutoff=10.0)],
    )
    backbone = EGNN(
        in_dim=pipeline.node_dim + TIME_DIM,
        edge_dim=pipeline.edge_dim,
        hidden_dim=16,
        num_layers=2,
        message_dim=16,
    )
    denoiser = BackboneDenoiser(backbone, time_dim=TIME_DIM)
    task = BackboneDiffusionTask(pipeline, cosine_beta_schedule(50))

    loss = task.loss(denoiser, batch)
    loss.backward()

    assert loss.requires_grad and torch.isfinite(loss)
    assert any(p.grad is not None and bool((p.grad.abs() > 0).any()) for p in denoiser.time_embedding.parameters())
    assert any(p.grad is not None and bool((p.grad.abs() > 0).any()) for p in backbone.parameters())


# ----- placeholder atoms must not reach the real ones ----------------------------------------


def _protein(residues: int, absent: set[int], seed: int = 0):
    """A protein whose `absent` atom rows are placeholders at the origin."""
    from equimol.structure import ATOM_NAMES, Structure

    generator = torch.Generator().manual_seed(seed)
    atoms = residues * 4
    pos = 6.0 * torch.randn(atoms, 3, generator=generator)
    mask = torch.ones(atoms, dtype=torch.bool)
    for row in absent:
        mask[row] = False
        pos[row] = 0.0
    codes = torch.tensor([ATOM_NAMES.index(name) for name in ("N", "CA", "C", "O")])
    return Structure(
        pos=pos,
        z=torch.tensor([7, 6, 6, 8]).repeat(residues),
        atom_name=codes.repeat(residues),
        residue_index=torch.arange(residues).repeat_interleave(4),
        residue_type=torch.zeros(atoms, dtype=torch.long),
        chain_id=torch.zeros(atoms, dtype=torch.long),
        node_mask=mask,
    )


def test_a_placeholder_coordinate_cannot_change_a_real_atom_s_prediction():
    """The whole point of node_mask reaching the graph: the loss masks absent atoms, but before
    this the message passing still let their origin placeholder pull on real neighbours."""
    from dataclasses import replace

    from equimol.pipeline import DistanceRBF, GraphPipeline, KNNBuilder, ResidueTypeOneHot
    from equimol.structure import StructureBatch

    torch.manual_seed(0)
    absent = {5, 9, 22}
    structure = _protein(8, absent)
    batch = StructureBatch.from_structures([structure])

    pipeline = GraphPipeline(
        builder=KNNBuilder(k=6),
        node_featurizers=[ResidueTypeOneHot()],
        edge_featurizers=[DistanceRBF(num_basis=6, cutoff=12.0)],
    )
    backbone = EGNN(
        in_dim=pipeline.node_dim + TIME_DIM, edge_dim=pipeline.edge_dim, hidden_dim=16, num_layers=3
    )
    denoiser = BackboneDenoiser(backbone, time_dim=TIME_DIM)
    t = torch.tensor([7])

    here = denoiser(pipeline(batch), t)

    # Fling every placeholder far away; nothing a real atom sees may change.
    moved = structure.pos.clone()
    for row in absent:
        moved[row] = torch.tensor([250.0, -130.0, 71.0])
    there = denoiser(pipeline(replace(batch, pos=moved)), t)

    present = structure.node_mask
    assert torch.allclose(here[present], there[present], atol=1e-6)


def test_a_placeholder_atom_receives_no_update_of_its_own():
    from equimol.pipeline import DistanceRBF, GraphPipeline, KNNBuilder, ResidueTypeOneHot
    from equimol.structure import StructureBatch

    torch.manual_seed(0)
    absent = {5, 9}
    batch = StructureBatch.from_structures([_protein(6, absent)])
    pipeline = GraphPipeline(
        builder=KNNBuilder(k=4),
        node_featurizers=[ResidueTypeOneHot()],
        edge_featurizers=[DistanceRBF(num_basis=6, cutoff=12.0)],
    )
    denoiser = BackboneDenoiser(
        EGNN(in_dim=pipeline.node_dim + TIME_DIM, edge_dim=pipeline.edge_dim, hidden_dim=16, num_layers=3),
        time_dim=TIME_DIM,
    )

    eps_hat = denoiser(pipeline(batch), torch.tensor([3]))

    for row in absent:
        assert torch.allclose(eps_hat[row], torch.zeros(3), atol=1e-7)
