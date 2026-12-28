import pytest
import torch

from equimol.backbones.painn2 import PaiNN2, PaiNN2Block, stf, stf_outer
from equimol.graphs.batch import GraphBatch

pytestmark = pytest.mark.backbones


def _graph(positions: torch.Tensor, seed: int = 0, edge_dim: int = 5, neighbours: int = 8) -> GraphBatch:
    """A fixed random graph on ``positions``, so only the geometry varies between calls."""
    generator = torch.Generator().manual_seed(seed)
    num_nodes = positions.shape[0]
    source = torch.randint(0, num_nodes, (num_nodes * neighbours,), generator=generator)
    destination = torch.arange(num_nodes).repeat_interleave(neighbours)
    return GraphBatch(
        h=torch.randn(num_nodes, 7, generator=generator),
        x=positions,
        edge_index=torch.stack((source, destination)),
        edge_attr=torch.randn(num_nodes * neighbours, edge_dim, generator=generator),
        batch=torch.zeros(num_nodes, dtype=torch.long),
        num_graphs=1,
    )


def _rotation() -> torch.Tensor:
    matrix, _ = torch.linalg.qr(torch.randn(3, 3))
    return matrix * torch.det(matrix).sign()


def _states(model: PaiNN2, graph: GraphBatch) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Run the layers by hand and keep (s, v, Q) after each one."""
    scalars = model.input_projection(graph.h)
    vectors = scalars.new_zeros((*scalars.shape, 3))
    tensors = scalars.new_zeros((scalars.shape[0], model.tensor_dim, 3, 3))
    edge_index = graph.edge_index.long()
    source, destination = edge_index
    relative = graph.x[source] - graph.x[destination]
    distance = torch.linalg.vector_norm(relative, dim=-1, keepdim=True)
    direction = relative / torch.where(distance > 0, distance, 1.0)
    features = torch.cat((distance, graph.edge_attr), dim=-1)
    out = []
    for layer in model.layers:
        scalars, vectors, tensors = layer(scalars, vectors, tensors, edge_index, direction, features)
        out.append((scalars, vectors, tensors))
    return out


def test_stf_is_symmetric_traceless_and_idempotent():
    torch.manual_seed(0)
    matrix = torch.randn(4, 3, 3)
    projected = stf(matrix)

    torch.testing.assert_close(projected, projected.mT)
    torch.testing.assert_close(
        projected.diagonal(dim1=-2, dim2=-1).sum(dim=-1), torch.zeros(4), atol=1e-6, rtol=0,
    )
    # A projection, so applying it twice changes nothing.
    torch.testing.assert_close(stf(projected), projected)


def test_stf_outer_subtracts_the_full_trace_not_a_fraction_of_it():
    """STF(u (x) v) removes (u.v) I/3; removing a different share leaves a trace behind."""
    torch.manual_seed(0)
    left, right = torch.randn(6, 3), torch.randn(6, 3)
    projected = stf_outer(left, right)

    trace = projected.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    torch.testing.assert_close(trace, torch.zeros(6), atol=1e-6, rtol=0)
    # Pin the value too: a symmetrisation that forgot the trace term would still be
    # symmetric, and a trace near zero alone does not say the rest is right.
    expected = (torch.einsum("ni,nj->nij", left, right) + torch.einsum("ni,nj->nij", right, left)) / 2
    expected = expected - (left * right).sum(-1)[:, None, None] * torch.eye(3) / 3
    torch.testing.assert_close(projected, expected)


def test_stf_outer_is_equivariant():
    """STF(Ru (x) Rv) = R STF(u (x) v) R^T, which is what makes Q a rank-2 feature."""
    torch.manual_seed(0)
    left, right = torch.randn(5, 3), torch.randn(5, 3)
    rotation = _rotation()

    turned = stf_outer(left @ rotation.mT, right @ rotation.mT)
    straight = rotation @ stf_outer(left, right) @ rotation.mT
    torch.testing.assert_close(turned, straight, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("seed", [0, 1])
def test_painn2_is_equivariant_under_rotation_translation_and_inversion(seed):
    torch.manual_seed(seed)
    positions = torch.randn(24, 3) * 0.4
    model = PaiNN2(in_dim=7, edge_dim=5, hidden_dim=16, num_layers=3).eval()
    rotation = _rotation()

    with torch.no_grad():
        base = model(_graph(positions)).vectors
        turned = model(_graph(positions @ rotation.mT)).vectors
        shifted = model(_graph(positions + torch.tensor([1.5, -2.0, 0.5]))).vectors
        flipped = model(_graph(-positions)).vectors

    torch.testing.assert_close(turned, base @ rotation.mT, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(shifted, base, atol=1e-5, rtol=1e-4)
    # Vectors are odd and the tensor even, so inversion flips the output exactly.
    torch.testing.assert_close(flipped, -base, atol=1e-5, rtol=1e-4)


def test_painn2_scalars_are_invariant():
    torch.manual_seed(0)
    positions = torch.randn(24, 3) * 0.4
    model = PaiNN2(in_dim=7, edge_dim=5, hidden_dim=16, num_layers=3).eval()
    rotation = _rotation()

    with torch.no_grad():
        base = model(_graph(positions)).scalars
        turned = model(_graph(positions @ rotation.mT)).scalars
        flipped = model(_graph(-positions)).scalars

    torch.testing.assert_close(turned, base, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(flipped, base, atol=1e-5, rtol=1e-4)


def test_the_rank_two_state_stays_symmetric_and_traceless_at_every_depth():
    """Q is only a rank-2 irrep while it carries no trace and no antisymmetric part."""
    torch.manual_seed(0)
    model = PaiNN2(in_dim=7, edge_dim=5, hidden_dim=16, num_layers=4)
    graph = _graph(torch.randn(20, 3) * 0.4)

    with torch.no_grad():
        for depth, (_, _, tensors) in enumerate(_states(model, graph)):
            assert (tensors - tensors.mT).abs().max() < 1e-6, f"asymmetric at layer {depth}"
            trace = tensors.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            assert trace.abs().max() < 1e-5, f"non-zero trace at layer {depth}"


def test_the_rank_two_state_is_populated_and_grows_with_depth():
    """A pathway that exists on paper but is identically zero would pass every other test."""
    torch.manual_seed(0)
    model = PaiNN2(in_dim=7, edge_dim=5, hidden_dim=16, num_layers=4)
    graph = _graph(torch.randn(20, 3) * 0.4)

    with torch.no_grad():
        magnitudes = [tensors.pow(2).mean().sqrt().item() for _, _, tensors in _states(model, graph)]

    assert magnitudes[0] > 0
    assert magnitudes[-1] > magnitudes[0]


def test_the_rank_two_state_changes_the_prediction():
    """Rank 2 reaches the output only through Q n and A w; ablating both must be visible."""
    torch.manual_seed(0)
    model = PaiNN2(in_dim=7, edge_dim=5, hidden_dim=16, num_layers=3).eval()
    graph = _graph(torch.randn(20, 3) * 0.4)

    with torch.no_grad():
        reference = model(graph).vectors
        saved = [(block.channel_Uq.weight.clone(), block.channel_Vq.weight.clone()) for block in model.layers]
        for block in model.layers:
            block.channel_Uq.weight.zero_()
            block.channel_Vq.weight.zero_()
        ablated = model(graph).vectors
        for block, (u_weight, v_weight) in zip(model.layers, saved):
            block.channel_Uq.weight.copy_(u_weight)
            block.channel_Vq.weight.copy_(v_weight)
        restored = model(graph).vectors

    assert not torch.allclose(reference, ablated, atol=1e-6)
    torch.testing.assert_close(reference, restored)


def test_rank_two_reaches_the_vectors_through_both_of_its_routes():
    """Q n in the message and A w in the mix, isolated by negating Q.

    Every invariant the gates are built from is even in Q -- ||B||_F and A : B both
    square it -- so Q and -Q produce identical gates, and only the terms linear in Q
    change sign. Their sum therefore keeps the Q-free part and cancels the rest, which
    is zero exactly when the route is missing. Ablating the channel mixings instead
    would not show this: zeroing them also zeroes ||B||_F, which moves the output
    through the scalars whether or not rank 2 ever reaches a vector.
    """
    torch.manual_seed(0)
    block = PaiNN2Block(hidden_dim=8, edge_dim=5, tensor_dim=2)
    scalars = torch.randn(6, 8)
    vectors = torch.randn(6, 8, 3)
    tensors = stf(torch.randn(6, 2, 3, 3))
    edge_index = torch.stack((torch.tensor([0, 1, 2, 3]), torch.tensor([1, 2, 3, 4])))
    direction = torch.nn.functional.normalize(torch.randn(4, 3), dim=-1)
    features = torch.randn(4, 6)

    with torch.no_grad():
        forward = block.message(scalars, vectors, tensors, edge_index, direction, features)[1]
        backward = block.message(scalars, vectors, -tensors, edge_index, direction, features)[1]
        mixed = block.mix(scalars, vectors, tensors)[1]
        mixed_flipped = block.mix(scalars, vectors, -tensors)[1]

    # Half the sum is the Q-free part, so the difference from it is the Q n term.
    assert (forward - (forward + backward) / 2).abs().max() > 1e-6
    assert (mixed - (mixed + mixed_flipped) / 2).abs().max() > 1e-6


@pytest.mark.parametrize("mixing", ["channel_Vv", "channel_Vq"])
def test_the_contractions_use_both_of_their_mixings(mixing):
    """u . w and A : B, not u . u and A : A.

    Negating the second mixing flips its contraction while leaving the norm the gates
    read -- ||w|| or ||B||_F -- untouched, since both are even. So the scalar update
    moves only if the contraction really pairs two different mixings.
    """
    torch.manual_seed(0)
    block = PaiNN2Block(hidden_dim=8, edge_dim=5, tensor_dim=2)
    scalars = torch.randn(6, 8)
    vectors = torch.randn(6, 8, 3)
    tensors = stf(torch.randn(6, 2, 3, 3))

    with torch.no_grad():
        straight = block.mix(scalars, vectors, tensors)[0]
        getattr(block, mixing).weight.neg_()
        flipped = block.mix(scalars, vectors, tensors)[0]

    assert (straight - flipped).abs().max() > 1e-6


def test_forward_feeds_the_layers_unit_directions_and_the_distance():
    """Reproduce the whole forward for one layer, so the wiring is pinned end to end."""
    torch.manual_seed(0)
    model = PaiNN2(in_dim=7, edge_dim=5, hidden_dim=8, num_layers=1).eval()
    positions = torch.tensor([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, -1.5, 0.0]])
    graph = GraphBatch(
        h=torch.randn(3, 7),
        x=positions,
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]),
        edge_attr=torch.randn(3, 5),
        batch=torch.zeros(3, dtype=torch.long),
        num_graphs=1,
    )

    source, destination = graph.edge_index
    relative = positions[source] - positions[destination]
    distance = torch.linalg.vector_norm(relative, dim=-1, keepdim=True)
    direction = relative / distance
    torch.testing.assert_close(torch.linalg.vector_norm(direction, dim=-1), torch.ones(3))

    scalars = model.input_projection(graph.h)
    with torch.no_grad():
        expected = model.layers[0](
            scalars,
            scalars.new_zeros((*scalars.shape, 3)),
            scalars.new_zeros((scalars.shape[0], model.tensor_dim, 3, 3)),
            graph.edge_index,
            direction,
            torch.cat((distance, graph.edge_attr), dim=-1),
        )
        output = model(graph)

    torch.testing.assert_close(output.scalars, expected[0])
    torch.testing.assert_close(output.vectors, expected[1])


def test_gradients_reach_every_parameter_except_three_at_the_boundaries():
    """Only the first and last layers hold unreachable weights, for structural reasons.

    v and Q are both exactly zero entering the first layer's message, so the two
    projections that read them there have nothing to differentiate. And Q is discarded
    after the last layer, so the projection feeding only its update is likewise idle.
    Everything in between must train, which is what this pins: a narrowing or widening
    matrix that silently never learns would otherwise look like a working pathway.
    """
    torch.manual_seed(0)
    depth = 4
    model = PaiNN2(in_dim=7, edge_dim=5, hidden_dim=16, num_layers=depth, tensor_dim=4)
    graph = _graph(torch.randn(20, 3) * 0.4)

    output = model(graph)
    (output.vectors.pow(2).mean() + output.scalars.pow(2).mean()).backward()

    dead = {
        name for name, parameter in model.named_parameters()
        if parameter.grad is None or not torch.isfinite(parameter.grad).all() or parameter.grad.abs().max() == 0
    }
    assert dead == {
        "layers.0.message_vector_in.weight",     # narrows v, which is zero here
        "layers.0.message_tensor_out.weight",    # widens Q n, and Q is zero here
        f"layers.{depth - 1}.mix_left_in.weight",  # feeds only the discarded Q update
    }, f"unexpected set of unreachable parameters: {sorted(dead)}"


def test_nodes_with_no_incoming_edges_stay_finite():
    """Real CATH k-NN graphs contain them, and they leave v and Q at exactly zero."""
    torch.manual_seed(0)
    source = torch.tensor([1, 2, 3, 4, 5, 0, 0])
    destination = torch.tensor([2, 3, 4, 5, 1, 1, 2])
    graph = GraphBatch(
        h=torch.randn(6, 7),
        x=torch.randn(6, 3) * 0.4,
        edge_index=torch.stack((source, destination)),
        edge_attr=torch.randn(7, 5),
        batch=torch.zeros(6, dtype=torch.long),
        num_graphs=1,
    )
    model = PaiNN2(in_dim=7, edge_dim=5, hidden_dim=16, num_layers=2)

    output = model(graph)
    assert torch.isfinite(output.vectors).all()
    output.vectors.pow(2).mean().backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)


def test_coincident_nodes_stay_finite():
    """A zero relative vector divides by one, not by zero."""
    torch.manual_seed(0)
    positions = torch.randn(12, 3) * 0.4
    positions[3] = positions[7]
    model = PaiNN2(in_dim=7, edge_dim=5, hidden_dim=16, num_layers=2)

    output = model(_graph(positions))
    assert torch.isfinite(output.vectors).all()


def test_activations_do_not_run_away_with_depth():
    """Rank 2 adds quadratic paths on top of PaiNN's; six layers must still be bounded."""
    torch.manual_seed(0)
    model = PaiNN2(in_dim=7, edge_dim=5, hidden_dim=32, num_layers=6)
    graph = _graph(torch.randn(64, 3) * 0.4)

    with torch.no_grad():
        states = _states(model, graph)

    for name, index in (("scalars", 0), ("vectors", 1), ("tensors", 2)):
        magnitudes = [state[index].pow(2).mean().sqrt().item() for state in states]
        assert all(value < 10.0 for value in magnitudes), f"{name} grew to {magnitudes}"


def test_the_block_adds_its_updates_rather_than_replacing_the_state():
    """Both stages are residual, as in PaiNN."""
    torch.manual_seed(0)
    block = PaiNN2Block(hidden_dim=8, edge_dim=5, tensor_dim=2)
    scalars = torch.randn(6, 8)
    vectors = torch.randn(6, 8, 3)
    tensors = stf(torch.randn(6, 2, 3, 3))
    edge_index = torch.stack((torch.tensor([0, 1, 2, 3]), torch.tensor([1, 2, 3, 4])))
    direction = torch.nn.functional.normalize(torch.randn(4, 3), dim=-1)
    features = torch.randn(4, 6)

    with torch.no_grad():
        output = block(scalars, vectors, tensors, edge_index, direction, features)
        message = block.message(scalars, vectors, tensors, edge_index, direction, features)
        middle = tuple(state + delta for state, delta in zip((scalars, vectors, tensors), message))
        mixed = block.mix(*middle)
        expected = tuple(state + delta for state, delta in zip(middle, mixed))

    for actual, wanted in zip(output, expected):
        torch.testing.assert_close(actual, wanted)


def test_the_gates_are_three_hidden_wide_and_four_tensor_wide():
    """Seven gates against PaiNN's three, but only three of them at the full width.

    Spending all seven at H is what made the three gate layers 72% of the parameters.
    """
    block = PaiNN2Block(hidden_dim=8, edge_dim=5, tensor_dim=2)
    gate_dim = 3 * 8 + 4 * 2

    assert block.node_message[-1].out_features == gate_dim
    assert block.edge_filter[-1].out_features == gate_dim
    assert block.update[-1].out_features == gate_dim
    # [s, ||w||, ||B||_F] -- the Frobenius norm is one per tensor channel.
    assert block.update[0].in_features == 2 * 8 + 2
    # The rank-2 channel mixings are T x T, not H x H.
    assert block.channel_Uq.weight.shape == (2, 2)
    assert block.channel_Uv.weight.shape == (8, 8)


def test_tensor_dim_defaults_to_a_quarter_of_hidden_dim():
    assert PaiNN2(in_dim=7, edge_dim=5, hidden_dim=128, num_layers=1).tensor_dim == 32
    assert PaiNN2(in_dim=7, edge_dim=5, hidden_dim=2, num_layers=1).tensor_dim == 1
    assert PaiNN2(in_dim=7, edge_dim=5, hidden_dim=16, num_layers=1, tensor_dim=7).tensor_dim == 7
    with pytest.raises(ValueError, match="tensor_dim must be positive"):
        PaiNN2(in_dim=7, edge_dim=5, hidden_dim=16, num_layers=1, tensor_dim=0)


def test_the_rank_two_state_carries_its_own_channel_count():
    model = PaiNN2(in_dim=7, edge_dim=5, hidden_dim=16, num_layers=2, tensor_dim=3)
    graph = _graph(torch.randn(12, 3) * 0.4)

    with torch.no_grad():
        scalars, vectors, tensors = _states(model, graph)[-1]

    assert scalars.shape == (12, 16)
    assert vectors.shape == (12, 16, 3)
    assert tensors.shape == (12, 3, 3, 3)


@pytest.mark.parametrize("tensor_dim", [1, 3, 16])
def test_narrowing_the_rank_two_state_keeps_it_equivariant(tensor_dim):
    """The channel mixings between the two widths touch only the channel axis."""
    torch.manual_seed(0)
    positions = torch.randn(16, 3) * 0.4
    model = PaiNN2(in_dim=7, edge_dim=5, hidden_dim=16, num_layers=3, tensor_dim=tensor_dim).eval()
    rotation = _rotation()

    with torch.no_grad():
        base = model(_graph(positions)).vectors
        turned = model(_graph(positions @ rotation.mT)).vectors
        flipped = model(_graph(-positions)).vectors

    torch.testing.assert_close(turned, base @ rotation.mT, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(flipped, -base, atol=1e-5, rtol=1e-4)
