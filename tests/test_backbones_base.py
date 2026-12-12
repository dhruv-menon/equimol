"""Tests for the backbone plumbing: BackboneOutput, the Backbone base class and the registry.

The per-model contract (shapes, symmetry, batching) is tested in test_backbone_conformance.py.
"""

import pytest
import torch

from equimol.backbones import SYMMETRIES, Backbone, BackboneOutput, available, build, register, registry
from equimol.graphs import GraphBatch

pytestmark = pytest.mark.backbones

N = 5


@pytest.fixture
def empty_registry(monkeypatch):
    """Isolate the global registry so test-only backbones don't leak into other tests."""
    monkeypatch.setattr(registry, "_REGISTRY", {})


def _toy_class(sym="E3"):
    class Toy(Backbone):
        symmetry = sym

        def __init__(self, in_dim: int, edge_dim: int = 0, width: int = 4) -> None:
            super().__init__()
            self.in_dim, self.edge_dim, self.width = in_dim, edge_dim, width

        @property
        def scalar_dim(self) -> int:
            return self.width

        def forward(self, graph: GraphBatch) -> BackboneOutput:
            return BackboneOutput(scalars=torch.zeros(graph.num_nodes, self.width))

    return Toy


# --- BackboneOutput -----------------------------------------------------------------------------


def test_output_accepts_all_fields():
    out = BackboneOutput(
        scalars=torch.randn(N, 8),
        vectors=torch.randn(N, 4, 3),
        pos=torch.randn(N, 3),
        irreps=torch.randn(N, 20),
    )
    assert out.num_nodes == N


def test_output_optional_fields_default_to_none():
    out = BackboneOutput(scalars=torch.randn(N, 8))
    assert out.vectors is None and out.pos is None and out.irreps is None


def test_output_accepts_an_empty_graph():
    assert BackboneOutput(scalars=torch.zeros(0, 8), vectors=torch.zeros(0, 2, 3)).num_nodes == 0


def test_output_is_frozen():
    out = BackboneOutput(scalars=torch.randn(N, 8))
    with pytest.raises(AttributeError):
        out.pos = torch.randn(N, 3)


@pytest.mark.parametrize(
    "fields",
    [
        {"scalars": torch.tensor(1.0)},
        {"scalars": torch.randn(N)},
        {"scalars": torch.randn(N, 2, 2)},
        {"scalars": torch.ones(N, 8, dtype=torch.long)},
        {"vectors": torch.randn(N - 1, 4, 3)},
        {"vectors": torch.randn(N, 4, 2)},
        {"vectors": torch.randn(N, 3)},
        {"vectors": torch.ones(N, 4, 3, dtype=torch.long)},
        {"pos": torch.randn(N + 1, 3)},
        {"pos": torch.randn(N, 2)},
        {"pos": torch.randn(N, 1, 3)},
        {"pos": torch.ones(N, 3, dtype=torch.long)},
        {"irreps": torch.randn(N - 1, 20)},
        {"irreps": torch.randn(N, 4, 5)},
        {"irreps": torch.ones(N, 20, dtype=torch.int32)},
    ],
    ids=lambda f: next(iter(f)),
)
def test_output_rejects_bad_fields(fields):
    with pytest.raises(ValueError):
        BackboneOutput(**{"scalars": torch.randn(N, 8), **fields})


# --- Backbone base class ------------------------------------------------------------------------


def test_backbone_capability_defaults():
    model = _toy_class()(in_dim=3)
    assert model.scalar_dim == 4
    assert model.vector_dim == 0
    assert model.updates_positions is False
    assert model.irreps_out is None


@pytest.mark.parametrize("symmetry", SYMMETRIES)
def test_backbone_accepts_valid_symmetry(symmetry):
    assert _toy_class(symmetry)(in_dim=3).symmetry == symmetry


@pytest.mark.parametrize("symmetry", [None, "E(3)", "e3", "SO3"])
def test_concrete_backbone_needs_valid_symmetry(symmetry):
    body = {
        "scalar_dim": property(lambda self: 1),
        "forward": lambda self, graph: None,
    }
    if symmetry is not None:
        body["symmetry"] = symmetry
    with pytest.raises(TypeError, match="symmetry"):
        type("Bad", (Backbone,), body)


def test_abstract_subclass_needs_no_symmetry():
    class Intermediate(Backbone):
        pass

    with pytest.raises(TypeError):
        Intermediate()  # still abstract


def test_subclass_inherits_symmetry():
    parent = _toy_class("SE3")

    class Child(parent):
        pass

    assert Child.symmetry == "SE3"


def test_backbone_is_an_nn_module():
    assert isinstance(_toy_class()(in_dim=3), torch.nn.Module)


# --- registry -----------------------------------------------------------------------------------


def test_register_returns_the_class_unchanged(empty_registry):
    cls = _toy_class()
    assert register("toy")(cls) is cls


def test_register_with_decorator_syntax(empty_registry):
    @register("toy")
    class Toy(_toy_class()):
        pass

    assert available() == ["toy"]
    assert isinstance(build("toy", in_dim=3), Toy)


def test_build_passes_config(empty_registry):
    register("toy")(_toy_class())
    model = build("toy", in_dim=3, edge_dim=2, width=7)
    assert (model.in_dim, model.edge_dim, model.scalar_dim) == (3, 2, 7)


def test_build_returns_a_new_instance_each_time(empty_registry):
    register("toy")(_toy_class())
    assert build("toy", in_dim=3) is not build("toy", in_dim=3)


def test_available_is_sorted(empty_registry):
    for name in ["c", "a", "b"]:
        register(name)(_toy_class())
    assert available() == ["a", "b", "c"]


def test_available_returns_a_copy(empty_registry):
    register("toy")(_toy_class())
    available().append("fake")
    assert available() == ["toy"]


def test_register_rejects_duplicate_names(empty_registry):
    register("toy")(_toy_class())
    with pytest.raises(ValueError, match="already registered"):
        register("toy")(_toy_class())


def test_one_class_under_two_names_is_allowed(empty_registry):
    cls = _toy_class()
    register("a")(cls)
    register("b")(cls)
    assert available() == ["a", "b"]


@pytest.mark.parametrize("thing", [lambda: None, int, "egnn", 3])
def test_register_rejects_non_backbones(empty_registry, thing):
    with pytest.raises(TypeError):
        register("x")(thing)
    assert available() == []


def test_register_rejects_abstract_backbones(empty_registry):
    class Intermediate(Backbone):
        pass

    with pytest.raises(TypeError, match="abstract"):
        register("x")(Intermediate)
    assert available() == []


def test_build_unknown_name_lists_available(empty_registry):
    register("egnn")(_toy_class())
    with pytest.raises(ValueError, match="egnn"):
        build("egn", in_dim=3)


def test_registry_fixture_isolates_tests(empty_registry):
    assert available() == []
