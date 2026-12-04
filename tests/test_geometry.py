import torch
import pytest

from equimol.geometry import backbone_atom_index
from equimol.geometry import backbone_bond_angles
from equimol.geometry import backbone_bond_lengths
from equimol.geometry import backbone_geometry
from equimol.geometry import backbone_torsions
from equimol.geometry import bond_angle
from equimol.geometry import bond_angle_features_from_index
from equimol.geometry import bond_angles_from_index
from equimol.geometry import covalent_radii
from equimol.geometry import dihedral_angle
from equimol.geometry import dihedral_angles_from_index
from equimol.geometry import dihedral_features_from_index
from equimol.geometry import infer_covalent_bonds
from equimol.geometry import molecular_topology_from_geometry
from equimol.geometry import protein_backbone_angle_index
from equimol.geometry import protein_backbone_bond_index
from equimol.geometry import protein_backbone_topology
from equimol.geometry import protein_backbone_torsion_index
from equimol.layers import PairwiseDistance
from equimol.utils import random_rotation, rotate, translate
from equimol.graphs import backbone_atom_bond_graph, fully_connected_edges

pytestmark = pytest.mark.geometry


def test_squared_distances_are_rigid_motion_invariant():
    torch.manual_seed(0)
    x = torch.randn(6, 3)
    edge_index = fully_connected_edges(x.size(0))
    rotation = random_rotation(3)
    shift = torch.tensor([2.0, -1.0, 0.5])

    squared_distances = PairwiseDistance(squared=True)
    before = squared_distances(x, edge_index)
    after = squared_distances(translate(rotate(x, rotation), shift), edge_index)

    assert torch.allclose(before, after, atol=1e-5)


def test_bond_angle_returns_right_angle_in_radians():
    a = torch.tensor([1.0, 0.0, 0.0])
    b = torch.tensor([0.0, 0.0, 0.0])
    c = torch.tensor([0.0, 1.0, 0.0])

    angle = bond_angle(a, b, c)

    assert torch.allclose(angle, torch.tensor(torch.pi / 2), atol=1e-5)


def test_bond_angle_returns_straight_angle_in_radians():
    a = torch.tensor([1.0, 0.0, 0.0])
    b = torch.tensor([0.0, 0.0, 0.0])
    c = torch.tensor([-1.0, 0.0, 0.0])

    angle = bond_angle(a, b, c)

    assert torch.allclose(angle, torch.tensor(torch.pi), atol=1e-5)


def test_bond_angle_supports_batched_inputs():
    a = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
    )
    b = torch.zeros((2, 3))
    c = torch.tensor(
        [
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ]
    )

    angle = bond_angle(a, b, c)

    expected = torch.tensor([torch.pi / 2, torch.pi])
    assert angle.shape == torch.Size([2])
    assert torch.allclose(angle, expected, atol=1e-5)


def test_bond_angle_supports_broadcasted_center():
    a = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
    )
    b = torch.tensor([0.0, 0.0, 0.0])
    c = torch.tensor(
        [
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ]
    )

    angle = bond_angle(a, b, c)

    expected = torch.tensor([torch.pi / 2, torch.pi])
    assert angle.shape == torch.Size([2])
    assert torch.allclose(angle, expected, atol=1e-5)


def test_bond_angle_is_translation_invariant():
    a = torch.tensor([1.0, 0.0, 0.0])
    b = torch.tensor([0.0, 0.0, 0.0])
    c = torch.tensor([0.0, 1.0, 0.0])
    shift = torch.tensor([2.0, -1.0, 0.5])

    before = bond_angle(a, b, c)
    after = bond_angle(a + shift, b + shift, c + shift)

    assert torch.allclose(before, after, atol=1e-5)


def test_bond_angle_is_rotation_invariant():
    a = torch.tensor([1.0, 0.0, 0.0])
    b = torch.tensor([0.0, 0.0, 0.0])
    c = torch.tensor([0.0, 1.0, 0.0])
    rotation = random_rotation(3)

    before = bond_angle(a, b, c)
    after = bond_angle(rotate(a, rotation), rotate(b, rotation), rotate(c, rotation))

    assert torch.allclose(before, after, atol=1e-5)


def test_bond_angle_validates_coordinate_dimension():
    a = torch.zeros(2)
    b = torch.zeros(2)
    c = torch.zeros(2)

    with pytest.raises(ValueError, match="coordinate dimension"):
        bond_angle(a, b, c)


def test_covalent_radii_returns_float_radii_and_rejects_unknown_atoms():
    radii = covalent_radii(torch.tensor([1, 6, 8]))

    assert radii.dtype == torch.float32
    assert torch.allclose(radii, torch.tensor([0.31, 0.76, 0.66]))

    with pytest.raises(ValueError, match="unsupported"):
        covalent_radii(torch.tensor([2]))


def test_infer_covalent_bonds_finds_directed_and_undirected_bonds():
    z = torch.tensor([8, 1, 1])
    coordinates = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.96, 0.0, 0.0],
            [-0.24, 0.93, 0.0],
        ]
    )

    directed = infer_covalent_bonds(z, coordinates, directed=True)
    undirected = infer_covalent_bonds(z, coordinates, directed=False)

    assert directed.shape == torch.Size([2, 4])
    assert undirected.shape == torch.Size([2, 2])
    assert {tuple(edge) for edge in directed.T.tolist()} == {
        (0, 1),
        (1, 0),
        (0, 2),
        (2, 0),
    }
    assert {tuple(edge) for edge in undirected.T.tolist()} == {(0, 1), (0, 2)}


def test_molecular_topology_from_geometry_builds_angle_and_torsion_indices():
    z = torch.tensor([6, 6, 6, 6])
    coordinates = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.4, 0.0, 0.0],
            [2.8, 0.0, 0.0],
            [4.2, 0.0, 0.0],
        ]
    )

    topology = molecular_topology_from_geometry(z, coordinates)

    assert topology.bond_index.shape == torch.Size([2, 6])
    assert topology.angle_index.shape[0] == 3
    assert topology.torsion_index.shape[0] == 4


def test_bond_angles_from_index_matches_direct_bond_angle():
    coordinates = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ]
    )
    angle_index = torch.tensor([[0, 0], [1, 1], [2, 3]])

    angles = bond_angles_from_index(coordinates, angle_index)
    expected = bond_angle(
        coordinates[angle_index[0]],
        coordinates[angle_index[1]],
        coordinates[angle_index[2]],
    )

    assert angles.shape == torch.Size([2])
    assert torch.allclose(angles, expected, atol=1e-5)


def test_bond_angle_features_from_index_returns_cosine_features():
    coordinates = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ]
    )
    angle_index = torch.tensor([[0, 0], [1, 1], [2, 3]])

    features = bond_angle_features_from_index(coordinates, angle_index)

    assert features.shape == torch.Size([2, 1])
    assert torch.allclose(features.squeeze(-1), torch.tensor([0.0, -1.0]), atol=1e-5)


def test_backbone_bond_lengths_return_expected_shapes_and_values():
    coordinates = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 2.0, 0.0]],
            [[2.0, 1.0, 0.0], [2.0, 2.0, 0.0], [3.0, 2.0, 0.0], [4.0, 2.0, 0.0]],
            [[4.0, 2.0, 0.0], [4.0, 3.0, 0.0], [5.0, 3.0, 0.0], [6.0, 3.0, 0.0]],
        ]
    )

    lengths = backbone_bond_lengths(coordinates)

    assert torch.allclose(lengths["n_ca"], torch.ones(3), atol=1e-5)
    assert torch.allclose(lengths["ca_c"], torch.ones(3), atol=1e-5)
    assert torch.allclose(lengths["c_o"], torch.ones(3), atol=1e-5)
    assert torch.allclose(lengths["c_n_next"], torch.ones(2), atol=1e-5)
    assert torch.allclose(
        lengths["ca_ca_next"],
        torch.tensor([torch.sqrt(torch.tensor(5.0)), torch.sqrt(torch.tensor(5.0))]),
        atol=1e-5,
    )


def test_backbone_bond_angles_return_expected_shapes_and_values():
    coordinates = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 2.0, 0.0]],
            [[2.0, 1.0, 0.0], [2.0, 2.0, 0.0], [3.0, 2.0, 0.0], [4.0, 2.0, 0.0]],
            [[4.0, 2.0, 0.0], [4.0, 3.0, 0.0], [5.0, 3.0, 0.0], [6.0, 3.0, 0.0]],
        ]
    )

    angles = backbone_bond_angles(coordinates)

    assert torch.allclose(angles["n_ca_c"], torch.full((3,), torch.pi / 2), atol=1e-5)
    assert torch.allclose(
        angles["ca_c_o"],
        torch.tensor([torch.pi, torch.pi, torch.pi]),
        atol=1e-5,
    )
    assert torch.allclose(
        angles["ca_c_n_next"],
        torch.tensor([torch.pi / 2, torch.pi]),
        atol=1e-5,
    )
    assert torch.allclose(
        angles["c_n_next_ca_next"],
        torch.full((2,), torch.pi / 2),
        atol=1e-5,
    )


def test_backbone_torsions_return_sin_cos_pairs():
    torch.manual_seed(0)
    coordinates = torch.randn(5, 4, 3)

    torsions = backbone_torsions(coordinates)

    assert torsions["phi"].shape == torch.Size([4, 2])
    assert torsions["psi"].shape == torch.Size([4, 2])
    assert torsions["omega"].shape == torch.Size([4, 2])
    for value in torsions.values():
        assert torch.allclose(torch.linalg.norm(value, dim=-1), torch.ones(4), atol=1e-5)


def test_dihedral_angles_from_index_matches_direct_dihedral():
    coordinates = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
            [2.0, 1.0, 1.0],
        ]
    )
    torsion_index = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4]])

    angles = dihedral_angles_from_index(coordinates, torsion_index)
    expected = dihedral_angle(
        coordinates[torsion_index[0]],
        coordinates[torsion_index[1]],
        coordinates[torsion_index[2]],
        coordinates[torsion_index[3]],
    )

    assert angles.shape == torch.Size([2])
    assert torch.allclose(angles, expected, atol=1e-5)


def test_dihedral_features_from_index_returns_sin_cos_pairs():
    coordinates = torch.randn(5, 3)
    torsion_index = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4]])

    features = dihedral_features_from_index(coordinates, torsion_index)

    assert features.shape == torch.Size([2, 2])
    assert torch.allclose(torch.linalg.norm(features, dim=-1), torch.ones(2), atol=1e-5)


def test_backbone_geometry_returns_expected_groups():
    coordinates = torch.randn(4, 4, 3)

    geometry = backbone_geometry(coordinates)

    assert set(geometry) == {"lengths", "angles", "torsions"}
    assert set(geometry["lengths"]) == {"n_ca", "ca_c", "c_o", "c_n_next", "ca_ca_next"}
    assert set(geometry["angles"]) == {
        "n_ca_c",
        "ca_c_o",
        "ca_c_n_next",
        "c_n_next_ca_next",
    }
    assert set(geometry["torsions"]) == {"phi", "psi", "omega"}


def test_backbone_geometry_handles_single_residue():
    coordinates = torch.randn(1, 4, 3)

    geometry = backbone_geometry(coordinates)

    assert geometry["lengths"]["n_ca"].shape == torch.Size([1])
    assert geometry["lengths"]["c_n_next"].shape == torch.Size([0])
    assert geometry["angles"]["n_ca_c"].shape == torch.Size([1])
    assert geometry["angles"]["ca_c_n_next"].shape == torch.Size([0])
    assert geometry["torsions"]["phi"].shape == torch.Size([0, 2])
    assert geometry["torsions"]["psi"].shape == torch.Size([0, 2])
    assert geometry["torsions"]["omega"].shape == torch.Size([0, 2])


def test_backbone_geometry_is_rigid_motion_invariant():
    torch.manual_seed(0)
    coordinates = torch.randn(6, 4, 3)
    rotation = random_rotation(3)
    shift = torch.tensor([2.0, -1.0, 0.5])
    transformed = translate(
        rotate(coordinates.reshape(-1, 3), rotation),
        shift,
    ).reshape_as(coordinates)

    before = backbone_geometry(coordinates)
    after = backbone_geometry(transformed)

    for group in before:
        for key in before[group]:
            assert torch.allclose(before[group][key], after[group][key], atol=1e-5)


def test_backbone_geometry_validates_coordinate_shape():
    with pytest.raises(ValueError, match="backbone coordinates"):
        backbone_bond_lengths(torch.randn(4, 3))

    with pytest.raises(ValueError, match="backbone coordinates"):
        backbone_bond_angles(torch.randn(4, 3, 3))

    with pytest.raises(ValueError, match="backbone coordinates"):
        backbone_torsions(torch.randn(4, 4, 2))


# ----- protein backbone topology -----

def _random_backbone(num_residues: int) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(num_residues, 4, 3, dtype=torch.float64)


def test_backbone_atom_index_maps_residues_to_flat_atom_ids():
    residues = torch.tensor([0, 2, 5])

    assert torch.equal(backbone_atom_index(residues, 0), torch.tensor([0, 8, 20]))
    assert torch.equal(backbone_atom_index(residues, 3), torch.tensor([3, 11, 23]))


def test_backbone_atom_index_validates_inputs():
    with pytest.raises(ValueError, match="atom_offset"):
        backbone_atom_index(torch.tensor([0]), 4)
    with pytest.raises(TypeError):
        backbone_atom_index(torch.tensor([0.0]), 1)
    with pytest.raises(ValueError, match="negative"):
        backbone_atom_index(torch.tensor([-1]), 1)


@pytest.mark.parametrize("num_residues", [0, 1, 5])
@pytest.mark.parametrize("directed", [True, False])
def test_protein_backbone_bond_index_matches_backbone_bond_graph(num_residues, directed):
    bonds = protein_backbone_bond_index(num_residues, directed=directed)
    graph = backbone_atom_bond_graph(num_residues, directed=directed)

    assert bonds.dtype == torch.long
    assert torch.equal(bonds, graph)


def test_protein_backbone_bond_index_bond_lengths_match_backbone_geometry():
    coordinates = _random_backbone(6)
    src, dst = protein_backbone_bond_index(6, directed=False)
    flat = coordinates.reshape(-1, 3)
    lengths = backbone_bond_lengths(coordinates)

    expected = torch.cat([lengths["n_ca"], lengths["ca_c"], lengths["c_o"], lengths["c_n_next"]])
    assert torch.allclose((flat[src] - flat[dst]).norm(dim=-1), expected, atol=1e-6)


@pytest.mark.parametrize("num_residues", [1, 2, 7])
def test_protein_backbone_angle_index_matches_backbone_bond_angles(num_residues):
    coordinates = _random_backbone(num_residues)
    angle_index = protein_backbone_angle_index(num_residues)
    angles = backbone_bond_angles(coordinates)

    expected = torch.cat([angles["n_ca_c"], angles["ca_c_o"], angles["ca_c_n_next"], angles["c_n_next_ca_next"]])
    assert angle_index.shape == (3, 2 * num_residues + 2 * (num_residues - 1))
    assert torch.allclose(bond_angles_from_index(coordinates.reshape(-1, 3), angle_index), expected)


@pytest.mark.parametrize("num_residues", [1, 2, 7])
def test_protein_backbone_torsion_index_matches_backbone_torsions(num_residues):
    coordinates = _random_backbone(num_residues)
    torsion_index = protein_backbone_torsion_index(num_residues)
    torsions = backbone_torsions(coordinates)

    expected = torch.cat([torsions["phi"], torsions["psi"], torsions["omega"]])
    assert torsion_index.shape == (4, 3 * (num_residues - 1))
    assert torch.allclose(dihedral_features_from_index(coordinates.reshape(-1, 3), torsion_index), expected)


def test_protein_backbone_topology_handles_empty_and_single_residue():
    empty = protein_backbone_topology(0)
    single = protein_backbone_topology(1, directed=False)

    assert empty.bond_index.shape == (2, 0)
    assert empty.angle_index.shape == (3, 0)
    assert empty.torsion_index.shape == (4, 0)
    assert single.bond_index.shape == (2, 3)
    assert single.angle_index.shape == (3, 2)
    assert single.torsion_index.shape == (4, 0)


def test_protein_backbone_topology_validates_num_residues():
    with pytest.raises(ValueError, match="non-negative"):
        protein_backbone_topology(-1)
