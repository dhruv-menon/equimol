import pytest
import torch

from equimol.adapters import MoleculeAdapter

pytestmark = pytest.mark.adapter


def test_molecule_adapter_builds_minimal_molecule_contract():
    adapter = MoleculeAdapter()
    molecule = {
        "z": [6, 8, 1],
        "coordinates": [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
    }

    out = adapter(molecule)

    assert torch.equal(out.z, torch.tensor([6, 8, 1]))
    assert out.z.dtype == torch.long
    assert out.coordinates.shape == torch.Size([3, 3])
    assert out.coordinates.dtype == torch.float32
    assert out.edge_index.shape == torch.Size([2, 0])
    assert out.edge_index.dtype == torch.long
    assert out.edge_attr is None
    assert torch.equal(out.batch, torch.tensor([0, 0, 0]))


def test_molecule_adapter_preserves_provided_edges_attrs_and_batch():
    adapter = MoleculeAdapter()
    molecule = {
        "z": torch.tensor([6, 8, 1]),
        "coordinates": torch.randn(3, 3),
        "edge_index": [[0, 1, 1], [1, 0, 2]],
        "edge_attr": [1.0, 2.0, 3.0],
        "batch": [0, 0, 0],
    }

    out = adapter(molecule)

    assert torch.equal(out.edge_index, torch.tensor([[0, 1, 1], [1, 0, 2]]))
    assert out.edge_attr.shape == torch.Size([3, 1])
    assert out.edge_attr.dtype == torch.float32
    assert torch.equal(out.batch, torch.tensor([0, 0, 0]))


def test_molecule_adapter_validates_coordinate_shape():
    adapter = MoleculeAdapter()

    with pytest.raises(ValueError, match="coordinates with shape"):
        adapter({"z": [6, 8], "coordinates": torch.randn(2, 4, 3)})


def test_molecule_adapter_validates_z_shape():
    adapter = MoleculeAdapter()

    with pytest.raises(ValueError, match="Expected z"):
        adapter({"z": [[6, 8]], "coordinates": torch.randn(2, 3)})

    with pytest.raises(ValueError, match="Expected z"):
        adapter({"z": [6], "coordinates": torch.randn(2, 3)})


def test_molecule_adapter_validates_edge_index_range():
    adapter = MoleculeAdapter()

    with pytest.raises(ValueError, match="negative"):
        adapter(
            {
                "z": [6, 8],
                "coordinates": torch.randn(2, 3),
                "edge_index": [[0], [-1]],
            }
        )

    with pytest.raises(ValueError, match="num_nodes=2"):
        adapter(
            {
                "z": [6, 8],
                "coordinates": torch.randn(2, 3),
                "edge_index": [[0], [2]],
            }
        )


def test_molecule_adapter_validates_edge_attr_length():
    adapter = MoleculeAdapter()

    with pytest.raises(ValueError, match="edge_attr"):
        adapter(
            {
                "z": [6, 8],
                "coordinates": torch.randn(2, 3),
                "edge_index": [[0], [1]],
                "edge_attr": torch.randn(2, 4),
            }
        )
