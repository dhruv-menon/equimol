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

"""The sampler's handedness report, which the distance report cannot see."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
import torch

from equimol.structure import Structure, StructureBatch

_SCRIPT = Path(__file__).resolve().parents[1] / "examples" / "samplers" / "cath_backbone_sample.py"
_SPEC = importlib.util.spec_from_file_location("cath_backbone_sample_example", _SCRIPT)
sampler = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sampler)


def ideal_helix(num_residues: int, *, handedness: int = 1) -> torch.Tensor:
    """Backbone of an ideal alpha helix, atom-major [4R, 3], in angstroms.

    Shapes:
        - output: [4R, 3], stride 4 over (N, CA, C, O).

    Contract:
        - handedness=1 builds the right-handed helix, -1 its mirror image
          through the xy-plane. Rise 1.5 A and 100 degrees of turn per residue
          put the CA(i..i+3) dihedral in the helical range.
    """
    radius, rise, turn = 2.3, 1.5, math.radians(100.0)
    coordinates = []
    for index in range(num_residues):
        angle = turn * index
        centre = torch.tensor([
            radius * math.cos(angle), radius * math.sin(angle), handedness * rise * index,
        ])
        # Offsets keep N, C and O near the CA without disturbing the CA trace.
        for offset in ((-0.6, 0.0, 0.0), (0.0, 0.0, 0.0), (0.6, 0.0, 0.0), (0.9, 0.5, 0.0)):
            coordinates.append(centre + torch.tensor(offset))
    return torch.stack(coordinates)


def batch_of(coordinates: torch.Tensor, *, node_mask: torch.Tensor | None = None) -> StructureBatch:
    residues = len(coordinates) // 4
    return StructureBatch.from_structures([
        Structure(
            pos=coordinates,
            z=torch.tensor([7, 6, 6, 8]).repeat(residues),
            residue_type=torch.zeros(4 * residues, dtype=torch.long),
            residue_index=torch.arange(residues).repeat_interleave(4),
            atom_name=torch.arange(4).repeat(residues),
            chain_id=torch.zeros(4 * residues, dtype=torch.long),
            node_mask=node_mask,
        )
    ])


def test_a_right_handed_helix_reports_almost_all_positive_dihedrals():
    coordinates = ideal_helix(20)
    assert sampler.report_handedness(coordinates, batch_of(coordinates)) == pytest.approx(1.0)


def test_the_mirror_image_reports_almost_none():
    coordinates = ideal_helix(20, handedness=-1)
    assert sampler.report_handedness(coordinates, batch_of(coordinates)) == pytest.approx(0.0)


def test_the_distance_report_cannot_tell_the_two_apart():
    """The reason this metric exists: every distance is reflection invariant."""
    right, left = ideal_helix(20), ideal_helix(20, handedness=-1)
    right_geometry = sampler.report_geometry(right, batch_of(right))
    left_geometry = sampler.report_geometry(left, batch_of(left))
    assert right_geometry.keys() == left_geometry.keys()
    for name, value in right_geometry.items():
        assert value == pytest.approx(left_geometry[name], abs=1e-5)
    assert sampler.report_handedness(right, batch_of(right)) != pytest.approx(
        sampler.report_handedness(left, batch_of(left))
    )


def test_a_rotation_does_not_change_the_report():
    coordinates = ideal_helix(20)
    angle = torch.tensor(0.7)
    rotation = torch.tensor([
        [torch.cos(angle), -torch.sin(angle), 0.0],
        [torch.sin(angle), torch.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])
    rotated = coordinates @ rotation.T + torch.tensor([3.0, -2.0, 1.0])
    assert sampler.report_handedness(rotated, batch_of(rotated)) == pytest.approx(
        sampler.report_handedness(coordinates, batch_of(coordinates))
    )


def test_a_racemic_backbone_lands_near_a_half():
    """Half right-handed, half mirrored: what a reflection-invariant model gives."""
    half = 20
    right = ideal_helix(half)
    left = ideal_helix(half, handedness=-1) + torch.tensor([0.0, 0.0, 60.0])
    coordinates = torch.cat((right, left))
    fraction = sampler.report_handedness(coordinates, batch_of(coordinates))
    assert 0.35 < fraction < 0.65


@pytest.mark.parametrize("absent", [0, 5, 10, 19])
def test_an_absent_alpha_carbon_drops_every_window_that_touches_it(absent):
    """Each of the four endpoint checks must hold, so displace one CA and mask it."""
    coordinates = ideal_helix(20)
    node_mask = torch.ones(len(coordinates), dtype=torch.bool)
    # A CA far off the helix would wreck any window it joins, were it not excluded.
    coordinates[absent * 4 + 1] = torch.tensor([80.0, -80.0, 80.0])
    node_mask[absent * 4 + 1] = False
    assert sampler.report_handedness(coordinates, batch_of(coordinates, node_mask=node_mask)) == (
        pytest.approx(1.0)
    )


def test_windows_do_not_span_two_structures():
    """A window over the join would be neither structure's; here it reads left-handed."""
    right, left = ideal_helix(6), ideal_helix(6, handedness=-1)
    separate = StructureBatch.from_structures(
        [batch_of(right).to_structures()[0], batch_of(left).to_structures()[0]]
    )
    coordinates = torch.cat((right, left))
    assert sampler.report_handedness(coordinates, separate) == pytest.approx(0.5)
    # Reading the same coordinates as one structure admits the spanning windows.
    assert sampler.report_handedness(coordinates, batch_of(coordinates)) == pytest.approx(3 / 7)


def test_a_backbone_with_no_helical_dihedrals_reports_nan():
    straight = torch.zeros(4 * 8, 3)
    straight[:, 0] = torch.arange(4 * 8, dtype=torch.float32)
    assert math.isnan(sampler.report_handedness(straight, batch_of(straight)))


def test_too_few_residues_reports_nan():
    coordinates = ideal_helix(3)
    assert math.isnan(sampler.report_handedness(coordinates, batch_of(coordinates)))
