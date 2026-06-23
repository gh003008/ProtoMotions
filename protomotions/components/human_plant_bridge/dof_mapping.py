from __future__ import annotations

from typing import Iterable, Sequence


LOWER_JOINTS = [
    "L_Hip",
    "L_Knee",
    "L_Ankle",
    "L_Toe",
    "R_Hip",
    "R_Knee",
    "R_Ankle",
    "R_Toe",
]

UPPER_JOINTS = [
    "Torso",
    "Spine",
    "Chest",
    "Neck",
    "Head",
    "L_Thorax",
    "L_Shoulder",
    "L_Elbow",
    "L_Wrist",
    "L_Hand",
    "R_Thorax",
    "R_Shoulder",
    "R_Elbow",
    "R_Wrist",
    "R_Hand",
]

SMPL_JOINTS = LOWER_JOINTS + UPPER_JOINTS
SMPL_AXES = ["x", "y", "z"]
SAGITTAL_6DOF = [0, 3, 6, 12, 15, 18]


def expected_smpl_dof_names() -> list[str]:
    return [f"{joint}_{axis}" for joint in SMPL_JOINTS for axis in SMPL_AXES]


def labels_for_indices(dof_names: Sequence[str], indices: Iterable[int]) -> list[str]:
    return [dof_names[int(index)] for index in indices]


def assert_human_model_smpl_order(dof_names: Sequence[str]) -> None:
    expected = expected_smpl_dof_names()
    actual = list(dof_names)
    if actual != expected:
        mismatches = [
            (idx, exp, got)
            for idx, (exp, got) in enumerate(zip(expected, actual))
            if exp != got
        ]
        first = mismatches[0] if mismatches else (len(expected), "<missing>", "<extra>")
        raise ValueError(
            "SMPL DOF order mismatch: "
            f"expected {first[1]!r} at index {first[0]}, got {first[2]!r}"
        )
