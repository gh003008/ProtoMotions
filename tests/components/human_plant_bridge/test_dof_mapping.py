import pytest

from protomotions.components.human_plant_bridge.dof_mapping import (
    SAGITTAL_6DOF,
    assert_human_model_smpl_order,
    expected_smpl_dof_names,
    labels_for_indices,
)


def test_expected_smpl_dof_names_has_69_entries():
    names = expected_smpl_dof_names()
    assert len(names) == 69
    assert names[:9] == [
        "L_Hip_x",
        "L_Hip_y",
        "L_Hip_z",
        "L_Knee_x",
        "L_Knee_y",
        "L_Knee_z",
        "L_Ankle_x",
        "L_Ankle_y",
        "L_Ankle_z",
    ]


def test_sagittal_6dof_labels_are_stable():
    names = expected_smpl_dof_names()
    assert SAGITTAL_6DOF == [0, 3, 6, 12, 15, 18]
    assert labels_for_indices(names, SAGITTAL_6DOF) == [
        "L_Hip_x",
        "L_Knee_x",
        "L_Ankle_x",
        "R_Hip_x",
        "R_Knee_x",
        "R_Ankle_x",
    ]


def test_assert_human_model_smpl_order_rejects_mismatch():
    names = expected_smpl_dof_names()
    bad = list(names)
    bad[0], bad[1] = bad[1], bad[0]
    with pytest.raises(ValueError, match="SMPL DOF order mismatch"):
        assert_human_model_smpl_order(bad)
