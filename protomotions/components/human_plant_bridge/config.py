from __future__ import annotations

from dataclasses import dataclass, field

from protomotions.components.human_plant_bridge.dof_mapping import SAGITTAL_6DOF


@dataclass
class HumanPlantBridgeConfig:
    human_model_root: str = "/home/gunhee/workspace/Human_Model_ver1.0"
    muscle_config: str = (
        "/home/gunhee/workspace/Human_Model_ver1.0/config/muscle_definitions.yaml"
    )
    profile_config: str = (
        "/home/gunhee/workspace/Human_Model_ver1.0/config/healthy_baseline.yaml"
    )
    control_mode: str = "direct_torque"
    active_dofs: list[int] = field(default_factory=lambda: list(SAGITTAL_6DOF))
    blend_alpha: float = 0.05
    mask_locked: bool = True
    command_mode: str = "activation"
