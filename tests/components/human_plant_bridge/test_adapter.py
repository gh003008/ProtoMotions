from protomotions.components.human_plant_bridge.config import HumanPlantBridgeConfig
from protomotions.components.human_plant_bridge.dof_mapping import SAGITTAL_6DOF


def test_bridge_config_defaults_to_sagittal_direct_mode():
    cfg = HumanPlantBridgeConfig()
    assert cfg.human_model_root == "/home/gunhee/workspace/Human_Model_ver1.0"
    assert cfg.control_mode == "direct_torque"
    assert cfg.active_dofs == SAGITTAL_6DOF
    assert cfg.blend_alpha == 0.05
    assert cfg.profile_config.endswith("config/healthy_baseline.yaml")
    assert cfg.muscle_config.endswith("config/muscle_definitions.yaml")
