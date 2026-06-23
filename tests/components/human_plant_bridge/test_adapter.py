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


import torch

from protomotions.components.human_plant_bridge.adapter import HumanPlantTorqueAdapter


class FakeJ2M:
    def __init__(self):
        self.calls = []

    def solve_torque_target(self, tau_target, q, dq):
        self.calls.append((tau_target.clone(), q.clone(), dq.clone()))
        batch = tau_target.shape[0]
        return torch.full((batch, 32), 0.25, device=tau_target.device)


class FakePlant:
    def __init__(self):
        self.num_muscles = 32
        self.calls = []

    def step(self, dof_pos, dof_vel, muscle_cmd, dt, command_mode, mask_locked):
        self.calls.append(
            (
                dof_pos.clone(),
                dof_vel.clone(),
                muscle_cmd.clone(),
                dt,
                command_mode,
                mask_locked,
            )
        )
        tau_total = torch.zeros_like(dof_pos)
        tau_total[:, [0, 3, 6, 12, 15, 18]] = 10.0
        return type("PlantOut", (), {"tau_total": tau_total, "activation": muscle_cmd})()


def test_adapter_blends_selected_humanplant_torques_only():
    cfg = HumanPlantBridgeConfig(blend_alpha=0.2)
    adapter = HumanPlantTorqueAdapter(
        cfg, j2m=FakeJ2M(), plant=FakePlant(), dof_names=None
    )
    dof_pos = torch.zeros(2, 69)
    dof_vel = torch.zeros(2, 69)
    teacher_tau = torch.ones(2, 69)

    out = adapter.compute_torque(
        dof_pos=dof_pos,
        dof_vel=dof_vel,
        teacher_torque=teacher_tau,
        dt=1.0 / 60.0,
    )

    assert out.shape == (2, 69)
    assert torch.allclose(out[:, cfg.active_dofs], torch.full((2, 6), 2.8))
    non_active = [idx for idx in range(69) if idx not in cfg.active_dofs]
    assert torch.allclose(out[:, non_active], torch.ones(2, len(non_active)))
