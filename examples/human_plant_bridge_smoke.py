import torch

from protomotions.components.human_plant_bridge.adapter import HumanPlantTorqueAdapter
from protomotions.components.human_plant_bridge.config import HumanPlantBridgeConfig
from protomotions.components.human_plant_bridge.dof_mapping import expected_smpl_dof_names


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    num_envs = 1
    cfg = HumanPlantBridgeConfig(blend_alpha=0.05)
    adapter = HumanPlantTorqueAdapter(
        cfg,
        dof_names=expected_smpl_dof_names(),
        device=device,
        num_envs=num_envs,
    )

    dof_pos = torch.zeros(num_envs, 69, device=device)
    dof_vel = torch.zeros(num_envs, 69, device=device)
    teacher_torque = torch.zeros(num_envs, 69, device=device)
    teacher_torque[:, cfg.active_dofs] = torch.tensor(
        [10.0, -5.0, 15.0, 10.0, -5.0, 15.0],
        device=device,
    )

    out = adapter.compute_torque(
        dof_pos=dof_pos,
        dof_vel=dof_vel,
        teacher_torque=teacher_torque,
        dt=1.0 / 60.0,
    )
    print("device", device)
    print("out_shape", tuple(out.shape))
    print("finite", bool(torch.isfinite(out).all().item()))
    print("active_tau", out[:, cfg.active_dofs].detach().cpu().tolist())


if __name__ == "__main__":
    main()
