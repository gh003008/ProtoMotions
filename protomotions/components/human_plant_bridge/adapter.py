from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Sequence

import torch

from protomotions.components.human_plant_bridge.config import HumanPlantBridgeConfig
from protomotions.components.human_plant_bridge.dof_mapping import (
    assert_human_model_smpl_order,
)


class HumanPlantTorqueAdapter:
    def __init__(
        self,
        config: HumanPlantBridgeConfig,
        j2m=None,
        plant=None,
        dof_names: Optional[Sequence[str]] = None,
        device: Optional[torch.device] = None,
        num_envs: Optional[int] = None,
    ):
        self.config = config
        self.active_dofs = list(config.active_dofs)
        self.active_dofs_t: Optional[torch.Tensor] = None
        self.device = device

        if dof_names is not None:
            assert_human_model_smpl_order(dof_names)

        if j2m is not None and plant is not None:
            self.j2m = j2m
            self.plant = plant
            return

        if device is None or num_envs is None:
            raise ValueError(
                "device and num_envs are required when constructing real HumanPlant/J2M"
            )

        self._ensure_human_model_importable()
        from standard_human_model.core.human_plant import HumanPlant
        from standard_human_model.core.joint_to_muscle import ImpedanceToActivation

        self.plant = HumanPlant.from_config(
            muscle_config=config.muscle_config,
            profile_config=config.profile_config,
            num_envs=num_envs,
            device=str(device),
        )
        self.j2m = ImpedanceToActivation(
            muscle_model=self.plant.body.muscle_model,
            moment_arm=self.plant.body.moment_arm,
            ligament=self.plant.body.ligament,
            active_dof_indices=self.active_dofs,
        )

    def _ensure_human_model_importable(self) -> None:
        root = str(Path(self.config.human_model_root).resolve())
        if root not in sys.path:
            sys.path.insert(0, root)

    def compute_torque(
        self,
        dof_pos: torch.Tensor,
        dof_vel: torch.Tensor,
        teacher_torque: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        if dof_pos.shape != dof_vel.shape or dof_pos.shape != teacher_torque.shape:
            raise ValueError(
                "dof_pos, dof_vel, and teacher_torque must have identical shape; "
                f"got {tuple(dof_pos.shape)}, {tuple(dof_vel.shape)}, "
                f"{tuple(teacher_torque.shape)}"
            )
        if dof_pos.ndim != 2 or dof_pos.shape[1] != 69:
            raise ValueError(f"expected [N, 69] tensors, got {tuple(dof_pos.shape)}")

        if self.active_dofs_t is None or self.active_dofs_t.device != dof_pos.device:
            self.active_dofs_t = torch.tensor(
                self.active_dofs, dtype=torch.long, device=dof_pos.device
            )

        tau_target = teacher_torque[:, self.active_dofs_t]
        muscle_cmd = self.j2m.solve_torque_target(
            tau_target=tau_target,
            q=dof_pos,
            dq=dof_vel,
        )
        plant_out = self.plant.step(
            dof_pos=dof_pos,
            dof_vel=dof_vel,
            muscle_cmd=muscle_cmd,
            dt=dt,
            command_mode=self.config.command_mode,
            mask_locked=self.config.mask_locked,
        )

        out = teacher_torque.clone()
        alpha = float(self.config.blend_alpha)
        out[:, self.active_dofs_t] = (
            (1.0 - alpha) * teacher_torque[:, self.active_dofs_t]
            + alpha * plant_out.tau_total[:, self.active_dofs_t]
        )
        return out
