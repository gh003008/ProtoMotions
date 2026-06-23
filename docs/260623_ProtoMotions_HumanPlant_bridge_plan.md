# ProtoMotions HumanPlant Bridge Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Connect the existing `Human_Model_ver1.0` HumanPlant/J2M stack to ProtoMotions with the smallest safe sagittal-DOF torque-control bridge.

**Architecture:** Keep `Human_Model_ver1.0` as the source of truth for HumanPlant and J2M. Add a ProtoMotions-local adapter that reads ProtoMotions SMPL `dof_pos/dof_vel`, computes muscle activation for a selected active DOF subset, asks HumanPlant for torque, and returns a full 69-DOF torque tensor. Start with sagittal 6DOF only and keep all non-bridged DOFs on a passthrough/teacher torque path until closed-loop survival is proven.

**Tech Stack:** ProtoMotions `smpl` MJCF, `ControlType.TORQUE`, PyTorch tensors, `standard_human_model` package from `/home/gunhee/workspace/Human_Model_ver1.0`, pytest.

---

## 0. Scope And Non-Goals

This plan is intentionally narrow. The current HumanModel worktree is active and dirty, so this ProtoMotions bridge must not modify files under `/home/gunhee/workspace/Human_Model_ver1.0`.

The first usable result is not full pathological walking. The first usable result is:

```text
ProtoMotions SMPL state
  -> sagittal 6DOF direct torque J2M
  -> HumanPlant torque
  -> full 69DOF torque tensor for ProtoMotions torque control
```

Non-goals for the first pass:

- No full 14DOF replacement.
- No SCI profile compiler.
- No exo contact/interface force model.
- No large-scale RL training.
- No migration of HumanPlant source code into ProtoMotions.

## 1. Current External State

The HumanModel side already has these relevant artifacts:

- `core/human_plant.py`: reflex-free Plant boundary.
- `core/human_body.py`: full CALM/Hill/passive/coupling execution stack.
- `core/joint_to_muscle.py`: `ImpedanceToActivation.solve_torque_target(...)`.
- `docs/handoffs/260619_j2m_direct_torque_status.md`: latest direct J2M status.

The key status from the HumanModel side is:

| Target | Status |
|---|---|
| PHC human torque forward-walk teacher | Available via A87/A93/A94 lineage |
| Sagittal 6DOF direct J2M offline | Ready enough for bridge smoke |
| Full 14DOF direct J2M | Not ready; ankle inv/ev and toe are plant/moment-arm limited |
| Closed-loop J2M walking | Not solved; only initialization/render smoke exists |

Therefore ProtoMotions must start with sagittal 6DOF and explicit blend control.

## 2. Compatibility Assumptions To Verify

ProtoMotions `protomotions/data/assets/mjcf/smpl_humanoid.xml` uses 69 hinge DOFs with names like:

```text
L_Hip_x, L_Hip_y, L_Hip_z,
L_Knee_x, L_Knee_y, L_Knee_z,
L_Ankle_x, L_Ankle_y, L_Ankle_z,
...
R_Ankle_x, R_Ankle_y, R_Ankle_z
```

`Human_Model_ver1.0/core/skeleton.py` expects the same SMPL 23 joint x 3 DOF layout. This must still be asserted in code because simulator conversion maps can reorder DOFs internally.

The first active bridge DOFs are:

```python
SAGITTAL_6DOF = [0, 3, 6, 12, 15, 18]
```

These correspond to:

```text
L_Hip.x, L_Knee.x, L_Ankle.x,
R_Hip.x, R_Knee.x, R_Ankle.x
```

## 3. File Structure

Create a small, isolated package under ProtoMotions:

```text
protomotions/components/human_plant_bridge/
├── __init__.py
├── config.py
├── dof_mapping.py
└── adapter.py
```

Responsibilities:

- `config.py`: dataclass configuration for external HumanModel paths, profile files, active DOFs, blend alpha, and torque limits.
- `dof_mapping.py`: name/order assertions and selected-DOF helpers.
- `adapter.py`: runtime object that owns HumanPlant/J2M instances and returns full 69DOF torque tensors.

Add tests:

```text
tests/components/human_plant_bridge/
├── test_dof_mapping.py
└── test_adapter.py
```

Do not modify ProtoMotions simulator backends in the first task. The adapter should be testable without launching IsaacGym.

## 4. Task Plan

### Task 1: DOF Mapping Contract

**Files:**
- Create: `protomotions/components/human_plant_bridge/__init__.py`
- Create: `protomotions/components/human_plant_bridge/dof_mapping.py`
- Test: `tests/components/human_plant_bridge/test_dof_mapping.py`

- [ ] **Step 1: Write the failing mapping tests**

Create `tests/components/human_plant_bridge/test_dof_mapping.py`:

```python
import pytest

from protomotions.components.human_plant_bridge.dof_mapping import (
    SAGITTAL_6DOF,
    expected_smpl_dof_names,
    assert_human_model_smpl_order,
    labels_for_indices,
)


def test_expected_smpl_dof_names_has_69_entries():
    names = expected_smpl_dof_names()
    assert len(names) == 69
    assert names[:9] == [
        "L_Hip_x", "L_Hip_y", "L_Hip_z",
        "L_Knee_x", "L_Knee_y", "L_Knee_z",
        "L_Ankle_x", "L_Ankle_y", "L_Ankle_z",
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
```

- [ ] **Step 2: Run the test and verify it fails**

Run:

```bash
pytest -q tests/components/human_plant_bridge/test_dof_mapping.py
```

Expected: import failure because `protomotions.components.human_plant_bridge` does not exist.

- [ ] **Step 3: Implement the mapping module**

Create `protomotions/components/human_plant_bridge/__init__.py`:

```python
"""Bridge utilities for connecting external HumanPlant models to ProtoMotions."""
```

Create `protomotions/components/human_plant_bridge/dof_mapping.py`:

```python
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
```

- [ ] **Step 4: Run the mapping tests**

Run:

```bash
pytest -q tests/components/human_plant_bridge/test_dof_mapping.py
```

Expected: `3 passed`.

- [ ] **Step 5: Commit**

```bash
git add protomotions/components/human_plant_bridge tests/components/human_plant_bridge
git commit -m "feat: add HumanPlant bridge DOF mapping"
```

### Task 2: Adapter Configuration

**Files:**
- Create: `protomotions/components/human_plant_bridge/config.py`
- Test: `tests/components/human_plant_bridge/test_adapter.py`

- [ ] **Step 1: Write failing config tests**

Append to `tests/components/human_plant_bridge/test_adapter.py`:

```python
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
```

- [ ] **Step 2: Run the test and verify it fails**

Run:

```bash
pytest -q tests/components/human_plant_bridge/test_adapter.py
```

Expected: import failure because `config.py` does not exist.

- [ ] **Step 3: Implement the config dataclass**

Create `protomotions/components/human_plant_bridge/config.py`:

```python
from __future__ import annotations

from dataclasses import dataclass, field

from protomotions.components.human_plant_bridge.dof_mapping import SAGITTAL_6DOF


@dataclass
class HumanPlantBridgeConfig:
    human_model_root: str = "/home/gunhee/workspace/Human_Model_ver1.0"
    muscle_config: str = "/home/gunhee/workspace/Human_Model_ver1.0/config/muscle_definitions.yaml"
    profile_config: str = "/home/gunhee/workspace/Human_Model_ver1.0/config/healthy_baseline.yaml"
    control_mode: str = "direct_torque"
    active_dofs: list[int] = field(default_factory=lambda: list(SAGITTAL_6DOF))
    blend_alpha: float = 0.05
    mask_locked: bool = True
    command_mode: str = "activation"
```

- [ ] **Step 4: Run config tests**

Run:

```bash
pytest -q tests/components/human_plant_bridge/test_adapter.py
```

Expected: `1 passed`.

- [ ] **Step 5: Commit**

```bash
git add protomotions/components/human_plant_bridge/config.py tests/components/human_plant_bridge/test_adapter.py
git commit -m "feat: add HumanPlant bridge config"
```

### Task 3: HumanPlant Torque Adapter

**Files:**
- Create: `protomotions/components/human_plant_bridge/adapter.py`
- Modify: `tests/components/human_plant_bridge/test_adapter.py`

- [ ] **Step 1: Write tests using fakes**

Append to `tests/components/human_plant_bridge/test_adapter.py`:

```python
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
        self.calls.append((dof_pos.clone(), dof_vel.clone(), muscle_cmd.clone(), dt, command_mode, mask_locked))
        tau_total = torch.zeros_like(dof_pos)
        tau_total[:, [0, 3, 6, 12, 15, 18]] = 10.0
        return type("PlantOut", (), {"tau_total": tau_total, "activation": muscle_cmd})()


def test_adapter_blends_selected_humanplant_torques_only():
    cfg = HumanPlantBridgeConfig(blend_alpha=0.2)
    adapter = HumanPlantTorqueAdapter(cfg, j2m=FakeJ2M(), plant=FakePlant(), dof_names=None)
    dof_pos = torch.zeros(2, 69)
    dof_vel = torch.zeros(2, 69)
    teacher_tau = torch.ones(2, 69)

    out = adapter.compute_torque(dof_pos=dof_pos, dof_vel=dof_vel, teacher_torque=teacher_tau, dt=1.0 / 60.0)

    assert out.shape == (2, 69)
    assert torch.allclose(out[:, cfg.active_dofs], torch.full((2, 6), 2.8))
    non_active = [idx for idx in range(69) if idx not in cfg.active_dofs]
    assert torch.allclose(out[:, non_active], torch.ones(2, len(non_active)))
```

- [ ] **Step 2: Run the test and verify it fails**

Run:

```bash
pytest -q tests/components/human_plant_bridge/test_adapter.py
```

Expected: import failure because `adapter.py` does not exist.

- [ ] **Step 3: Implement the adapter**

Create `protomotions/components/human_plant_bridge/adapter.py`:

```python
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Sequence

import torch

from protomotions.components.human_plant_bridge.config import HumanPlantBridgeConfig
from protomotions.components.human_plant_bridge.dof_mapping import assert_human_model_smpl_order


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
        self.active_dofs_t = None
        self.device = device

        if dof_names is not None:
            assert_human_model_smpl_order(dof_names)

        if j2m is not None and plant is not None:
            self.j2m = j2m
            self.plant = plant
            return

        if device is None or num_envs is None:
            raise ValueError("device and num_envs are required when constructing real HumanPlant/J2M")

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
                f"got {tuple(dof_pos.shape)}, {tuple(dof_vel.shape)}, {tuple(teacher_torque.shape)}"
            )
        if dof_pos.ndim != 2 or dof_pos.shape[1] != 69:
            raise ValueError(f"expected [N, 69] tensors, got {tuple(dof_pos.shape)}")

        if self.active_dofs_t is None or self.active_dofs_t.device != dof_pos.device:
            self.active_dofs_t = torch.tensor(self.active_dofs, dtype=torch.long, device=dof_pos.device)

        tau_target = teacher_torque[:, self.active_dofs_t]
        muscle_cmd = self.j2m.solve_torque_target(tau_target=tau_target, q=dof_pos, dq=dof_vel)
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
```

- [ ] **Step 4: Run adapter tests**

Run:

```bash
pytest -q tests/components/human_plant_bridge/test_adapter.py
```

Expected: all adapter tests pass.

- [ ] **Step 5: Run bridge test suite**

Run:

```bash
pytest -q tests/components/human_plant_bridge
```

Expected: all bridge tests pass.

- [ ] **Step 6: Commit**

```bash
git add protomotions/components/human_plant_bridge tests/components/human_plant_bridge
git commit -m "feat: add HumanPlant torque adapter"
```

### Task 4: ProtoMotions Integration Smoke Hook

**Files:**
- Create: `examples/human_plant_bridge_smoke.py`
- Test: no simulator test in CI; this is a local smoke script.

- [ ] **Step 1: Create a smoke script**

Create `examples/human_plant_bridge_smoke.py`:

```python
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
    teacher_torque[:, cfg.active_dofs] = torch.tensor([10.0, -5.0, 15.0, 10.0, -5.0, 15.0], device=device)

    out = adapter.compute_torque(dof_pos=dof_pos, dof_vel=dof_vel, teacher_torque=teacher_torque, dt=1.0 / 60.0)
    print("device", device)
    print("out_shape", tuple(out.shape))
    print("finite", bool(torch.isfinite(out).all().item()))
    print("active_tau", out[:, cfg.active_dofs].detach().cpu().tolist())


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run smoke script**

Run:

```bash
PYTHONPATH=/home/gunhee/workspace/Human_Model_ver1.0:$PYTHONPATH python examples/human_plant_bridge_smoke.py
```

Expected:

```text
out_shape (1, 69)
finite True
```

- [ ] **Step 3: Commit**

```bash
git add examples/human_plant_bridge_smoke.py
git commit -m "test: add HumanPlant bridge smoke script"
```

## 5. Integration After This Plan

After the adapter tests and smoke script pass, the next implementation document should cover the actual ProtoMotions env wiring:

```text
BaseEnv subclass or control component
  -> compute teacher torque or policy torque
  -> HumanPlantTorqueAdapter.compute_torque(...)
  -> simulator.step(torque_tensor) with ControlType.TORQUE
```

The first simulator rollout should not train. It should replay or compute a teacher torque and verify:

- episode initializes,
- torque tensor is finite,
- sagittal bridge DOFs receive blended HumanPlant torque,
- non-bridged DOFs remain controlled,
- the rollout survives meaningfully longer than the PHC-1 5-step render smoke.

## 6. Self-Review

Spec coverage:

- Sagittal-first bridge: covered by Tasks 1 and 3.
- HumanModel untouched: covered by using external package import only.
- ProtoMotions-local work: covered by all file paths under ProtoMotions.
- Direct torque J2M: covered by Task 3.
- Immediate simulator wiring: intentionally deferred until adapter tests pass.

Placeholder scan:

- No TBD/TODO placeholders are required for implementation.
- Deferred work is explicitly listed as non-goals or next-plan scope.

Type consistency:

- `HumanPlantBridgeConfig.active_dofs` is `list[int]`.
- `HumanPlantTorqueAdapter.compute_torque(...)` consumes `[N, 69]` tensors and returns `[N, 69]`.
- `solve_torque_target(...)` is called with the HumanModel API names documented in the 2026-06-19 handoff.
