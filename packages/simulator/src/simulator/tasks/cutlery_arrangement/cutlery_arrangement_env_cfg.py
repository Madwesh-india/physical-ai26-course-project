import math

import isaaclab.sim as sim_utils
import torch

from isaaclab.assets import AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.schemas import MassPropertiesCfg
from isaaclab.utils import configclass

from leisaac.utils.general_assets import parse_usd_and_create_subassets
from leisaac.utils.domain_randomization import domain_randomization
from simulator import ASSETS_ROOT
from simulator.assets.scenes.dining_room import DINING_ROOM_CFG, DINING_ROOM_USD_PATH
from simulator.utils.domain_randomization import (
    choose_object_reference_forms,
    randomize_light_conditions,
    randomize_objects_apart,
)

from simulator.tasks.template.single_arm_franka_cfg import (
    SingleArmFrankaObservationsCfg,
    SingleArmFrankaTaskEnvCfg,
    SingleArmFrankaTaskSceneCfg,
    SingleArmFrankaTerminationsCfg,
)

DINING_OBJECTS_ROOT = ASSETS_ROOT / "scenes" / "dining_room" / "objects"

# kujiale dining_table_0000 (light wood, convexDecomposition colliders, self-contained).
# Origin is at the table's vertical CENTER (spans z +-0.355), so place at z=0.355 to
# sit the base on the floor (top ends up at ~0.71).
DININGTABLE_USD = str(
    ASSETS_ROOT / "scenes" / "dining_table_0000" / "dining_table.usd"
)
DININGTABLE_WORLD_POS: tuple[float, float, float] = (7.0, 3.5, 0.354)
DININGTABLE_WORLD_ROT: tuple[float, float, float, float] = ( 0.70711, 0.0, 0.0, -0.70711)

# Fixed plate world position. The plate sits in front of the robot with
# sufficient free space on both x sides for the two drop targets.
PLATE_WORLD_POS: tuple[float, float, float] = (7.0, 2.9, 0.74416) # (0.50, -0.40, 0.05)


@configclass
class CutleryArrangementSceneCfg(SingleArmFrankaTaskSceneCfg):
    """Scene configuration for the cutlery arrangement task."""

    scene: AssetBaseCfg = DINING_ROOM_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")

    # RectLight baked into the scene USD (/root/RectLight), as in eval/; wrap the existing prim so it can be
    # randomized and recorded (recorded_light_names).
    rect_light: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene/RectLight")

    # Standalone white table (matte, static colliders baked in). Static furniture
    # -> AssetBaseCfg (no rigid body). Tune DININGTABLE_WORLD_POS for the scene.
    diningtable: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Scene/diningtable",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=DININGTABLE_WORLD_POS,
            rot=DININGTABLE_WORLD_ROT,
        ),
        spawn=sim_utils.UsdFileCfg(
            usd_path=DININGTABLE_USD,
        ),
    )

    plate: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Scene/plate",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=PLATE_WORLD_POS,
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(DINING_OBJECTS_ROOT / "Plate" / "plate.usd"),
            mass_props=MassPropertiesCfg(mass=0.1),
        ),
    )

    knife: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Scene/knife",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(DINING_OBJECTS_ROOT / "Knife" / "knife.usd"),
            mass_props=MassPropertiesCfg(mass=0.1),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(6.95, 3.15, 0.75), rot=(0.0, 0.0, 0.0, 1.0)),
    )

    fork: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Scene/fork",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(DINING_OBJECTS_ROOT / "Fork" / "fork.usd"),
            mass_props=MassPropertiesCfg(mass=0.1),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(7.05, 3.05, 0.75), rot=(1.0, 0.0, 0.0, 0.0)),
    )


def cutlery_arranged(
    env,
    plate_cfg: SceneEntityCfg,
    fork_cfg: SceneEntityCfg,
    knife_cfg: SceneEntityCfg,
    side_offset: float,
    half_size: float,
) -> torch.Tensor:
    """Success: fork and knife each inside a square of side ``2 * half_size`` beside the plate.

    The square centres lie ``side_offset`` from the plate centre along x: the fork's at -x (the
    robot faces +y, so -x is its left; the right side of the front camera image), the knife's at +x.
    """
    plate_pos = env.scene[plate_cfg.name].data.root_pos_w
    fork_offset = env.scene[fork_cfg.name].data.root_pos_w[:, :2] - plate_pos[:, :2]
    knife_offset = env.scene[knife_cfg.name].data.root_pos_w[:, :2] - plate_pos[:, :2]

    fork_target = torch.tensor([-side_offset, 0.0], device=env.device)
    knife_target = torch.tensor([side_offset, 0.0], device=env.device)
    fork_in = torch.all(torch.abs(fork_offset - fork_target) <= half_size, dim=1)
    knife_in = torch.all(torch.abs(knife_offset - knife_target) <= half_size, dim=1)
    return torch.logical_and(fork_in, knife_in)


@configclass
class TerminationsCfg(SingleArmFrankaTerminationsCfg):
    """Termination configuration for the cutlery arrangement task."""

    success = DoneTerm(
        func=cutlery_arranged,
        params={
            "plate_cfg": SceneEntityCfg("plate"),
            "fork_cfg": SceneEntityCfg("fork"),
            "knife_cfg": SceneEntityCfg("knife"),
            "side_offset": 0.12,  # square centre to plate centre (m)
            "half_size": 0.05,  # 10 cm x 10 cm square
        },
    )


@configclass
class CutleryArrangementEnvCfg(SingleArmFrankaTaskEnvCfg):
    """Configuration for the cutlery arrangement task environment."""

    scene: CutleryArrangementSceneCfg = CutleryArrangementSceneCfg(env_spacing=15.0)  # kitchen is 12.1 m x 7.0 m; envs must not overlap
    observations: SingleArmFrankaObservationsCfg = SingleArmFrankaObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    task_description: str = "place the fork on the left and the knife on the right of the plate."  # set from the template
    tracked_object_names: list[str] = ["fork", "knife"]
    fixed_object_names: list[str] = ["plate"]
    recorded_light_names: list[str] = ["rect_light"]
    # Object Properties axis (STAR-Gen S-PROP): how the task text refers to each object, {form: phrase}.
    # The objects never change; only the words do. "name" refers by name, "color" by color only.
    # reference_weights sets how often each form is used (one form per episode, for every object).
    object_references: dict[str, dict[str, str]] = {
        "fork": {"name": "fork", "color": "pink object"},
        "knife": {"name": "knife", "color": "orange object"},
    }
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}
    task_description_template: str = "place the {fork} on the left and the {knife} on the right of the plate."

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 40  # graded episode length for this task

        self.viewer.eye = (0.8, 0.87, 0.67)
        self.viewer.lookat = (0.4, -1.3, -0.2)
        self.dynamic_reset_gripper_effort_limit = False

        self.scene.robot.init_state.pos = (7.0, 2.4, 0.6)
        self.scene.robot.init_state.rot = (0.707, 0.0, 0.0, 0.707)


        # Per-task front camera: pos (7.05,4.5,1.6), aimed at table workspace
        # (7,3.5,~1.05). rot computed as opengl look-at quaternion (w,x,y,z).
        self.scene.front.offset.pos = (7.05, 4.77904, 1.16108)
        self.scene.front.offset.rot = (0.00747, 0.00888, 0.64418, 0.76479)
        self.scene.front.offset.convention = "opengl"
        self.scene.front.spawn.focal_length = 55


        self.scene.robot.init_state.joint_pos = {
            "panda_joint1": 0.0,
            "panda_joint2": -math.pi / 4.0,
            "panda_joint3": 0.0,
            "panda_joint4": -3.0 * math.pi / 4.0,
            "panda_joint5": 0.0,
            "panda_joint6": math.pi / 2.0,
            "panda_joint7": math.pi / 4.0,
            "panda_finger_joint1": 0.04,
            "panda_finger_joint2": 0.04,
        }

        parse_usd_and_create_subassets(DINING_ROOM_USD_PATH, self)

        domain_randomization(
            self,
            random_options=[
                # The utensils start about 14 cm apart; keep their roots at least
                # 8 cm apart so random placement does not create an overlap.
                *([] if __import__("os").environ.get("TOPUP_BATCH") not in {"1", "2", "3", "S1", "S2", "S3", "S4", "S5"} else [None for _ in (0,) if print(f"[TOPUP_BATCH={__import__('os').environ['TOPUP_BATCH']}] active")]),
                randomize_objects_apart(
                    pose_ranges={
                        "knife": {
                            "x": {None: (-0.05, 0.05), "1": (0.019, 0.048), "2": (0.019, 0.048), "3": (-0.05, 0.05), "S1": (-0.05, 0.05), "S2": (-0.05, 0.05), "S3": (-0.048, -0.019), "S4": (-0.014, 0.014), "S5": (0.019, 0.048)}[__import__("os").environ.get("TOPUP_BATCH") or None],
                            "y": {None: (-0.05, 0.05), "1": (-0.048, -0.019), "2": (0.019, 0.048), "3": (-0.05, 0.05), "S1": (-0.048, 0.014), "S2": (-0.048, 0.014), "S3": (0.019, 0.048), "S4": (0.019, 0.048), "S5": (0.019, 0.048)}[__import__("os").environ.get("TOPUP_BATCH") or None],
                            "z": (0.0, 0.0),
                        },
                        "fork": {
                            "x": {None: (-0.05, 0.05), "1": (0.019, 0.048), "2": (-0.05, 0.05), "3": (-0.05, 0.05), "S1": (-0.048, -0.019), "S2": (-0.014, 0.014), "S3": (-0.05, 0.05), "S4": (-0.05, 0.05), "S5": (-0.05, 0.05)}[__import__("os").environ.get("TOPUP_BATCH") or None],
                            "y": {None: (-0.05, 0.05), "1": (-0.048, -0.019), "2": (-0.05, 0.05), "3": (-0.05, 0.05), "S1": (0.019, 0.048), "S2": (0.019, 0.048), "S3": (-0.05, 0.05), "S4": (-0.05, 0.05), "S5": (-0.05, 0.05)}[__import__("os").environ.get("TOPUP_BATCH") or None],
                            "z": (0.0, 0.0),
                        },
                    },
                    min_distance=0.08,
                ),
                # The scene's RectLight, the light the evaluation files randomize. Choose the ranges your data
                # should cover; the evaluation files use intensity 2500-8000 and 3000-6500 K.
                randomize_light_conditions(
                    "rect_light",
                    intensity_range={None: (2500.0, 8000.0), "1": (6200.0, 7950.0), "2": (2550.0, 4300.0), "3": (2550.0, 4300.0), "S1": (2550.0, 4300.0), "S2": (4380.0, 6120.0), "S3": (2500.0, 8000.0), "S4": (2500.0, 8000.0), "S5": (2500.0, 8000.0)}[__import__("os").environ.get("TOPUP_BATCH") or None],
                    color_variation=0.0,
                    textures=[],
                    color_temperature_range={None: (3000.0, 6500.0), "1": (3050.0, 4120.0), "2": (4200.0, 5300.0), "3": (5380.0, 6450.0), "S1": (4200.0, 5300.0), "S2": (4200.0, 5300.0), "S3": (3000.0, 6500.0), "S4": (3000.0, 6500.0), "S5": (3000.0, 6500.0)}[__import__("os").environ.get("TOPUP_BATCH") or None],
                ),
                choose_object_reference_forms(self.reference_weights),
            ],
        )
