"""Random-drop recovery: four leg-position commands and passive wheels."""
import copy
from dataclasses import replace

from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.spec_config import CollisionCfg

from src.assets.robots.xgoranger import get_xgoranger_robot_cfg
from src.assets.robots.xgoranger.xgoranger_constants import LEG_JOINTS
from src.tasks.velocity.latency import apply_joint_feedback_delay
from src.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from src.tasks.velocity import mdp as mini_mdp
from . import mdp, schedules


def xgoranger_recovery_env_cfg(play=False):
    cfg = make_velocity_env_cfg()
    cfg.episode_length_s = 7.0
    cfg.sim.mujoco.timestep = .002
    cfg.sim.mujoco.integrator = "implicitfast"
    # Robot geoms use contype=1/conaffinity=0: ground contact only.
    # Keep the normal parent filter as an additional default safeguard.
    cfg.sim.mujoco.disableflags = ()
    cfg.decimation = 10
    cfg.sim.nconmax = 128
    cfg.sim.njmax = 2000
    cfg.scene.num_envs = 1 if play else 2048
    cfg.scene.entities = {"robot": get_xgoranger_robot_cfg()}
    if play:
        articulation = cfg.scene.entities["robot"].articulation
        cfg.scene.entities["robot"].articulation = replace(articulation, actuators=tuple(
            replace(a, delay_min_lag=0, delay_max_lag=0) for a in articulation.actuators))
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    # Ground material controls robot-ground friction, including values below
    # the robot's 0.6 coefficient; equal priorities would take their maximum.
    # Robot-robot contact materials remain unchanged.
    cfg.scene.terrain.collisions = (CollisionCfg(
        geom_names_expr=("terrain",), contype=2, conaffinity=1,
        condim=3, priority=1,
    ),)
    cfg.scene.sensors = (ContactSensorCfg(
        name="base_ground_contact",
        primary=ContactMatch(mode="body", pattern="base_link", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",), reduce="none", num_slots=1,
    ),)
    # Preserve the Mini2S IMU / gravity / command / phase / joint feedback /
    # previous-action layout, selecting only the four controlled leg joints.
    for group in ("actor", "critic"):
        cfg.observations[group].terms = copy.deepcopy(cfg.observations[group].terms)
        terms = cfg.observations[group].terms
        for name in ("height_scan", "foot_height", "foot_air_time", "foot_contact", "foot_contact_forces"):
            terms.pop(name, None)
        for name in ("joint_pos", "joint_vel"):
            terms[name].params = {"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS, preserve_order=True)}
    cfg.observations["actor"].enable_corruption = not play
    # Slightly strengthen the existing sensor noise; critic feedback stays clean.
    # Play still disables corruption, preserving deterministic policy inspection.
    for term in cfg.observations["actor"].terms.values():
        if term.noise is not None:
            term.noise = replace(term.noise,
                n_min=term.noise.n_min * 1.1, n_max=term.noise.n_max * 1.1)
    apply_joint_feedback_delay(cfg, play=play)
    cfg.actions = {
        "joint_pos": mdp.PassiveDropJointPositionActionCfg(
            entity_name="robot", actuator_names=LEG_JOINTS, preserve_order=True,
            scale=.25, use_default_offset=True,
        ),
    }
    command = cfg.commands["twist"]
    command.heading_command = False
    command.rel_heading_envs = 0
    command.rel_standing_envs = 1
    command.ranges.lin_vel_x = command.ranges.lin_vel_y = command.ranges.ang_vel_z = (0., 0.)
    command.ranges.heading = None
    command.debug_vis = False
    cfg.events = {"random_drop": EventTermCfg(func=mdp.reset_random_drop, mode="reset")}
    if not play:
        cfg.events["ground_friction"] = EventTermCfg(
            func=dr.geom_friction, mode="reset", params={
                "asset_cfg": SceneEntityCfg("terrain", geom_names=("terrain",)),
                "ranges": (.1, 1.), "distribution": "uniform",
                "operation": "abs", "axes": [0], "shared_random": True,
            },
        )
    legs = SceneEntityCfg("robot", joint_names=LEG_JOINTS, preserve_order=True)
    cfg.rewards = {
        "upright": RewardTermCfg(func=mdp.upright, weight=2.5),
        "home_pose": RewardTermCfg(func=mdp.pose, weight=6., params={"asset_cfg": legs, "std": .125, "alignment_power": 2.}),
        # Divide by dt in the raw function so actual reward is exactly -1 per
        # colliding control step, independent of force and contact-point count.
        "base_ground_collision": RewardTermCfg(func=mdp.base_ground_collision, weight=-1.),
        "hold_still": RewardTermCfg(func=mdp.hold_still, weight=-1., params={"asset_cfg": legs}),
        "joint_vel": RewardTermCfg(func=mini_mdp.joint_vel_l2, weight=-.02, params={"asset_cfg": legs}),
        "joint_acc": RewardTermCfg(func=mini_mdp.joint_acc_l2, weight=-2.5e-7, params={"asset_cfg": legs}),
        "joint_limits": RewardTermCfg(func=mini_mdp.joint_pos_limits, weight=-10., params={"asset_cfg": legs}),
        "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-.6 if play else -.1),
        "success_bonus": RewardTermCfg(func=mdp.recovery_success_bonus, weight=50.),
        "deadline_penalty": RewardTermCfg(func=mdp.recovery_deadline_penalty, weight=-10.),
    }
    # Reaching the seven-second deadline is a task failure (terminated), not a
    # time-limit truncation. PPO must not bootstrap value across this boundary.
    cfg.terminations = {
        "success": TerminationTermCfg(func=mdp.recovery_success,
            params={"asset_cfg": legs, "tilt_tolerance_deg": 10., "joint_tolerance_deg": 10., "hold_duration_s": 1.5}),
        "deadline_failure": TerminationTermCfg(func=mdp.deadline_failure),
    }
    if not play:
        cfg.events["action_rate_schedule"] = EventTermCfg(
            func=schedules.update_action_rate_weight, mode="step", params={
                "start_weight": -.1, "end_weight": -.6,
                "ramp_iterations": 3000, "steps_per_iteration": 48,
            },
        )
    cfg.curriculum.clear()
    cfg.metrics.clear()
    cfg.viewer.body_name = "base_link"
    cfg.viewer.distance = 1.
    cfg.viewer.elevation = -15.
    return cfg
