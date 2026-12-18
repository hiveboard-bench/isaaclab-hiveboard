import math
from collections.abc import Callable

import torch
import isaaclab.utils.math as math_utils
from isaaclab.managers import EventTermCfg
from isaaclab.utils.configclass import configclass

from isaaclab_hiveboard import tasks_simple as simple
from isaaclab_hiveboard.mdp.commands.skills import SkillSet


@configclass
class FullTaskCfg(simple.TaskCfg):
    predicates: tuple[Callable, ...] = ()
    stage_memory: tuple[str, ...] = ("stage_index", "stage_samples")
    measure: Callable | None = None
    retained: Callable | None = None
    commands: Callable | None = None
    setup: Callable | None = None
    tune: Callable | None = None

    @property
    def stages(self):
        return tuple(predicate.__name__ for predicate in self.predicates)


BUTTON = simple.ASSETS["button"]
LID_PINCH = (0.35355339, 0.61237244, 0.61237244, 0.35355339)
LID_CLOSED = -math.pi / 2
LID_TARGET = math.radians(30.0)


def open_cover(env):
    joints = simple.mechanism_asset(env).data.joint_pos.torch
    return joints[:, env.cover_joint_id] >= -math.radians(5.0)


def press_button(env):
    task = env.cfg.task
    upright = open_cover(env)
    plunger = simple.mechanism_asset(env).data.joint_pos.torch[:, env.plunger_joint_id]
    down = plunger <= task.target + task.tolerance
    armed = upright & (env.stage_samples.bool() | (plunger >= task.start - task.tolerance))
    touched = torch.zeros_like(upright)
    for sensor in ("plunger_finger_contact", "plunger_jaw_contact"):
        forces = env.scene[sensor].data.force_matrix_w.torch.reshape(env.num_envs, -1, 3)
        touched |= forces.sum(dim=1).norm(dim=-1) > 1.0
    env.stage_samples.copy_(armed & ~down)
    return armed & down & touched


def reset_stages(env, env_ids):
    simple.reset_goal(env, env_ids)
    if not hasattr(env, "stage_index"):
        env.stage_index = torch.zeros_like(env.goal_reached, dtype=torch.long)
        env.stage_samples = torch.zeros_like(env.stage_index)
    ids = simple.all_ids(env, env_ids)
    env.stage_index[ids] = 0
    env.stage_samples[ids] = 0


def reset_button(env, env_ids):
    reset_stages(env, env_ids)
    if not hasattr(env, "cover_joint_id"):
        button = simple.mechanism_asset(env)
        env.cover_joint_id = button.find_joints("RevoluteJoint")[0][0]
        env.plunger_joint_id = button.find_joints(BUTTON.joint)[0][0]


def stage_progress(env):
    stage = env.stage_index
    advance = torch.zeros_like(stage, dtype=torch.bool)
    for i, measured in enumerate(env.cfg.task.predicates):
        advance |= (stage == i) & measured(env)
    return stage.add_(advance)


def setup_button(cfg):
    cfg.scene.button.init_state.joint_pos["RevoluteJoint"] = LID_CLOSED
    for sensor in ("finger_contact", "jaw_contact"):
        setattr(cfg.scene, "plunger_" + sensor, getattr(cfg.scene, sensor).replace(
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Button/Geometry/World/button_pivot"]
        ))
    cfg.events.reset_goal = EventTermCfg(func=reset_button, mode="reset")


def tune_button(cfg):
    robot = cfg.robot
    skills = SkillSet(robot_joint_names=list(robot.arm_joint_names), **robot.planner)
    sequence = cfg.commands.pose_command
    sequence.valve_joint_name = "RevoluteJoint"
    sequence.valve_joint_closed = LID_CLOSED
    sequence.valve_joint_open = LID_TARGET
    sequence.valve_min_delta_rad = 0.35
    cfg.events.expert_diversity.params["ranges"]["turn_rate"] = (0.3, 0.5)
    for cmd in sequence.commands:
        if getattr(cmd, "target_frame_name", None) == "push":
            cmd.velocity = 0.025

    planned = {"plan_batch_size": cfg.scene.num_envs}
    goto = {**planned, "wrist_flip_joints": robot.wrist_flip,
            "upright_axis": robot.upright_axes.get(BUTTON.method, (0.0, 0.0, 1.0))}
    sequence.commands[:0] = [
        skills.approach("lid_approaching", **goto),
        skills.engage("lid_grasp", velocity=0.1, distance_threshold=0.01, **goto),
        skills.grip(duration_s=max(0.4, robot.min_duration_s["grip"])),
        skills.turn(axis=(0.0, 0.0, 1.0), angular_velocity=0.4, angle_threshold_deg=2.0, **planned),
        skills.release(duration_s=max(0.4, robot.min_duration_s["release"])),
        skills.retreat("lid_clear", velocity=0.1, hold_current_orientation=True, **goto),
        skills.retreat("lid_back", hold_current_orientation=True, **goto),
        skills.retreat("button_clear", **goto),
    ]


def relative_part_pose(env):
    root = simple.mechanism_asset(env).data
    part = env.scene["manipuland"].data
    return math_utils.subtract_frame_transforms(
        root.root_pos_w.torch, root.root_quat_w.torch, part.root_pos_w.torch, part.root_quat_w.torch
    )


def relative_part_twist(env):
    root = simple.mechanism_asset(env).data
    part = env.scene["manipuland"].data
    velocity = part.root_link_lin_vel_w.torch - root.root_link_lin_vel_w.torch
    delta = part.root_pos_w.torch - root.root_pos_w.torch
    velocity -= torch.linalg.cross(root.root_ang_vel_w.torch, delta)
    omega = part.root_ang_vel_w.torch - root.root_ang_vel_w.torch
    return tuple(math_utils.quat_apply_inverse(root.root_quat_w.torch, x) for x in (velocity, omega))


def grasp_part(env):
    grasped = env.action_manager.get_term("gripper_action").raw_actions[:, 0] < 0
    for name in ("finger_contact", "jaw_contact"):
        force = env.scene[name].data.force_matrix_w.torch.reshape(env.num_envs, -1, 3)
        grasped &= force.sum(dim=1).norm(dim=-1) > 1.0
    return grasped


def drawer_error(env, rate=False):
    pos, quat = relative_part_pose(env)
    distance = pos.norm(dim=-1)
    sine = quat[:, :3].norm(dim=-1)
    tilt = 0.076 * sine
    if not rate:
        return torch.maximum(distance, tilt)
    v, omega = relative_part_twist(env)
    spin = (omega * quat[:, :3]).sum(-1) * quat[:, 3] / sine.clamp_min(1e-9)
    return torch.where(distance >= tilt, (pos * v).sum(-1) / distance.clamp_min(1e-9), 0.038 * spin)


def align_drawer(env):
    pos, quat = relative_part_pose(env)
    return (
        grasp_part(env) & (pos[:, 0] >= 0.015) & (pos[:, 0] <= 0.026)
        & (pos[:, 1:].norm(dim=-1) < 0.002) & (quat[:, :3].norm(dim=-1) < 0.03)
    )


def eye_geometry(pos, quat):
    axes = math_utils.matrix_from_quat(quat)
    bore = axes[:, :, 0]
    offset = 0.002 * bore - 0.010 * axes[:, :, 2]
    eye = pos + offset
    lateral = eye[:, 1:] - pos.new_tensor((-0.0001, 0.035))
    end = torch.where((lateral * bore[:, 1:]).sum(-1) >= 0, 0.004, -0.004)
    rim = lateral + end[:, None] * bore[:, 1:]
    clearance = 0.005 * bore[:, 0].abs() - 0.0025 + 0.00015
    return eye, bore, offset, end, rim, clearance


def shock_error(env, rate=False):
    eye, bore, offset, end, rim, clearance = eye_geometry(*relative_part_pose(env))
    axial = eye[:, 0] - env.cfg.task.asset.axial_reference
    distance = rim.norm(dim=-1)
    radial = distance - clearance + env.cfg.task.tolerance
    if not rate:
        return torch.maximum(axial.abs(), radial)
    v, omega = relative_part_twist(env)
    eye_v = v + torch.linalg.cross(omega, offset)
    bore_v = torch.linalg.cross(omega, bore)
    rim_v = eye_v[:, 1:] + end[:, None] * bore_v[:, 1:]
    radial_v = (rim * rim_v).sum(-1) / distance.clamp_min(1e-9)
    radial_v -= 0.005 * bore[:, 0].sign() * bore_v[:, 0]
    return torch.where(axial.abs() >= radial, axial.sign() * eye_v[:, 0], radial_v)


def align_eye(env):
    eye, _, _, _, rim, clearance = eye_geometry(*relative_part_pose(env))
    return (
        grasp_part(env) & (eye[:, 0] >= 0.032) & (eye[:, 0] <= 0.060)
        & (rim.norm(dim=-1) <= clearance)
    )


def seat_part(env):
    return env.cfg.task.measure(env) <= env.cfg.task.tolerance


def insert_commands(cfg):
    skills = SkillSet(robot_joint_names=list(cfg.robot.arm_joint_names), **cfg.robot.planner)
    goto = {"plan_batch_size": cfg.scene.num_envs, "canonicalize_upward": False,
            "wrist_flip_joints": cfg.robot.wrist_flip}
    carry = [frame for frame in cfg.task.asset.targets if frame.startswith("carry_")]
    return [
        skills.approach("approaching", distance_threshold=0.008, **goto),
        skills.engage("grasp", distance_threshold=0.0015, orientation_threshold_deg=2.,
                      orientation_frame_name=cfg.task.asset.orientation_frame, **goto),
        skills.grip(duration_s=0.7),
        *(skills.move(frame, held_frame_name="part", velocity=0.035, distance_threshold=0.00085,
                      orientation_threshold_deg=1.5, chain_with_next=frame in carry[1:-2], **goto)
          for frame in carry),
        skills.release(duration_s=0.8),
        skills.retreat("clear", hold_current_orientation=True, **goto),
    ]


def insert_targets(path, grasp, pinch, standoff, waypoints):
    return {
        "part": {"path": path, "pos": (0., 0., 0.), "rot": simple.IDENTITY},
        "grasp": {"path": path, "pos": grasp, "rot": pinch},
        "approaching": {"path": path, "pos": (grasp[0] + standoff, *grasp[1:]), "rot": pinch},
        "clear": {"path": path, "pos": (grasp[0] + standoff, *grasp[1:]), "rot": pinch},
        **{f"carry_{i}": {"pos": pos, "rot": rot} for i, (pos, rot) in enumerate(waypoints)},
    }


def tune_insert(cfg):
    cfg.events.expert_diversity.params["ranges"]["turn_rate"] = (0.035, 0.035)


def key_angle(env, rate=False):
    _, quat = relative_part_pose(env)
    bow = math_utils.matrix_from_quat(quat)[:, :, 1]
    if not rate:
        return torch.atan2(bow[:, 2], bow[:, 1])
    _, omega = relative_part_twist(env)
    velocity = torch.linalg.cross(omega, bow)
    return (bow[:, 1] * velocity[:, 2] - bow[:, 2] * velocity[:, 1]) / (
        bow[:, 1:].square().sum(-1).clamp_min(1e-8))


def seated_key(pos, quat):
    return (
        (pos[:, 0] >= -.005) & (pos[:, 0] <= -.001)
        & ((pos[:, 1:] - pos.new_tensor((-.001636, .000019))).norm(dim=-1) <= .0035)
        & (quat[:, 1:3].square().sum(-1) <= math.sin(math.radians(2.)) ** 2)
    )


def insert_key_vertically(env):
    pos, quat = relative_part_pose(env)
    x = pos[:, 0]
    aligned = (quat[:, :3].norm(dim=-1) < 0.04) & (
        (pos[:, 1:] - pos.new_tensor((-.001636, .000019))).norm(dim=-1) <= .0013)
    passing = aligned & ((env.stage_samples == 1) | ((x >= .0111) & (x < .04)))
    retained = seated_key(pos, quat) & (passing | (env.stage_samples == 2))
    env.stage_samples.copy_(torch.where(retained, 2, passing.long()) * grasp_part(env))
    return env.stage_samples == 2


def unlocked_key(env):
    pos, quat = relative_part_pose(env)
    bow = math_utils.matrix_from_quat(quat)[:, :, 1]
    angle = torch.atan2(bow[:, 2], bow[:, 1])
    return seated_key(pos, quat) & ((angle - env.cfg.task.target).abs() < env.cfg.task.tolerance)


def turn_seated_key(env):
    return (env.stage_samples == 2) & unlocked_key(env)


def key_commands(cfg):
    skills = SkillSet(robot_joint_names=list(cfg.robot.arm_joint_names), **cfg.robot.planner)
    commands = insert_commands(cfg)
    commands.insert(-2, skills.turn(
        axis=(1., 0., 0.), angle_deg=90., angle_threshold_deg=1., use_valve_angle=False,
        plan_batch_size=cfg.scene.num_envs,
    ))
    return commands


def full_revolution(env):
    return simple.mechanism_position(env) <= -math.tau


def quarter_turn(env):
    task = env.cfg.task
    return simple.mechanism_position(env) <= task.target + task.tolerance


def hold_opposite_state(env):
    task = env.cfg.task
    opposite = (simple.mechanism_position(env) - task.target).abs() <= task.tolerance
    env.stage_samples.add_(1).mul_(opposite)
    return env.stage_samples >= math.ceil(0.3 / env.step_dt) + 1


def tune_ball(cfg):
    sequence = cfg.commands.pose_command.commands
    if cfg.robot.name == "franka":
        for cmd in sequence:
            if cmd.phase in ("approach", "engage"):
                cmd.canonicalize_upward = False
    cfg.events.expert_diversity.params["overshoot"] = (math.radians(16.), .05)
    turn = next(c for c in sequence if hasattr(c, "use_valve_angle"))
    turn.angle_threshold_deg = .25
    goal = simple.MechanismGoalCfg(high=cfg.task.target + cfg.task.tolerance)
    turn.until = goal
    sequence.insert(sequence.index(turn) + 1, turn.replace())


def fit_corpo4(cfg):
    cfg.scene.honeycomb.spawn.usd_path = simple.assets.BALL_VALVE_RING_PANEL_USD
    cfg.scene.honeycomb.spawn.collision_props = None


SMALL = simple.ASSETS["small_valve"]
BALL = simple.ASSETS["ball_valve"].replace(grip_width=.006, targets={
    **simple.ASSETS["ball_valve"].targets,
    "lever_pivot": {"pos": (.022, .083944307, 0.)},
})
FIXED_POSE = {axis: (0., 0.) for axis in ("x", "y", "z", "roll", "pitch", "yaw")}
DRAWER_PATH = (
    (.060, -.105, 0., 0.), (.052, 0., .012, 0.), (.0415, 0., .012, 3.),
    (.040, 0., .0125, 6.), (.0385, 0., .0125, 9.), (.037, 0., .0125, 12.),
    (.0355, 0., .0125, 15.), (.034, 0., .0125, 18.), (.0325, 0., .0115, 20.),
    (.032, 0., .0085, 20.), (.0315, 0., .007, 17.), (.030, 0., .0055, 14.),
    (.029, 0., .004, 11.), (.0275, 0., .0025, 8.), (.0265, 0., .002, 5.),
    (.025, 0., .001, 2.), (.0235, 0., .0003, 0.),
    (.0005, 0., .0002, 0.),
)
SHOCK_ROT = (0., 1., 0., 0.)


def build(cfg, robot_name, task_name):
    simple.build_task(cfg, robot_name, TASKS[task_name])
    cfg.robot.postures = {"home": cfg.robot.postures["home"]}
    cfg.robot.arm_range = (0., 0.)
    cfg.task.pose = FIXED_POSE.copy()
    cfg.events.reset_goal = EventTermCfg(func=reset_stages, mode="reset")
    if cfg.task.asset.manipuland_usd:
        for sensor in ("finger_contact", "jaw_contact"):
            getattr(cfg.scene, sensor).filter_prim_paths_expr = ["{ENV_REGEX_NS}/Manipuland/.*"]
    if cfg.task.setup:
        cfg.task.setup(cfg)
    return cfg


def expert(cfg):
    simple.expert(cfg, cfg.task.commands)
    if cfg.task.tune:
        cfg.task.tune(cfg)
    return cfg.task.episode_length_s


def thread_pose(env):
    pos, quat = relative_part_pose(env)
    x, y, z, w = quat.unbind(-1)
    centered = pos[:, 1:].norm(dim=-1) < .0015
    aligned = centered & (
        2 * (x*z + w*y) > math.cos(math.radians(4))
    )
    return env.cfg.task.asset.axial_reference - pos[:, 0], centered, aligned, quat


def thread_azimuth(quat):
    x, y, z, w = quat.unbind(-1)
    return torch.atan2(x*z - w*y, x*y + w*z)


def thread_depth(env, rate=False):
    depth, _, aligned, _ = thread_pose(env)
    if rate:
        return torch.where(aligned & (depth > 0), -relative_part_twist(env)[0][:, 0], 0.)
    return torch.where(aligned, depth.clamp_min(0), 0.)


def retains_thread(env):
    return (thread_depth(env) - env.cfg.task.target).abs() <= env.cfg.task.tolerance


def lift_thread(env):
    pos, _ = relative_part_pose(env)
    return grasp_part(env) & (pos[:, 0] > .009) & (pos[:, 1:].norm(dim=-1) > .025)


def align_thread(env):
    depth, _, aligned, _ = thread_pose(env)
    return grasp_part(env) & aligned & (depth >= -.045) & (depth <= .0005)


def seat_thread(env):
    task = env.cfg.task
    depth, centered, aligned, quat = thread_pose(env)
    angle = thread_azimuth(quat)
    lead = task.asset.pitch
    on_thread = aligned & (env.stage_index >= 2) & (depth >= -.0003)
    delta = env.thread_angle - angle
    twist = torch.atan2(delta.sin(), delta.cos()) * (lead / math.tau)
    following = on_thread & ((depth - env.thread_travel).abs() <= 1.4 * lead)
    travel = torch.minimum(env.thread_travel + twist, depth).clamp_min(0.)
    held_depth = torch.where(centered, torch.minimum(env.thread_travel, depth).clamp_min(0.), 0.)
    env.thread_travel.copy_(torch.where(following, travel, held_depth))
    env.thread_angle.copy_(angle)
    return (on_thread & ((depth - task.target).abs() <= task.tolerance)
            & (env.thread_travel >= task.target - lead))


def reset_thread(env, env_ids):
    reset_stages(env, env_ids)
    if not hasattr(env, 'thread_travel'):
        env.thread_travel = torch.zeros_like(env.goal_reached, dtype=torch.float)
        env.thread_angle = torch.zeros_like(env.thread_travel)
    ids = simple.all_ids(env, env_ids)
    env.thread_angle[ids] = thread_azimuth(relative_part_pose(env)[1][ids])
    env.thread_travel[ids] = 0.


def setup_thread(cfg, grip_limit=20.):
    scene = cfg.scene
    for obj in (getattr(scene, cfg.task.asset.name), scene.manipuland, scene.honeycomb):
        x, y, z = obj.init_state.pos
        obj.init_state.pos = (x - .09, y, z + .12)
    scene.table = scene.ground.replace(
        prim_path='{ENV_REGEX_NS}/Table', collision_group=0,
        spawn=scene.ground.spawn.replace(size=(.38, .44, .12)),
        init_state=scene.ground.init_state.replace(pos=(.51, 0., .06)),
    )
    if grip_limit is not None:
        hand = scene.robot.actuators["fr3_hand"]
        scene.robot.actuators["fr3_hand"] = hand.replace(effort_limit_sim=grip_limit)
    cfg.events.mechanism_physics_material = cfg.events.manipuland_physics_material = None
    cfg.events.contacts.params["shape_regex"] = cfg.robot.contact_shapes
    cfg.decimation = 16
    cfg.sim.render_interval = cfg.decimation
    cfg.events.reset_goal = EventTermCfg(func=reset_thread, mode='reset')


def thread_commands(cfg, settle_on_axis=True):
    skills = SkillSet(robot_joint_names=list(cfg.robot.arm_joint_names), **cfg.robot.planner)
    plan = {'plan_batch_size': cfg.scene.num_envs}
    goto = {**plan, 'canonicalize_upward': False, 'velocity': .15}
    carry = {**goto, 'held_frame_name': 'part', 'distance_threshold': .001}
    turn = {**plan, 'axis': (1., 0., 0.), 'use_valve_angle': False,
            'angular_velocity': 4.5, 'max_joint_velocity': (2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26)}
    stroke = cfg.task.asset.turn_step_deg
    return [
        skills.approach('above', **goto),
        skills.turn('axis', gripper_open=True, angle_deg=180., rotate_in_place=True, **turn),
        skills.engage('grasp', hold_current_orientation=True, distance_threshold=.0015, **goto),
        skills.grip(duration_s=.85),
        skills.move('lift', **carry),
        skills.move('over_entry', **carry),
        skills.move('entry', **{**carry, 'velocity': .025}),
        *([skills.hold(phase='actuate', duration_s=.25)] if settle_on_axis else []),
        skills.turn('axis', angle_deg=-stroke, rotate_in_place=not settle_on_axis,
                    screw_pitch_m_per_revolution=cfg.task.asset.pitch, end_frame_name='wound',
                    **turn),
        skills.release(duration_s=.16),
        skills.turn('axis', gripper_open=True, angle_deg=stroke, rotate_in_place=True, **turn),
        skills.grip(duration_s=(.08 - cfg.task.asset.grip_width) / .10 + .10),
        skills.release(duration_s=.4),
        skills.retreat('clear', hold_current_orientation=True, **goto),
    ]


def thread_at_tcp(cfg):
    return thread_commands(cfg, settle_on_axis=False)


def tune_thread(cfg, cycle_length=4):
    sequence = cfg.commands.pose_command
    stop = len(sequence.commands) - 2
    sequence.repeat_until_stage = (stop - cycle_length, stop, len(cfg.task.stages))
    cfg.events.expert_diversity.params['ranges'].update(turn_rate=(4.5, 4.5), reach_scale=(1., 1.))


def thread_task(name, fixture, part, body, entry, seat, pitch, height, jaw, tolerance, settle_on_axis=True):
    posed = (.5, .5, .5, .5)
    pinch = (.5, -.5, -.5, -.5)
    path = 'Manipuland/' + body
    targets = {
        'part': {'path': path, 'pos': (0., 0., 0.)},
        'grasp': {'path': path, 'pos': (0., 0., height), 'rot': pinch},
        'above': {'path': path, 'pos': (0., 0., height + .06), 'rot': pinch},
        'lift': {'pos': (entry + .035, -.145, 0.), 'rot': posed},
        'over_entry': {'pos': (entry + .035, 0., 0.), 'rot': posed},
        'entry': {'pos': (entry - .00025, 0., 0.), 'rot': posed},
        'axis': {'pos': (entry, 0., 0.)},
        'wound': {'pos': (entry, 0., 0.), 'rot': (0., -.5, -math.sqrt(.75), 0.)},
        'clear': {'pos': (entry + height + .08, 0., 0.)},
    }
    asset = simple.AssetCfg(
        name='thread', prim='Thread', usd=fixture, manipuland_usd=part,
        manipuland_pos=(.0001, -.145, 0.), manipuland_rot=posed,
        panel_pos=(0., 0., 0.), joint=None, joints={}, pitch=pitch, axial_reference=entry,
        frame_path='base', frame_rot=simple.IDENTITY, targets=targets, grasp_frame='grasp',
        mode='contact_grasp', grip_width=jaw, turn_step_deg=300.,
        solver={'nconmax': 800, 'njmax': 2400},
        robot_material={'static_friction_range': (.9, .9), 'dynamic_friction_range': (.8, .8)},
    )
    return FullTaskCfg(
        name=name, robot='franka', start=0., target=entry-seat, tolerance=tolerance,
        asset=asset, episode_length_s=120., predicates=(lift_thread, align_thread, seat_thread),
        stage_memory=('stage_index', 'stage_samples', 'thread_angle', 'thread_travel'),
        measure=thread_depth, retained=retains_thread,
        commands=thread_commands if settle_on_axis else thread_at_tcp,
        setup=setup_thread, tune=tune_thread,
    )


def lamp_commands(cfg):
    commands = thread_commands(cfg)
    turn, release, rewind, grip = commands[-6:-2]
    reacquire = commands[2].copy()
    finish_lead = commands[6].replace(
        target_frame_name='first_flank', distance_threshold=.0004, orientation_threshold_deg=1.,
    )
    unload = commands[6].replace(
        target_frame_name='axis', held_axis_offset=(0, .0007), velocity=.015,
        distance_threshold=.0003, orientation_threshold_deg=2.,
    )
    clear = commands[0].replace(target_frame_name='clear', hold_current_orientation=True, distance_threshold=.003)
    return [
        *commands[:-6], turn, finish_lead, commands[7].copy(), release, rewind, reacquire, grip,
        unload, turn.copy(), release.copy(), clear, rewind.copy(),
        reacquire.replace(hold_current_orientation=False, orientation_frame_name='clear'), grip.copy(),
        *commands[-2:],
    ]


def setup_lamp(cfg):
    setup_thread(cfg, grip_limit=None)


def tune_lamp(cfg):
    tune_thread(cfg, cycle_length=7)


def lamp_task():
    task = thread_task(
        'tighten_lamp', simple.assets.LAMP_FIXTURE_NEWTON_USD, simple.assets.LAMP_BULB_NEWTON_USD, 'Bulb',
        .039, .015, .00597, .076, .042, .0005,
    )
    task.asset.turn_step_deg = 240.
    c, s = math.cos(-math.tau/3), math.sin(-math.tau/3)
    task.asset.targets['first_flank'] = {
        'pos': (.039 - .00025 - task.asset.pitch*2/3, 0., 0.),
        'rot': ((c+s)/2, (c-s)/2, (c+s)/2, (c-s)/2),
    }
    task.asset.targets['clear']['rot'] = (0., 1., 0., 0.)
    return task.replace(commands=lamp_commands, setup=setup_lamp, tune=tune_lamp)


TASKS = {
    "tighten_lamp": lamp_task(),
    "tighten_m30_thread": thread_task(
        "tighten_m30_thread", simple.assets.M30_FIXTURE_NEWTON_USD, simple.assets.M30_NUT_NEWTON_USD,
        "Nut", .065, .015, .002, .012, .037, .0005,
    ),
    "insert_peg": thread_task(
        "insert_peg", simple.assets.PEG_FIXTURE_NEWTON_USD, simple.assets.PEG_NEWTON_USD, "Peg",
        .015, 0., .00125, .029, .002, .00035,
    ),
    "tighten_m8_thread": thread_task(
        "tighten_m8_thread", simple.assets.M8_FIXTURE_NEWTON_USD, simple.assets.M8_NUT_NEWTON_USD,
        "Nut", .045, .025, .00125, .010, .010, .00035, settle_on_axis=False,
    ),
    "open_small_valve": FullTaskCfg(
        name="open_small_valve", start=0., target=-math.tau, tolerance=0.,
        episode_length_s=90., predicates=(full_revolution,),
        asset=SMALL.replace(turn_step_deg=180., orientation_frame="fixture_grasp", targets={
            **SMALL.targets,
            "fixture_grasp": {"path": "Valve/Geometry/valvula_gaveta", "pos": (0., 0., 0.),
                              "rot": (.5, .5, .5, .5)},
        }),
    ),
    "open_high_torque_valve": FullTaskCfg(
        name="open_high_torque_valve", start=0., target=-math.tau, tolerance=0.,
        episode_length_s=120., predicates=(full_revolution,),
        asset=simple.ASSETS["high_torque_valve"].replace(
            frame_rot=(-.5, .5, .5, .5), turn_step_deg=180.,
            targets={
                "approaching": {"pos": (0., 0., .275)},
                "nut_grasp": {"pos": (0., 0., .167), "contact_pos": (0., 0., .1587),
                              "contact_length": .0067},
                "rotate_frame": {"pos": (0., 0., .1587)},
            },
        ),
    ),
    "open_ball_valve": FullTaskCfg(
        name="open_ball_valve", start=0., target=-math.pi / 2, tolerance=1e-4,
        episode_length_s=60., predicates=(quarter_turn,), asset=BALL, tune=tune_ball,
    ),
    "open_ball_valve_ring": FullTaskCfg(
        name="open_ball_valve_ring", start=0., target=-math.pi / 2, tolerance=1e-4,
        episode_length_s=90., predicates=(quarter_turn,), setup=fit_corpo4, tune=tune_ball,
        asset=BALL.replace(usd=simple.assets.BALL_VALVE_RING_USD,
                           solver={"nconmax": 800, "njmax": 2000}),
    ),
    "switch_circuit_breaker": FullTaskCfg(
        name="switch_circuit_breaker", start=math.pi / 6, target=-math.pi / 6,
        tolerance=math.radians(2.), episode_length_s=60., predicates=(hold_opposite_state,),
        asset=simple.ASSETS["circuit_breaker"],
    ),
    "turn_key": FullTaskCfg(
        name="turn_key", robot="franka", start=0., target=math.pi / 2, tolerance=.07,
        episode_length_s=180., pose=FIXED_POSE,
        predicates=(grasp_part, insert_key_vertically, turn_seated_key),
        measure=key_angle, retained=unlocked_key, commands=key_commands,
        asset=simple.AssetCfg(
            name="lock", prim="Lock", usd=simple.assets.KEY_FIXTURE_NEWTON_USD,
            manipuland_usd=simple.assets.LOOSE_KEY_NEWTON_USD,
            manipuland_pos=(-.008, -.14, 0.), panel_pos=(-.014, 0., 0.),
            joint=None, joints={}, frame_path="Geometry/lock", frame_rot=simple.IDENTITY,
            grasp_frame="grasp", mode="contact_grasp", grip_width=.0065,
            robot_material=simple.ASSETS["drawer"].robot_material,
            targets={
                **insert_targets(
                    "Manipuland/Geometry/key", (.07, .001136, 0.),
                    simple.ASSETS["key"].frame_rot, .065,
                    ((pos, simple.IDENTITY) for pos in (
                        (.055, -.14, 0.), (.025, -.001636, .000019), (-.003, -.001636, .000019),
                    )),
                ),
                "rotate_frame": {"pos": (0., -.001636, .000019)},
            },
        ),
    ),
    "press_covered_button": FullTaskCfg(
        name="press_covered_button", robot="franka", start=0.0, target=-0.010,
        tolerance=0.0005, persistent_goal=False, episode_length_s=60.0,
        predicates=(open_cover, press_button), setup=setup_button, tune=tune_button,
        asset=BUTTON.replace(targets={
            **BUTTON.targets,
            "lid_approaching": {"pos": (0.053, -0.0864, 0.0), "rot": LID_PINCH},
            "lid_grasp": {"pos": (0.006, -0.005, 0.0), "rot": LID_PINCH},
            "rotate_frame": {"pos": (-0.0034325, 0.0304632, 0.0), "rot": simple.FACE},
            "lid_clear": {"pos": (0.13, 0.09, 0.0)},
            "lid_back": {"pos": (0.28, 0.13, 0.0)},
            "button_clear": {"pos": (0.20, 0.06, 0.0), "rot": (0.0, 0.70710678, 0.70710678, 0.0)},
        }),
    ),
    "insert_drawer": FullTaskCfg(
        name="insert_drawer", robot="franka", start=math.hypot(.0224, .105), target=0.,
        tolerance=.0015, episode_length_s=120., pose=FIXED_POSE,
        predicates=(grasp_part, align_drawer, seat_part), measure=drawer_error,
        commands=insert_commands, tune=tune_insert,
        asset=simple.ASSETS["drawer"].replace(
            manipuland_pos=(-.0224, -.105, 0.),
            targets=insert_targets(
                "Manipuland/Geometry/drawer", (.04825, .001, .009),
                (0., -math.sqrt(.5), math.sqrt(.5), 0.), .075,
                (((x, y, z), (0., math.sin(math.radians(a)/2), 0., math.cos(math.radians(a)/2)))
                 for x, y, z, a in DRAWER_PATH),
            ),
        ),
    ),
    "insert_shock_absorber": FullTaskCfg(
        name="insert_shock_absorber", robot="franka", start=.10375, target=0., tolerance=.0015,
        episode_length_s=180., pose=FIXED_POSE,
        predicates=(grasp_part, align_eye, seat_part), measure=shock_error,
        commands=insert_commands, tune=tune_insert,
        asset=simple.AssetCfg(
            name="shock_free", prim="ShockPin", usd=simple.assets.SHOCK_PIN_FIXTURE_NEWTON_USD,
            manipuland_usd=simple.assets.SHOCK_PART_NEWTON_USD, manipuland_pos=(.015, -.105, .025),
            manipuland_rot=SHOCK_ROT, panel_pos=(0., 0., 0.), joint=None, joints={},
            frame_path="base", frame_rot=simple.IDENTITY, axial_reference=.028,
            grasp_frame="grasp", mode="contact_grasp", grip_width=.027,
            orientation_frame="approaching",
            robot_material=simple.ASSETS["drawer"].robot_material,
            targets={
                **insert_targets(
                    "Manipuland/Shock", (-.003, 0., .059), simple.IDENTITY, -.075,
                    (((.056, -.111, .025), (.211825, .977308, 0., 0.)),
                     ((.05804, -.0001, .02563), (0., .994522, 0., .104528)),
                     ((.03254, -.0001, .02563), (0., .994522, 0., .104528))),
                ),
                "approaching": {"pos": (.093, -.111, -.034), "rot": SHOCK_ROT},
            },
        ),
    ),
}
