#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, JointState
from trajectory_msgs.msg import JointTrajectoryPoint
from rclpy.duration import Duration as RclpyDuration

from tamp_interfaces.msg import PlanStep
from tamp_interfaces.srv import Plan, Execute, SetTampEnv, MoveToTarget, MoveToTargetJs, SetTampCfg
from builtin_interfaces.msg import Duration
from simulation_interfaces.srv import GetEntityState, SetSimulationState
from std_srvs.srv import SetBool

from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup

from typing import Optional, List, Dict
import copy
import json
import math
import time
import traceback

from cutamp.algorithm import run_cutamp, setup_cutamp
from cutamp.config import TAMPConfiguration, validate_tamp_config
from cutamp.constraint_checker import ConstraintChecker
from cutamp.scripts.utils import (
    default_constraint_to_mult,
    default_constraint_to_tol,
    setup_logging,
    get_tetris_tuned_constraint_to_mult,
)
import logging
from cutamp.cost_reduction import CostReducer
from cutamp.tamp_world import InitialStateCollisionError

from envs.utils import TAMPEnvManager, ENTITIES
from orchestration.planner_api import PlanningResult, with_explicit_pour_steps
from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig
import os as _os
import numpy as np
import random
import torch

from curobo.types.state import JointState as CuroboJointState
from curobo.types.math import Pose as CuroboPose
from curobo.types.base import TensorDeviceType
from std_msgs.msg import Float32, String
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy, QoSHistoryPolicy
import tf2_ros

import os
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
import csv



def _classify_plan_error(err):
    """Name a planner exception so an ENVIRONMENT fault is not scored as a
    planning failure.

    A run that dies because the GPU is full says nothing about whether the
    planner can solve the scene, but it reaches the trial CSV through the same
    field as a genuine "no satisfying particle" -- the real-glassware batch of
    2026-09-16 recorded 4/10 seeds as planning failures when every one of them
    was `CUDA out of memory` with 10.5 of 11.5 GiB held by unrelated training
    jobs. Those trials have to be EXCLUDED from a success rate, not counted
    against it, so the reason has to survive to the analysis.
    """
    name = type(err).__name__
    text = str(err)
    if "CUDA out of memory" in text or "CUDA_ERROR_OUT_OF_MEMORY" in text:
        return "CUDA_OOM"
    if "CUDA" in text and ("illegal memory access" in text or "device-side assert" in text):
        return "CUDA_FAULT"
    return name


class TAMP:

    def __init__(
        self,
        config: TAMPConfiguration,
        use_tetris_tuned_weights: bool = None,
    ):
        validate_tamp_config(config)

        self.config = config

        self.env = None

        self.current_env_name = "unknown"

        setup_logging()

        self.use_tetris_tuned_weights = use_tetris_tuned_weights

        self.constraint_to_mult = (
            get_tetris_tuned_constraint_to_mult() if self.use_tetris_tuned_weights else default_constraint_to_mult.copy()
        )
        self.cost_reducer = CostReducer(self.constraint_to_mult)
        self.constraint_checker = ConstraintChecker(default_constraint_to_tol.copy())
        self._log = logging.getLogger(__name__)

        self.curobo_plan = None
        self.total_num_satisfying = None

        self.max_attempts = 3
        # With a planning budget [s] the planner restarts until a plan is found
        # or the budget is spent, instead of stopping after max_attempts. An
        # attempt is only started inside the budget and nothing else depends on
        # it, so what has happened by any time t is the same for every budget
        # >= t: one run at the largest budget is censored at the smaller ones.
        self.plan_budget_s = float(os.environ.get("SDL_PLAN_BUDGET_S", "0") or 0)

        self.cmd_js_names = ["j1", "j2", "j3", "j4", "j5", "j6"]
        self.has_planned = False


    def update_config(self, config: TAMPConfiguration):
        if self.has_planned and config.robot != self.config.robot:
            raise RuntimeError(
                "robot configuration cannot change after planning in this process "
                f"({self.config.robot!r} -> {config.robot!r}); start the planner "
                "process assigned to that configuration"
            )
        self.config = config


    def update_env(
        self,
        name,
        poses: Dict[str, List[float]],
        movables: List[str],
        statics: List[str],
        ex_collision: List[str],
        rearrange_grid: str | None = None,
    ):
        self.current_env_name = name

        # A new manager produces an isolated world snapshot for every request.
        # Reusing the old manager mutated Cuboids in place and leaked state from
        # one task/trial into the next.
        env_manager = TAMPEnvManager()
        env_manager.update_entities(
            poses=poses,
            movables=movables,
            statics=statics,
            ex_collision=ex_collision,
            rearrange_grid=rearrange_grid,
        )

        if name == "transfer" :
            self.env, pour_region_pose = env_manager.load_env(name)
            self._log.info(f"pour_region_pose : {pour_region_pose}")
        else :
            self.env = env_manager.load_env(name)
        
    
    def plan(
        self,
        q_init: Optional[List[float]] = None,
        experiment_id: Optional[str] = None
    ):
        self.has_planned = True
        self.total_num_satisfying = 0
        self.last_plan_error = None

        # cuTAMP initialises its particles with torch.rand / torch.randint and
        # nothing seeded them, so the same layout can plan differently on two
        # runs: of five transfer seeds that failed on one 30-seed batch, four
        # succeeded when re-run unchanged. A single run is therefore not a
        # stable per-seed outcome, and a paired McNemar built on one compares
        # one draw against another.
        #
        # Seeding here does NOT fix that, and the attempt was measured rather
        # than assumed: with SDL_PLANNER_SEED set and the simulator's poses
        # identical to the recorded precision, two runs of seeds 7 and 14 still
        # returned different satisfying-particle counts (310 vs 272, 564 vs
        # 568). The residual nondeterminism is inside the CUDA work, so
        # reproducibility has to come from REPETITIONS, not from a seed: the
        # harness varies PLANNER_SEED_OFFSET across batches so repetitions are
        # deliberate draws over the same layouts rather than accidental ones,
        # and a per-seed success probability is estimated from them.
        self._plan_base_seed = None
        _seed_env = os.environ.get("SDL_PLANNER_SEED", "").strip()
        if _seed_env:
            try:
                self._plan_base_seed = int(_seed_env)
            except ValueError:
                self._log.warning(
                    "SDL_PLANNER_SEED=%r is not an int; leaving the planner "
                    "unseeded", _seed_env)

        start_time = time.time()
        attempts_used = 0
        success = False

        if self.plan_budget_s > 0:
            limit = "within %.0f s" % self.plan_budget_s
        else:
            limit = "of %d" % self.max_attempts
        if self.env is not None:
            while (time.time() - start_time < self.plan_budget_s if self.plan_budget_s > 0
                   else attempts_used < self.max_attempts):

                attempts_used += 1

                if self._plan_base_seed is not None:
                    _s = self._plan_base_seed * 1000 + attempts_used
                    random.seed(_s)
                    np.random.seed(_s % (2 ** 32))
                    torch.manual_seed(_s)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(_s)
                    self._log.info("[plan] seeded attempt %d with %d",
                                   attempts_used, _s)

                env = copy.deepcopy(self.env)

                try:
                    self.curobo_plan, self.total_num_satisfying = run_cutamp(
                        env=env,
                        config=self.config,
                        cost_reducer=self.cost_reducer,
                        constraint_checker=self.constraint_checker,
                        q_init=q_init,
                        experiment_id=experiment_id
                    )
                except Exception as e:
                    # Do NOT silently turn a planner crash into a fake "0 satisfying":
                    # doing so previously reported a genuinely SOLVED plan as a
                    # planning failure (and retried it 3x). Surface the FULL
                    # traceback so downstream crashes (e.g. an empty cuRobo
                    # trajectory in solve_curobo) are diagnosable. Retry behaviour
                    # is preserved by the enclosing loop.
                    self._log.exception(
                        "run_cutamp raised on attempt %d (%s) for env '%s'",
                        attempts_used, limit, self.current_env_name,
                    )
                    self.last_plan_error = e
                    self.total_num_satisfying = 0
                    # The same world is handed to every attempt, so a start
                    # state in collision stays in collision whatever the seed:
                    # restarting only spins until the budget (1472 attempts in
                    # 180 s on rtx5080_20261001c, perception seed 10).
                    if isinstance(e, InitialStateCollisionError):
                        self._log.error("not restarting: the initial state is in collision")
                        break

                if self.total_num_satisfying > 0:
                    success = True
                    break
        else:
            raise ValueError("update_env is needed before plan")

        # All attempts crashed (never reached a real 0-satisfying result): make the
        # failure visible rather than masquerading as "planned, found nothing".
        if not success and self.last_plan_error is not None:
            self._log.error(
                "TAMP planning failed on all %d attempt(s) for env '%s' due to an "
                "exception (see traceback above): %r",
                attempts_used, self.current_env_name, self.last_plan_error,
            )
        
        end_time = time.time()
        planning_time = end_time - start_time

        # # CSV 파일에 결과 로깅
        # self._log_planning_result(
        #     task_name=self.current_env_name,
        #     experiment_id=experiment_id,
        #     success=success,
        #     attempts=attempts_used,
        #     planning_time=planning_time
        # )

        failure_reason = ""
        if not success:
            failure_reason = (
                f"planner_exception:{_classify_plan_error(self.last_plan_error)}"
                if self.last_plan_error is not None else "no_satisfying_particles"
            )
        return PlanningResult(
            plan=self.curobo_plan,
            success=success,
            total_num_satisfying=int(self.total_num_satisfying or 0),
            attempts=attempts_used,
            planning_time_s=planning_time,
            failure_reason=failure_reason,
        )
    

    def motion_plan(
        self,
        q_init: List,
        ee_translation_goal: np.array,
        ee_orientation_goal: np.array,
    ):
        tensor_args = TensorDeviceType()

        _, _, timer, world = setup_cutamp(self.env, self.config, q_init)
        motion_gen = world.get_motion_gen(collision_activation_distance=self.config.world_activation_distance)
        if self.config.warmup_motion_gen:
            with timer.time("curobo_motion_gen_warmup"):
                motion_gen.warmup()

        plan_config = MotionGenPlanConfig(
            timeout=0.5, time_dilation_factor=self.config.time_dilation_factor
        )

        cu_js = CuroboJointState(
            position=tensor_args.to_device(q_init),
            velocity=tensor_args.to_device(q_init) * 0.0,
            acceleration=tensor_args.to_device(q_init) * 0.0,
            jerk=tensor_args.to_device(q_init) * 0.0,
            joint_names=self.cmd_js_names,
        )
        ik_goal = CuroboPose(
            position=tensor_args.to_device(ee_translation_goal),
            quaternion=tensor_args.to_device(ee_orientation_goal),
        )

        result = motion_gen.plan_single(cu_js.unsqueeze(0), ik_goal, plan_config)
        succ = result.success.item()
        if succ:
            cmd_plan = result.get_interpolated_plan().get_ordered_joint_state(self.cmd_js_names)
        else:
            return None
        
        return cmd_plan


    def motion_plan_js(
        self,
        q_init: List,
        q_des: List,
        env=None,
    ):
        """Joint-space motion from *q_init* to *q_des*, collision-checked in
        *env* (default: the current request's world).

        The motion generator is kept for as long as *env* is the same object:
        building and warming one takes 3-4 s, which a recovery scan used to pay
        at every leg of a sweep over a world that does not change."""
        tensor_args = TensorDeviceType()

        env = env if env is not None else self.env
        cached = getattr(self, "_js_motion_gen", None)
        if cached is not None and cached[0] is env:
            motion_gen = cached[1]
        else:
            _, _, timer, world = setup_cutamp(env, self.config, q_init)
            motion_gen = world.get_motion_gen(collision_activation_distance=self.config.world_activation_distance)
            if self.config.warmup_motion_gen:
                with timer.time("curobo_motion_gen_warmup"):
                    motion_gen.warmup()
            self._js_motion_gen = (env, motion_gen)

        plan_config = MotionGenPlanConfig(
            max_attempts=1, time_dilation_factor=self.config.time_dilation_factor
        )

        cu_js_init = CuroboJointState(
            position=tensor_args.to_device(q_init),
            velocity=tensor_args.to_device(q_init) * 0.0,
            acceleration=tensor_args.to_device(q_init) * 0.0,
            jerk=tensor_args.to_device(q_init) * 0.0,
            joint_names=self.cmd_js_names,
        )
        cu_js_des = CuroboJointState(
            position=tensor_args.to_device(q_des),
            velocity=tensor_args.to_device(q_des) * 0.0,
            acceleration=tensor_args.to_device(q_des) * 0.0,
            jerk=tensor_args.to_device(q_des) * 0.0,
            joint_names=self.cmd_js_names,
        )

        result = motion_gen.plan_single_js(cu_js_init.unsqueeze(0), cu_js_des.unsqueeze(0), plan_config)
        succ = result.success.item()
        if succ:
            cmd_plan = result.get_interpolated_plan().get_ordered_joint_state(self.cmd_js_names)
        else:
            return None
    
        return cmd_plan


    def _log_planning_result(self, task_name, experiment_id, success, attempts, planning_time):
        """
        Planning 결과를 CSV 파일로 저장합니다.
        """
        env_name = self.current_env_name
        log_file = "/home/home/sdl_ws/src/sdl_project/TAMP/tamp/logs/table_9/tranfer_stir_move/experiments.csv"
        file_exists = os.path.isfile(log_file)
        
        with open(log_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["trial", "env_name", "success", "planning_time_sec", "attempts", "total_num_satisfying"])
            
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            writer.writerow([
                timestamp, 
                env_name,
                success,
                f"{planning_time:.4f}",
                attempts, 
                self.total_num_satisfying
            ])
        
        self._log.info(f"Planning log saved to {log_file} (Task: {task_name}, Time: {planning_time:.4f}s)")

        

class TAMPServer(Node):

    def __init__(self, tamp):
        
        super().__init__("tamp_server")

        self.tamp: TAMP = tamp
        self.get_logger().info(f"Initialize TAMP Module ...")

        self.reentrant_group = ReentrantCallbackGroup()

        # variables
        self.plan_to_execute = None
        self.plan_index = 0
        self.current_plan_step = 0
        self.execute_plan_timer = None
        self.move_to_target_timer = None

        # duration between plan_steps 
        self.is_waiting_after_step = False
        self.wait_start_time = None
        self.wait_duration = RclpyDuration(seconds=0.4)

        # commands
        self.arm_commands_publisher = self.create_publisher(JointState, "isaac_arm_commands", 10)
        self.gripper_commands_cli = self.create_client(SetBool, "isaac_gripper_commands", callback_group=self.reentrant_group)

        # MAJOR-1 (REFACTOR.md III): before a gripper CLOSE the executor tells the
        # sim WHICH object the planner intends to grasp (the Pick op's target), so
        # the sim welds that object instead of the geometric-nearest one. Latched
        # (TRANSIENT_LOCAL + RELIABLE, depth 1) so the sim reliably has the name
        # by the time the close service is called, even across the DDS boundary.
        _latched_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.grasp_target_pub = self.create_publisher(String, "set_grasp_target", _latched_qos)
        # Publishes the op_name currently being executed so an external harness
        # can attribute measured carried-vessel tilt to the transport (MoveHolding)
        # phase specifically, separate from the pour (R3#2 theta_max question).
        self.current_op_pub = self.create_publisher(String, "tamp_current_op", _latched_qos)
        # Why a topic and not a Plan.srv field: the reason a plan failed has to
        # reach the trial harness, but adding a field to Plan.srv rebuilds
        # tamp_interfaces and every package that links it. Latched so the
        # harness reads the value even if it subscribes after the service call
        # returns.
        self.plan_failure_pub = self.create_publisher(
            String, "tamp_plan_failure_reason", _latched_qos)
        self.set_simulation_state_cli = self.create_client(SetSimulationState, "set_simulation_state", callback_group=self.reentrant_group)
        # Held around each plan; see _hold_plant_for_planning.
        self.hold_sim_cli = self.create_client(SetBool, "isaac_hold_for_planning", callback_group=self.reentrant_group)

        # TF
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        # Newest stamp seen from the cameras, i.e. "now" in the sensor clock.
        # Used only to age-check a perception pose; camera_info is chosen over
        # the image topic because it is tiny and shares the same clock.
        self._sensor_now = None
        for _cam in ("camera_1", "camera_2", "camera_3"):
            self.create_subscription(
                CameraInfo, "/%s/camera_info" % _cam, self._on_camera_info, 10)

        # Per request, perception state only: how each tagged vessel was
        # localized, the recovery scan's latched wrist views, and the world the
        # scan's motions are checked against (see _recovery_motion_world).
        self._loc_info = {}
        self._scan_cache = {}
        self._pending_entities = []
        self._recovery_env = None
        self._perception_report = {}
        # What perception put into the World State against the simulator's own
        # poses, and what the check before execution found: one JSON object per
        # plan, latched like tamp_plan_failure_reason, for the trial harness.
        self.perception_report_pub = self.create_publisher(
            String, "tamp_perception_report", _latched_qos)

        # subscription
        self.joint_states_subscription = self.create_subscription(JointState, "isaac_joint_states", self.joint_states_cb, 10)

        # services
        self.plan_srv = self.create_service(
            Plan, 'tamp_plan', self.tamp_plan_cb, 
            callback_group=self.reentrant_group
        )
        self.execute_srv = self.create_service(
            Execute, 'plan_execute', self.execute_plan_cb, 
            callback_group=self.reentrant_group
        )
        self.set_tamp_env_srv = self.create_service(
            SetTampEnv, 'set_tamp_env', self.set_tamp_env_cb, 
            callback_group=self.reentrant_group
        )
        self.set_tamp_cfg_srv = self.create_service(
            SetTampCfg, 'set_tamp_cfg', self.set_tamp_cfg_cb,
            callback_group=self.reentrant_group
        )
        self.move_to_target_srv = self.create_service(
            MoveToTarget, 'move_to_target', self.move_to_target_cb,
            callback_group=self.reentrant_group
        )
        self.move_to_target_js_srv = self.create_service(
            MoveToTargetJs, 'move_to_target_js', self.move_to_target_js_cb,
            callback_group=self.reentrant_group
        )
        
        # clients
        self.get_entity_state_cli = self.create_client(
            GetEntityState, 'get_entity_state',
            callback_group=self.reentrant_group
        )

        # robot states
        self.joint_states = JointState()
        self.arm_commands = JointState()

        # operator
        self.last_operator = None
        self.saved_state_after_operator = None 

        # Whether the gripper is closed on something. The perception recovery
        # ladder refuses to move an arm that is holding a vessel, so this has
        # to be maintained on EVERY plant -- the real server sets it in its own
        # execute_gripper_action for the same reason.
        self._holding = False
        #: _perception_pose calls made for the entity currently being localized.
        self._recovery_attempts = 0

        self.scale = 0.0
        self.scale_sub = self.create_subscription(
            Float32, "raw_scale_data",
            self.scale_cb, 10
        )


    # # Using Tag Data
    # async def set_tamp_env_cb(self, request, response):

    #     env_name = request.env_name
    #     entities = request.entities
    #     movables = request.movables
    #     statics = request.statics
    #     ex_collision = request.ex_collision

    #     entities_states = {
    #         "poses": {},
    #         "movables": movables,
    #         "statics": statics,
    #         "ex_collision": ex_collision,
    #     }

    #     for entity in entities:
    #         # 1. Perception Node에서 발행하는 TF를 최우선으로 찾습니다. (예: beaker)
    #         target_frame = f"{entity}"
            
    #         try:
    #             # TF Buffer에서 베이스 링크 기준 최신 변환값을 가져옵니다.
    #             trans = self.tf_buffer.lookup_transform(
    #                 'base_link', 
    #                 target_frame, 
    #                 rclpy.time.Time()
    #             )
                
    #             # [꿀팁] 이전 단계에서 발견한 깊이 오차 보정 (Z축 Grounding)
    #             # 물체가 비커나 플라스크일 경우 테이블 높이(0.002)로 Z값을 강제 고정하여 파지 안정성을 높입니다.
    #             z_value = trans.transform.translation.z
    #             if entity in ["beaker", "flask"]:
    #                 z_value = 0.002 
                
    #             entity_pose = [
    #                 trans.transform.translation.x,
    #                 trans.transform.translation.y,
    #                 z_value + 0.01,  # 기존의 여유 충돌 값(+0.01) 유지
    #                 trans.transform.rotation.w,
    #                 trans.transform.rotation.x,
    #                 trans.transform.rotation.y,
    #                 trans.transform.rotation.z
    #             ]
    #             entities_states["poses"][entity] = entity_pose
    #             self.get_logger().info(f"[{entity}] TF Pose 획득 완료 (Frame: {target_frame})")

    #         except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
    #             # 2. TF 트리에 없는 정적 물체(table, stirrer 등)는 기존처럼 시뮬레이션 서비스로 획득합니다.
    #             self.get_logger().info(f"[{entity}] TF가 없어 Isaac Sim 서비스로 대체합니다.")
                
    #             if not self.get_entity_state_cli.wait_for_service(timeout_sec=1.0):
    #                 self.get_logger().warn('GetEntityState service not available, skipping...')
    #                 continue

    #             get_entity_state_request = GetEntityState.Request()
    #             get_entity_state_request.entity = "/World/" + entity

    #             get_entity_state_response = await self.get_entity_state_cli.call_async(get_entity_state_request)

    #             if get_entity_state_response.result.result == 1:
    #                 entity_pose = [
    #                     get_entity_state_response.state.pose.position.x,
    #                     get_entity_state_response.state.pose.position.y,
    #                     get_entity_state_response.state.pose.position.z + 0.01,
    #                     get_entity_state_response.state.pose.orientation.w,
    #                     get_entity_state_response.state.pose.orientation.x,
    #                     get_entity_state_response.state.pose.orientation.y,
    #                     get_entity_state_response.state.pose.orientation.z
    #                 ]
    #                 entities_states["poses"][entity] = entity_pose

    #     response.success = True

    #     self.tamp.update_env(
    #         name=env_name,
    #         poses=entities_states["poses"],
    #         movables=entities_states["movables"],
    #         statics=entities_states["statics"],
    #         ex_collision=entities_states["ex_collision"]
    #     )

    #     return response
    
    # World State source. "ground_truth" reads the simulator's own poses;
    # "perception" reads the AprilTag pipeline's fused TF for the tagged
    # vessels and the simulator only for the untagged furniture (table,
    # stirrer, trays), which carries no tag in either the simulated or the
    # physical cell. Set with SDL_STATE_SOURCE.
    PERCEPTION_ENTITIES = ("beaker", "flask")

    # A perception pose older than this is not a current observation. Detection
    # is intermittent for a partly occluded tag, and a TF buffer keeps the last
    # transform indefinitely, so without an age check a planning trial can be
    # built on a pose measured a minute earlier and still be reported as
    # perception-in-the-loop.
    PERCEPTION_MAX_AGE_S = float(os.environ.get("SDL_PERCEPTION_MAX_AGE_S", "2.0"))
    # ...and one stamped this far AFTER the newest image predates a clock
    # restart (see _on_camera_info). Normally the age is >= 0: a detection
    # carries its image's stamp, and camera_info with that stamp comes first.
    PERCEPTION_FUTURE_TOL_S = 1.0

    # ---- perception recovery -------------------------------------------
    #
    # What happens when a tagged vessel is NOT localized. Before this the
    # answer was "fail the request on the first look", which is not what the
    # manuscript describes: III-C2 and V-B both say the executor waits up to
    # 5 s for a re-detection before it halts and reports the affected object.
    # That wait did not exist in the code. L0 below is it.
    #
    # Every rung either produces a REAL observation or gives up. None of them
    # substitutes a pose from anywhere else: a request that falls off the end
    # is a perception failure and is recorded as one, for the reason
    # set_tamp_env_cb states.
    #
    #   L0 wait     re-poll the same viewpoint (the manuscript's 5 s)
    #   L1 retreat  park the arm at home, in case the arm is the occluder,
    #               then re-poll
    #   L2 scan     sweep the arm to carry a wrist camera somewhere else,
    #               polling as it goes
    RECOVERY_ENABLED = os.environ.get("SDL_RECOVERY", "1") == "1"
    RECOVERY_WAIT_S = float(os.environ.get("SDL_RECOVERY_WAIT_S", "5.0"))
    RECOVERY_POLL_S = float(os.environ.get("SDL_RECOVERY_POLL_S", "0.25"))
    #: L1 is off since 09-30. It never moved in any campaign: it ran before the
    #: request's world existed and refused ("no world model yet"). At a trial's
    #: first request the arm is at its start pose anyway, and L2 moves the
    #: camera that can actually look somewhere else.
    RECOVERY_RETREAT = os.environ.get("SDL_RECOVERY_RETREAT", "0") == "1"

    #: L2, on since 09-30: the wrist camera (camera_3, isaacsim Task) is in the
    #: paper's scene, so sweeping the arm now moves a viewpoint. As in
    #: cho_robot_project's occlusion_recovery, the arm visits fixed viewpoints,
    #: dwells at each, and stops at the first one whose wrist camera sees the
    #: object; that pose is latched before the arm goes back.
    RECOVERY_SCAN = os.environ.get("SDL_RECOVERY_SCAN", "1") == "1"
    RECOVERY_SCAN_S = float(os.environ.get("SDL_RECOVERY_SCAN_S", "90.0"))
    #: Time at each viewpoint for the detector to see the tag once the arm is
    #: still, and the window whose wrist samples are averaged into the latched
    #: pose [s].
    RECOVERY_DWELL_S = float(os.environ.get("SDL_RECOVERY_DWELL_S", "1.5"))
    RECOVERY_LATCH_S = float(os.environ.get("SDL_RECOVERY_LATCH_S", "0.5"))

    #: Where L1 parks the arm: the configuration tamp_client.py do_home()
    #: sends, so "retreated" is a pose an operator already recognises.
    RECOVERY_HOME = [
        float(v) for v in os.environ.get(
            "SDL_RECOVERY_HOME", "0.0,-1.05,-2.18,-1.57,1.57,0.0").split(",")
    ]

    #: L2's viewpoints, as absolute 6-joint configurations separated by ";",
    #: solved by scripts/trials/solve_scan_poses.py --look for the wrist mount in
    #: perception/perception_manager/config/wrist_camera.yaml: the optical axis
    #: aimed from 0.38 m at points (0.36|0.60, 0.05|0.25|0.45) on the beaker's
    #: tag plane (z 0.18 m; the flask's plate is at 0.20 m), tilted 37-47 deg
    #: from vertical. A camera 0.22 m out from the wrist cannot look straight
    #: down from high enough to take in the region; an oblique view can. Scored
    #: by the same script, the six contain both tag plates, whole and 20 px
    #: inside the frame, on 30/30 evaluated layouts, and miss 2 (beaker) and 10
    #: (flask) of 2000 fresh draws from the randomizer's distribution.
    #: Ordered as a serpentine so consecutive legs are neighbours.
    SCAN_POSES = [
        [float(v) for v in leg.split(",")]
        for leg in os.environ.get(
            "SDL_RECOVERY_SCAN_POSES",
            "0.0661,-0.7172,-1.8296,-1.6981,1.7875,-0.0001;"
            "0.1611,-1.0577,-1.8622,-1.1878,1.6635,-0.0001;"
            "0.3440,-1.1838,-1.8276,-1.0923,1.7993,-0.0001;"
            "0.2619,-0.8407,-1.9063,-1.5114,2.0041,-0.0003;"
            "0.5370,-1.1199,-1.8965,-1.2078,2.1067,-0.0003;"
            "0.5608,-1.3965,-1.7271,-0.9492,1.8494,-0.0002"
        ).split(";") if leg.strip()
    ]

    # ---- the check before the arm moves ---------------------------------
    #
    # Planning takes seconds, and the world can change in them. After a plan
    # and before execution, the fixed cameras look again; an object within
    # VERIFY_TOL_M (xy) of where it was planned has not moved and the plan
    # stands. Further than that, it moved: it is localized again and the plan
    # is redone, once. A pose the recovery scan produced is the better one
    # (the wrist camera sees the tag from 0.3-0.5 m), so a fixed-camera view
    # that agrees with it keeps it rather than replacing it, and a fixed view
    # that still sees nothing -- the reason the scan ran -- keeps it too.
    # 15 mm is cho_robot_project's replay tolerance (object_layout.py), well
    # above both views' measured error.
    VERIFY_BEFORE_EXECUTION = os.environ.get("SDL_VERIFY_BEFORE_EXECUTION", "1") == "1"
    VERIFY_TOL_M = float(os.environ.get("SDL_VERIFY_TOL_M", "0.015"))
    VERIFY_WAIT_S = float(os.environ.get("SDL_VERIFY_WAIT_S", "3.0"))

    def _on_camera_info(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self._sensor_now is not None and t < self._sensor_now - 1.0:
            # The simulator rebuilt its world (every trial's tool change does)
            # and its clock started again from zero. tf2 then takes every new
            # transform for "data from the past" (TF_OLD_DATA) and goes on
            # answering with the ones from before, for as long as the old
            # stamps stay newest -- about 20 s, with stale perception poses and
            # a wrist camera on an arm that has since moved. Static transforms
            # survive a clear.
            self.get_logger().warn(
                "[state] sensor clock went back %.1f s -> %.1f s (simulator "
                "rebuilt); clearing the TF buffer" % (self._sensor_now, t))
            self.tf_buffer.clear()
            self._sensor_now = t
            return
        if self._sensor_now is None or t > self._sensor_now:
            self._sensor_now = t

    #: Which of perception_manager's frames an observation is read from: the
    #: fixed cell cameras alone, the wrist camera alone, or the object's own
    #: frame (the wrist camera replaces the fixed pair while it sees the tag).
    PERCEPTION_FRAME_SUFFIX = {"fixed": "_fixed", "wrist": "_wrist", "fused": ""}

    def _observe(self, entity, which="fixed", newer_than=None, quiet=False):
        """base_link -> *entity* as camera group *which* sees it, or None.

        Returns (pose, stamp): the pose in the ground-truth path's convention
        (the object's own pose, w-first quaternion, no z correction -- the
        planner lift is applied downstream in envs/utils.py, so adding one here
        would double it) and its sensor-clock stamp. With *newer_than*, only an
        observation stamped after it counts, i.e. a new image rather than the
        last one before the simulator was held.
        """
        frame = entity + self.PERCEPTION_FRAME_SUFFIX[which]
        try:
            t = self.tf_buffer.lookup_transform("base_link", frame, rclpy.time.Time())
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as exc:
            if not quiet:
                self.get_logger().warn(
                    "[state] %s has no perception pose (%s): %s" % (entity, which, exc))
            return None
        stamp = t.header.stamp.sec + t.header.stamp.nanosec * 1e-9
        # Compare in the SENSOR clock, not the wall clock. Isaac Sim stamps its
        # rendered images from a simulation clock that starts at zero, so the
        # fused transform's stamp and self.get_clock() are ~1.8e9 s apart and a
        # wall-clock age rejects every pose.
        if self._sensor_now is None:
            if not quiet:
                self.get_logger().warn(
                    "[state] no camera_info seen yet, so a perception pose's age "
                    "cannot be checked; treating %s as not localized" % entity)
            return None
        age = self._sensor_now - stamp
        if age < -self.PERCEPTION_FUTURE_TOL_S:
            # Stamped after the newest image: seen before the simulator rebuilt
            # its world and restarted its clock, and delivered after the buffer
            # was cleared for it. tf2 answers with it for as long as its stamp
            # stays the newest, so the pose would be the scene before the
            # rebuild (20261001f: 34 of 90 perception trials planned from such
            # a pose, one of them 77 mm off). Clear again and wait for a new one.
            if not quiet:
                self.get_logger().warn(
                    "[state] %s perception pose (%s) is stamped %.1f s after the "
                    "newest image (from before the simulator rebuilt); clearing "
                    "the TF buffer, not localized" % (entity, which, -age))
            self.tf_buffer.clear()
            return None
        if age > self.PERCEPTION_MAX_AGE_S:
            if not quiet:
                self.get_logger().warn(
                    "[state] %s perception pose (%s) is %.1f s old (limit %.1f s); "
                    "treating it as not localized" % (entity, which, age,
                                                      self.PERCEPTION_MAX_AGE_S))
            return None
        if newer_than is not None and stamp <= newer_than:
            return None
        p, q = t.transform.translation, t.transform.rotation
        if not quiet:
            self.get_logger().info(
                "[state] %s from perception (%s) at (%.4f, %.4f, %.4f), age %.2f s"
                % (entity, which, p.x, p.y, p.z, age))
        return [p.x, p.y, p.z, q.w, q.x, q.y, q.z], stamp

    def _perception_pose(self, entity):
        """The fixed cameras' pose for *entity*, or None (see `_observe`).

        The name the ladder has always polled; the real server overrides it to
        read cho_object_pose instead of TF.
        """
        got = self._observe(entity, "fixed")
        return None if got is None else got[0]

    def _log_recovery(self, entity, outcome, stage, started, reason=None):
        """One fixed-format line per localization attempt.

        Fixed format because it is the raw material for a reported number: how
        often recovery rescued a trial and how long it took is exactly the
        "influence on planning success" R1 asked about, and a grep over the run
        logs has to be able to produce it without parsing prose.

            [recovery] entity=beaker outcome=recovered stage=retreat elapsed_s=7.31 attempts=29

        outcome is one of immediate | recovered | failed | skipped, stage one
        of wait | retreat | scan.
        """
        line = ("[recovery] entity=%s outcome=%s stage=%s elapsed_s=%.2f "
                "attempts=%d" % (entity, outcome, stage,
                                 time.monotonic() - started,
                                 self._recovery_attempts))
        if reason:
            line += " reason=%s" % reason
        self.get_logger().info(line)

    def _poll_perception_pose(self, entity, timeout_s):
        """Re-try `_perception_pose` for up to *timeout_s*; first hit wins.

        Blocking on purpose. `set_tamp_env_cb` is declared async, but an rclpy
        coroutine is not driven by an asyncio loop -- `await asyncio.sleep`
        never resumes there -- which is why the motion path in this file also
        sleeps with `time.sleep`. Sleeping this callback does not stop a pose
        from arriving: the executor is a MultiThreadedExecutor over a
        ReentrantCallbackGroup, so the TF, camera_info and object-pose
        callbacks that would produce one keep running on the other threads.

        Calls `self._perception_pose`, so a subclass that reads its poses from
        somewhere else (the real server reads cho_object_pose topics rather
        than TF) is polled through its own implementation.
        """
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while time.monotonic() < deadline:
            time.sleep(self.RECOVERY_POLL_S)
            self._recovery_attempts += 1
            pose = self._perception_pose(entity)
            if pose is not None:
                return pose
        return None

    def _recovery_motion_world(self):
        """The world model a recovery motion is collision-checked against.

        Recovery runs before `update_env` for the current request -- there is
        no complete World State yet, that is the problem being recovered from.
        set_tamp_env_cb builds what is known (the untagged furniture from the
        simulator, the vessels localized so far) into `_recovery_env` first; a
        vessel not yet seen is, necessarily, missing from it, which is why the
        scan's viewpoints are high above the bench. Without that (the real
        server), the model the PREVIOUS request built, or None.
        """
        env = getattr(self, "_recovery_env", None)
        return env if env is not None else getattr(self.tamp, "env", None)

    def _replay_js(self, plan, dt):
        """Stream a joint-space plan to the plant at *dt* per waypoint."""
        for i in range(plan.position.shape[0]):
            self._publish_arm_command(plan.position[i].tolist(), plan.joint_names)
            time.sleep(dt)

    def _latch_wrist(self, entity, after):
        """Average the wrist camera's views of *entity* newer than *after* over
        RECOVERY_LATCH_S; None if it has none. The position is averaged, the
        orientation is the newest sample's."""
        samples, last = [], after
        end = time.monotonic() + self.RECOVERY_LATCH_S
        while time.monotonic() < end:
            got = self._observe(entity, "wrist", newer_than=last, quiet=True)
            if got is not None:
                samples.append(got[0])
                last = got[1]
            time.sleep(0.05)
        if not samples:
            return None
        pose = list(samples[-1])
        for k in range(3):
            pose[k] = sum(p[k] for p in samples) / len(samples)
        self.get_logger().info(
            "[recovery] latched %s from %d wrist sample(s) at (%.4f, %.4f, %.4f)"
            % (entity, len(samples), pose[0], pose[1], pose[2]))
        return pose

    def _recovery_retreat(self):
        """L1: park the arm at RECOVERY_HOME. True only if it got there.

        Planned, never interpolated. A blind joint-space ramp from wherever the
        previous plan left the arm to home crosses the bench, and the whole
        reason this runs is that the scene is not fully known -- driving an
        unplanned path through it to fix a perception problem would trade a
        failed trial for a collision.
        """
        q = self._arm_q()
        if not q:
            self.get_logger().warn(
                "[recovery] no measured arm configuration; not retreating")
            return False

        if self._recovery_motion_world() is None:
            self.get_logger().warn(
                "[recovery] no world model yet (update_env has not run in this "
                "process), so a retreat cannot be collision-checked; not "
                "retreating")
            return False

        try:
            plan = self.tamp.motion_plan_js(list(q), list(self.RECOVERY_HOME),
                                            env=self._recovery_motion_world())
        except Exception:
            self.get_logger().error(
                "[recovery] retreat planning raised:\n%s" % traceback.format_exc())
            return False

        if plan is None:
            self.get_logger().warn(
                "[recovery] no collision-free path to the retreat pose; giving "
                "up on this rung rather than interpolating there blindly")
            return False

        # The last request's world, not this one's -- said out loud because it
        # is the one assumption this motion rests on.
        self.get_logger().info(
            "[recovery] retreating to %s, planned against the world state of "
            "the previous request" % (
                " ".join("%.3f" % v for v in self.RECOVERY_HOME),))

        if not self._start_execution():
            self.get_logger().warn(
                "[recovery] the plant refused the arm; not retreating")
            return False

        dt = float(_os.environ.get("SDL_EXEC_DT", "0.04"))
        reached = False
        try:
            for i in range(plan.position.shape[0]):
                self._publish_arm_command(
                    plan.position[i].tolist(), plan.joint_names)
                time.sleep(dt)
            reached = True
        except Exception:
            # Broad on purpose: the real plant raises EStopRequested and
            # ChoCommandFailed, neither of which this module can import
            # without depending on the hardware package. A recovery motion
            # that was refused is a failed rung, and the reason is logged
            # rather than swallowed.
            self.get_logger().error(
                "[recovery] retreat aborted:\n%s" % traceback.format_exc())
        finally:
            self._finish_execution(reached)
        return reached

    def _recovery_scan(self, entity, deadline):
        """L2: carry the wrist camera over the bench until it sees *entity*.

        The arm visits SCAN_POSES in order, each leg planned with
        `motion_plan_js` (an unplannable leg is skipped, not forced), and dwells
        RECOVERY_DWELL_S at each for images taken after it stopped. The first
        viewpoint whose wrist camera sees the tag ends the sweep, and the pose
        is latched there, before the arm leaves (a wrist view expires with the
        view). Any other pending vessel it sees on the way is latched too, into
        `_scan_cache`, so a second localization does not sweep again. The arm
        then goes back, planned, to where it started, so the plan that follows
        starts from the trial's own start configuration.
        """
        world = self._recovery_motion_world()
        if world is None:
            self.get_logger().warn("[recovery] no world model; not scanning")
            return None
        legs = [list(q) for q in self.SCAN_POSES]
        if not legs:
            self.get_logger().warn("[recovery] no scan poses configured; not scanning")
            return None
        q_start = self._arm_q()
        if not q_start:
            self.get_logger().warn("[recovery] no measured arm configuration; not scanning")
            return None
        q_start = list(q_start)
        if not self._start_execution():
            self.get_logger().warn("[recovery] the plant refused the arm; not scanning")
            return None

        dt = float(_os.environ.get("SDL_EXEC_DT", "0.04"))
        # One sweep for every pending vessel the fixed cameras cannot see right
        # now, as cho_robot_project's single_pass does: sweeping for each in
        # turn went over the same viewpoints again, and back to the start in
        # between. A vessel the fixed cameras do see is left to them.
        pending = [e for e in getattr(self, "_pending_entities", [entity])
                   if e not in self._scan_cache
                   and (e == entity or self._perception_pose(e) is None)]
        if entity not in pending:
            pending.append(entity)
        moved = False
        try:
            for li, leg in enumerate(legs):
                if all(e in self._scan_cache for e in pending) or time.monotonic() >= deadline:
                    break
                q = self._arm_q()
                try:
                    plan = self.tamp.motion_plan_js(list(q), list(leg), env=world)
                except Exception:
                    self.get_logger().error(
                        "[recovery] scan leg planning raised:\n%s" % traceback.format_exc())
                    break
                if plan is None:
                    self.get_logger().info(
                        "[recovery] scan leg %d is not reachable collision-free; skipping it" % li)
                    continue
                self._replay_js(plan, dt)
                moved = True
                arrived = self._sensor_now
                end = time.monotonic() + self.RECOVERY_DWELL_S
                while time.monotonic() < end:
                    time.sleep(self.RECOVERY_POLL_S)
                    self._recovery_attempts += 1
                    seen = [e for e in pending if e not in self._scan_cache
                            and self._observe(e, "wrist", newer_than=arrived, quiet=True)]
                    for e in seen:
                        pose = self._latch_wrist(e, arrived)
                        if pose is not None:
                            self._scan_cache[e] = {"pose": pose, "leg": li}
                    if all(e in self._scan_cache for e in pending):
                        break
                self.get_logger().info(
                    "[recovery] scan leg %d: latched %s of %s" % (
                        li, sorted(e for e in pending if e in self._scan_cache), sorted(pending)))
        except Exception:
            self.get_logger().error("[recovery] scan aborted:\n%s" % traceback.format_exc())
        finally:
            if moved:
                try:
                    back = self.tamp.motion_plan_js(list(self._arm_q()), q_start, env=world)
                except Exception:
                    back = None
                    self.get_logger().error(
                        "[recovery] return planning raised:\n%s" % traceback.format_exc())
                if back is not None:
                    self._replay_js(back, dt)
                    time.sleep(0.5)
                else:
                    self.get_logger().error(
                        "[recovery] could not plan the way back to the start "
                        "configuration; the plan will start where the scan ended")
            self._finish_execution(entity in self._scan_cache)
        return self._scan_cache.get(entity, {}).get("pose")

    def _localize_with_recovery(self, entity):
        """A perception pose for *entity*, with the recovery ladder behind it.

        The single entry point both `set_tamp_env_cb` implementations use, so
        the simulated and the physical path recover identically and a rung
        added here reaches both. The fixed cameras are asked first
        (`_perception_pose`, which the real server overrides); the wrist camera
        only through the scan. Records how the pose was obtained in
        `_loc_info[entity]` (source fixed | recovery, the stage, the time).

        Returns None when every rung failed, and the caller then does what it
        did before: fail the request. Nothing here falls back to ground truth.
        """
        started = time.monotonic()
        self._recovery_attempts = 1
        if not hasattr(self, "_loc_info"):
            self._loc_info = {}
        if not hasattr(self, "_scan_cache"):
            self._scan_cache = {}

        def done(pose, source, outcome, stage, reason=None):
            self._log_recovery(entity, outcome, stage, started, reason=reason)
            self._loc_info[entity] = {
                "source": source if pose is not None else "failed",
                "stage": stage, "outcome": outcome,
                "elapsed_s": round(time.monotonic() - started, 2)}
            return pose

        pose = self._perception_pose(entity)
        if pose is not None:
            return done(pose, "fixed", "immediate", "wait")

        # Seen by the wrist camera during an earlier scan of this request.
        cached = self._scan_cache.get(entity)
        if cached is not None:
            return done(cached["pose"], "recovery", "recovered", "scan")

        if not self.RECOVERY_ENABLED:
            return done(None, None, "failed", "wait", reason="disabled")

        # L0 -- the wait the manuscript already describes.
        self.get_logger().warn(
            "[recovery] %s not localized; waiting up to %.1f s for a "
            "re-detection" % (entity, self.RECOVERY_WAIT_S))
        pose = self._poll_perception_pose(entity, self.RECOVERY_WAIT_S)
        if pose is not None:
            return done(pose, "fixed", "recovered", "wait")

        stage = ("retreat" if self.RECOVERY_RETREAT
                 else ("scan" if self.RECOVERY_SCAN else None))
        if stage is None:
            return done(None, None, "failed", "wait")

        if self._holding:
            # Not a conservatism that can be traded away. The gripper is
            # holding a vessel, the planner's upright constraint holds only
            # along the path it planned, and on hardware the vessel has liquid
            # in it. Losing the trial is the cheaper outcome.
            self.get_logger().warn(
                "[recovery] the gripper is holding something; a recovery "
                "motion would carry it, so this fails closed instead")
            return done(None, None, "skipped", stage, reason="holding")

        # L1 -- the arm itself may be what is in the way (off by default).
        if self.RECOVERY_RETREAT:
            if self._recovery_retreat():
                pose = self._poll_perception_pose(entity, self.RECOVERY_WAIT_S)
                if pose is not None:
                    return done(pose, "fixed", "recovered", "retreat")
            stage = "retreat"

        # L2 -- move the wrist camera's viewpoint.
        if self.RECOVERY_SCAN:
            stage = "scan"
            pose = self._recovery_scan(
                entity, time.monotonic() + self.RECOVERY_SCAN_S)
            if pose is not None:
                return done(pose, "recovery", "recovered", "scan")

        return done(None, None, "failed", stage)

    async def _ground_truth_pose(self, entity):
        """The simulator's own pose of /World/<entity>, or None."""
        req = GetEntityState.Request()
        req.entity = "/World/" + entity
        res = await self.get_entity_state_cli.call_async(req)
        if res.result.result != 1:
            return None
        p, o = res.state.pose.position, res.state.pose.orientation
        return [p.x, p.y, p.z, o.w, o.x, o.y, o.z]

    def _build_recovery_env(self, poses, statics):
        """A collision world from what is known so far, for recovery motions.

        *poses* are the entities localized so far (the simulator's furniture,
        the vessels perception has found); *statics* the request's own. One of
        them has to be a movable for cuTAMP's world, and nothing is planned on
        it. A vessel perception has not found is not in it -- nothing can be.
        """
        known = [n for n in poses if n in ENTITIES]
        movable = next((n for n in self.PERCEPTION_ENTITIES if n in poses),
                       next((n for n in known if n != "table"), None))
        if movable is None:
            return None
        names = []
        for n in list(known) + list(statics):
            if n != movable and n not in names and n in ENTITIES:
                names.append(n)
        try:
            mgr = TAMPEnvManager()
            # copies: update_entities lifts vessel z in place
            mgr.update_entities(poses={n: list(poses[n]) for n in poses if n in ENTITIES},
                                movables=[movable], statics=names, ex_collision=[])
            return mgr.load_env("default")
        except Exception:
            self.get_logger().error(
                "[recovery] could not build a world for recovery motions:\n%s"
                % traceback.format_exc())
            return None

    @staticmethod
    def _pose_error(pose, gt):
        """Perceived minus simulator pose: xy and z [mm], yaw [deg] (wrapped)."""
        def yaw(q):
            w, x, y, z = q
            return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        dyaw = (yaw(pose[3:7]) - yaw(gt[3:7]) + 180.0) % 360.0 - 180.0
        return {"err_xy_mm": round(1000 * math.hypot(pose[0] - gt[0], pose[1] - gt[1]), 2),
                "err_z_mm": round(1000 * (pose[2] - gt[2]), 2),
                "err_yaw_deg": round(dyaw, 2),
                "pose": [round(v, 5) for v in pose[:3]],
                "gt": [round(v, 5) for v in gt[:3]]}

    def _publish_perception_report(self):
        self.perception_report_pub.publish(String(data=json.dumps(self._perception_report)))

    async def set_tamp_env_cb(self, request, response):

        while not self.get_entity_state_cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('service not available, waiting again...')

        state_source = os.environ.get("SDL_STATE_SOURCE", "ground_truth").strip()
        if state_source not in ("ground_truth", "perception"):
            self.get_logger().error(
                "[state] unknown SDL_STATE_SOURCE %r; refusing to guess"
                % state_source)
            response.success = False
            return response

        env_name = request.env_name
        entities = list(request.entities)
        perceived = [e for e in entities
                     if state_source == "perception" and e in self.PERCEPTION_ENTITIES]

        entities_states = {
            "poses": {},
            "movables": request.movables,
            "statics": request.statics,
            "ex_collision": request.ex_collision,
            "rearrange_grid": request.rearrange_grid,
        }

        # 1. The simulator, for everything it is asked about. A tagged vessel's
        # pose from here is kept ONLY to score perception against afterwards;
        # it never reaches the World State in the perception condition.
        sources, gt = {}, {}
        for entity in entities:
            pose = await self._ground_truth_pose(entity)
            if pose is None:
                if env_name in ("transfer_real_beakers", "place_real"):
                    # An entity the simulator does not report keeps its ENTITIES
                    # placeholder pose -- the world origin, or a riser's own
                    # placeholder -- and the planner would plan against it there.
                    # Earlier environments tolerate that silently and their
                    # measured numbers were taken that way, so the refusal is
                    # scoped to round two's. (It used to sit on the perceived
                    # branch below, where a reported pose never reached it.)
                    self.get_logger().error(
                        "[state] the simulator reports no /World/%s; start it with "
                        "SDL_TARGET_VESSEL=beaker2 and the same SDL_LAYOUT_XY / "
                        "SDL_RACK_BOXES / SDL_RISERS for %s" % (entity, env_name))
                    response.success = False
                    return response
                continue
            gt[entity] = pose
            if entity not in perceived:
                entities_states["poses"][entity] = pose
                sources[entity] = "ground_truth"

        # 2. The tagged vessels, from perception, with the recovery ladder.
        self._perception_report = {"state_source": state_source}
        if perceived:
            self._loc_info, self._scan_cache = {}, {}
            self._pending_entities = list(perceived)
            report = {}
            try:
                for entity in perceived:
                    self._recovery_env = self._build_recovery_env(
                        entities_states["poses"], request.statics)
                    entity_pose = self._localize_with_recovery(entity)
                    info = dict(self._loc_info.get(entity, {}))
                    if entity_pose is None:
                        report[entity] = info
                        self._perception_report["entities"] = report
                        self._publish_perception_report()
                        # A tagged vessel the pipeline never localized, and the
                        # recovery ladder did not change that. Falling back to
                        # ground truth here would silently report a
                        # perception-in-the-loop result that was not one.
                        self.get_logger().error(
                            "[state] no perception pose for %s; the trial is a "
                            "perception failure, not a planning one" % entity)
                        response.success = False
                        return response
                    if entity in gt:
                        info.update(self._pose_error(entity_pose, gt[entity]))
                    report[entity] = info
                    entities_states["poses"][entity] = entity_pose
                    sources[entity] = "perception:%s" % info.get("source", "?")
                    self._pending_entities.remove(entity)
            finally:
                self._recovery_env = None
                # the scan's cached motion generator holds GPU memory the plan wants
                self.tamp._js_motion_gen = None
            self._perception_report["entities"] = report

        self.get_logger().info(
            "[state] source=%s %s" % (state_source, " ".join(
                "%s:%s" % (k, sources[k]) for k in sorted(sources))))
        if perceived:
            self.get_logger().info("[perception] " + json.dumps(self._perception_report))

        # Kept so the check before execution can rebuild the world with a
        # vessel that moved.
        self._last_env_request = dict(
            name=env_name, poses=dict(entities_states["poses"]),
            movables=entities_states["movables"], statics=entities_states["statics"],
            ex_collision=entities_states["ex_collision"],
            rearrange_grid=entities_states["rearrange_grid"])
        self.tamp.update_env(
            name=env_name,
            poses={k: list(v) for k, v in entities_states["poses"].items()},
            movables=entities_states["movables"],
            statics=entities_states["statics"],
            ex_collision=entities_states["ex_collision"],
            rearrange_grid=entities_states["rearrange_grid"],
        )
        self._publish_perception_report()
        response.success = bool(entities_states["poses"])
        return response
    
    def set_tamp_cfg_cb(self, request, response):

        if request.num_particles == 0:
            request.num_particles = 1024
        if request.robot == "":
            request.robot = "fr5"
        if request.grasp_dof == 0:
            request.grasp_dof = 4
        if request.approach == "":
            request.approach = "optimization"
        if request.num_resampling_attempts == 0:
            request.num_resampling_attempts = 100
        if request.num_opt_steps == 0:
            request.num_opt_steps = 1000
        if request.num_initial_plans == 0:
            request.num_initial_plans = 1
        if request.opt_viz_interval == 0:
            request.opt_viz_interval = 10
        if request.time_dilation_factor == 0.0:
            # 0.0 -> ZeroDivisionError in cuRobo trajectory retime (1.0 /
            # time_dilation_factor). Clients (e.g. tamp_client.set_tamp_cfg) don't
            # set this field, so it arrives as 0.0; default it like every other
            # field above, matching the __main__ default of 0.5.
            request.time_dilation_factor = 0.5

        config = TAMPConfiguration(
            num_particles=request.num_particles,
            robot=request.robot,
            grasp_dof=request.grasp_dof,
            approach=request.approach,
            num_resampling_attempts=request.num_resampling_attempts,
            num_opt_steps=request.num_opt_steps,
            max_loop_dur=None,
            optimize_soft_costs=request.optimize_soft_costs,
            soft_cost=None,
            num_initial_plans=request.num_initial_plans, # Changed from 1 to 30
            cache_subgraphs=None,
            curobo_plan=True,
            enable_visualizer=request.enable_visualizer,
            opt_viz_interval=request.opt_viz_interval,
            viz_robot_mesh=request.viz_robot_mesh,
            enable_experiment_logging=request.enable_experiment_logging,
            time_dilation_factor=request.time_dilation_factor,
            rr_spawn=request.rr_spawn,
            num_curobo_candidates=CUROBO_CANDIDATES,
            curobo_candidate_min_dist=CUROBO_CANDIDATE_MIN_DIST_RAD,
        )
        validate_tamp_config(config)

        try:
            self.tamp.update_config(config=config)
            response.success = True
        except RuntimeError as exc:
            self.get_logger().error(str(exc))
            response.success = False

        return response

    def joint_states_cb(self, msg):
        self.joint_states = msg
    
    def scale_cb(self, msg):
        self.scale = msg.data

    # The simulator stops stepping while cuTAMP plans, so the scene does not
    # share the GPU with the optimiser; SDL_PLAN_HOLD_SIM=0 plans beside a
    # stepping scene, as every run before 2026-09-28 did.
    PLAN_HOLD_SIM = os.environ.get("SDL_PLAN_HOLD_SIM", "1") == "1"

    def tamp_plan_cb(self, request, response):

        # q_init is read BEFORE the plant is held: /isaac_joint_states only
        # publishes while the scene steps, and the original pause-then-read
        # left q0 empty and crashed solve_curobo. The hold is released in the
        # finally below, however planning ends.
        q_init = list(self._arm_q())  # num_dof = 6
        if len(q_init) < 6:
            # isaac_joint_states not received yet (e.g. the sim is paused, so the
            # Isaac ActionGraph joint-state publisher isn't ticking). An empty
            # q_init makes best_particle["q0"] empty and crashes solve_curobo
            # ("shape '[1, 6]' is invalid for input of size 0"). Fall back to the
            # robot's home configuration so planning still runs.
            from cutamp.robots import get_q_home
            q_init = list(get_q_home(self.tamp.config.robot))
            self.get_logger().warn(
                f"isaac_joint_states unavailable ({len(self.joint_states.position)} dofs); "
                f"using q_home for '{self.tamp.config.robot}' as q_init."
            )

        try:
            result = self._plan_held(q_init)
            report = self._perception_report
            if (result.success and self.VERIFY_BEFORE_EXECUTION
                    and report.get("state_source") == "perception" and report.get("entities")):
                moved = self._verify_before_execution()
                if moved:
                    # A vessel is not where it was planned: plan again, once,
                    # with where the fixed cameras see it now.
                    req = self._last_env_request
                    poses = dict(req["poses"])
                    poses.update(moved)
                    req["poses"] = poses
                    self.tamp.update_env(
                        name=req["name"], poses={k: list(v) for k, v in poses.items()},
                        movables=req["movables"], statics=req["statics"],
                        ex_collision=req["ex_collision"], rearrange_grid=req["rearrange_grid"])
                    self.get_logger().warn(
                        "[verify] %s moved since planning; planning again"
                        % ", ".join(sorted(moved)))
                    result = self._plan_held(q_init)
                    report["replanned"] = True
            self._publish_perception_report()

            curobo_plan = with_explicit_pour_steps(result.plan)
            total_num_satisfying = result.total_num_satisfying
            response.plan_success = result.success
            response.total_num_satisfying = total_num_satisfying

            if result.success:
                self.plan_to_execute = curobo_plan
                response.curobo_plan = self.process_plan(curobo_plan)
            else:
                # A failed request invalidates any plan left by an earlier call.
                # Do not try to encode None and do not allow stale execution.
                self.plan_to_execute = None
                response.curobo_plan = []

            self.plan_failure_pub.publish(String(data=result.failure_reason or ""))

            self.get_logger().info(
                f"TAMP planning finished. Success: {response.plan_success}, "
                f"Satisfying particles: {total_num_satisfying}, "
                f"attempts: {result.attempts}, time: {result.planning_time_s:.3f}s, "
                f"failure_reason: {result.failure_reason or 'none'}"
            )

        except Exception as e:
            self.get_logger().error(f"TAMP planning failed with exception: {e}")
            response.plan_success = False
            self.plan_failure_pub.publish(
                String(data="plan_cb_exception:%s" % _classify_plan_error(e)))

        return response

    def _plan_held(self, q_init):
        """One planning call with the plant held; released however it ends."""
        held = self._hold_plant_for_planning(True)
        try:
            return self.tamp.plan(q_init, None)
        finally:
            if held:
                self._hold_plant_for_planning(False)

    def _verify_before_execution(self):
        """Look again with the fixed cameras, after planning and before the arm
        moves. Returns {vessel: new pose} for the vessels that moved (see
        VERIFY_TOL_M), and records each vessel's outcome in the perception report:

            verified     the fixed cameras see it within tolerance; the planned
                         pose stands (a recovered one included -- it is the
                         better measurement, so an agreeing coarser view does
                         not replace it)
            moved        the fixed cameras see it further away than that
            unseen       the fixed cameras do not see it; the planned pose
                         stands (for a recovered pose, the reason there was a
                         scan at all)

        Only images taken after planning count: the simulator renders nothing
        while it is held, so the newest image before that is not a new look.
        """
        after = self._sensor_now
        started = time.monotonic()
        report = self._perception_report["entities"]
        planned = {e: self._last_env_request["poses"][e] for e in report
                   if e in self._last_env_request["poses"]}
        seen, remaining = {}, list(planned)
        deadline = time.monotonic() + self.VERIFY_WAIT_S
        while remaining and time.monotonic() < deadline:
            for e in list(remaining):
                got = self._observe(e, "fixed", newer_than=after, quiet=True)
                if got is not None:
                    seen[e] = got[0]
                    remaining.remove(e)
            time.sleep(0.1)
        moved = {}
        for e, P in planned.items():
            v = {"verify_s": round(time.monotonic() - started, 2)}
            if e in seen:
                d = math.hypot(seen[e][0] - P[0], seen[e][1] - P[1])
                v["verify_dxy_mm"] = round(1000 * d, 2)
                v["verify"] = "verified" if d <= self.VERIFY_TOL_M else "moved"
                if d > self.VERIFY_TOL_M:
                    moved[e] = seen[e]
            else:
                v["verify"] = "unseen"
            report[e].update(v)
            self.get_logger().info("[verify] %s %s%s (planned from %s)" % (
                e, v["verify"],
                (" by %.1f mm" % v["verify_dxy_mm"]) if "verify_dxy_mm" in v else "",
                report[e].get("source", "?")))
        return moved
    

    def process_plan(self, plan):

        processed_plan = []

        for plan_step in plan:
            value = PlanStep()
            value.op_name = plan_step.get("op_name", "")

            if plan_step["type"] == "trajectory":
                value.type = 0 # TRAJECTORY
                traj = []

                dt = 0.1 # plan_step["dt"]
                duration = Duration()
                dt_nanosec = int(dt * 1e9)

                for i in range(plan_step["plan"].position.shape[0]):
                    traj_point = JointTrajectoryPoint()
                    
                    traj_point.positions = plan_step["plan"].position[i].tolist()
                    traj_point.velocities = plan_step["plan"].velocity[i].tolist()
                    traj_point.accelerations = plan_step["plan"].acceleration[i].tolist()
                    traj_point.time_from_start = duration
                    traj.append(traj_point)

                    duration.nanosec += dt_nanosec
                    
                    if duration.nanosec >= 1e9:
                        duration.sec += 1
                        duration.nanosec = int(duration.nanosec % 1e9)

                value.joint_trajectory.points = traj
                value.joint_trajectory.header.stamp = self.get_clock().now().to_msg()
                value.joint_trajectory.joint_names = plan_step["plan"].joint_names

            elif plan_step["type"] == "gripper":
                value.type = 1 
                value.action = plan_step["action"]
            elif plan_step["type"] == "pour_path":
                # Published as a POUR step: clients only need to know that a pour
                # happens here; the joint path is executed in this process.
                value.type = 2  # POUR
                value.action = "pour_path"

            elif plan_step["type"] == "pour":
                value.type = 2
            else:
                raise ValueError("unsupported plan step type")
            
            processed_plan.append(value)

        return processed_plan
    
    # ---- plant hooks --------------------------------------------------
    #
    # Everything below this line is the same plan, executed against a
    # different plant. A subclass that drives real hardware
    # (scripts/server/tamp_real_server.py) overrides these hooks and inherits
    # the plan loop, the pour laws and the planner unchanged -- which is the
    # point: the control law the paper reports must be ONE implementation, not
    # a simulated one and a physical one that drifted apart.

    def _start_execution(self):
        """Ready the plant for a plan. False aborts the request.

        In simulation that is starting the Isaac timeline. There is no timeline
        on real hardware, so the subclass replaces this -- and note it now
        returns a bool: the bare `return` this used to do handed rclpy None for
        a service response, which raises instead of answering.
        """
        start_req = SetSimulationState.Request()
        start_req.state.state = 1  # play

        if not self.set_simulation_state_cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().error("Simulation Pause Failed")
            return False

        self.set_simulation_state_cli.call(start_req)
        return True

    def _hold_plant_for_planning(self, hold):
        """Stop (hold=True) or resume the plant's stepping around a plan.

        In simulation the scene renders on the GPU the planner optimises on,
        so the simulator stops stepping for the length of the plan
        (isaac_hold_for_planning in simulation.py). True means the simulator
        acknowledged. A hold that fails is logged and planning goes ahead
        beside a stepping scene. Real hardware has nothing to hold, so the
        subclass replaces this with a no-op.
        """
        if not self.PLAN_HOLD_SIM:
            return False
        what = "hold" if hold else "resume"
        if not self.hold_sim_cli.wait_for_service(timeout_sec=2.0):
            self.get_logger().error("isaac_hold_for_planning unavailable; cannot %s the simulator" % what)
            return False
        request = SetBool.Request()
        request.data = bool(hold)
        # Idempotent on the simulator side, so a lost response is simply retried.
        for _ in range(3):
            future = self.hold_sim_cli.call_async(request)
            deadline = time.time() + 5.0
            while not future.done() and time.time() < deadline:
                time.sleep(0.005)
            if future.done() and future.result() is not None and future.result().success:
                self.get_logger().info("simulator %s for planning" % ("held" if hold else "resumed"))
                return True
            future.cancel()
        self.get_logger().error("simulator did not acknowledge the %s for planning" % what)
        return False

    def _finish_execution(self, success):
        """Release the plant after a plan, however it ended."""
        return

    def _publish_arm_command(self, positions, joint_names=None):
        """Send one arm configuration to the plant.

        The single emit point for every motion in this file -- replayed
        trajectories, both pour loops, the un-tilt, move_to_target. The
        simulated arm is position controlled and chases whatever is published
        here; a real arm takes the same stream through its trajectory
        controller.
        """
        self.arm_commands.header.stamp = self.get_clock().now().to_msg()
        self.arm_commands.name = joint_names or self.tamp.cmd_js_names
        self.arm_commands.position = positions
        self.arm_commands_publisher.publish(self.arm_commands)

    def _arm_q(self):
        """The measured arm configuration, as a list of the 6 joint values.

        A slice here because the simulator publishes exactly the arm. On a
        build with a gripper the same message carries the finger joint too, so
        the real subclass indexes by name instead.
        """
        return list(self.joint_states.position[:6])

    def _execute_trajectory_step(self, plan_part):
        """Replay one planned trajectory segment on the plant."""
        plan_trajectory = plan_part["plan"]
        # Replay period per planned waypoint. This deliberately overrides
        # cuRobo's interpolation_dt (~0.02 s): the simulated arm is position
        # controlled and chases each published target, so replaying slower
        # reduces tracking error. That matters much more for a side grasp
        # than a top grasp -- a side grasp maps wrist-roll tracking error
        # onto the held vessel's tilt 1:1 (which is exactly why it can pour
        # at all), whereas under a top grasp the same error becomes yaw.
        # Configurable so the executed-tilt/execution-time trade-off can be
        # measured and reported rather than hidden in a literal.
        dt = float(_os.environ.get("SDL_EXEC_DT", "0.04"))
        num_waypoints = plan_trajectory.position.shape[0]

        for i in range(num_waypoints):
            self._publish_arm_command(
                plan_trajectory.position[i].tolist(), plan_trajectory.joint_names)
            time.sleep(dt)

        time.sleep(dt)

    # ---- the plan loop, shared by every plant ---------------------------

    #: Plan step types this loop dispatches. A subclass that drives a
    #: different plant overrides the hooks above, never this dispatch, so a
    #: step type added here cannot be silently unhandled on hardware.
    PLAN_STEP_TYPES = ("trajectory", "gripper", "pour", "pour_path")

    def execute_plan_cb(self, request, response):

        if not self._start_execution():
            response.execute_success = False
            return response

        if not self.plan_to_execute or len(self.plan_to_execute) == 0:
            self.get_logger().warn("No plan to execute.")
            self._finish_execution(False)
            response.execute_success = False
            return response

        self.get_logger().info("Starting plan execution...")

        success = False
        try:
            for plan_index, plan_part in enumerate(self.plan_to_execute):

                current_op = plan_part.get("op_name", "")
                # Broadcast the op currently executing so an external harness can
                # isolate transport (MoveHolding) tilt from the pour (R3#2).
                self._publish_current_op(current_op)

                # trajectory or gripper execution logic
                plan_type = plan_part.get("type")

                if plan_type == "trajectory":
                    self._execute_trajectory_step(plan_part)

                elif plan_type == "gripper":
                    self.get_logger().info(f"Executing gripper: {plan_part['action']}")
                    self.execute_gripper_action(plan_part)
                    time.sleep(1.0)

                elif plan_type == "pour":
                    self.saved_state_after_operator = self._arm_q()
                    self.pouring()
                    self.get_logger().info("Explicit pouring step completed.")

                elif plan_type == "pour_path":
                    self.saved_state_after_operator = self._arm_q()
                    self.pouring_along_path(plan_part)
                    self.get_logger().info("Lip-pivot pouring step completed.")

                else:
                    self.get_logger().error(f"Unknown plan type: {plan_type}")
                    response.execute_success = False
                    return response

            self.get_logger().info("Plan execution completed.")
            success = True
            response.execute_success = True
            return response
        except Exception:
            # A refused or failed command is a failed plan, not a dead server.
            # Without this the exception escapes the service callback, rclpy
            # tears the executor down, and the operator loses the node in the
            # middle of a plan -- with the arm still holding whatever it picked
            # up. The traceback is logged in full because the reason a command
            # was refused is the whole value of refusing it.
            self.get_logger().error(
                "Plan execution failed:\n%s" % traceback.format_exc())
            response.execute_success = False
            return response
        finally:
            # In a finally because a supervisor outside this process cannot tell
            # a failed execution from a slow one except by timing out: the idle
            # announcement has to survive the failure that caused it.
            self._publish_current_op("idle")
            self._finish_execution(success)

    def _publish_current_op(self, op_name: str):
        msg = String()
        msg.data = str(op_name)
        self.current_op_pub.publish(msg)

    def _pour_shaping_kernel(self, dt, kernel_horizon=2.5,
                             shaping_freq=0.8, shaping_decay=1.2, alpha=0.15):
        """Convolution kernel that smooths the PD output into a wrist command."""
        n_kernel = int(kernel_horizon / dt)
        t_kernel = np.arange(n_kernel) * dt
        raw = np.exp(-shaping_decay * t_kernel) * np.sin(2.0 * np.pi * shaping_freq * t_kernel)
        kernel = raw
        if np.sum(np.abs(raw)) > 1e-6:
            kernel = (1 - alpha) * (raw / np.sum(np.abs(raw))) \
                     + alpha * (raw / (np.max(np.abs(raw)) + 1e-6))
        return kernel, n_kernel

    def pouring_along_path(self, plan_part):
        """Pour by moving ALONG a planned lip-pivot path.

        `pouring()` rotates the wrist joint, whose axis passes through the grasp
        point, so the vessel's lip swings away from the target as it tilts
        (measured 36-81 mm from the flask axis at peak tilt, against a ~17 mm
        mouth radius). This instead walks a joint path that rotates the vessel
        about a horizontal axis through its own lip, so the lip stays where the
        placement put it -- over the mouth -- at every angle.

        The weight controller is unchanged in character: the same PD output and
        convolution shaping, the same rate limit, and the same stopping rule. It
        just advances a position along the path instead of an angle of one joint,
        so the pour is still adaptive. The path's end IS the tilt cap, which also
        removes the runaway the old loop allowed (measured pour angles ranged
        from 30.6 to 84.4 degrees).
        """
        positions = plan_part["positions"]
        path = np.asarray(
            positions.detach().cpu().numpy() if hasattr(positions, "detach") else positions,
            dtype=float,
        )
        n_way = path.shape[0] - 1
        step_rad = float(plan_part.get("step_rad", 0.0))
        if n_way < 1 or step_rad <= 0.0:
            self.get_logger().warn("Empty lip-pivot pour path; falling back to the wrist pour.")
            self.pouring()
            return

        Kp, Kd = 0.008, 0.002
        weight_target = 50.0
        dt = 0.04
        max_steps = 800
        MAX_TILT_RATE = 0.5      # [rad/s] same saturation as the wrist pour

        kernel, n_kernel = self._pour_shaping_kernel(dt)
        self.get_logger().info(
            "Starting lip-pivot pouring: %d waypoints, %.3f rad per waypoint "
            "(max tilt %.1f deg)." % (n_way, step_rad, np.degrees(n_way * step_rad))
        )

        def q_at(u):
            u = float(np.clip(u, 0.0, n_way))
            lo = int(np.floor(u))
            hi = min(lo + 1, n_way)
            frac = u - lo
            return (1.0 - frac) * path[lo] + frac * path[hi]

        def publish(u):
            self._publish_arm_command(q_at(u).tolist())

        u = 0.0
        prev_error = 0.0
        pd_history = []
        for step in range(max_steps):
            error = weight_target - self.scale
            d_error = (error - prev_error) / dt
            prev_error = error
            pd_output = Kp * error + Kd * d_error

            pd_history.append(pd_output)
            if len(pd_history) > n_kernel:
                pd_history.pop(0)
            valid = min(len(pd_history), n_kernel)
            v_cmd = float(np.dot(np.array(pd_history[-valid:]), kernel[:valid][::-1]))
            v_cmd = max(-MAX_TILT_RATE, min(MAX_TILT_RATE, v_cmd))

            u = float(np.clip(u + (v_cmd * dt) / step_rad, 0.0, n_way))
            publish(u)

            self.get_logger().info(
                "[Pouring] step=%d, weight=%.2f, err=%.2f, pd=%.3f, v_cmd=%.4f, "
                "tilt=%.1fdeg (u=%.2f/%d)"
                % (step, self.scale, error, pd_output, v_cmd,
                   np.degrees(u * step_rad), u, n_way)
            )

            if abs(error) < 0.5:
                self.get_logger().info("Target weight reached. Stopping pouring.")
                break
            if u >= n_way and v_cmd > 0:
                self.get_logger().warn(
                    "Reached the end of the planned pour path (%.1f deg) without "
                    "reaching the target weight." % np.degrees(n_way * step_rad)
                )
                break
            time.sleep(dt)

        # Un-tilt by reversing along the SAME path, at the same rate limit, so the
        # vessel ends exactly where the placement left it and the remaining plan
        # steps carry it upright.
        back_du = (MAX_TILT_RATE * dt) / step_rad
        while u > 0.0:
            u = max(0.0, u - back_du)
            publish(u)
            time.sleep(dt)
        self.get_logger().info("Lip-pivot pour returned to the upright placement.")

    def pouring(self):

        self.get_logger().info("Starting PD-controlled pouring with convolution shaping...")

        Kp = 0.008
        Kd = 0.002

        weight_target = 50.0
        dt = 0.04
        max_steps = 800

        # --- Tilt-rate limit (IV-2) ---------------------------------------------------
        # The PD output is convolution-shaped, so v_cmd (wrist angular velocity) can spike.
        # Saturate it to a maximum consistent with a *controlled* pour so the wrist cannot
        # slew abruptly (which would slosh/over-pour on real hardware and spike the tilt in sim).
        # 0.5 rad/s (~28.6 deg/s): at the 25 Hz (dt=0.04 s) loop this caps each step to
        # ~0.02 rad (~1.15 deg), keeping the tilt motion smooth.
        MAX_TILT_RATE = 0.5     # [rad/s] wrist angular-velocity saturation
        # --- Absolute pour-tilt safety cap (θ_max for the POUR, not the 5 deg transport bound) -
        # Bounds runaway if the (synthetic) scale never reaches the target: stop after this much
        # cumulative wrist rotation from the pour start. ~2.0 rad (~115 deg) is well past a normal
        # pour (which stops on |error|<0.5), so it never fires on a healthy pour.
        MAX_POUR_TILT = 2.0     # [rad] max cumulative wrist tilt from pour start

        current_q = list(self._arm_q())
        last_idx = 5
        theta_start = current_q[last_idx]   # wrist angle at pour start (for the absolute-tilt cap)
        prev_error = 0.0

        kernel_horizon = 2.5   # 필터 길이 1초
        n_kernel = int(kernel_horizon / dt)

        t_kernel = np.arange(n_kernel) * dt

        shaping_freq = 0.8      # Hz (1.25초 주기 근처)
        shaping_decay = 1.2     # exp(-a t) 감쇠

        kernel = np.exp(-shaping_decay * t_kernel) * np.sin(2.0 * np.pi * shaping_freq * t_kernel)

        if np.sum(np.abs(kernel)) > 1e-6:
            kernel_raw = np.exp(-shaping_decay * t_kernel) * np.sin(2*np.pi*shaping_freq * t_kernel)

            kernel_sum_norm = kernel_raw / np.sum(np.abs(kernel_raw))
            kernel_max_norm = kernel_raw / (np.max(np.abs(kernel_raw)) + 1e-6)

            alpha = 0.15   
            kernel = (1 - alpha) * kernel_sum_norm + alpha * kernel_max_norm

        pd_history = []

        self.get_logger().info(f"Pouring kernel length: {n_kernel}, first 5 taps: {kernel[:5]}")

        for step in range(max_steps):

            current_weight = self.scale 
            error = weight_target - current_weight
            d_error = (error - prev_error) / dt
            prev_error = error

            pd_output = Kp * error + Kd * d_error

            pd_history.append(pd_output)
            if len(pd_history) > n_kernel:
                pd_history.pop(0)

            valid_len = min(len(pd_history), n_kernel)
            pd_segment = np.array(pd_history[-valid_len:])           # 최근 valid_len개
            kernel_segment = kernel[:valid_len][::-1]                # 뒤집어서 causal conv

            v_cmd = float(np.dot(pd_segment, kernel_segment))        # wrist 각속도 (rad/s)

            # (5b) tilt-rate limit: saturate wrist angular velocity to +/- MAX_TILT_RATE
            v_cmd = max(-MAX_TILT_RATE, min(MAX_TILT_RATE, v_cmd))

            current_q[last_idx] += v_cmd * dt

            # (5c) absolute pour-tilt safety cap: never rotate the wrist past MAX_POUR_TILT
            tilt_from_start = current_q[last_idx] - theta_start
            if abs(tilt_from_start) >= MAX_POUR_TILT:
                current_q[last_idx] = theta_start + np.sign(tilt_from_start) * MAX_POUR_TILT
                self.get_logger().warn(
                    f"Pour tilt cap reached (|Δθ|>={MAX_POUR_TILT:.2f} rad). Stopping pouring."
                )
                # publish the clamped pose once, then stop
                self._publish_arm_command(current_q.copy())
                break

            # (6) 명령 publish
            self._publish_arm_command(current_q.copy())

            # (7) 로그
            self.get_logger().info(
                f"[Pouring] step={step}, weight={current_weight:.2f}, "
                f"err={error:.2f}, pd={pd_output:.3f}, v_cmd={v_cmd:.4f}, "
                f"wrist={current_q[last_idx]:.3f}, "
                f"pd_output={pd_output:.2f}"
            )

            # (8) 목표 근처면 정지
            if abs(error) < 0.5:
                self.get_logger().info("Target weight reached. Stopping pouring.")
                break

            time.sleep(dt)

        self.get_logger().info("✔ PD + convolution-shaped pouring finished.")

        # Return the pour joint to its pre-pour attitude before the plan continues.
        # The pour tilts the held vessel by design (with the side grasp the pour
        # joint rotates about the ee approach axis, so vessel tilt tracks it 1:1),
        # but the REMAINING plan steps still carry the vessel to its placement.
        # Carrying it tilted would spill on real hardware and makes the measured
        # transport tilt meaningless: before this, Place executed at 56.7 deg while
        # the planner's own carry segments were 0.13 deg. Rate-bounded with the
        # same MAX_TILT_RATE as the pour, and it ends exactly at theta_start.
        self._untilt_pour_joint(current_q, last_idx, theta_start, MAX_TILT_RATE, dt)

    def _untilt_pour_joint(self, current_q, joint_idx, target, max_rate, dt):
        """Rate-bounded return of the pour joint to `target`, ending exactly there."""
        start = float(current_q[joint_idx])
        delta = float(target) - start
        if abs(delta) <= 1e-9:
            return
        steps = max(1, int(np.ceil(abs(delta) / max(max_rate * dt, 1e-9))))
        for step in range(1, steps + 1):
            current_q[joint_idx] = start + delta * (step / steps)
            self._publish_arm_command(current_q.copy())
            time.sleep(dt)
        self.get_logger().info(
            "Pour joint returned to its pre-pour attitude (%.3f rad) over %d rate-bounded steps."
            % (float(target), steps)
        )


    def execute_gripper_action(self, plan_part):
        """
        Executes a gripper action by making a synchronous service call.
        """
        # Wait for the service to be available.
        if not self.gripper_commands_cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().error('Gripper command service not available.')
            return

        request = SetBool.Request()

        closing = plan_part["action"] == "close"

        if closing:
            # Track the grasp for the perception recovery ladder,
            # conservatively: a close counts from the moment it is commanded,
            # and only a command that came back successful clears it. A false
            # "holding" costs a recovery attempt; a false "not holding" moves
            # the arm with a vessel in it.
            self._holding = True
            request.data = True
            # MAJOR-1: publish the planner's intended grasp target (if the plan
            # step carries one) and give the latched topic a moment to be
            # delivered + applied in the sim BEFORE the close service fires, so
            # the sim welds the intended object rather than the nearest one.
            target = plan_part.get("target")
            if target:
                msg = String()
                msg.data = str(target)
                self.grasp_target_pub.publish(msg)
                self.get_logger().info(f"grasp target -> '{target}' (published before close)")
                time.sleep(0.5)
        else:  # open
            request.data = False

        # Use the synchronous service call. This blocks until the call is complete.
        # This is safe due to the MultiThreadedExecutor and the client's ReentrantCallbackGroup.
        response = self.gripper_commands_cli.call(request)

        if not response.success:
            self.get_logger().warn(f"Gripper action failed: {response.message}")
        elif not closing:
            self._holding = False


    def move_to_target_cb(self, request, response):

        self.cmd_plan = self.tamp.motion_plan(
            q_init=list(self._arm_q()),
            ee_translation_goal=np.array(request.target_position),
            ee_orientation_goal=np.array(request.target_orientation),
        )

        self.current_plan_step = 0
        timer_period = 0.016
        
        self.move_to_target_timer = self.create_timer(timer_period, self.move_to_target_timer_cb)
        response.success = True

        return response
    
    def move_to_target_js_cb(self, request, response):

        self.cmd_plan = self.tamp.motion_plan_js(
            q_init=list(self._arm_q()),
            q_des=request.q_des,
        )

        self.current_plan_step = 0
        timer_period = 0.016
        
        self.move_to_target_timer = self.create_timer(timer_period, self.move_to_target_timer_cb)
        response.success = True

        return response

    def move_to_target_timer_cb(self):

        if not self.cmd_plan or self.current_plan_step >= len(self.cmd_plan):
            if self.move_to_target_timer is not None:
                self.move_to_target_timer.cancel()
                self.move_to_target_timer = None
            return

        self._publish_arm_command(
            self.cmd_plan[self.current_plan_step].position.tolist())

        self.current_plan_step += 1
        

# Satisfying particles cuRobo is tried on before an optimization's result is
# given up, and how far apart [rad] they must be (cutamp.algorithm.
# get_candidate_particles). Both were declared before the first campaign that
# used them and not tuned on its layouts. Eight: a candidate cuRobo cannot plan
# costs 0.5-1.0 s (offline, RTX 5080) against ~8 s of particle optimization
# that a restart repeats, so trying all eight stays near the price of one
# restart. 0.1 rad (~6 deg) in some joint of some configuration: a judgement,
# not a measurement, to keep near-copies of a failed particle from using up the
# eight. set_tamp_cfg_cb sends them too, since its request does not carry them.
CUROBO_CANDIDATES = 8
CUROBO_CANDIDATE_MIN_DIST_RAD = 0.1


def default_config():
    """The planner settings every run of this server uses.

    A function rather than a literal inside __main__ so that another entry
    point -- the real-hardware server -- runs the SAME configuration. These
    numbers (particles, optimisation steps) are reported in the paper, and a
    second copy of them is a second set of results waiting to disagree.
    """
    return TAMPConfiguration(
        num_particles=1024,
        robot="fr5",
        grasp_dof=6,
        approach="optimization",
        num_resampling_attempts=100,
        num_opt_steps=1000,
        max_loop_dur=None,
        optimize_soft_costs=False,
        soft_cost=None,
        num_initial_plans=1, # Changed from 1 to 30
        cache_subgraphs=None,
        curobo_plan=True,
        enable_visualizer=False,
        # opt_viz_interval=10,
        viz_robot_mesh=False,
        enable_experiment_logging=False,
        time_dilation_factor=0.5,
        num_curobo_candidates=CUROBO_CANDIDATES,
        curobo_candidate_min_dist=CUROBO_CANDIDATE_MIN_DIST_RAD,
    )


def main(server_factory=None, config=None):
    """Spin a TAMP server. *server_factory* selects which plant it drives."""
    rclpy.init()

    tamp = TAMP(
        config=config or default_config(),
        use_tetris_tuned_weights=None
    )

    tamp_server = (server_factory or TAMPServer)(tamp)

    executor = MultiThreadedExecutor(num_threads=4)

    executor.add_node(tamp_server)

    try:
        tamp_server.get_logger().info(
            "Starting %s with MultiThreadedExecutor." % type(tamp_server).__name__)
        executor.spin()
    finally:
        executor.shutdown()
        tamp_server.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
