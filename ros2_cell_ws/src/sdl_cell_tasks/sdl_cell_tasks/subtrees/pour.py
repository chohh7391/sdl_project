# Copyright 2026 Hyunho Cho
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Hand a held vessel to the pouring controller, pour by weight, take the arm back.

What stands in a replay where its recorded pour was. The recording's own pour
tipped a simulated vessel by a planned amount; this pours a measured amount,
and everything about HOW -- measuring the vessel in the jaws, moving the lip to
where the stream lands in the receiver, tipping it about the lip, bringing the
arm back to exactly the configuration it was handed over in -- is the pouring
controller's (`pour_geometry: measured`), not the tree's. The tree only owns the
hand-over:

    [read the empty receiver] -> switch to the pour controller -> verify ->
    pour -> switch back to the controller that was driving -> verify

One step goes earlier, right after the jaws close on the vessel
(`grasp_measure_children`): measuring where it sits in them, while it is still
on the bench 0.6 m from side_2 and the arm stands still for the gripper settle,
rather than from where the recording hangs it for the pour, 0.95 m from side_2.
The pour goal carries that grasp.

That measurement is a head start, not a precondition. The jaws turn the vessel
as they close, and a marker that was in view before can be out of it after; a
grasp that goes unmeasured leaves the pour goal without one, and the controller
then measures the marker itself once the arm has stood still at the pour start
-- where side_1 sees it from 0.37 m. Only if neither sees it is the pour
refused, before anything moves.

The switches are verified for the same reason every replay switch is: the
exclusive switch is BEST_EFFORT, so activating a controller the bringup never
loaded still reports ok. The core's SwitchControllerServiceBehavior lists the
controllers before and after it switches, and each switch here is followed by
a ListControllers check as a step of its own, so the tree shows it.

The pour controller is the task's ``pour_controller`` parameter, and it must be
one the robot registry lists among the arm's exclusive controllers -- which is
what sdl_cell_bringup's registry adds -- so that the switch back, and the
guarded root's abort, take it down (``utils/pour_controller.py``).

A pour that does not reach its target -- short, refused before it moved,
cancelled -- does not stop the replay by default. Whatever the result, the
controller has put the arm back where it was handed over, so the recording can
carry on from there; the result is in the log. What IS checked before resuming
is that the arm really is back there (/joint_states, 0.01 rad), because the
trajectory controller would take the next waypoint from wherever it actually
is. With ``required`` a failed pour fails the mission instead, and the guarded
root leaves the arm on the hold controller, vessel in hand.

Three things a two-beaker plan says about its pour, which a task may pass
(``sdl_beaker_transfer`` passes all three, from the plan):

* ``receiver`` -- the rim centre of the vessel poured into, base frame [m], as
  perception measured it. The goal carries it (Pour.action
  ``receiver_rim_center``). A controller under ``pour_geometry: measured``, the
  real cell's, lays its lip path out around it and refuses a goal without it;
  under ``joint`` (the MuJoCo cell's) it is not used, which is why it is not
  required here.
* ``grasp_marker`` -- the held vessel's position as perception measured it before
  the plan was made: the grasp is measured with it and the joints only, so a
  standing camera that re-measures the vessel from a poor view cannot move the
  pour's lip.
* ``put_back`` -- where the vessel is set down after the pour: ``start``, where it
  was taken from, or ``elsewhere``. After that release the pose node is told
  which (``place_children``), as it was told the robot took the vessel when the
  jaws closed (``grasp_measure_children``); see behaviors/service/release_held_pose.py
  for what that needs of the pose node.
"""

import math

import py_trees

from cho_task_manager.behaviors.service import (
    ListControllersServiceBehavior,
    SwitchControllerServiceBehavior,
)
from cho_task_manager.behaviors.topic import JointStateCheckBehavior
from cho_task_manager.utils.controller_names import arm_joint_names, arm_model
from sdl_cell_tasks.behaviors.action import MATERIALS, PourActionBehavior
from sdl_cell_tasks.behaviors.service import HeldPoseServiceBehavior, ReleaseHeldPoseBehavior
from sdl_cell_tasks.behaviors.topic import GraspMarkerSampleBehavior, ScaleLatchBehavior
from sdl_cell_tasks.behaviors.topic.grasp_marker import GRASP_JOINTS_KEY, GRASP_MARKER_KEY
from sdl_cell_tasks.utils.pour_controller import checked_pour_controller

#: Blackboard key (TASK_NAMESPACE) the empty receiver's weight is latched under.
CONTAINER_KEY = 'pour_container_grams'
#: Read the empty receiver off the scale just before the pour.
CONTAINER_AUTO = 'auto'
#: Say this for the grams to pour everything out instead: no scale, the vessel
#: tipped to the controller's end tilt and held there (Pour.action MODE_ALL).
POUR_ALL = 'all'
#: Where the held vessel's marker is published: pour_vessel.yaml's topic.
DEFAULT_MARKER_TOPIC = '/perception/object_pose/held_beaker'
#: Say this instead of a topic to leave the measuring to the controller, at the pour.
MARKER_AT_POUR = 'none'

#: Where the replay sets the poured vessel down: where it took it from (the
#: two-beaker transfer returns beaker1 to its mount), or somewhere else.
PUT_BACK_START = 'start'
PUT_BACK_ELSEWHERE = 'elsewhere'
PUT_BACK = (PUT_BACK_START, PUT_BACK_ELSEWHERE)

#: Seconds the pour behaviour waits on top of the goal's own timeout: measuring
#: the vessel (up to 5 s), the alignment (about 20 cm at 20 mm/s from a recorded
#: pre-pour pose) and the way back, none of which the law's timeout counts.
POUR_OVERHEAD_SEC = 90.0
#: The controller's default goal timeout, when the tree does not set one.
DEFAULT_POUR_TIMEOUT_SEC = 120.0
#: The same for a granular goal: the real cell's granular.timeout. Waiting the
#: liquid's 120 s gave up on a 30 g sugar pour at 210 s (2026-10-01), 6 s after
#: it had reached 30.10 g and while it was handing the beaker back, and left
#: the arm holding it over the receiver.
DEFAULT_GRANULAR_POUR_TIMEOUT_SEC = 300.0


class PourRequest:
    """What to pour, as a task was asked for it."""

    def __init__(self, target_grams, container, material='liquid', flow_index=0.0,
                 timeout=0.0, marker_topic=DEFAULT_MARKER_TOPIC, required=False,
                 receiver_rim=None, grasp_marker=None, put_back=PUT_BACK_ELSEWHERE,
                 pour_all=False, max_tilt=0.0):
        #: Grams to pour; 0.0 when pour_all.
        self.target_grams = target_grams
        #: Pour everything out, reading no scale (Pour.action MODE_ALL).
        self.pour_all = bool(pour_all)
        #: Grams, or CONTAINER_AUTO.
        self.container = container
        self.material = material
        self.flow_index = flow_index
        #: The goal's timeout [s]; 0 leaves it to the controller.
        self.timeout = timeout
        #: Where the grasp is measured from after the jaws close; None leaves it
        #: to the controller when the pour starts.
        self.marker_topic = marker_topic
        #: Whether a pour that misses its target stops the replay.
        self.required = required
        #: The receiver's rim centre, base frame [m], where perception put the
        #: vessel poured into; None sends a goal without one.
        self.receiver_rim = list(receiver_rim) if receiver_rim is not None else None
        #: The held vessel's position as perception measured it before planning
        #: (base frame, m), used as the grasp's marker; None reads marker_topic.
        self.grasp_marker = list(grasp_marker) if grasp_marker is not None else None
        #: Where the vessel is set down after the pour: PUT_BACK_START (where it
        #: was taken from) or PUT_BACK_ELSEWHERE.
        self.put_back = put_back
        #: The goal's max_tilt [rad]; 0 leaves it to the controller (a pour-all
        #: then drains to drain.end_tilt). For a pour-all whose plan reaches less
        #: than that: the drain fails when it cannot reach its bound (12-09).
        self.max_tilt = float(max_tilt)

    def as_dict(self):
        return {
            'target_grams': self.target_grams,
            'container': self.container,
            'material': self.material,
            'flow_index': self.flow_index,
            'timeout': self.timeout,
            'marker_topic': self.marker_topic,
            'required': self.required,
            'receiver_rim': self.receiver_rim,
            'grasp_marker': self.grasp_marker,
            'put_back': self.put_back,
            'pour_all': self.pour_all,
            'max_tilt': self.max_tilt,
        }


#: The pour keys a task takes in its task_params, and their values when not given.
POUR_PARAM_DEFAULTS = {
    'replay_pour_grams': 0.0,
    'replay_pour_container': CONTAINER_AUTO,
    'replay_pour_material': 'liquid',
    'replay_pour_flow_index': 0.0,
    'replay_pour_timeout': 0.0,
    'replay_pour_marker_topic': DEFAULT_MARKER_TOPIC,
    'replay_pour_required': False,
    'replay_pour_receiver': None,
    'replay_pour_grasp_marker': None,
    'replay_pour_put_back': PUT_BACK_ELSEWHERE,
    'replay_pour_max_tilt_deg': 0.0,
}


def _amount(params, key):
    value = params.get(key)
    if value is None or value == '':
        return 0.0
    if isinstance(value, bool):
        raise ValueError('%s must be a number; got %r' % (key, value))
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError('%s must be a number; got %r' % (key, value)) from None


def parse_pour_request(params, prefix='replay_pour_'):
    """The pour a task was asked for, or None when it was asked for none.

    *params* is the task's own parameters (``robot_config['task_params']``, a
    YAML mapping, so a value may arrive as a number, a bool or a string). Keys,
    all under *prefix*: ``grams`` (0 or unset: no pour; ``all`` to pour
    everything out with no scale -- ``container`` is then not read and the
    receiver need not be on the pan), ``container`` (grams,
    or ``auto`` -- the default -- to read the empty receiver off the scale),
    ``material`` (``liquid`` or ``granular``), ``flow_index`` (0..1),
    ``timeout`` (seconds; 0 leaves it to the controller) and ``marker_topic``
    (the held vessel's marker, measured right after the jaws close; ``none`` to
    have the controller measure it at the pour instead), ``required`` (a
    pour that misses its target stops the replay; by default it carries on),
    ``receiver`` and ``grasp_marker`` (``x, y, z`` in the arm's base frame [m],
    a list of three numbers or a ``"x,y,z"`` string; unset: none) and
    ``put_back`` (``start`` or ``elsewhere``, the default) -- see the module
    docstring for those three -- and ``max_tilt_deg`` (the goal's tilt bound in
    degrees; 0 or unset leaves it to the controller: a pour-all drains to the
    controller's drain.end_tilt, which a plan may not reach).
    """
    raw_grams = params.get(prefix + 'grams')
    pour_all = isinstance(raw_grams, str) and raw_grams.strip().lower() == POUR_ALL
    grams = 0.0 if pour_all else _amount(params, prefix + 'grams')
    if not math.isfinite(grams) or grams < 0.0:
        raise ValueError('%sgrams must be a positive amount, or 0 for no pour; got %r'
                         % (prefix, grams))
    if grams == 0.0 and not pour_all:
        return None

    raw = params.get(prefix + 'container')
    if pour_all:
        # Nothing is weighed, so there is no empty receiver to read.
        raw = '0'
    raw = CONTAINER_AUTO if raw is None or raw == '' else str(raw).strip().lower()
    if raw == CONTAINER_AUTO:
        container = CONTAINER_AUTO
    else:
        try:
            container = float(raw)
        except ValueError:
            raise ValueError(
                "%scontainer must be the EMPTY receiver's weight in grams, or 'auto' to read "
                'it off the scale; got %r' % (prefix, raw)) from None
        if not math.isfinite(container) or container < 0.0:
            raise ValueError('%scontainer must be zero or positive grams; got %r'
                             % (prefix, raw))

    material = str(params.get(prefix + 'material') or 'liquid').strip().lower()
    if material not in MATERIALS:
        raise ValueError('%smaterial must be one of %s; got %r'
                         % (prefix, sorted(MATERIALS), material))
    flow_index = _amount(params, prefix + 'flow_index')
    if not 0.0 <= flow_index <= 1.0:
        raise ValueError('%sflow_index is a 0..1 position within the material class, not '
                         'a physical unit; got %r' % (prefix, flow_index))
    timeout = _amount(params, prefix + 'timeout')
    if not math.isfinite(timeout) or timeout < 0.0:
        raise ValueError('%stimeout must be zero (the controller\'s) or positive seconds; '
                         'got %r' % (prefix, timeout))
    topic = str(params.get(prefix + 'marker_topic') or DEFAULT_MARKER_TOPIC).strip()
    marker_topic = None if topic.lower() == MARKER_AT_POUR else topic
    required = str(params.get(prefix + 'required') or 'false').strip().lower()
    if required not in ('true', 'false'):
        raise ValueError('%srequired must be true or false; got %r' % (prefix, required))
    receiver_rim = _point(params, prefix + 'receiver')
    grasp_marker = _point(params, prefix + 'grasp_marker')
    put_back = str(params.get(prefix + 'put_back') or PUT_BACK_ELSEWHERE).strip().lower()
    if put_back not in PUT_BACK:
        raise ValueError('%sput_back must be one of %s: where the vessel is set down after the '
                         'pour; got %r' % (prefix, list(PUT_BACK), put_back))
    max_tilt_deg = _amount(params, prefix + 'max_tilt_deg')
    if not 0.0 <= max_tilt_deg <= 180.0:
        raise ValueError('%smax_tilt_deg must be 0 (the controller\'s) or a tilt in degrees up to '
                         '180; got %r' % (prefix, max_tilt_deg))
    return PourRequest(grams, container, material, flow_index, timeout, marker_topic,
                       required == 'true', receiver_rim, grasp_marker, put_back, pour_all,
                       math.radians(max_tilt_deg))


def _point(params, key):
    """``x, y, z`` under *key* as three floats, or None when it is not set.

    A YAML list of three numbers, or a string ``"x,y,z"`` (spaces work too).
    """
    raw = params.get(key)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    values = raw.replace(',', ' ').split() if isinstance(raw, str) else raw
    try:
        point = [float(v) for v in values if not isinstance(v, bool)]
    except (TypeError, ValueError):
        point = []
    if len(point) != 3 or not all(math.isfinite(v) for v in point):
        raise ValueError('%s must be three numbers, x,y,z in metres; got %r' % (key, raw))
    return point


def grasp_measure_children(robot_config, request, prefix=''):
    """What goes right after the jaws close on the vessel that will be poured.

    The grasp is measured off the vessel's pose (or the perceived position the
    plan was made for, ``grasp_marker``), and then the pose node is told the
    robot has taken it: a pose it was holding for the vessel while no camera saw
    it (``hold_unseen``) described the vessel at rest, and from here on the
    robot is moving it.

    Never fails the replay: an unmeasured grasp is measured at the pour instead,
    and a pose node holding nothing has nothing to release.
    """
    if request.marker_topic is None and request.grasp_marker is None:
        return []
    sampler = GraspMarkerSampleBehavior(
        name='%sMeasure_Grasp' % prefix,
        marker_topic=request.marker_topic,
        required_frame=arm_model(robot_config)['arm_base_link'],
        joint_names=arm_joint_names(robot_config),
        marker=request.grasp_marker,
    )
    # The sampler logs why it saw nothing; the pour behaviour then says the
    # controller will measure the marker itself.
    return [
        py_trees.decorators.FailureIsSuccess(
            name='%sMeasure_Grasp_Or_At_Pour' % prefix, child=sampler),
        py_trees.decorators.FailureIsSuccess(
            name='%sRelease_Held_Pose_Or_None' % prefix,
            child=ReleaseHeldPoseBehavior(
                name='%sRelease_Held_Pose' % prefix,
                pose_topic=request.marker_topic or DEFAULT_MARKER_TOPIC)),
    ]


def place_children(request, prefix=''):
    """What goes right after the jaws open on the poured vessel, setting it down.

    The pose node was told the robot took it; now it is told where it went --
    back where it was taken from (``restore``: the pose held before holds again)
    or elsewhere (``resume``: the next measurement is believed). Never fails
    the replay, for the same reason the release does not.
    """
    if request.marker_topic is None and request.grasp_marker is None:
        return []
    verb = 'restore' if request.put_back == PUT_BACK_START else 'resume'
    return [py_trees.decorators.FailureIsSuccess(
        name='%s%s_Held_Pose_Or_None' % (prefix, verb.capitalize()),
        child=HeldPoseServiceBehavior(
            name='%s%s_Held_Pose' % (prefix, verb.capitalize()),
            pose_topic=request.marker_topic or DEFAULT_MARKER_TOPIC, verb=verb))]


def pour_handover_children(robot_config, request, return_controller, pour_controller,
                           prefix='', pour_reference=None, resume_from=None):
    """The behaviours that replace a recorded pour, in order.

    *pour_controller* is the controller the pour is handed to (the task's
    ``pour_controller`` parameter); it has to be one of the robot registry's
    exclusive arm controllers, and a ValueError says so otherwise
    (:func:`checked_pour_controller`). *pour_reference* is the recording's
    deepest tilt (``PourSegment.reference``): the controller tips about the
    axis the EE turns about to reach it. None leaves it to the pour joint and
    the configured direction. *resume_from* is the configuration the replay
    resumes from (``PourSegment.start``), checked before it does.
    """
    pour = checked_pour_controller(robot_config, pour_controller)

    children = []
    if request.container == CONTAINER_AUTO:
        # Before the switch: the receiver is empty now, and nothing the tree does
        # next touches the pan.
        children.append(ScaleLatchBehavior(
            name='%sRead_Empty_Receiver' % prefix, record_as=CONTAINER_KEY))
        container = {'container_grams_key': CONTAINER_KEY}
    else:
        container = {'container_grams': request.container}
    grasp = ({'grasp_joints_key': GRASP_JOINTS_KEY, 'grasp_marker_key': GRASP_MARKER_KEY}
             if request.marker_topic is not None or request.grasp_marker is not None else {})

    goal_timeout = request.timeout or (
        DEFAULT_GRANULAR_POUR_TIMEOUT_SEC if request.material == 'granular'
        else DEFAULT_POUR_TIMEOUT_SEC)
    children.extend([
        SwitchControllerServiceBehavior(
            name='%sSwitch_To_%s' % (prefix, pour),
            activate=[pour],
            robot_config=robot_config,
        ),
        ListControllersServiceBehavior(
            name='%sVerify_%s_Active' % (prefix, pour),
            require_active=[pour],
        ),
    ])
    pour_behaviour = PourActionBehavior(
        name=('%sPour_All' % prefix if request.pour_all
              else '%sPour_%gg' % (prefix, request.target_grams)),
        controller_name=pour,
        target_grams=request.target_grams,
        material=request.material,
        flow_index=request.flow_index,
        pour_timeout=request.timeout,
        timeout_sec=goal_timeout + POUR_OVERHEAD_SEC,
        pour_reference_joints=pour_reference,
        receiver_rim_center=request.receiver_rim,
        pour_all=request.pour_all,
        max_tilt=request.max_tilt,
        **container,
        **grasp,
    )
    if request.required:
        children.append(pour_behaviour)
    else:
        # The result is logged by the behaviour; the replay carries on from
        # where the controller put the arm back, which is checked next.
        children.append(py_trees.decorators.FailureIsSuccess(
            name='%sPour_Result_Logged' % prefix, child=pour_behaviour))
    if resume_from is not None:
        children.append(JointStateCheckBehavior(
            name='%sVerify_Back_At_Pour_Start' % prefix,
            joint_names=arm_joint_names(robot_config), target=resume_from))
    children.extend([
        SwitchControllerServiceBehavior(
            name='%sSwitch_Back_To_%s' % (prefix, return_controller),
            activate=[return_controller],
            robot_config=robot_config,
        ),
        ListControllersServiceBehavior(
            name='%sVerify_%s_Active_Again' % (prefix, return_controller),
            require_active=[return_controller],
        ),
    ])
    return children


__all__ = [
    'CONTAINER_AUTO',
    'CONTAINER_KEY',
    'DEFAULT_GRANULAR_POUR_TIMEOUT_SEC',
    'DEFAULT_MARKER_TOPIC',
    'DEFAULT_POUR_TIMEOUT_SEC',
    'MARKER_AT_POUR',
    'POUR_PARAM_DEFAULTS',
    'PUT_BACK',
    'PUT_BACK_ELSEWHERE',
    'PUT_BACK_START',
    'PourRequest',
    'grasp_measure_children',
    'parse_pour_request',
    'place_children',
    'pour_handover_children',
]
