import glob
import itertools
import json
import os
import warnings
from dataclasses import dataclass
from src.utils.plotting import plot_heatmaps, plot_xy_panels, values_text

import numpy as np
import mujoco


MYOSIM_DIR = "assets/myo_sim"
ARM_MODEL = "assets/myo_sim/arm/myoarm.xml"     # a MyoSim name ("myoarm") or an XML path

PLANAR_DOFS = {
    "shoulder": {"elv_angle": 1.0, "shoulder_rot": 1.0},
    "elbow": {"elbow_flexion": 1.0},
}

# held by the setup: horizontal shoulder (85.7 deg) and forearm rotation
PLANAR_FIXED_DEG = {"shoulder_elv": 85.7, "pro_sup": 0.0}

# spatial arm: the planar DoFs plus the elevation of the shoulder, which the muscles now hold against gravity
SPATIAL_DOFS = {
    "shoulder": {"elv_angle": 1.0, "shoulder_rot": 1.0},
    "elevation": {"shoulder_elv": 1.0},
    "elbow": {"elbow_flexion": 1.0},
}
SPATIAL_FIXED_DEG = {"pro_sup": 0.0}

# controlled muscles, written by analysis_muscles.ipynb (Arm.save_selection)
MUSCLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "muscles")
PLANAR_MUSCLES_FILE = os.path.join(MUSCLES_DIR, "planar_arm.json")
SPATIAL_MUSCLES_FILE = os.path.join(MUSCLES_DIR, "spatial_arm.json")

ELBOW_MODEL = "assets/myo_sim/elbow/myoelbow_1dof6muscles.xml"
ELBOW_DOFS = {"elbow": {"r_elbow_flex": 1.0}}

HAND_BODY = "thirdmc"
SUBJECT_AXES = ((-1.0, 0.0), (0.0, -1.0))     # rows: right, forward of the subject in world (x, y); up = world z

# categories of the selection rule
CONTROLLED = "controlled"
NO_MOMENT_ARM = "no moment arm on the DoFs"
NO_ACTIVE_FORCE = "no active force"
OTHER_JOINTS = "acts on other joints"
TOO_WEAK = "too weak"
FORCE_TOL = 1e-6        # [Nm] smallest active torque that counts


# ----- model -----
def model_path(path_model: str) -> str:
    """An XML path as it is, or the XML of a MyoSim model name (e.g. "myoarm") under MYOSIM_DIR."""
    if os.path.isfile(path_model):
        return path_model
    found = glob.glob(os.path.join(MYOSIM_DIR, "**", f"{path_model}.xml"), recursive=True)
    if len(found) != 1:
        raise FileNotFoundError(f"{path_model}: not an XML file, and {len(found)} MyoSim models with this name")
    return found[0]


def load_spec(path_model: str) -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(model_path(path_model))


def compile_model(spec: mujoco.MjSpec) -> mujoco.MjModel:
    return spec.compile()


def joint_equalities(model: mujoco.MjModel) -> list:
    """(dependent joint, reference joint or -1, polynomial coefficients) of the active joint equalities.
    MuJoCo: q1 - q1_0 = a0 + a1 (q2 - q2_0) + ... + a4 (q2 - q2_0)^4, with q_0 = qpos0."""
    return [(int(model.eq_obj1id[i]), int(model.eq_obj2id[i]) if model.eq_obj2id[i] >= 0 else -1,
             model.eq_data[i, :5].copy())
            for i in range(model.neq) if model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT and model.eq_active0[i]]


def apply_equalities(model: mujoco.MjModel, equalities: list, qpos, B) -> None:
    """Dependent joints from their reference (in place): qpos (nq,) and the rows of B = dq/dc (nv, ...)."""
    q0 = model.qpos0
    for dependent, reference, a in equalities:
        i, v = model.jnt_qposadr[dependent], model.jnt_dofadr[dependent]
        if reference < 0:
            qpos[i] = q0[i] + a[0]
            B[v] = 0.0
            continue
        x = qpos[model.jnt_qposadr[reference]] - q0[model.jnt_qposadr[reference]]
        qpos[i] = q0[i] + a[0] + a[1] * x + a[2] * x**2 + a[3] * x**3 + a[4] * x**4
        B[v] = (a[1] + 2 * a[2] * x + 3 * a[3] * x**2 + 4 * a[4] * x**3) * B[model.jnt_dofadr[reference]]


def dense_moment(data: mujoco.MjData, moment: np.ndarray) -> np.ndarray:
    """dL/dq (nu, nv) [m] of every actuator at the current state, written in moment."""
    if hasattr(data, "moment_rownnz"):    # MuJoCo >= 3.2: sparse moment
        mujoco.mju_sparse2dense(moment, data.actuator_moment, data.moment_rownnz, data.moment_rowadr,
                                data.moment_colind)
    else:                                 # older MuJoCo: dense (nu, nv)
        moment[:] = np.asarray(data.actuator_moment).reshape(moment.shape)
    return moment


def zonotope_shares(K: np.ndarray) -> np.ndarray:
    """Share (P, M) of each muscle in the measure of the zonotope of the active torques {K u, 0 <= u <= 1}
    (length with 1 DoF, area with 2, volume with 3), K (P, n, M) [Nm] in P postures: the share lost without it.
    The measure is the sum of |det K_S| over the sets S of n muscles."""
    P, n, M = K.shape
    sets = np.array(list(itertools.combinations(range(M), n)))           # (S, n)
    volumes = np.abs(np.linalg.det(np.moveaxis(K[:, :, sets], 1, -2)))  # (P, S)
    shares = np.zeros((P, M))
    for k in range(n):
        np.add.at(shares.T, sets[:, k], volumes.T)
    return shares / np.maximum(volumes.sum(axis=1, keepdims=True), 1e-12)


def zonotope_polygon(K: np.ndarray) -> np.ndarray:
    """Vertices (2M + 1, 2), counterclockwise and closed, of the zonotope {K u, 0 <= u <= 1} of K (2, M) [Nm]."""
    g = K.T / 2.0
    down = (g[:, 1] < 0) | ((g[:, 1] == 0) & (g[:, 0] < 0))
    g[down] *= -1                                            # every edge with angle in [0, 180) deg
    g = g[np.argsort(np.arctan2(g[:, 1], g[:, 0]))]
    lowest = K.sum(axis=1) / 2.0 - g.sum(axis=0)
    return lowest + np.vstack([np.zeros(2), np.cumsum(np.vstack([2 * g, -2 * g]), axis=0)])


def load_muscles(path: str) -> list:
    """Names of the controlled muscles saved by Arm.save_selection."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)["muscles"]


def _saved_muscles(muscles, path: str):
    """muscles as given, or the list saved in path if muscles is None (None if the file does not exist)."""
    if muscles is None and os.path.exists(path):
        return load_muscles(path)
    return muscles


@dataclass(frozen=True)
class Muscle:
    """Who the muscle is and what it crosses. The numbers (K, tau_0) are computed by Arm,
    because MuJoCo computes all the muscles together."""
    name: str
    index: int              # actuator id in MuJoCo
    f_max: float            # [N] peak isometric force (F0 of the notes)
    dofs: tuple             # controlled DoFs with a non-zero moment arm in the workspace

    @property
    def is_biarticular(self) -> bool:
        return len(self.dofs) > 1


class Arm:
    def __init__(self, path_model: str, dofs: dict, fixed_deg: dict = None, muscles=None,
                 moment_arm_tol: float = 1e-3, subject_axes=((1.0, 0.0), (0.0, 1.0)), check_paths: bool = True,
                 scan_points: int = 5, min_zonotope_share: float = 0.0):
        """dofs: {dof name: {MuJoCo joint: coefficient}}, q_joint = fixed + coefficient * c_dof.
        fixed_deg: {MuJoCo joint: value [deg]}: joints held by the setup (e.g. a table); every other joint that
        is not a DoF and not set by the model is held at 0 too, but the muscles that act on it are not controlled.
        muscles: names of the controlled muscles, or None = the selection rule (see selection);
        the others stay at activation 0, but their passive force is in tau_0.
        moment_arm_tol [m]: a muscle acts on a joint if its moment arm exceeds it somewhere in the workspace.
        subject_axes: rows = (right, forward) of the subject in world (x, y), for the plots in the plane.
        check_paths: warn if the path of a controlled muscle jumps (see check_muscle_paths).
        scan_points: points per DoF of the workspace grid of the selection rule.
        min_zonotope_share: a muscle is too weak if, without it, the set of active torques of the muscles
        (zonotope: length with 1 DoF, area with 2, volume with 3) loses less than this share, on average over the
        workspace grid (see zonotope_shares). 0: no muscle is too weak."""
        self.path_model = model_path(path_model)
        self._model = compile_model(load_spec(self.path_model))
        self._data = mujoco.MjData(self._model)
        m = self._model
        if m.na != m.nu:
            raise ValueError("expected one activation state per muscle")
        if m.nq != m.nv:
            raise ValueError("expected only hinge/slide joints: qpos and qvel with the same layout")

        # q = q_fixed + B_user c, then the joint equalities of the model (e.g. the shoulder rhythm)
        self.dof_names = tuple(dofs)
        self._dofs = {dof: dict(joints) for dof, joints in dofs.items()}
        self._fixed_deg = dict(fixed_deg or {})
        self._q_fixed = np.zeros(m.nq)
        for joint, value in self._fixed_deg.items():
            self._q_fixed[self._adr(joint)] = np.deg2rad(value)
        self._B_user = np.zeros((m.nv, self.n_dofs))
        for k, joints in enumerate(dofs.values()):
            for joint, coefficient in joints.items():
                self._B_user[self._adr(joint), k] = coefficient
        self._equalities = joint_equalities(m)
        user_joints = {self._model.joint(j).id for js in self._dofs.values() for j in js} | \
                      {self._model.joint(j).id for j in self._fixed_deg}
        for dependent, _, _ in self._equalities:
            if dependent in user_joints:
                raise ValueError(f"joint {m.joint(dependent).name} is set by an equality of the model")
        self._moment = np.zeros((m.nu, m.nv))
        self.range_deg = self._dof_ranges()

        # muscles: the selection rule on the workspace, then the controlled ones
        self.moment_arm_tol = moment_arm_tol
        self.min_zonotope_share = min_zonotope_share
        self.scan = self._scan(scan_points)
        self.selection = self._select()
        category = {row["muscle"]: row["category"] for row in self.selection}
        if muscles is None:
            names = [row["muscle"] for row in self.selection if row["category"] == CONTROLLED]
        else:
            names = list(muscles)
            for name in names:                   # KeyError on an unknown name
                if category[name] in (NO_MOMENT_ARM, NO_ACTIVE_FORCE):
                    raise ValueError(f"{name}: {category[name]} in the workspace, it never changes the torque")
            others = [name for name in names if category[name] == OTHER_JOINTS]
            if others:
                warnings.warn(f"controlled although they act on joints that are neither DoFs nor fixed: {others}")
        self._idx = np.array([m.actuator(name).id for name in names])
        r = self.scan["r"]
        self.muscles = [Muscle(name=name, index=int(i),
                               f_max=float(m.actuator_gainprm[i, 2]) if m.actuator_gaintype[i] == mujoco.mjtGain.mjGAIN_MUSCLE
                               else np.nan,
                               dofs=tuple(dof for k, dof in enumerate(self.dof_names) if r[i, k] > moment_arm_tol))
                        for name, i in zip(names, self._idx)]
        self.subject_axes = np.asarray(subject_axes, dtype=float)
        if check_paths:
            jumps = self.check_muscle_paths()
            if jumps:
                warnings.warn("the path of some muscles jumps in the workspace (wrapping): "
                              + "; ".join(f"{j['muscle']} {j['jump_mm']:.0f} mm between {j['theta_from']} and "
                                          f"{j['theta_to']} deg" for j in jumps)
                              + f" (MuJoCo {mujoco.__version__}). Near a jump the torques, and so the activations, jump.")

    @classmethod
    def planar(cls, path_model: str = ARM_MODEL, muscles=None, **kwargs):
        """Arm on a table at shoulder height: 2 DoFs (shoulder, elbow). muscles None: the list saved in
        PLANAR_MUSCLES_FILE (the selection rule if the file does not exist)."""
        return cls(path_model, PLANAR_DOFS, PLANAR_FIXED_DEG, _saved_muscles(muscles, PLANAR_MUSCLES_FILE),
                   subject_axes=SUBJECT_AXES, **kwargs)

    @classmethod
    def spatial(cls, path_model: str = ARM_MODEL, muscles=None, **kwargs):
        """Free arm: 3 DoFs (shoulder, elevation, elbow); the muscles also hold the arm against gravity.
        muscles None: the list saved in SPATIAL_MUSCLES_FILE (the selection rule if the file does not exist)."""
        return cls(path_model, SPATIAL_DOFS, SPATIAL_FIXED_DEG, _saved_muscles(muscles, SPATIAL_MUSCLES_FILE),
                   subject_axes=SUBJECT_AXES, **kwargs)

    @classmethod
    def elbow(cls, path_model: str = ELBOW_MODEL, muscles=None, **kwargs):
        """1 DoF: the elbow model of MyoSim (same world axes as the arm)."""
        return cls(path_model, ELBOW_DOFS, muscles=muscles, subject_axes=SUBJECT_AXES, **kwargs)

    # ----- sizes and names -----
    @property
    def n_dofs(self) -> int:
        return len(self.dof_names)

    @property
    def n_muscles(self) -> int:
        return len(self._idx)

    @property
    def muscle_names(self) -> list:
        return [muscle.name for muscle in self.muscles]

    @property
    def has_hand(self) -> bool:
        """The model has the hand (HAND_BODY): the planar and spatial arm yes, the elbow model no."""
        return mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, HAND_BODY) >= 0

    # ----- from c to the MuJoCo joints -----
    def _adr(self, joint: str) -> int:
        return int(self._model.jnt_qposadr[self._model.joint(joint).id])

    def full_qpos(self, theta) -> tuple:
        """theta [deg] (n,) -> qpos of the model [rad] (nq,) and B = dq/dc (nv, n) [rad/rad]."""
        c = np.deg2rad(np.asarray(theta, dtype=float).reshape(self.n_dofs))
        q = self._q_fixed + self._B_user @ c
        B = self._B_user.copy()
        apply_equalities(self._model, self._equalities, q, B)
        return q, B

    def full_qvel(self, theta, theta_dot) -> np.ndarray:
        """theta [deg], theta_dot [deg/s] (n,) -> qvel of the model [rad/s] (nv,)."""
        _, B = self.full_qpos(theta)
        return B @ np.deg2rad(np.asarray(theta_dot, dtype=float).reshape(self.n_dofs))

    def _dof_ranges(self) -> np.ndarray:
        """[min, max] [deg] of each DoF: every joint it moves stays inside its limits (the others at 0).
        Exact for linear couplings, like the planar arm."""
        m = self._model
        q, B = self.full_qpos(np.zeros(self.n_dofs))
        ranges = np.tile([-np.inf, np.inf], (self.n_dofs, 1))
        for joint in range(m.njnt):
            if not m.jnt_limited[joint]:
                continue
            adr = m.jnt_qposadr[joint]
            lo, hi = m.jnt_range[joint]
            for k in np.flatnonzero(B[adr]):
                bounds = sorted(((lo - q[adr]) / B[adr, k], (hi - q[adr]) / B[adr, k]))
                ranges[k] = max(ranges[k, 0], bounds[0]), min(ranges[k, 1], bounds[1])
        return np.rad2deg(ranges)

    def _primary_joints(self) -> list:
        """(qpos adr, coefficient) of the first joint of each DoF: the one that measures it."""
        return [(self._adr(next(iter(joints))), next(iter(joints.values()))) for joints in self._dofs.values()]

    def controlled_state(self, qpos, qvel) -> tuple:
        """qpos [rad], qvel [rad/s] of the model -> theta [deg], theta_dot [deg/s] (n,), read on the primary joints."""
        theta = np.array([(qpos[adr] - self._q_fixed[adr]) / a for adr, a in self._primary_joints()])
        theta_dot = np.array([qvel[adr] / a for adr, a in self._primary_joints()])
        return np.rad2deg(theta), np.rad2deg(theta_dot)

    @property
    def muscle_indices(self) -> np.ndarray:
        """Actuator ids of the controlled muscles, in the order of the columns of K."""
        return self._idx.copy()

    def simulation_model(self, timestep_ms: float = 1.0, contacts: bool = False,
                         solref=(0.004, 1.0), solimp=(0.9999, 0.9999, 0.001, 0.5, 2.0),
                         phantom_inertia: float = 1e-5) -> mujoco.MjModel:
        """The model with the couplings as joint equalities, for mj_step: the primary joint of each DoF is free,
        the other joints of a DoF follow it, every other joint (not set by the model) is held at its fixed value.
        No contacts by default: there is no table, and the hand must not hit the body.
        solimp close to 1 (as the equalities of the model itself): almost hard constraints. With the default
        solimp (0.9, 0.95) the weight of the forearm twists the humerus by ~2 deg and the hand drops by ~3 cm.
        Phantom bodies (the OpenSim shoulder chain: 1 g, inertia 1 kg m^2) get phantom_inertia [kg m^2]:
        with 1 kg m^2 they add about 2.8 kg m^2 to the shoulder, ten times the inertia of the arm itself.
        None keeps the model as it is."""
        m = self._model
        spec = load_spec(self.path_model)
        for equality in spec.equalities:     # the shoulder rhythm of the model: same stiffness as ours
            equality.solref = solref
            equality.solimp = solimp
        if phantom_inertia is not None:
            for body in spec.bodies:
                if body.mass < 0.01 and max(body.inertia) >= 0.1:
                    body.inertia = [phantom_inertia] * 3
        primary = {adr: (k, a) for k, (adr, a) in enumerate(self._primary_joints())}
        dependent = {int(m.jnt_qposadr[eq[0]]) for eq in self._equalities}
        q0 = m.qpos0
        for joint in range(m.njnt):
            adr = int(m.jnt_qposadr[joint])
            if adr in primary or adr in dependent:
                continue
            equality = spec.add_equality()
            equality.type = mujoco.mjtEq.mjEQ_JOINT
            equality.objtype = mujoco.mjtObj.mjOBJ_JOINT
            equality.name1 = m.joint(joint).name
            equality.solref = solref
            equality.solimp = solimp
            dofs = np.flatnonzero(self._B_user[adr])
            if len(dofs) == 0:                               # held at its fixed value
                equality.data[:5] = [self._q_fixed[adr] - q0[adr], 0, 0, 0, 0]
                continue
            k = int(dofs[0])                                 # follows the primary joint of DoF k
            adr_p, a_p = self._primary_joints()[k]
            a1 = self._B_user[adr, k] / a_p                  # q - q_fixed = a1 (q_p - q_fixed_p)
            equality.name2 = m.joint(int(np.flatnonzero(m.jnt_qposadr == adr_p)[0])).name
            a0 = self._q_fixed[adr] - q0[adr] - a1 * (self._q_fixed[adr_p] - q0[adr_p])
            equality.data[:5] = [a0, a1, 0, 0, 0]
        model = spec.compile()
        model.opt.timestep = timestep_ms / 1000.0
        if not contacts:
            model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        return model

    # ----- MuJoCo -----
    def _forward(self, theta, theta_dot, act_controlled: float, idx=None) -> np.ndarray:
        """One mj_forward: the controlled muscles (or the actuators idx) at act_controlled, the others at 0.
        Returns B."""
        m, d = self._model, self._data
        q, B = self.full_qpos(theta)
        d.qpos[:] = q
        d.qvel[:] = B @ np.deg2rad(np.asarray(theta_dot, dtype=float).reshape(self.n_dofs))
        d.act[:] = 0.0
        d.act[self._idx if idx is None else idx] = act_controlled
        mujoco.mj_forward(m, d)   # computes the state, does not advance in time
        return B

    def _moment_c(self, B: np.ndarray) -> np.ndarray:
        """dL/dc (nu, n) [m/rad] at the current state: MuJoCo moment (dL/dq) times B."""
        return dense_moment(self._data, self._moment) @ B

    # ----- the linear map of the notes -----
    def get_tau0(self, theta) -> np.ndarray:
        """tau_0(theta) (n,) [Nm]: torque with all activations at 0 (passive forces of ALL the muscles).
        The passive force depends only on the muscle length, so only on the angles: theta_dot = 0.
        qfrc_actuator contains only the muscles: no gravity, no joint damping."""
        B = self._forward(theta, np.zeros(self.n_dofs), 0.0)
        return B.T @ self._data.qfrc_actuator

    def get_K(self, theta, theta_dot) -> np.ndarray:
        """K (n, M) [Nm]: column i = torque of muscle i at activation 1, minus its passive part.
        Two mj_forward instead of M + 1: the force of each muscle depends only on its own activation,
        and MuJoCo gives it muscle by muscle (actuator_force); torque = moment arm x force."""
        _, K = self.get_tau0_K(theta, theta_dot)
        return K

    def get_tau0_K(self, theta, theta_dot) -> tuple:
        """tau_0 (n,) and K (n, M) with two mj_forward."""
        B = self._forward(theta, theta_dot, 0.0)
        tau_0 = B.T @ self._data.qfrc_actuator      # passive: independent of theta_dot
        force_0 = self._data.actuator_force.copy()
        dL_dc = self._moment_c(B)

        self._forward(theta, theta_dot, 1.0)
        delta_force = self._data.actuator_force - force_0   # active force at u = 1, per muscle
        K = dL_dc[self._idx].T * delta_force[self._idx]     # qfrc = (dL/dc)^T force
        return tau_0, K

    def get_tau(self, tau_0, K, u) -> np.ndarray:
        """tau(u) = tau_0 + K u: the linear model of the notes. No MuJoCo here."""
        return tau_0 + K @ u

    def get_moment_arms(self, theta) -> np.ndarray:
        """Moment arms (n, M) [m] of the controlled muscles: r = -dL/dc,
        positive if the muscle pulls the DoF in the positive direction."""
        B = self._forward(theta, np.zeros(self.n_dofs), 0.0)
        return -self._moment_c(B)[self._idx].T

    def muscle_velocity_scale(self) -> tuple:
        """L0 * vmax [m/s] and fvmax (M,) of the controlled muscles: MuJoCo reads F_V at
        V = muscle velocity / (L0 vmax), and F_V = fvmax for fast lengthening."""
        m = self._model
        if np.any(m.actuator_gaintype[self._idx] != mujoco.mjtGain.mjGAIN_MUSCLE):
            raise ValueError("every controlled actuator must be a MuJoCo muscle")
        prm = m.actuator_gainprm[self._idx]                  # range (0, 1), ..., vmax (6), fvmax (8)
        length_range = m.actuator_lengthrange[self._idx]
        L0 = (length_range[:, 1] - length_range[:, 0]) / (prm[:, 1] - prm[:, 0])
        return L0 * prm[:, 6], prm[:, 8].copy()

    def hand_position(self, theta, body: str = HAND_BODY) -> np.ndarray:
        """Position [m] (3,) of a body of the hand: only the kinematics, no forces."""
        self._data.qpos[:], _ = self.full_qpos(theta)
        mujoco.mj_kinematics(self._model, self._data)
        return self._data.xpos[self._model.body(body).id].copy()

    def shoulder_position(self) -> np.ndarray:
        """Position [m] (3,) of the shoulder (origin of the humerus) at theta = 0: the origin of the frame of the
        subject (planar arm: the posture of the table; spatial arm: the arm along the body)."""
        self._data.qpos[:], _ = self.full_qpos(np.zeros(self.n_dofs))
        mujoco.mj_kinematics(self._model, self._data)
        return self._data.xpos[self._model.body("humerus").id].copy()

    def to_subject(self, position) -> np.ndarray:
        """World x, y [, z] [m] (..., 2 or 3) -> (right, forward [, up]) [m] from the shoulder, in the frame of the
        subject."""
        position = np.asarray(position, dtype=float)
        shoulder = self.shoulder_position()
        plane = (position[..., :2] - shoulder[:2]) @ self.subject_axes.T
        if position.shape[-1] == 2:
            return plane
        return np.concatenate([plane, position[..., 2:] - shoulder[2]], axis=-1)

    # ----- muscles -----
    def check_muscle_paths(self, step_deg: float = 5.0, tol_m: float = 0.005) -> list:
        """Jumps of the length of the controlled muscles on a grid of the workspace: between two neighbouring
        points the length must change as the moment arms predict (trapezoid); a difference above tol_m is a jump
        of the path (a wrapping that switches side). Returns the worst jump of each muscle."""
        axes = [np.arange(lo, hi + 1e-9, step_deg) for lo, hi in self.range_deg]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        shape = grid.shape[:-1]
        L = np.empty(shape + (self.n_muscles,))
        dL = np.empty(shape + (self.n_muscles, self.n_dofs))
        for index in np.ndindex(shape):
            B = self._forward(grid[index], np.zeros(self.n_dofs), 0.0)
            L[index] = self._data.actuator_length[self._idx]
            dL[index] = self._moment_c(B)[self._idx]
        worst = {}
        for k in range(self.n_dofs):
            change = np.diff(L, axis=k)
            predicted = 0.5 * (np.take(dL[..., k], range(1, shape[k]), axis=k)
                               + np.take(dL[..., k], range(shape[k] - 1), axis=k)) * np.deg2rad(step_deg)
            mismatch = np.abs(change - predicted)
            for index in zip(*np.nonzero(mismatch > tol_m)):
                *point, muscle = index
                if mismatch[index] > worst.get(muscle, {}).get("jump_m", 0.0):
                    after = list(point)
                    after[k] += 1
                    worst[muscle] = dict(muscle=self.muscles[muscle].name, jump_m=mismatch[index],
                                         jump_mm=1000 * mismatch[index],
                                         theta_from=grid[tuple(point)].round(1).tolist(),
                                         theta_to=grid[tuple(after)].round(1).tolist())
        return list(worst.values())

    def workspace_grid(self, points: int = 5) -> np.ndarray:
        """Uniform grid (points^n, n) [deg] on the ranges of the DoFs."""
        axes = [np.linspace(lo, hi, points) for lo, hi in self.range_deg]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, self.n_dofs)

    def joint_roles(self) -> dict:
        """{joint: role}: "dof" (moved by a DoF), "follower" (set by an equality of the model, e.g. the
        scapula), "fixed" (held by the setup, fixed_deg), "other" (held at 0 only by the simulation: wrist, fingers)."""
        m = self._model
        dependent = {eq[0] for eq in self._equalities}
        fixed = {m.joint(j).id for j in self._fixed_deg}
        roles = {}
        for j in range(m.njnt):
            roles[m.joint(j).name] = ("dof" if self._B_user[m.jnt_dofadr[j]].any() else "follower" if j in dependent
                                      else "fixed" if j in fixed else "other")
        return roles

    def _active_all(self, theta) -> tuple:
        """B, MuJoCo moment dL/dq (nu, nv) and active torque (n, nu) [Nm] at u = 1 of every actuator, velocity 0."""
        d, every = self._data, np.arange(self._model.nu)
        B = self._forward(theta, np.zeros(self.n_dofs), 0.0, idx=every)
        force_0 = d.actuator_force.copy()
        moment = dense_moment(d, self._moment).copy()
        self._forward(theta, np.zeros(self.n_dofs), 1.0, idx=every)
        return B, moment, ((moment @ B) * (d.actuator_force - force_0)[:, None]).T

    def _scan(self, points: int) -> dict:
        """Largest values of every actuator on a grid of the workspace (theta_dot = 0):
        r (nu, n) [m] |moment arm| on the DoFs, K (nu, n) [Nm] |active torque| on the DoFs,
        r_joints (nu, njnt) [m] |moment arm| on every joint not set by an equality (followers included),
        K_postures (P, n, nu) [Nm] active torque on the DoFs in every posture of the grid."""
        m, d = self._model, self._data
        r, K, r_joints = np.zeros((m.nu, self.n_dofs)), np.zeros((m.nu, self.n_dofs)), np.zeros((m.nu, m.njnt))
        K_postures = []
        for theta in self.workspace_grid(points):
            B, moment, K_all = self._active_all(theta)
            r = np.maximum(r, np.abs(moment @ B))
            K_postures.append(K_all)
            K = np.maximum(K, np.abs(K_all.T))
            B_joints = np.eye(m.nv)                   # a joint moved, its followers with it
            apply_equalities(m, self._equalities, d.qpos.copy(), B_joints)
            r_joints = np.maximum(r_joints, np.abs(moment @ B_joints)[:, m.jnt_dofadr])
        return dict(r=r, K=K, r_joints=r_joints, K_postures=np.array(K_postures), points=points)

    def _select(self) -> list:
        """The selection rule, one row per actuator. Controlled: a moment arm on a DoF, an active torque, no
        action on an "other" joint (its torque there would only be absorbed by the simulation, e.g. the wrist) and,
        among these, a share of the zonotope of at least min_zonotope_share.
        Joints fixed by the setup do not count: the setup holds them (the shoulder elevation on a table)."""
        m, tol = self._model, self.moment_arm_tol
        roles = list(self.joint_roles().values())
        others = [j for j in range(m.njnt) if roles[j] == "other"]
        rows = []
        for i in range(m.nu):
            on_dofs = [dof for k, dof in enumerate(self.dof_names) if self.scan["r"][i, k] > tol]
            on_others = [m.joint(j).name for j in others if self.scan["r_joints"][i, j] > tol]
            torque = float(self.scan["K"][i].max())
            category = (NO_MOMENT_ARM if not on_dofs else NO_ACTIVE_FORCE if torque < FORCE_TOL
                        else OTHER_JOINTS if on_others else CONTROLLED)
            rows.append(dict(muscle=m.actuator(i).name, category=category, dofs=" + ".join(on_dofs),
                             r_dofs_mm=round(1000 * float(self.scan["r"][i].max()), 1), torque_Nm=round(torque, 2),
                             zonotope_share_pct=None, other_joints=", ".join(on_others),
                             r_others_mm=round(1000 * float(max((self.scan["r_joints"][i, j] for j in others),
                                                                default=0.0)), 1)))
        candidates = [i for i, row in enumerate(rows) if row["category"] == CONTROLLED]
        shares = zonotope_shares(self.scan["K_postures"][:, :, candidates]).mean(axis=0)
        for i, share in zip(candidates, shares):
            rows[i]["zonotope_share_pct"] = round(100 * float(share), 2)
            if share < self.min_zonotope_share:
                rows[i]["category"] = TOO_WEAK
        return rows

    def plot_K(self, muscles: list, dof: str, points: int = 41, save_path: str = None, show: bool = True) -> None:
        """Active torque K [Nm] of some controlled muscles on one DoF, over the angles of the two DoFs, at velocity 0.
        Red: the muscle pulls the DoF towards positive angles, blue: towards negative ones, white: no torque."""
        if self.n_dofs != 2:
            raise ValueError("the map is over the angles of exactly 2 DoFs")
        j = self.dof_names.index(dof)
        columns = [self.muscle_names.index(name) for name in muscles]
        axes = [np.linspace(lo, hi, points) for lo, hi in self.range_deg]
        K = np.empty((points, points, len(columns)))
        for a, b in np.ndindex(points, points):
            K[a, b] = self.get_K([axes[0][a], axes[1][b]], np.zeros(2))[j, columns]
        plot_heatmaps(title=f"Active torque on {dof} at u = 1, velocity 0", x=axes[0], y=axes[1],
                      z=[K[..., k] for k in range(len(columns))], subplot_titles=list(muscles),
                      x_label=f"{self.dof_names[0]} [deg]", y_label=f"{self.dof_names[1]} [deg]",
                      colorbar_label=f"K on {dof} [Nm]", cmap="bwr", centered=True, ncols=len(columns),
                      save_path=save_path, show=show)

    def plot_zonotope(self, postures, min_share: float, save_path: str = None, show: bool = True) -> None:
        """Polygon of the active torques {K u, 0 <= u <= 1} [Nm] (2 DoFs, velocity 0) in some postures [deg]:
        with the muscles of the qualitative rule, and with those of them whose share is at least min_share."""
        if self.n_dofs != 2:
            raise ValueError("the polygon is in the plane of exactly 2 DoFs")
        names = [row["muscle"] for row in self.selection if row["zonotope_share_pct"] is not None]
        strong = [row["muscle"] for row in self.selection if row["zonotope_share_pct"] is not None
                  and row["zonotope_share_pct"] >= 100 * min_share]
        panels = []
        for theta in np.atleast_2d(postures):
            K = self._active_all(theta)[2]
            polygons = [zonotope_polygon(K[:, [self._model.actuator(n).id for n in muscles]])
                        for muscles in (names, strong)]
            area = [0.5 * abs(np.sum(p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1])) for p in polygons]
            panels.append(dict(curves=[(p[:, 0], p[:, 1]) for p in polygons],
                               x_label=f"{self.dof_names[0]} torque [Nm]", y_label=f"{self.dof_names[1]} torque [Nm]",
                               title=f"theta = {values_text(theta)} deg: area -{100 * (1 - area[1] / area[0]):.1f}%"))
        plot_xy_panels(title="Active torques of the muscles (zonotope)", panels=panels,
                       labels=[f"{len(names)} muscles", f"{len(strong)} muscles (share >= {100 * min_share:g}%)"],
                       colors=["0.6", "C3"], linestyles=["-", "--"], equal_aspect=False,
                       save_path=save_path, show=show)

    def save_selection(self, path: str) -> None:
        """The controlled muscles (read by load_muscles) and the table of the rule, as JSON."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        content = dict(model=os.path.basename(self.path_model), dofs=self._dofs, fixed_deg=self._fixed_deg,
                       moment_arm_tol=self.moment_arm_tol, min_zonotope_share=self.min_zonotope_share,
                       muscles=self.muscle_names, selection=self.selection)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(content, f, indent=2)
        print(f"{self.n_muscles} muscles saved in: {path}")

    def __repr__(self) -> str:
        ranges = ", ".join(f"{dof} [{lo:g}, {hi:g}] deg" for dof, (lo, hi) in zip(self.dof_names, self.range_deg))
        return f"Arm({self.n_dofs} DoFs: {ranges}; {self.n_muscles} muscles)"
