"""Which muscles act on which joints: the graph of the allocation problem.

A muscle and a joint are linked when the moment arm is non-zero in some posture. Two sources:
- from_arm: the controlled muscles of an Arm and its DoFs, on its workspace (what the controller sees);
- from_model: all the muscles and independent joints of any MuJoCo model, on random postures. Joints set by an
  equality (scapula, vertebrae, knee translations, ...) count on the joint that drives them.
Groups of joints with no muscle in common are independent problems; a muscle on two groups couples them.
"""
from collections import defaultdict

import mujoco
import networkx as nx
import numpy as np
import pandas as pd

from src.model.arm import Arm, apply_equalities, dense_moment, compile_model, joint_equalities, load_spec
from src.utils.plotting import plot_graph


class MuscleGraph:
    """muscles (M,), joints (J,), R (M, J) [m] largest |moment arm|, A = R > tol: muscle i acts on joint j."""

    def __init__(self, muscles: list, joints: list, R: np.ndarray, tol: float = 1e-3, name: str = ""):
        self.muscles, self.joints, self.R = list(muscles), list(joints), np.asarray(R)
        self.A = self.R > tol
        self.name = name

    @classmethod
    def from_arm(cls, arm: Arm) -> "MuscleGraph":
        """The controlled muscles of arm and its DoFs (moment arms on the workspace, as the selection rule)."""
        return cls(arm.muscle_names, arm.dof_names, arm.scan["r"][arm.muscle_indices], arm.moment_arm_tol,
                   name=f"{arm.path_model}, {arm.n_dofs} DoFs")

    @classmethod
    def from_model(cls, path_model: str, n_postures: int = 30, tol: float = 1e-3, seed: int = 0) -> "MuscleGraph":
        """path_model: a MyoSim model name or an XML path. All the muscles and the independent hinge/slide joints
        with at least one muscle; n_postures random
        postures inside the joint ranges; tol [m]: smallest moment arm that counts."""
        model = compile_model(load_spec(path_model))
        R = _moment_arms(model, n_postures, seed)
        joints = [j for j in range(model.njnt) if (R[:, j] > tol).any()]
        return cls([model.actuator(i).name for i in range(model.nu)], [model.joint(j).name for j in joints],
                   R[:, joints], tol, name=path_model)

    # ----- structure -----
    def muscles_of(self, joint: str) -> list:
        return [m for m, on in zip(self.muscles, self.A[:, self.joints.index(joint)]) if on]

    def joints_of(self, muscle: str) -> list:
        return [j for j, on in zip(self.joints, self.A[self.muscles.index(muscle)]) if on]

    def edges(self, joints: list = None) -> dict:
        """{(joint a, joint b): [muscles on both]}: the couplings between the joints (default all)."""
        joints = joints or self.joints
        shared = defaultdict(list)
        for muscle in self.muscles:
            on = [j for j in self.joints_of(muscle) if j in joints]
            for a in range(len(on)):
                for b in range(a + 1, len(on)):
                    shared[(on[a], on[b])].append(muscle)
        return dict(shared)

    def groups(self, joints: list = None) -> list:
        """Groups of joints linked by muscles (connected components): the independent problems."""
        graph = nx.Graph()
        graph.add_nodes_from(joints or self.joints)
        graph.add_edges_from(self.edges(joints))
        return sorted((sorted(c) for c in nx.connected_components(graph)), key=len, reverse=True)

    def table(self) -> pd.DataFrame:
        """One row per muscle: the joints it acts on and how many."""
        return pd.DataFrame([dict(muscle=m, n_joints=len(self.joints_of(m)), joints=" + ".join(self.joints_of(m)))
                             for m in self.muscles])

    # ----- plots -----
    def plot(self, joints: list = None, title: str = None, save_path: str = None, show: bool = True,
             seed: int = 0) -> None:
        """Joints (default all) as nodes, one colour per independent group; an edge between two joints when
        muscles act on both, thickness and label = number of shared muscles."""
        joints = joints or self.joints
        edges = self.edges(joints)
        graph = nx.Graph()
        graph.add_nodes_from(joints)
        graph.add_edges_from(edges)
        groups = self.groups(joints)
        positions, group_of = {}, {}
        for g, members in enumerate(groups):     # every independent group in its own column
            layout = nx.spring_layout(graph.subgraph(members), seed=seed, k=2.0 / np.sqrt(len(members)),
                                      iterations=300)
            xy = np.array(list(layout.values())).reshape(-1, 2)
            xy = (xy - xy.min(axis=0)) / np.maximum(np.ptp(xy, axis=0), 1e-9)   # unit box
            for name, (x, y) in zip(layout, xy):
                positions[name] = (1.4 * g + x, y)
                group_of[name] = g
        plot_graph(title=title or f"Joints coupled by muscles ({len(joints)} joints, {len(groups)} independent groups)",
                   positions=positions, edges=[(a, b, len(m)) for (a, b), m in edges.items()],
                   node_colors={j: f"C{group_of[j] % 10}" for j in joints}, save_path=save_path, show=show)

    def plot_muscles(self, joints: list = None, title: str = None, save_path: str = None, show: bool = True) -> None:
        """Muscles and joints (default all) as nodes: joints on the left, on the right the muscles that act on
        them, ordered by the joints they cross; edge thickness = moment arm, one colour per set of joints."""
        joints = joints or self.joints
        rows = [(m, tuple(j for j in joints if self.A[i, self.joints.index(j)])) for i, m in enumerate(self.muscles)]
        rows = sorted([r for r in rows if r[1]], key=lambda r: (np.mean([joints.index(j) for j in r[1]]), -len(r[1])))
        kinds = list(dict.fromkeys(crossed for _, crossed in rows))
        positions = {m: (1.0, -k) for k, (m, _) in enumerate(rows)}
        for k, j in enumerate(joints):      # joints evenly along the column of the muscles, in their order
            positions[j] = (0.0, -(len(rows) - 1) * (k + 0.5) / len(joints))
        edges = [(j, m, 1000 * self.R[self.muscles.index(m), self.joints.index(j)])
                 for j in joints for m, crossed in rows if j in crossed]
        colors = {m: f"C{kinds.index(crossed) % 10}" for m, crossed in rows}
        colors.update({j: "0.6" for j in joints})
        plot_graph(title=title or f"{len(rows)} muscles on {len(joints)} joints (thickness: moment arm)",
                   positions=positions, edges=edges, node_colors=colors, label_edges=False,
                   figsize=(7, 1.5 + 0.3 * len(rows)), save_path=save_path, show=show)

    def __repr__(self) -> str:
        return (f"MuscleGraph({self.name}: {len(self.muscles)} muscles, {len(self.joints)} joints, "
                f"{len(self.groups())} independent groups)")


# ----- helpers -----
def _moment_arms(model: mujoco.MjModel, n_postures: int, seed: int) -> np.ndarray:
    """(nu, njnt) [m] largest |moment arm| of every muscle on every independent hinge/slide joint over random
    postures (0 on the others). Dependent joints follow their equality, and their moment arm counts on the
    joint that drives them."""
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    equalities = joint_equalities(model)
    dependent = {e[0] for e in equalities}
    scalar = [j for j in range(model.njnt) if j not in dependent and int(model.jnt_type[j]) in
              (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))]
    moment = np.zeros((model.nu, model.nv))
    out = np.zeros((model.nu, model.njnt))
    for _ in range(n_postures):
        qpos = model.qpos0.copy()
        for j in scalar:
            if model.jnt_limited[j]:
                qpos[model.jnt_qposadr[j]] = rng.uniform(*model.jnt_range[j])
        B = np.eye(model.nv)                        # dq/dq_j: joint j moved, its followers with it
        apply_equalities(model, equalities, qpos, B)
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        r = np.abs(dense_moment(data, moment) @ B)
        out[:, scalar] = np.maximum(out[:, scalar], r[:, model.jnt_dofadr[scalar]])
    return out
