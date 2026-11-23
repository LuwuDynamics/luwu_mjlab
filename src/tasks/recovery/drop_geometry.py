"""Collision support geometry for random-drop recovery events."""

import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_mul


class DropGeometry:
    """Exact primitive/mesh support using compiled transforms and batched FK.

    Evaluate the lowest active collision point for arbitrary root orientation
    and joint positions before the root is placed at its drop clearance.
    """
    def __init__(self, env):
        asset = env.scene["robot"]
        model = env.sim.mj_model
        self.bodies = []
        self.geoms = []
        body_lookup = {int(b): i for i, b in enumerate(asset.indexing.body_ids.cpu().tolist())}
        joint_lookup = {model.joint("robot/" + n).id: i for i, n in enumerate(asset.joint_names)}
        for body_id, local in body_lookup.items():
            joints = [j for j in range(model.njnt)
                      if model.jnt_bodyid[j] == body_id and j in joint_lookup]
            assert len(joints) <= 1, "Drop geometry requires one hinge per child body"
            joint = joints[0] if joints else None
            if joint is not None:
                assert np.allclose(model.jnt_pos[joint], 0), "Nonzero hinge anchors need FK support"
            tensor = lambda x: torch.tensor(np.array(x), device=env.device, dtype=torch.float32)
            self.bodies.append((local, body_lookup.get(int(model.body_parentid[body_id])),
                                tensor(model.body_pos[body_id]), tensor(model.body_quat[body_id]),
                                None if joint is None else joint_lookup[joint],
                                None if joint is None else tensor(model.jnt_axis[joint])))
            for gid in range(model.ngeom):
                if model.geom_bodyid[gid] != body_id or not (
                    model.geom_contype[gid] or model.geom_conaffinity[gid]):
                    continue
                kind = int(model.geom_type[gid])
                vertices = None
                if kind == mujoco.mjtGeom.mjGEOM_MESH:
                    mesh = model.geom_dataid[gid]
                    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                    points = model.mesh_vert[start:start+count].copy()
                    graph = model.mesh_graphadr[mesh]
                    if graph >= 0:
                        nv = int(model.mesh_graph[graph])
                        points = points[model.mesh_graph[graph+2+nv:graph+2+2*nv]]
                    vertices = tensor(points)
                elif kind not in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER,
                                  mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_SPHERE):
                    raise ValueError(f"Unsupported drop collision geom type: {kind}")
                self.geoms.append((local, tensor(model.geom_pos[gid]), tensor(model.geom_quat[gid]),
                                   kind, tensor(model.geom_size[gid]), vertices))
        assert self.geoms, "Drop geometry requires active collision geoms"

    def lowest(self, root_quat, joint_pos):
        n = len(root_quat)
        poses = {}
        lowest = torch.full((n,), float("inf"), device=root_quat.device)
        for local, parent, pos, quat, joint, axis in self.bodies:
            if parent is None:
                p, q = torch.zeros(n, 3, device=root_quat.device), root_quat
            else:
                pp, pq = poses[parent]
                p = pp + quat_apply(pq, pos.expand(n, -1))
                q = quat_mul(pq, quat.expand(n, -1))
                if joint is not None:
                    half = joint_pos[:, joint] * .5
                    rotation = torch.cat((half.cos()[:, None], half.sin()[:, None] * axis), dim=1)
                    q = quat_mul(q, rotation)
            poses[local] = (p, q)
        up = torch.zeros(n, 3, device=root_quat.device)
        up[:, 2] = 1
        for body, pos, quat, kind, size, vertices in self.geoms:
            bp, bq = poses[body]
            gp = bp + quat_apply(bq, pos.expand(n, -1))
            gq = quat_mul(bq, quat.expand(n, -1))
            normal = quat_apply_inverse(gq, up)
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                minimum = (normal @ vertices.T).amin(dim=1) + gp[:, 2]
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                minimum = gp[:, 2] - (normal.abs() * size).sum(dim=1)
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                minimum = gp[:, 2] - size[0] * normal[:, :2].norm(dim=1) - size[1] * normal[:, 2].abs()
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                minimum = gp[:, 2] - size[0] - size[1] * normal[:, 2].abs()
            else:
                minimum = gp[:, 2] - size[0]
            lowest = torch.minimum(lowest, minimum)
        return lowest
