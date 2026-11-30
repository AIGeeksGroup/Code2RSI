"""Isaac Sim 5.1 / Omni PhysX 107.3 surface deformable adapter.

Uses the documented codeless beta schemas, not the legacy surface headers.
See https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/deformables_beta/deformable_beta.html
Imports USD through constructor arguments after SimulationApp starts.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .geometry import make_shirt, measure_shape, select_patch, select_finite_patch


def apply_schema(prim, name):
    if not prim.ApplyAPI(name) or not prim.HasAPI(name):
        raise RuntimeError(f"Required PhysX schema unavailable: {name}")


def set_attribute(prim, name, value):
    attr = prim.GetAttribute(name)
    if not attr or not attr.Set(value):
        raise RuntimeError(f"Cannot set registered PhysX attribute {name}")


@dataclass(frozen=True)
class GarmentObservation:
    node_positions: tuple
    center: tuple
    attached: dict
    measured: dict
    attachment_errors_m: dict
    attached_nodes: dict = field(default_factory=dict)
    grasp_records: dict = field(default_factory=dict)
    strain: dict = field(default_factory=dict)

    def to_dict(self):
        return dict(node_positions=self.node_positions, center=self.center,
                    attached=self.attached, measured=self.measured,
                    attachment_errors_m=self.attachment_errors_m,
                    attached_nodes=self.attached_nodes, grasp_records=self.grasp_records,
                    strain=self.strain,
                    measurement_kind="geometric_diagnostics_not_task_scores",
                    attachment_count_kind="authored_constraints_not_contact_confirmation")


class IsaacGarment:
    """Connected shirt with independently owned, proximity-limited pinches."""

    grasp_policy = "finite_patch"

    @classmethod
    def create(cls, stage, Gf, UsdGeom, PhysxSchema, *, UsdPhysics, UsdShade,
               center, initial_fold, initial_yaw=0.0, grasp_policy="finite_patch"):
        return cls(stage, Gf, UsdGeom, PhysxSchema, UsdPhysics, UsdShade,
                   center, initial_fold, initial_yaw, grasp_policy=grasp_policy)

    def __init__(self, stage, Gf, UsdGeom, PhysxSchema, UsdPhysics, UsdShade,
                 center, initial_fold, initial_yaw, grasp_policy="finite_patch"):
        if grasp_policy not in ("legacy", "finite_patch"):
            raise ValueError("Unknown grasp policy")
        self.grasp_policy = grasp_policy
        self.stage, self.Gf = stage, Gf
        self.geometry = make_shirt(center, initial_fold, initial_yaw)
        self._attached_nodes = {"left": (), "right": ()}
        self._local_points = {"left": (), "right": ()}
        self._attachments = {}
        self._grasp_records = {}
        self._edges = sorted({tuple(sorted((a,b))) for t in self.geometry.triangles
                              for a,b in zip(t, (*t[1:],t[0]))})
        self._rest_edge_lengths = [math.dist(self.geometry.rest[a], self.geometry.rest[b])
                                   for a,b in self._edges]
        self.mesh = UsdGeom.Mesh.Define(stage, "/World/garment")
        self.mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in self.geometry.points])
        self.mesh.CreateFaceVertexCountsAttr([3]*len(self.geometry.triangles))
        self.mesh.CreateFaceVertexIndicesAttr([i for f in self.geometry.triangles for i in f])
        self.mesh.CreateSubdivisionSchemeAttr("none")
        self.mesh.CreateDoubleSidedAttr(True)
        prim = self.mesh.GetPrim()
        apply_schema(prim, "OmniPhysicsDeformableBodyAPI")
        apply_schema(prim, "OmniPhysicsSurfaceDeformableSimAPI")
        apply_schema(prim, "PhysxSurfaceDeformableBodyAPI")
        set_attribute(prim, "omniphysics:mass", 0.35)
        set_attribute(prim, "omniphysics:restShapePoints", [Gf.Vec3f(*p) for p in self.geometry.rest])
        set_attribute(prim, "omniphysics:restTriVtxIndices", [Gf.Vec3i(*t) for t in self.geometry.triangles])
        set_attribute(prim, "physxDeformableBody:solverPositionIterationCount", 24)
        set_attribute(prim, "physxDeformableBody:linearDamping", 0.03)
        set_attribute(prim, "physxDeformableBody:selfCollision", True)
        set_attribute(prim, "physxDeformableBody:enableSpeculativeCCD", True)
        UsdPhysics.CollisionAPI.Apply(prim)
        collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        collision.CreateContactOffsetAttr(0.004)
        collision.CreateRestOffsetAttr(0.001)
        material = UsdShade.Material.Define(stage, "/World/garment_material")
        mat = material.GetPrim()
        for api in ("OmniPhysicsBaseMaterialAPI", "OmniPhysicsDeformableMaterialAPI",
                    "OmniPhysicsSurfaceDeformableMaterialAPI"):
            apply_schema(mat, api)
        youngs, poisson = 2.0e5, 0.35
        for name,value in {
            "dynamicFriction": 0.65, "density": 180.0,
            "youngsModulus": youngs, "poissonsRatio": poisson,
            "surfaceThickness": 0.001,
            "surfaceBendStiffness": youngs/(12*(1-poisson**2)),
        }.items():
            set_attribute(mat, "omniphysics:"+name, value)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            material, UsdShade.Tokens.weakerThanDescendants, "physics")

    def points(self):
        values = self.mesh.GetPointsAttr().Get()
        if values is None or len(values) != len(self.geometry.points):
            raise RuntimeError("garment readback has missing or unexpected nodes")
        points = tuple(tuple(float(v) for v in p) for p in values)
        if any(not math.isfinite(v) or abs(v)>10 for p in points for v in p):
            raise RuntimeError("garment readback diverged or contains non-finite positions")
        return points

    def attach(self, side, wrist_path, wrist_position):
        if side not in self._attached_nodes:
            raise ValueError("grasp owner must be left or right")
        if self._attached_nodes[side]:
            return self._attached_nodes[side]
        points = self.points()
        occupied = {n for ns in self._attached_nodes.values() for n in ns}
        selector = select_patch if self.grasp_policy == "legacy" else select_finite_patch
        nodes = selector(points, self.geometry.triangles, wrist_position, occupied)
        if not nodes:
            return ()
        # Wrist rigid-body parent has translation only; collider scale lives
        # on its child. Local anchors use CURRENT positions, never rest points.
        local = tuple(tuple(points[n][a]-wrist_position[a] for a in range(3)) for n in nodes)
        path = f"/World/attachments/{side}_grasp"
        attachment = self.stage.DefinePrim(path, "OmniPhysicsVtxXformAttachment")
        try:
            for name,target in (("src0", self.mesh.GetPath()), ("src1", wrist_path)):
                rel = attachment.GetRelationship("omniphysics:"+name)
                if not rel or not rel.SetTargets([target]):
                    raise RuntimeError("VtxXform attachment schema unavailable")
            set_attribute(attachment, "omniphysics:vtxIndicesSrc0", list(nodes))
            set_attribute(attachment, "omniphysics:localPositionsSrc1", [self.Gf.Vec3f(*p) for p in local])
        except Exception:
            self.stage.RemovePrim(path)
            raise
        self._attachments[side] = path
        self._attached_nodes[side], self._local_points[side] = nodes, local
        self._grasp_records[side] = {
            "policy": self.grasp_policy, "nodes": list(nodes),
            "wrist_at_grasp_m": list(wrist_position),
            "local_offsets_m": local,
            "rest_positions_m": [self.geometry.rest[n] for n in nodes],
            "is_cuff_node": {s: [n in self.geometry.groups[s+"_cuff"] for n in nodes]
                             for s in ("left", "right")},
            "contact_model": "finite_patch_proxy_not_finger_contact",
        }
        return nodes

    def release(self, side):
        path = self._attachments.pop(side, None)
        if path is not None:
            self.stage.RemovePrim(path)
        self._attached_nodes[side], self._local_points[side] = (), ()

    def observe(self, wrist_positions):
        points = self.points()
        center = tuple(sum(p[a] for p in points)/len(points) for a in range(3))
        errors = {}
        for side,nodes in self._attached_nodes.items():
            errors[side] = max((math.dist(points[n], tuple(wrist_positions[side][a]+local[a] for a in range(3)))
                                for n,local in zip(nodes,self._local_points[side])), default=0.0)
        ratios = sorted(math.dist(points[a],points[b])/rest
                        for (a,b),rest in zip(self._edges,self._rest_edge_lengths))
        strain = {"max_edge_ratio": ratios[-1],
                  "p95_edge_ratio": ratios[round(.95*(len(ratios)-1))],
                  "fraction_edges_over_1_1": sum(r>1.1 for r in ratios)/len(ratios),
                  "kind": "geometric_extension_not_force"}
        return GarmentObservation(points, center, {s:len(ns) for s,ns in self._attached_nodes.items()},
                                  measure_shape(self.geometry,points), errors,
                                  {s:list(ns) for s,ns in self._attached_nodes.items()},
                                  self._grasp_records.copy(), strain)
