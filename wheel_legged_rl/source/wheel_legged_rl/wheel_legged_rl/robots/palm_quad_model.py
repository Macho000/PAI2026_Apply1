"""Parametric model of the palm-sized 12-joint quadruped (``palm_quad``): URDF / MJCF generation and kinematics.

Pure Python + numpy (no Isaac). ``scripts/gen_palm_quad.py`` writes the files to ``assets/palm_quad/``; the
``RobotSpec`` in ``robots/palm_quad.py`` reads the same parameters, so the spec, the URDF and the MJCF cannot drift
apart (``tests/test_palm_quad_model.py`` regenerates the files and compares them with the committed ones).

Layout (same joint arrangement as the Unitree Go2): per leg ``hip`` (abduction, axis x), ``thigh`` (axis y) and
``calf`` (knee, axis y). The thigh and knee motors both sit on the hip link at the thigh axis; the knee is driven
through a linkage (reduction 1.5), which the model folds into the knee actuator (armature, T-N curve) and treats
as a direct revolute joint. The hip (abduction) motors are inside the body.

Every mass, length and limit here is an ESTIMATE (status: 推定) until the parts are designed; the sources are given
next to each value. Inertias are those of boxes / cylinders of the given mass.

Feet: variant ``pad`` (案 A, default) is a "paw pad": an ellipsoid 12 mm (front-back) x 8 mm (left-right) whose
bottom is a large-radius dome (semi-axis 3 mm vertical -> radii of curvature 12 mm / 5.3 mm at the contact point).
The URDF uses a generated ellipsoid STL (the importer makes its convex hull); the MJCF uses a native ellipsoid. The
pad is rotated on the calf so that it lies flat in the default stance. Variant ``point`` (案 B) is a 4 mm sphere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

LEGS = ("FL", "FR", "RL", "RR")
JOINTS = ("hip", "thigh", "calf")


@dataclass(frozen=True)
class PalmQuadParams:
    """All dimensions in m, masses in kg, angles in rad. Every value: status 推定 (handover prompt, 2026-12-03)."""

    # --- geometry (handover: "寸法（初期値、パラメータ化すること）") ---------------------------------------
    body_size: tuple[float, float, float] = (0.070, 0.040, 0.025)
    hip_x: float = 0.030
    """Hip (abduction) joint position, +-x [m]."""
    hip_y: float = 0.020
    """Hip (abduction) joint position, +-y [m]."""
    hip_offset: float = 0.012
    """Lateral offset hip joint -> thigh joint [m]."""
    thigh_length: float = 0.030
    calf_length: float = 0.030
    link_width: float = 0.006
    """Thickness of the thigh / calf collision boxes [m] (PLA links, ESTIMATE)."""
    actuator_radius: float = 0.0135
    """Actuator outer radius (phi 25-30 mm -> 27 mm) [m]."""
    actuator_length: float = 0.020
    """Axial length of the two coaxial actuators (thigh + knee) on the hip link [m] (ESTIMATE)."""

    # --- feet -----------------------------------------------------------------------------------------------------
    foot: str = "pad"
    """``pad`` (案 A, paw pad ellipsoid) or ``point`` (案 B, sphere)."""
    pad_semi_axes: tuple[float, float, float] = (0.006, 0.004, 0.003)
    """Ellipsoid semi-axes (front-back, left-right, vertical) [m]: 12 x 8 mm footprint."""
    point_radius: float = 0.004

    # --- masses (handover: total ~290-310 g) ----------------------------------------------------------------------
    battery_mass: float = 0.050  # 4 x AAA NiMH
    brain_body_mass: float = 0.040  # brain board + body shell
    actuator_mass: float = 0.016  # one joint (PCB motor + 25:1 gearbox + inverter); update after the R-S-R analysis
    thigh_link_mass: float = 0.004
    calf_link_mass: float = 0.0025
    foot_mass: float = 0.0005

    # --- default stance and limits --------------------------------------------------------------------------------
    default_joint_pos: dict[str, float] = field(
        default_factory=lambda: {".*_hip_joint": 0.0, ".*_thigh_joint": 0.8, ".*_calf_joint": -1.5}
    )
    hip_limit: tuple[float, float] = (-0.8, 0.8)
    front_thigh_limit: tuple[float, float] = (-1.57, 3.49)  # Go2 front thigh
    rear_thigh_limit: tuple[float, float] = (-0.52, 4.0)  # Go2 rear thigh -0.52..4.53; standing on the rear legs
    calf_limit: tuple[float, float] = (-2.7, -0.6)

    @property
    def total_mass(self) -> float:
        return self.base_mass + 4 * (self.hip_link_mass + self.thigh_link_mass + self.calf_link_mass + self.foot_mass)

    @property
    def base_mass(self) -> float:
        """Battery + brain/body + the four hip (abduction) actuators inside the body."""
        return self.battery_mass + self.brain_body_mass + 4 * self.actuator_mass

    @property
    def hip_link_mass(self) -> float:
        """Thigh and knee actuators, both on the hip link."""
        return 2 * self.actuator_mass

    def default_angle(self, joint: str) -> float:
        return {"hip": 0.0, "thigh": self._default("thigh"), "calf": self._default("calf")}[joint]

    def _default(self, joint: str) -> float:
        for pattern, value in self.default_joint_pos.items():
            if pattern == f".*_{joint}_joint":
                return value
        return 0.0

    def with_foot(self, foot: str) -> PalmQuadParams:
        return replace(self, foot=foot)

    def validate(self) -> None:
        if self.foot not in ("pad", "point"):
            raise ValueError(f"foot must be 'pad' or 'point', got {self.foot!r}")
        for name in ("hip_x", "hip_y", "thigh_length", "calf_length", "actuator_mass"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.foot_clearance_height <= 0:
            raise ValueError("the foot is not the lowest point of the leg in the default stance")

    # --- kinematics -----------------------------------------------------------------------------------------------

    def foot_offset(self) -> float:
        """Distance from the foot frame origin (calf tip) to the lowest point of the foot [m], default stance."""
        return self.pad_semi_axes[2] if self.foot == "pad" else self.point_radius

    def foot_center(self, thigh: float, calf: float) -> tuple[float, float]:
        """(x, z) of the calf tip relative to the thigh joint, in the hip-link frame (planar, hip angle 0)."""
        x = -(self.thigh_length * math.sin(thigh) + self.calf_length * math.sin(thigh + calf))
        z = -(self.thigh_length * math.cos(thigh) + self.calf_length * math.cos(thigh + calf))
        return x, z

    @property
    def nominal_base_height(self) -> float:
        """Base height on flat ground in the default stance (hip joints lie in the base's z = 0 plane)."""
        _, z = self.foot_center(self.default_angle("thigh"), self.default_angle("calf"))
        return -z + self.foot_offset()

    @property
    def foot_clearance_height(self) -> float:
        """Height of the lowest non-foot point (body bottom / hip actuators / knee) above the ground, default stance."""
        h = self.nominal_base_height
        lowest = min(-self.body_size[2] / 2, -self.actuator_radius)
        _, knee_z = (
            -self.thigh_length * math.sin(self.default_angle("thigh")),
            -self.thigh_length * math.cos(self.default_angle("thigh")),
        )
        lowest = min(lowest, knee_z - self.link_width / 2)
        return h + lowest

    @property
    def pad_pitch(self) -> float:
        """Pitch of the foot frame on the calf that makes the pad lie flat in the default stance."""
        return -(self.default_angle("thigh") + self.default_angle("calf"))

    # --- inertia about the joints (for the gain design) ------------------------------------------------------------

    def link_inertia_about(self, joint: str) -> float:
        """Inertia of the links distal to ``joint`` about its axis in the default stance [kg m^2] (point masses at
        the link centres + the box inertia of each link; the actuator rotors are NOT included -- that is the
        armature)."""
        t, c = self.default_angle("thigh"), self.default_angle("calf")
        L1, L2 = self.thigh_length, self.calf_length

        def rod(m: float, length: float) -> float:
            return m * length**2 / 12.0

        knee = np.array([-L1 * math.sin(t), -L1 * math.cos(t)])
        calf_mid = knee + 0.5 * L2 * np.array([-math.sin(t + c), -math.cos(t + c)])
        tip = knee + L2 * np.array([-math.sin(t + c), -math.cos(t + c)])
        if joint == "calf":
            return rod(self.calf_link_mass, L2) + self.calf_link_mass * (L2 / 2) ** 2 + self.foot_mass * L2**2
        if joint == "thigh":
            return (
                rod(self.thigh_link_mass, L1)
                + self.thigh_link_mass * (L1 / 2) ** 2
                + rod(self.calf_link_mass, L2)
                + self.calf_link_mass * float(calf_mid @ calf_mid)
                + self.foot_mass * float(tip @ tip)
            )
        if joint == "hip":
            # about the x axis: lateral offset of everything + vertical extent of the leg
            r_act = self.hip_offset
            inertia = self.hip_link_mass * (r_act**2 + self.actuator_radius**2 / 2)
            for m, z in (
                (self.thigh_link_mass, -L1 * math.cos(t) / 2),
                (self.calf_link_mass, float(calf_mid[1])),
                (self.foot_mass, float(tip[1])),
            ):
                inertia += m * (self.hip_offset**2 + z**2)
            return inertia
        raise KeyError(joint)


# ---------------------------------------------------------------------------------------------------------------------
# Inertia helpers
# ---------------------------------------------------------------------------------------------------------------------


def box_inertia(m: float, size: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z = size
    return (m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12)


def cylinder_y_inertia(m: float, radius: float, length: float) -> tuple[float, float, float]:
    """Solid cylinder with its axis along y."""
    radial = m * (3 * radius * radius + length * length) / 12
    return (radial, m * radius * radius / 2, radial)


def ellipsoid_inertia(m: float, a: float, b: float, c: float) -> tuple[float, float, float]:
    return (m * (b * b + c * c) / 5, m * (a * a + c * c) / 5, m * (a * a + b * b) / 5)


def _sign_x(leg: str) -> float:
    return 1.0 if leg[0] == "F" else -1.0


def _sign_y(leg: str) -> float:
    return 1.0 if leg[1] == "L" else -1.0


def _f(v: float) -> str:
    return f"{v:.6g}"


def _vec(v) -> str:
    return " ".join(_f(float(x)) for x in v)


# ---------------------------------------------------------------------------------------------------------------------
# Ellipsoid mesh (ASCII STL)
# ---------------------------------------------------------------------------------------------------------------------


def ellipsoid_stl(a: float, b: float, c: float, n_lon: int = 24, n_lat: int = 12, name: str = "foot_pad") -> str:
    """Closed, outward-facing triangle mesh of an ellipsoid (ASCII STL, metres)."""
    verts = []
    for i in range(n_lat + 1):
        th = math.pi * i / n_lat
        for j in range(n_lon):
            ph = 2 * math.pi * j / n_lon
            verts.append((a * math.sin(th) * math.cos(ph), b * math.sin(th) * math.sin(ph), c * math.cos(th)))
    tris = []
    for i in range(n_lat):
        for j in range(n_lon):
            p0 = i * n_lon + j
            p1 = i * n_lon + (j + 1) % n_lon
            p2 = (i + 1) * n_lon + j
            p3 = (i + 1) * n_lon + (j + 1) % n_lon
            if i != 0:
                tris.append((p0, p2, p1))
            if i != n_lat - 1:
                tris.append((p1, p2, p3))
    lines = [f"solid {name}"]
    for t in tris:
        v = [np.array(verts[k]) for k in t]
        n = np.cross(v[1] - v[0], v[2] - v[0])
        norm = np.linalg.norm(n)
        n = n / norm if norm > 0 else n
        lines.append(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}")
        lines.append("    outer loop")
        for p in v:
            lines.append(f"      vertex {p[0]:.6e} {p[1]:.6e} {p[2]:.6e}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {name}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------------------------------
# URDF
# ---------------------------------------------------------------------------------------------------------------------


def _inertial(m: float, com, diag) -> str:
    ixx, iyy, izz = diag
    return (
        f'    <inertial>\n      <origin xyz="{_vec(com)}" rpy="0 0 0"/>\n      <mass value="{_f(m)}"/>\n'
        f'      <inertia ixx="{_f(ixx)}" ixy="0" ixz="0" iyy="{_f(iyy)}" iyz="0" izz="{_f(izz)}"/>\n    </inertial>\n'
    )


def _geom_xml(kind: str, size, origin=(0, 0, 0), rpy=(0, 0, 0), tag: str = "collision", mesh: str = "") -> str:
    if kind == "box":
        g = f'<box size="{_vec(size)}"/>'
    elif kind == "cylinder":
        g = f'<cylinder radius="{_f(size[0])}" length="{_f(size[1])}"/>'
    elif kind == "sphere":
        g = f'<sphere radius="{_f(size[0])}"/>'
    elif kind == "mesh":
        g = f'<mesh filename="{escape(mesh)}"/>'
    else:
        raise ValueError(kind)
    return (
        f'    <{tag}>\n      <origin xyz="{_vec(origin)}" rpy="{_vec(rpy)}"/>\n'
        f"      <geometry>{g}</geometry>\n    </{tag}>\n"
    )


def joint_limits(p: PalmQuadParams, leg: str, joint: str) -> tuple[float, float]:
    if joint == "hip":
        return p.hip_limit
    if joint == "thigh":
        return p.front_thigh_limit if leg[0] == "F" else p.rear_thigh_limit
    return p.calf_limit


def generate_urdf(
    p: PalmQuadParams,
    effort: dict[str, float],
    velocity: dict[str, float],
    mesh_path: str = "meshes/foot_pad.stl",
    name: str = "palm_quad",
) -> str:
    """URDF text. ``effort`` / ``velocity``: per joint type (hip / thigh / calf) peak torque and no-load speed (the
    explicit actuator applies the real limits; these are only the PhysX joint limits)."""
    p.validate()
    out = [
        f'<?xml version="1.0"?>\n<!-- generated by scripts/gen_palm_quad.py; do not edit -->\n<robot name="{name}">\n'
    ]
    bx, by, bz = p.body_size
    out.append('  <link name="base">\n')
    out.append(_inertial(p.base_mass, (0, 0, 0), box_inertia(p.base_mass, p.body_size)))
    out.append(_geom_xml("box", (bx, by, bz), tag="visual"))
    out.append(_geom_xml("box", (bx, by, bz)))
    out.append("  </link>\n")
    for leg in LEGS:
        sx, sy = _sign_x(leg), _sign_y(leg)
        # hip link: thigh + knee actuators (cylinder along y, centred on the thigh axis)
        act_center = (0.0, sy * (p.hip_offset), 0.0)
        out.append(f'  <link name="{leg}_hip">\n')
        out.append(
            _inertial(
                p.hip_link_mass,
                act_center,
                cylinder_y_inertia(p.hip_link_mass, p.actuator_radius, p.actuator_length),
            )
        )
        rpy_cyl = (math.pi / 2, 0, 0)  # URDF cylinders lie along z; rotate onto y
        out.append(_geom_xml("cylinder", (p.actuator_radius, p.actuator_length), act_center, rpy_cyl, "visual"))
        out.append(_geom_xml("cylinder", (p.actuator_radius, p.actuator_length), act_center, rpy_cyl))
        out.append("  </link>\n")
        lo, hi = joint_limits(p, leg, "hip")
        out.append(
            f'  <joint name="{leg}_hip_joint" type="revolute">\n'
            f'    <origin xyz="{_vec((sx * p.hip_x, sy * p.hip_y, 0))}" rpy="0 0 0"/>\n'
            f'    <parent link="base"/>\n    <child link="{leg}_hip"/>\n    <axis xyz="1 0 0"/>\n'
            f'    <limit lower="{_f(lo)}" upper="{_f(hi)}" effort="{_f(effort["hip"])}" '
            f'velocity="{_f(velocity["hip"])}"/>\n  </joint>\n'
        )
        # thigh
        L1, w = p.thigh_length, p.link_width
        out.append(f'  <link name="{leg}_thigh">\n')
        out.append(_inertial(p.thigh_link_mass, (0, 0, -L1 / 2), box_inertia(p.thigh_link_mass, (w, w, L1))))
        out.append(_geom_xml("box", (w, w, L1), (0, 0, -L1 / 2), tag="visual"))
        out.append(_geom_xml("box", (w, w, L1 * 0.8), (0, 0, -L1 / 2)))
        out.append("  </link>\n")
        lo, hi = joint_limits(p, leg, "thigh")
        out.append(
            f'  <joint name="{leg}_thigh_joint" type="revolute">\n'
            f'    <origin xyz="{_vec((0, sy * p.hip_offset, 0))}" rpy="0 0 0"/>\n'
            f'    <parent link="{leg}_hip"/>\n    <child link="{leg}_thigh"/>\n    <axis xyz="0 1 0"/>\n'
            f'    <limit lower="{_f(lo)}" upper="{_f(hi)}" effort="{_f(effort["thigh"])}" '
            f'velocity="{_f(velocity["thigh"])}"/>\n  </joint>\n'
        )
        # calf (collision stops short of the foot so that only the foot touches the ground in a normal stance)
        L2 = p.calf_length
        out.append(f'  <link name="{leg}_calf">\n')
        out.append(_inertial(p.calf_link_mass, (0, 0, -L2 / 2), box_inertia(p.calf_link_mass, (w, w, L2))))
        out.append(_geom_xml("box", (w * 0.8, w * 0.8, L2), (0, 0, -L2 / 2), tag="visual"))
        out.append(_geom_xml("box", (w * 0.8, w * 0.8, L2 * 0.6), (0, 0, -L2 * 0.4)))
        out.append("  </link>\n")
        lo, hi = joint_limits(p, leg, "calf")
        out.append(
            f'  <joint name="{leg}_calf_joint" type="revolute">\n'
            f'    <origin xyz="0 0 {_f(-L1)}" rpy="0 0 0"/>\n'
            f'    <parent link="{leg}_thigh"/>\n    <child link="{leg}_calf"/>\n    <axis xyz="0 1 0"/>\n'
            f'    <limit lower="{_f(lo)}" upper="{_f(hi)}" effort="{_f(effort["calf"])}" '
            f'velocity="{_f(velocity["calf"])}"/>\n  </joint>\n'
        )
        # foot
        out.append(f'  <link name="{leg}_foot">\n')
        if p.foot == "pad":
            a, b, c = p.pad_semi_axes
            out.append(_inertial(p.foot_mass, (0, 0, 0), ellipsoid_inertia(p.foot_mass, a, b, c)))
            out.append(_geom_xml("mesh", (), tag="visual", mesh=mesh_path))
            out.append(_geom_xml("mesh", (), mesh=mesh_path))
            foot_rpy = (0, p.pad_pitch, 0)
        else:
            r = p.point_radius
            out.append(_inertial(p.foot_mass, (0, 0, 0), ellipsoid_inertia(p.foot_mass, r, r, r)))
            out.append(_geom_xml("sphere", (r,), tag="visual"))
            out.append(_geom_xml("sphere", (r,)))
            foot_rpy = (0, 0, 0)
        out.append("  </link>\n")
        out.append(
            f'  <joint name="{leg}_foot_joint" type="fixed">\n'
            f'    <origin xyz="0 0 {_f(-L2)}" rpy="{_vec(foot_rpy)}"/>\n'
            f'    <parent link="{leg}_calf"/>\n    <child link="{leg}_foot"/>\n  </joint>\n'
        )
    out.append("</robot>\n")
    return "".join(out)


# ---------------------------------------------------------------------------------------------------------------------
# MJCF (MuJoCo) -- same bodies; the actuators are plain motors, the PD + T-N model runs in scripts/sim2sim_mujoco.py
# ---------------------------------------------------------------------------------------------------------------------


def generate_mjcf(
    p: PalmQuadParams,
    effort: dict[str, float],
    armature: dict[str, float],
    timestep: float = 0.002,
    name: str = "palm_quad",
) -> str:
    p.validate()
    bx, by, bz = p.body_size
    h0 = p.nominal_base_height + 0.01
    lines = [
        "<!-- generated by scripts/gen_palm_quad.py; do not edit -->",
        f'<mujoco model="{name}">',
        '  <compiler angle="radian" autolimits="true"/>',
        f'  <option timestep="{_f(timestep)}" integrator="implicitfast"/>',
        "  <default>",
        '    <geom contype="1" conaffinity="1" condim="3" friction="0.8 0.005 0.0001" margin="0.0"/>',
        '    <joint damping="0" frictionloss="0"/>',
        "  </default>",
        "  <worldbody>",
        '    <light pos="0 0 1" dir="0 0 -1"/>',
        '    <geom name="floor" type="plane" size="2 2 0.01" rgba="0.8 0.8 0.8 1"/>',
        f'    <body name="base" pos="0 0 {_f(h0)}">',
        "      <freejoint/>",
        f'      <inertial pos="0 0 0" mass="{_f(p.base_mass)}" '
        f'diaginertia="{_vec(box_inertia(p.base_mass, p.body_size))}"/>',
        f'      <geom name="base" type="box" size="{_vec((bx / 2, by / 2, bz / 2))}" rgba="0.9 0.6 0.3 1"/>',
        '      <site name="imu" pos="0 0 0"/>',
    ]
    for leg in LEGS:
        sx, sy = _sign_x(leg), _sign_y(leg)
        L1, L2, w = p.thigh_length, p.calf_length, p.link_width
        act_c = (0, sy * p.hip_offset, 0)
        lo, hi = joint_limits(p, leg, "hip")
        lines += [
            f'      <body name="{leg}_hip" pos="{_vec((sx * p.hip_x, sy * p.hip_y, 0))}">',
            f'        <joint name="{leg}_hip_joint" axis="1 0 0" range="{_f(lo)} {_f(hi)}" '
            f'armature="{_f(armature["hip"])}"/>',
            f'        <inertial pos="{_vec(act_c)}" mass="{_f(p.hip_link_mass)}" '
            f'diaginertia="{_vec(cylinder_y_inertia(p.hip_link_mass, p.actuator_radius, p.actuator_length))}"/>',
            f'        <geom type="cylinder" size="{_f(p.actuator_radius)} {_f(p.actuator_length / 2)}" '
            f'pos="{_vec(act_c)}" euler="{_f(math.pi / 2)} 0 0" rgba="0.3 0.3 0.3 1"/>',
        ]
        lo, hi = joint_limits(p, leg, "thigh")
        lines += [
            f'        <body name="{leg}_thigh" pos="{_vec(act_c)}">',
            f'          <joint name="{leg}_thigh_joint" axis="0 1 0" range="{_f(lo)} {_f(hi)}" '
            f'armature="{_f(armature["thigh"])}"/>',
            f'          <inertial pos="0 0 {_f(-L1 / 2)}" mass="{_f(p.thigh_link_mass)}" '
            f'diaginertia="{_vec(box_inertia(p.thigh_link_mass, (w, w, L1)))}"/>',
            f'          <geom type="box" size="{_vec((w / 2, w / 2, L1 * 0.4))}" pos="0 0 {_f(-L1 / 2)}"/>',
        ]
        lo, hi = joint_limits(p, leg, "calf")
        lines += [
            f'          <body name="{leg}_calf" pos="0 0 {_f(-L1)}">',
            f'            <joint name="{leg}_calf_joint" axis="0 1 0" range="{_f(lo)} {_f(hi)}" '
            f'armature="{_f(armature["calf"])}"/>',
            f'            <inertial pos="0 0 {_f(-L2 / 2)}" mass="{_f(p.calf_link_mass)}" '
            f'diaginertia="{_vec(box_inertia(p.calf_link_mass, (w, w, L2)))}"/>',
            f'            <geom type="box" size="{_vec((w * 0.4, w * 0.4, L2 * 0.3))}" pos="0 0 {_f(-L2 * 0.4)}"/>',
        ]
        if p.foot == "pad":
            a, b, c = p.pad_semi_axes
            foot_geom = (
                f'<geom name="{leg}_foot" type="ellipsoid" size="{_vec((a, b, c))}" '
                f'friction="0.8 0.005 0.0001" rgba="0.2 0.2 0.2 1"/>'
            )
            foot_inertia = ellipsoid_inertia(p.foot_mass, a, b, c)
            euler = f"0 {_f(p.pad_pitch)} 0"
        else:
            r = p.point_radius
            foot_geom = f'<geom name="{leg}_foot" type="sphere" size="{_f(r)}" rgba="0.2 0.2 0.2 1"/>'
            foot_inertia = ellipsoid_inertia(p.foot_mass, r, r, r)
            euler = "0 0 0"
        lines += [
            f'            <body name="{leg}_foot" pos="0 0 {_f(-L2)}" euler="{euler}">',
            f'              <inertial pos="0 0 0" mass="{_f(p.foot_mass)}" diaginertia="{_vec(foot_inertia)}"/>',
            f"              {foot_geom}",
            "            </body>",
            "          </body>",
            "        </body>",
            "      </body>",
        ]
    lines += ["    </body>", "  </worldbody>", "  <actuator>"]
    for leg in LEGS:
        for j in JOINTS:
            lines.append(
                f'    <motor name="{leg}_{j}" joint="{leg}_{j}_joint" ctrlrange="{_f(-effort[j])} {_f(effort[j])}"/>'
            )
    lines += [
        "  </actuator>",
        "  <sensor>",
        '    <gyro name="gyro" site="imu"/>',
        '    <framequat name="base_quat" objtype="site" objname="imu"/>',
        "  </sensor>",
        "</mujoco>",
    ]
    return "\n".join(lines) + "\n"


def write_assets(out_dir: str | Path, p: PalmQuadParams, effort, velocity, armature) -> dict[str, Path]:
    """Write ``palm_quad.urdf`` (pad feet), ``palm_quad_point.urdf`` (point feet), the matching MJCF files and the
    foot mesh. Returns the written paths."""
    out_dir = Path(out_dir)
    (out_dir / "meshes").mkdir(parents=True, exist_ok=True)
    files = {
        "meshes/foot_pad.stl": ellipsoid_stl(*p.pad_semi_axes),
        "palm_quad.urdf": generate_urdf(p.with_foot("pad"), effort, velocity),
        "palm_quad_point.urdf": generate_urdf(p.with_foot("point"), effort, velocity, name="palm_quad_point"),
        "palm_quad.xml": generate_mjcf(p.with_foot("pad"), effort, armature),
        "palm_quad_point.xml": generate_mjcf(p.with_foot("point"), effort, armature, name="palm_quad_point"),
    }
    written = {}
    for rel, text in files.items():
        path = out_dir / rel
        path.write_text(text)
        written[rel] = path
    return written
