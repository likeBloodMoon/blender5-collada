# SPDX-FileCopyrightText: 2026 Blender5-Collada Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""BeamNG Modding Tools: Copy JBeam pos/rot/scale (ZXY) and Snap Origin <-> In-Game Placement."""

from __future__ import annotations

import json
import math
from typing import Any

import bpy
from bpy.props import BoolProperty, EnumProperty
from mathutils import Euler, Matrix, Vector

ORIG_MATRIX_PROP = "beamng_orig_matrix"
PLACED_MATRIX_PROP = "beamng_placed_matrix"
AT_ORIGIN_PROP = "beamng_at_origin"

_REGISTERED_CLASSES: tuple = ()
_LAST_COPIED_TRANSFORM: str = ""


def get_last_copied_jbeam_transform() -> str:
    return _LAST_COPIED_TRANSFORM


def matrix_to_flat16(mat: Matrix) -> list[float]:
    return [float(mat[r][c]) for r in range(4) for c in range(4)]


def flat16_to_matrix(vals: Any) -> Matrix | None:
    if vals is None:
        return None
    try:
        seq = list(vals)
    except TypeError:
        return None
    if len(seq) != 16:
        return None
    return Matrix((
        (float(seq[0]), float(seq[1]), float(seq[2]), float(seq[3])),
        (float(seq[4]), float(seq[5]), float(seq[6]), float(seq[7])),
        (float(seq[8]), float(seq[9]), float(seq[10]), float(seq[11])),
        (float(seq[12]), float(seq[13]), float(seq[14]), float(seq[15])),
    ))


def _clean_num(val: float, ndigits: int = 5) -> float | int:
    v = round(float(val), ndigits)
    if abs(v) < 10.0 ** (-ndigits):
        return 0
    if abs(v - round(v)) < 1e-6:
        return int(round(v))
    return v


def matrix_has_shear(mat: Matrix, tol: float = 1e-3) -> bool:
    """Return True if the 3x3 linear part of ``mat`` contains non-orthogonal shear."""
    m3 = mat.to_3x3()
    cols = [Vector((m3[0][c], m3[1][c], m3[2][c])) for c in range(3)]
    lens = [v.length for v in cols]
    for a, b in ((0, 1), (1, 2), (0, 2)):
        if lens[a] > 1e-8 and lens[b] > 1e-8:
            cos_ab = abs(cols[a].dot(cols[b])) / (lens[a] * lens[b])
            if cos_ab > tol:
                return True
    return False


def matrix_to_jbeam_prs(
    world_mat: Matrix,
    orig_mat: Matrix | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Decompose a Blender object transform into exact BeamNG flexbody ``(pos, rot_deg_ZXY, scale)``.

    BeamNG composes flexbody transforms as ``M_flex = T(pos) @ R_ZXY(rx, ry, rz) @ S(sx, sy, sz)``,
    where ``R_ZXY = Euler((rad(rx), rad(ry), rad(rz)), 'ZXY').to_matrix()``.
    If ``orig_mat`` is supplied, decomposes the relative flexbody delta ``world_mat @ orig_mat^-1``.
    For reflections (``det < 0``), emits a clean single negative X scale instead of inverting all 3 axes.
    """
    if orig_mat is not None:
        rel = world_mat @ orig_mat.inverted_safe()
    else:
        rel = world_mat
    loc = rel.to_translation()
    m3 = rel.to_3x3()
    c0 = Vector((m3[0][0], m3[1][0], m3[2][0]))
    c1 = Vector((m3[0][1], m3[1][1], m3[2][1]))
    c2 = Vector((m3[0][2], m3[1][2], m3[2][2]))
    sx, sy, sz = c0.length, c1.length, c2.length
    if sx > 1e-8 and sy > 1e-8 and sz > 1e-8:
        if m3.determinant() < 0.0:
            sx = -sx
            r0 = -c0 / abs(sx)
        else:
            r0 = c0 / sx
        r1 = c1 / sy
        r2 = c2 / sz
        rot_m3 = Matrix((
            (r0.x, r1.x, r2.x),
            (r0.y, r1.y, r2.y),
            (r0.z, r1.z, r2.z),
        ))
        eul = rot_m3.to_quaternion().to_euler("ZXY")
        scale = Vector((sx, sy, sz))
    else:
        _loc, rot_q, scale = rel.decompose()
        eul = rot_q.to_euler("ZXY")
    pos = (
        0.0 if abs(loc.x) < 1e-6 else round(float(loc.x), 5),
        0.0 if abs(loc.y) < 1e-6 else round(float(loc.y), 5),
        0.0 if abs(loc.z) < 1e-6 else round(float(loc.z), 5),
    )
    def _norm_deg(rad_val: float) -> float:
        d = round(math.degrees(rad_val), 4)
        if abs(d) < 1e-4:
            return 0.0
        if abs(d + 180.0) < 1e-4:
            return 180.0
        return d

    rot_deg = (_norm_deg(eul.x), _norm_deg(eul.y), _norm_deg(eul.z))
    scl = (
        round(float(scale.x), 5),
        round(float(scale.y), 5),
        round(float(scale.z), 5),
    )
    return pos, rot_deg, scl


def jbeam_prs_to_matrix(
    pos: tuple[float, float, float],
    rot_deg: tuple[float, float, float],
    scale: tuple[float, float, float],
) -> Matrix:
    """Inverse of ``matrix_to_jbeam_prs``: build 4x4 BeamNG flexbody placement matrix."""
    rot_mat = (
        Euler((math.radians(rot_deg[0]), math.radians(rot_deg[1]), math.radians(rot_deg[2])), "ZXY")
        .to_matrix()
        .to_4x4()
    )
    scale_mat = Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0))
    return Matrix.Translation(pos) @ rot_mat @ scale_mat


def format_jbeam_transform(
    pos: tuple[float, float, float],
    rot_deg: tuple[float, float, float],
    scale: tuple[float, float, float],
    *,
    mesh_name: str = "",
    groups: tuple[str, ...] | list[str] = (),
    as_flexbody_row: bool = False,
) -> str:
    """Format ``(pos, rot_deg, scale)`` as ready-to-paste BeamNG jbeam JSON."""
    mod_dict = {
        "pos": {"x": _clean_num(pos[0], 4), "y": _clean_num(pos[1], 4), "z": _clean_num(pos[2], 4)},
        "rot": {"x": _clean_num(rot_deg[0], 3), "y": _clean_num(rot_deg[1], 3), "z": _clean_num(rot_deg[2], 3)},
        "scale": {"x": _clean_num(scale[0], 4), "y": _clean_num(scale[1], 4), "z": _clean_num(scale[2], 4)},
    }
    if as_flexbody_row:
        grp_list = [str(g) for g in groups if str(g).strip()] or ["group_name"]
        row = [mesh_name or "mesh_name", grp_list, [], mod_dict]
        return json.dumps(row, separators=(", ", ":"))
    return json.dumps(mod_dict, separators=(", ", ":"))


def get_object_jbeam_prs(
    ob,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Compute live BeamNG ``(pos, rot_deg, scale)`` for a Blender object."""
    orig = flat16_to_matrix(ob.get(ORIG_MATRIX_PROP))
    if bool(ob.get(AT_ORIGIN_PROP)):
        placed = flat16_to_matrix(ob.get(PLACED_MATRIX_PROP))
        if placed is not None:
            return matrix_to_jbeam_prs(placed, orig)
    return matrix_to_jbeam_prs(ob.matrix_world, orig)


def toggle_object_jbeam_placement(ob, mode: str = "TOGGLE") -> bool:
    """Snap a JBeam-placed object between its original .dae Origin transform and In-Game placement.

    Returns True if ``ob`` was modified.
    """
    orig = flat16_to_matrix(ob.get(ORIG_MATRIX_PROP))
    placed = flat16_to_matrix(ob.get(PLACED_MATRIX_PROP))
    if orig is None or placed is None:
        return False
    at_origin = bool(ob.get(AT_ORIGIN_PROP))
    if mode == "ORIGIN":
        want_origin = True
    elif mode == "INGAME":
        want_origin = False
    else:
        want_origin = not at_origin

    if want_origin == at_origin:
        return False

    if want_origin:
        # Save latest in-game matrix in case the user moved/tweaked the object in Blender
        ob[PLACED_MATRIX_PROP] = matrix_to_flat16(ob.matrix_world)
        ob.matrix_world = orig
        ob[AT_ORIGIN_PROP] = True
    else:
        ob.matrix_world = placed
        ob[AT_ORIGIN_PROP] = False
    return True


def _get_object_groups(ob) -> list[str]:
    raw = ob.get("beamng_groups")
    if isinstance(raw, str) and raw:
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                return [str(g) for g in data if isinstance(g, str) and g]
        except Exception:
            pass
    return []


def _find_placed_objects_in_vehicle(context) -> list:
    from .skins_ui import find_target_vehicle_collection

    vc = find_target_vehicle_collection(context)
    if vc is None:
        return []
    return [
        ob
        for ob in vc.all_objects
        if ob.type == "MESH" and ORIG_MATRIX_PROP in ob and PLACED_MATRIX_PROP in ob
    ]


class WM_OT_collada_beamng_copy_jbeam_transform(bpy.types.Operator):
    """Copy the active object's transform as exact BeamNG JBeam pos/rot(ZXY)/scale JSON"""

    bl_idname = "wm.collada_beamng_copy_jbeam_transform"
    bl_label = "Copy JBeam Transform"

    as_flexbody_row: BoolProperty(
        name="Full Flexbody Row",
        description="Copy a complete flexbody table row instead of just the {pos, rot, scale} modifier dict",
        default=False,
    )

    def execute(self, context):
        global _LAST_COPIED_TRANSFORM
        ob = context.active_object
        if ob is None:
            self.report({"ERROR"}, "Select an active object first")
            return {"CANCELLED"}
        pos, rot_deg, scale = get_object_jbeam_prs(ob)
        orig = flat16_to_matrix(ob.get(ORIG_MATRIX_PROP))
        cur_mat = (
            flat16_to_matrix(ob.get(PLACED_MATRIX_PROP))
            if bool(ob.get(AT_ORIGIN_PROP)) and ob.get(PLACED_MATRIX_PROP) is not None
            else ob.matrix_world
        )
        rel_mat = (cur_mat @ orig.inverted_safe()) if (orig is not None and cur_mat is not None) else cur_mat
        has_shear = rel_mat is not None and matrix_has_shear(rel_mat)
        mesh_name = str(ob.get("beamng_dae_name") or ob.name)
        groups = _get_object_groups(ob)
        text = format_jbeam_transform(
            pos, rot_deg, scale, mesh_name=mesh_name, groups=groups, as_flexbody_row=self.as_flexbody_row
        )
        _LAST_COPIED_TRANSFORM = text
        try:
            context.window_manager.clipboard = text
        except Exception:
            pass
        if has_shear:
            self.report(
                {"WARNING"},
                f"Transform contains shear (JBeam pos/rot/scale is approximate): {text}",
            )
        else:
            self.report({"INFO"}, f"Copied JBeam transform: {text}")
        return {"FINISHED"}


class WM_OT_collada_beamng_toggle_placement(bpy.types.Operator):
    """Snap JBeam-placed flexbodies between Origin (for clean .dae export) and In-Game Placement"""

    bl_idname = "wm.collada_beamng_toggle_placement"
    bl_label = "Toggle JBeam Placement"
    bl_options = {"UNDO"}

    mode: EnumProperty(
        name="Mode",
        items=(
            ("TOGGLE", "Toggle", "Toggle between Origin and In-Game placement"),
            ("ORIGIN", "Snap to Origin", "Snap placed flexbodies back to their .dae origin for clean export"),
            ("INGAME", "Restore In-Game", "Restore JBeam in-game placement transforms"),
        ),
        default="TOGGLE",
    )
    all_in_vehicle: BoolProperty(
        name="Whole Vehicle",
        description="Apply to every JBeam-placed flexbody in the active imported vehicle",
        default=False,
    )

    def execute(self, context):
        if self.all_in_vehicle:
            targets = _find_placed_objects_in_vehicle(context)
        else:
            targets = [
                ob
                for ob in context.selected_objects
                if ORIG_MATRIX_PROP in ob and PLACED_MATRIX_PROP in ob
            ]
            if not targets and context.active_object is not None:
                ob = context.active_object
                if ORIG_MATRIX_PROP in ob and PLACED_MATRIX_PROP in ob:
                    targets = [ob]
        if not targets:
            self.report({"WARNING"}, "No JBeam-placed flexbodies found in selection")
            return {"CANCELLED"}

        changed = 0
        for ob in targets:
            if toggle_object_jbeam_placement(ob, mode=self.mode):
                changed += 1
        context.view_layer.update()
        label = "Origin" if self.mode == "ORIGIN" else ("In-Game" if self.mode == "INGAME" else "toggled")
        self.report({"INFO"}, f"Moved {changed}/{len(targets)} flexbody(ies) ({label})")
        return {"FINISHED"}


class VIEW3D_PT_collada_beamng_tools(bpy.types.Panel):
    bl_label = "BeamNG Modding Tools"
    bl_idname = "VIEW3D_PT_collada_beamng_tools"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Tool"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        ob = context.active_object

        # 1. Copy JBeam pos/rot(ZXY)/scale
        box1 = layout.box()
        box1.label(text="JBeam Transform (Z -> X -> Y)", icon="OBJECT_ORIGIN")
        if ob is None:
            box1.label(text="Select an object to inspect / copy", icon="INFO")
        else:
            dae_nm = str(ob.get("beamng_dae_name") or ob.name)
            pos, rot_deg, scale = get_object_jbeam_prs(ob)
            box1.label(text=f"Mesh: {dae_nm}")
            col = box1.column(align=True)
            col.label(text=f"pos:   {_clean_num(pos[0], 4)}, {_clean_num(pos[1], 4)}, {_clean_num(pos[2], 4)}")
            col.label(text=f"rot:   {_clean_num(rot_deg[0], 2)}, {_clean_num(rot_deg[1], 2)}, {_clean_num(rot_deg[2], 2)}")
            col.label(text=f"scale: {_clean_num(scale[0], 4)}, {_clean_num(scale[1], 4)}, {_clean_num(scale[2], 4)}")
            row = box1.row(align=True)
            op1 = row.operator("wm.collada_beamng_copy_jbeam_transform", text="Copy JBeam", icon="COPYDOWN")
            op1.as_flexbody_row = False
            op2 = row.operator("wm.collada_beamng_copy_jbeam_transform", text="Copy Row", icon="TEXT")
            op2.as_flexbody_row = True

        # 2. Snap Placed Flexbodies: Origin <-> In-Game
        box2 = layout.box()
        box2.label(text="Placed Flexbodies (Export Helper)", icon="EXPORT")
        sel_placed = [
            o for o in context.selected_objects if ORIG_MATRIX_PROP in o and PLACED_MATRIX_PROP in o
        ]
        if ob is not None and ORIG_MATRIX_PROP in ob and PLACED_MATRIX_PROP in ob:
            state_txt = "At Origin (Ready for Export)" if bool(ob.get(AT_ORIGIN_PROP)) else "At In-Game Position"
            box2.label(text=f"Active: {state_txt}", icon="CHECKMARK" if bool(ob.get(AT_ORIGIN_PROP)) else "AUTO")
        row_sel = box2.row(align=True)
        row_sel.enabled = bool(sel_placed) or (
            ob is not None and ORIG_MATRIX_PROP in ob and PLACED_MATRIX_PROP in ob
        )
        op_o = row_sel.operator("wm.collada_beamng_toggle_placement", text="Origin (Sel)", icon="EMPTY_AXIS")
        op_o.mode = "ORIGIN"
        op_o.all_in_vehicle = False
        op_i = row_sel.operator("wm.collada_beamng_toggle_placement", text="In-Game (Sel)", icon="AUTO")
        op_i.mode = "INGAME"
        op_i.all_in_vehicle = False

        veh_placed = _find_placed_objects_in_vehicle(context)
        if veh_placed:
            n_orig = sum(1 for o in veh_placed if bool(o.get(AT_ORIGIN_PROP)))
            box2.label(text=f"Vehicle placed: {len(veh_placed)} ({n_orig} at origin)")
            row_all = box2.row(align=True)
            op_ao = row_all.operator("wm.collada_beamng_toggle_placement", text="All -> Origin")
            op_ao.mode = "ORIGIN"
            op_ao.all_in_vehicle = True
            op_ai = row_all.operator("wm.collada_beamng_toggle_placement", text="All -> In-Game")
            op_ai.mode = "INGAME"
            op_ai.all_in_vehicle = True


_CLASSES = (
    WM_OT_collada_beamng_copy_jbeam_transform,
    WM_OT_collada_beamng_toggle_placement,
    VIEW3D_PT_collada_beamng_tools,
)


def register_tools_ui() -> None:
    global _REGISTERED_CLASSES
    if _REGISTERED_CLASSES:
        return
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    _REGISTERED_CLASSES = _CLASSES


def unregister_tools_ui() -> None:
    global _REGISTERED_CLASSES
    for cls in reversed(_REGISTERED_CLASSES):
        bpy.utils.unregister_class(cls)
    _REGISTERED_CLASSES = ()
