# SPDX-FileCopyrightText: 2010-2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Utilities, math, ID sanitization, and Blender 5.0+ API compatibility helpers.

Directly ported from Blender 4.5.1's collada_internal.cpp, collada_utils.cpp, and BCMath.cpp.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import bpy
import bmesh
from mathutils import Euler, Matrix, Quaternion, Vector
from bpy_extras.io_utils import axis_conversion

if TYPE_CHECKING:
    from bpy.types import AnimData, Bone, FCurve, Material, Mesh, Object, Scene, ViewLayer


LIMITED_PRECISION = 6
DOUBLE_SIDED_ATTR = "double_sided"
MESH_CONVERTIBLE_TYPES = ("CURVE", "FONT", "SURFACE", "META")

# Exact 256-byte translation tables from collada_internal.cpp
_TRANSLATE_START_NAME_MAP = bytes([
    95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,
    95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,
    95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,
    95,  95,  95,  95,  95,  95,  95,  95,  65,  66,  67,  68,  69,  70,  71,  72,  73,  74,  75,
    76,  77,  78,  79,  80,  81,  82,  83,  84,  85,  86,  87,  88,  89,  90,  95,  95,  95,  95,
    95,  95,  97,  98,  99,  100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113,
    114, 115, 116, 117, 118, 119, 120, 121, 122, 95,  95,  95,  95,  95,

    128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146,
    147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165,
    166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184,
    185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203,
    204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222,
    223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241,
    242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255,
])

_TRANSLATE_NAME_MAP = bytes([
    95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,
    95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,  95,
    95,  95,  95,  95,  95,  95,  95,  45,  95,  95,  48,  49,  50,  51,  52,  53,  54,  55,  56,
    57,  95,  95,  95,  95,  95,  95,  95,  65,  66,  67,  68,  69,  70,  71,  72,  73,  74,  75,
    76,  77,  78,  79,  80,  81,  82,  83,  84,  85,  86,  87,  88,  89,  90,  95,  95,  95,  95,
    95,  95,  97,  98,  99,  100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113,
    114, 115, 116, 117, 118, 119, 120, 121, 122, 95,  95,  95,  95,  95,

    128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146,
    147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165,
    166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184,
    185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203,
    204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222,
    223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241,
    242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255,
])


def _sanitize_id_name(name: str) -> str:
    raw = name.encode("utf-8")
    out = bytearray(len(raw))
    out[0] = _TRANSLATE_START_NAME_MAP[raw[0]]
    for i in range(1, len(raw)):
        out[i] = _TRANSLATE_NAME_MAP[raw[i]]
    return out.decode("utf-8", errors="surrogateescape")


class GlobalIdMap:
    """Port of global_id_map and translate_id() with collision-free IDs across clean and sanitized names (#42)."""

    def __init__(self) -> None:
        self._assigned: dict[object, str] = {}
        self._used_ids: set[str] = set()
        self._geom_assigned: dict[object, str] = {}
        self._geom_used_ids: set[str] = set()

    def clear(self) -> None:
        self._assigned.clear()
        self._used_ids.clear()
        self._geom_assigned.clear()
        self._geom_used_ids.clear()

    def translate_id(self, name: str) -> str:
        if not name:
            return name
        cached = self._assigned.get(name)
        if cached is not None:
            return cached

        id_translated = _sanitize_id_name(name)
        cand = id_translated
        if cand in self._used_ids:
            suffix = 2
            while f"{id_translated}{suffix}" in self._used_ids:
                suffix += 1
            cand = f"{id_translated}{suffix}"

        self._assigned[name] = cand
        self._used_ids.add(cand)
        return cand

    def translate_geometry_id(self, key: object, preferred_name: str, *, suffix: str = "-mesh") -> str:
        """Allocate a unique geometry/morph ID keyed by ``key`` in a dedicated geometry namespace.

        Keeping geometry IDs separate from ``_used_ids`` prevents normal meshes from
        colliding with their own object node names while ensuring distinct datablocks
        (local vs library-linked, MESH vs CURVE/FONT/SURFACE/META, or modified copies)
        never emit duplicate ``<geometry id=...>`` values.
        """
        if not preferred_name:
            return preferred_name
        cached = self._geom_assigned.get(key)
        if cached is not None:
            return cached

        stem = _sanitize_id_name(preferred_name)
        cand = f"{stem}{suffix}"
        if cand in self._geom_used_ids:
            idx = 2
            while f"{stem}{idx}{suffix}" in self._geom_used_ids:
                idx += 1
            cand = f"{stem}{idx}{suffix}"

        self._geom_assigned[key] = cand
        self._geom_used_ids.add(cand)
        return cand


def get_geometry_id(id_map: GlobalIdMap, ob: Object, use_instantiation: bool = True) -> str:
    if not use_instantiation or ob.data is None:
        return id_map.translate_geometry_id(("ob", ob.as_pointer()), ob.name)
    preferred = ob.data.name if ob.type == "MESH" else f"{ob.data.name}_{ob.type.lower()}"
    return id_map.translate_geometry_id(("data", ob.data.as_pointer()), preferred)


def get_morph_target_id(id_map: GlobalIdMap, ob: Object, key_name: str) -> str:
    preferred = f"{_sanitize_id_name(ob.name)}-mesh_morph_{id_map.translate_id(key_name)}"
    return id_map.translate_geometry_id(("morph", ob.as_pointer(), key_name), preferred, suffix="")


def get_light_id(id_map: GlobalIdMap, ob: Object) -> str:
    return id_map.translate_id(ob.name) + "-light"


def get_camera_id(id_map: GlobalIdMap, ob: Object) -> str:
    return id_map.translate_id(ob.name) + "-camera"


def get_effect_id(id_map: GlobalIdMap, mat: Material) -> str:
    return id_map.translate_id(mat.name) + "-effect"


def get_material_id(id_map: GlobalIdMap, mat: Material) -> str:
    return id_map.translate_id(mat.name) + "-material"


def get_joint_sid(id_map: GlobalIdMap, bone_name: str) -> str:
    return id_map.translate_id(bone_name)


def get_controller_id(id_map: GlobalIdMap, ob_arm: Object, ob: Object) -> str:
    return f"{id_map.translate_id(ob_arm.name)}_{id_map.translate_id(ob.name)}-skin"


def get_morph_controller_id(id_map: GlobalIdMap, ob: Object) -> str:
    return f"{id_map.translate_id(ob.name)}-morph"


def get_action_id(
    id_map: GlobalIdMap,
    action_name: str,
    ob_name: str,
    channel_type: str,
    axis_name: str = "",
    axis_separator: str = "_",
) -> str:
    result = f"{action_name}_{channel_type}"
    if ob_name:
        result = f"{ob_name}_{result}"
    if axis_name:
        result += f"{axis_separator}{axis_name}"
    return id_map.translate_id(result)


# ---------------------------------------------------------------------------
# Math & Axis Conversion (exact port of BCMath.cpp & collada_utils.cpp)
# ---------------------------------------------------------------------------

def double_round(val: float, precision: int) -> float:
    """Match Blender's double_round(val, precision)."""
    factor = 10.0 ** precision
    return math.floor(val * factor + 0.5) / factor


def sanitize_matrix(mat: Matrix, precision: int = LIMITED_PRECISION) -> Matrix:
    out = mat.copy()
    for r in range(4):
        for c in range(4):
            out[r][c] = double_round(out[r][c], precision)
    return out


def sanitize_vec3(v: Vector, precision: int = LIMITED_PRECISION) -> Vector:
    return Vector((
        double_round(v[0], precision),
        double_round(v[1], precision),
        double_round(v[2], precision),
    ))


def build_global_transform(global_forward: str, global_up: str) -> Matrix:
    """Exact port of BCMatrix(global_forward, global_up).

    Default in Blender 4.5.1: BC_DEFAULT_FORWARD = 'Y', BC_DEFAULT_UP = 'Z'.
    """
    if global_forward == "Y" and global_up == "Z":
        return Matrix.Identity(4)
    try:
        m3 = axis_conversion(
            from_forward="Y",
            from_up="Z",
            to_forward=global_forward,
            to_up=global_up,
        )
        return m3.to_4x4()
    except Exception:
        return Matrix.Identity(4)


def bc_add_global_transform_mat(mat: Matrix, global_transform: Matrix, invert: bool = False) -> Matrix:
    if invert:
        return global_transform.inverted() @ mat
    return global_transform @ mat


def bc_apply_global_transform_mat(mat: Matrix, global_transform: Matrix, invert: bool = False) -> Matrix:
    globinv = global_transform.inverted()
    if invert:
        return globinv @ mat
    return global_transform @ mat @ globinv


def bc_add_global_transform_vec(vec: Vector, global_transform: Matrix, invert: bool = False) -> Vector:
    gt = sanitize_matrix(global_transform, 6)
    if invert:
        gt = gt.inverted()
    return gt @ vec


def bc_decompose(mat: Matrix) -> tuple[Vector, Euler, Quaternion, Vector]:
    """Match bc_decompose: loc, euler(XYZ), quat, scale."""
    loc, quat, scale = mat.decompose()
    eul = quat.to_euler("XYZ")
    return loc, eul, quat, scale


def matrix_to_dae_flat(mat: Matrix, limit_precision: bool = False) -> list[float]:
    """Convert Blender row-major 4x4 Matrix to COLLADA row-major flat 16 values.

    Note: In Blender C++, Matrix[col][row] is column-major, so transpose_m4 produces
    row-major for COLLADA. In Python mathutils, Matrix[row][col] is ALREADY row-major!
    So iterating row 0..3, col 0..3 gives the exact COLLADA matrix order!
    """
    vals: list[float] = []
    for r in range(4):
        for c in range(4):
            v = mat[r][c]
            if limit_precision:
                v = double_round(v, LIMITED_PRECISION)
            vals.append(v)
    return vals


def dae_flat_to_matrix(vals: list[float]) -> Matrix:
    """Convert 16 COLLADA matrix floats (row-major) into mathutils.Matrix."""
    return Matrix((
        (vals[0], vals[1], vals[2], vals[3]),
        (vals[4], vals[5], vals[6], vals[7]),
        (vals[8], vals[9], vals[10], vals[11]),
        (vals[12], vals[13], vals[14], vals[15]),
    ))


def focallength_to_fov(focal_length: float, sensor: float) -> float:
    return 2.0 * math.atan((sensor / 2.0) / focal_length)


def fov_to_focallength(hfov: float, sensor: float) -> float:
    return sensor / (2.0 * math.tan(hfov / 2.0))


# ---------------------------------------------------------------------------
# Object & Export Set Helpers
# ---------------------------------------------------------------------------

def get_assigned_armature(ob: Object) -> Object | None:
    """Exact port of bc_get_assigned_armature()."""
    if ob.parent and ob.parent_type == "ARMATURE" and ob.parent.type == "ARMATURE":
        return ob.parent
    ob_arm = None
    for mod in ob.modifiers:
        if mod.type == "ARMATURE" and mod.object is not None:
            ob_arm = mod.object
    return ob_arm


def flush_edit_mode_objects(view_layer: ViewLayer, depsgraph=None) -> bool:
    """Flush unsaved Edit Mode changes back to datablocks before export."""
    updated = False
    for ob in view_layer.objects:
        if ob.mode == "EDIT":
            if ob.update_from_editmode():
                updated = True
    if updated:
        view_layer.update()
        if depsgraph is not None:
            depsgraph.update()
    return updated


def build_export_set(
    scene: Scene,
    view_layer: ViewLayer,
    selected: bool,
    include_children: bool,
    include_armatures: bool,
    sort_by_name: bool,
    collection: str = "",
) -> list[Object]:
    """Exact port of BKE_object_relational_superset + bc_bubble_sort_by_Object_name."""
    # Base objects in view_layer order (matching BKE_object_relational_superset).
    # view_layer.objects already excludes objects in excluded collections while
    # keeping objects hidden via H (hide_set) or Disable in Viewports (hide_viewport).
    if collection:
        coll = bpy.data.collections.get(collection)
        if coll is None:
            return []
        coll_ptrs = {ob.as_pointer() for ob in coll.all_objects}
        layer_objs = [ob for ob in view_layer.objects if ob.as_pointer() in coll_ptrs]
    else:
        layer_objs = list(view_layer.objects)

    layer_ptrs = {ob.as_pointer() for ob in layer_objs} if include_armatures else set()

    if selected:
        seed = [ob for ob in layer_objs if ob.select_get(view_layer=view_layer)]
    else:
        seed = list(layer_objs)

    export_set: list[Object] = []
    seen: set[int] = set()

    def add_obj(o: Object) -> None:
        ptr = o.as_pointer()
        if ptr not in seen:
            seen.add(ptr)
            export_set.append(o)

    for ob in seed:
        add_obj(ob)

    if include_children or include_armatures:
        children_by_parent_ptr: dict[int, list[Object]] = {}
        if include_children:
            for child in layer_objs:
                par = child.parent
                if par is not None:
                    children_by_parent_ptr.setdefault(par.as_pointer(), []).append(child)
        # Iteratively expand relations
        idx = 0
        while idx < len(export_set):
            ob = export_set[idx]
            idx += 1
            if include_children:
                for child in children_by_parent_ptr.get(ob.as_pointer(), ()):
                    add_obj(child)
            if include_armatures:
                arm = get_assigned_armature(ob)
                if arm is not None and arm.as_pointer() in layer_ptrs:
                    add_obj(arm)

    if sort_by_name:
        export_set.sort(key=lambda o: o.name)
    else:
        # BKE_object_relational_superset uses BLI_linklist_prepend while iterating
        # view_layer->object_bases forward, which reverses the order.
        export_set.reverse()

    return export_set


def is_export_root(ob: Object, export_set_ptrs: set[int]) -> bool:
    """Exact port of bc_is_base_node()."""
    par = ob.parent
    while par is not None:
        if par.as_pointer() in export_set_ptrs:
            return False
        par = par.parent
    return True


def is_root_bone(bone: Bone, deform_bones_only: bool) -> bool:
    if deform_bones_only:
        root = None
        b = bone
        while b is not None:
            if b.use_deform:
                root = b
            b = b.parent
        return bone == root
    return bone.parent is None


def is_leaf_bone(bone: Bone) -> bool:
    for child in bone.children:
        if child.use_connect:
            return False
    return True


def get_bone_property_matrix(bone: Bone, key: str) -> Matrix | None:
    prop = bone.get(key)
    if prop is not None and len(prop) == 16:
        # Stored in C++ column-major float[4][4], so mat[i][j] = array[4*i + j]
        # In mathutils row-major, column i row j -> row j col i
        return Matrix((
            (prop[0], prop[4], prop[8], prop[12]),
            (prop[1], prop[5], prop[9], prop[13]),
            (prop[2], prop[6], prop[10], prop[14]),
            (prop[3], prop[7], prop[11], prop[15]),
        ))
    return None


def set_editbone_property_matrix(ebone, key: str, mat: Matrix) -> None:
    # Store in C++ column-major layout for full compatibility with 4.5.1
    arr = [0.0] * 16
    for c in range(4):
        for r in range(4):
            arr[4 * c + r] = float(mat[r][c])
    ebone[key] = arr


# ---------------------------------------------------------------------------
# Mesh Helpers (Triangulation matching bc_triangulate_mesh)
# ---------------------------------------------------------------------------

KEEP_NORMALS_ATTR = "__collada_keep_normals__"


_RENDER_MOD_ATTR_PAIRS = (
    ("levels", "render_levels"),          # SUBSURF, MULTIRES
    ("steps", "render_steps"),            # SCREW
    ("resolution", "render_resolution"),  # OCEAN
)


def get_mesh_copy(
    depsgraph,
    ob: Object,
    apply_modifiers: bool,
    triangulate: bool,
    keep_normals: bool = True,
    keep_quads: bool = False,
    eval_mode: str = "view",
    readonly: bool = False,
) -> tuple[Mesh, bool]:
    """Return (mesh, needs_free).

    If apply_modifiers is True, gets evaluated mesh copy at ``eval_mode`` ("view" or "render").
    If triangulate is True, triangulates using SHORT_EDGE quad method and BEAUTY ngon method,
    matching bc_triangulate_mesh() in collada_utils.cpp. When keep_quads is also True, only
    n-gons (faces with more than 4 vertices) are triangulated and quads are preserved.
    If keep_normals is True and triangulate is True, preserves pre-triangulation corner normals
    in a temporary FLOAT_VECTOR CORNER attribute (KEEP_NORMALS_ATTR) across bmesh triangulation.
    If readonly is True and neither modifier evaluation nor triangulation is needed, returns
    (ob.data, False) directly without creating a temporary mesh datablock.
    """
    if apply_modifiers or ob.type != "MESH":
        saved_mod_attrs: list[tuple[object, str, object]] = []
        if eval_mode == "render":
            for mod in ob.modifiers:
                if mod.show_viewport != mod.show_render:
                    saved_mod_attrs.append((mod, "show_viewport", mod.show_viewport))
                    mod.show_viewport = mod.show_render
                for v_attr, r_attr in _RENDER_MOD_ATTR_PAIRS:
                    if hasattr(mod, v_attr) and hasattr(mod, r_attr):
                        v_val = getattr(mod, v_attr)
                        r_val = getattr(mod, r_attr)
                        if v_val != r_val:
                            saved_mod_attrs.append((mod, v_attr, v_val))
                            setattr(mod, v_attr, r_val)
            if saved_mod_attrs:
                ob.update_tag()
                depsgraph.update()
        try:
            ob_eval = ob.evaluated_get(depsgraph)
            me = ob_eval.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
            if me is None:
                mesh_copy = bpy.data.meshes.new("__collada_empty__")
            else:
                mesh_copy = me.copy()
                ob_eval.to_mesh_clear()

            # Realize Geometry Nodes instances into mesh_copy (#45, #64)
            if any(mod.type == "NODES" and mod.show_viewport for mod in ob.modifiers):
                # Ensure object-linked host materials are present on mesh_copy before remapping
                if hasattr(ob, "material_slots") and len(ob.material_slots) > 0:
                    while len(mesh_copy.materials) < len(ob.material_slots):
                        mesh_copy.materials.append(None)
                    for slot_i, slot in enumerate(ob.material_slots):
                        if slot.link == "OBJECT" and slot.material is not None:
                            mesh_copy.materials[slot_i] = slot.material

                mat_to_slot: dict[int, int] = {}
                none_slot: int | None = None
                for slot_i, ma in enumerate(mesh_copy.materials):
                    if ma is None:
                        if none_slot is None:
                            none_slot = slot_i
                    else:
                        mat_to_slot.setdefault(ma.as_pointer(), slot_i)
                host_has_faces = len(mesh_copy.polygons) > 0

                def _ensure_mat_slot(ma) -> int:
                    nonlocal none_slot
                    if ma is None:
                        if none_slot is None:
                            none_slot = len(mesh_copy.materials)
                            mesh_copy.materials.append(None)
                        return none_slot
                    ptr = ma.as_pointer()
                    idx = mat_to_slot.get(ptr)
                    if idx is None:
                        if len(mesh_copy.materials) == 0 and host_has_faces:
                            none_slot = 0
                            mesh_copy.materials.append(None)
                        idx = len(mesh_copy.materials)
                        mesh_copy.materials.append(ma)
                        mat_to_slot[ptr] = idx
                    return idx

                inv_parent = ob_eval.matrix_world.inverted_safe()
                inst_bm = None
                tmp_inst_me = None
                inst_count = 0
                try:
                    for inst in depsgraph.object_instances:
                        if not inst.is_instance or inst.parent != ob_eval:
                            continue
                        inst_ob = inst.object
                        if inst_ob is None or inst_ob.type != "MESH":
                            continue
                        inst_me = inst_ob.to_mesh()
                        try:
                            if inst_me is None or len(inst_me.vertices) == 0:
                                continue
                            if inst_bm is None:
                                inst_bm = bmesh.new()
                                if len(mesh_copy.vertices) > 0:
                                    inst_bm.from_mesh(mesh_copy)
                                tmp_inst_me = bpy.data.meshes.new("__collada_gn_inst_tmp__")

                            inst_mats = list(inst_me.materials)
                            if hasattr(inst_ob, "material_slots") and len(inst_ob.material_slots) >= len(inst_mats):
                                inst_mats = [
                                    (
                                        inst_ob.material_slots[i].material
                                        if inst_ob.material_slots[i].link == "OBJECT"
                                        else (
                                            inst_mats[i]
                                            if i < len(inst_mats)
                                            else inst_ob.material_slots[i].material
                                        )
                                    )
                                    for i in range(len(inst_ob.material_slots))
                                ]
                            slot_remap = {src_i: _ensure_mat_slot(ma) for src_i, ma in enumerate(inst_mats)}
                            default_slot = (
                                slot_remap[0]
                                if 0 in slot_remap
                                else (None if len(mesh_copy.materials) == 0 else _ensure_mat_slot(None))
                            )

                            # Transform & remap in a per-instance BMesh to avoid O(M^2 * V) lookup rebuilds
                            rel_mat = inv_parent @ inst.matrix_world
                            one_bm = bmesh.new()
                            try:
                                one_bm.from_mesh(inst_me)
                                bmesh.ops.transform(one_bm, matrix=rel_mat, verts=one_bm.verts)
                                if rel_mat.determinant() < 0.0:
                                    bmesh.ops.reverse_faces(one_bm, faces=one_bm.faces)
                                if slot_remap or default_slot is not None:
                                    for f in one_bm.faces:
                                        dst = slot_remap.get(f.material_index)
                                        if dst is None:
                                            dst = default_slot if default_slot is not None else 0
                                        f.material_index = dst
                                one_bm.to_mesh(tmp_inst_me)
                            finally:
                                one_bm.free()
                            inst_bm.from_mesh(tmp_inst_me)
                            inst_count += 1
                        finally:
                            inst_ob.to_mesh_clear()
                    if inst_bm is not None and inst_count > 0:
                        inst_bm.normal_update()
                        inst_bm.to_mesh(mesh_copy)
                        mesh_copy.update()
                finally:
                    if inst_bm is not None:
                        inst_bm.free()
                    if tmp_inst_me is not None:
                        bpy.data.meshes.remove(tmp_inst_me)
        finally:
            if saved_mod_attrs:
                for mod, attr, orig_val in reversed(saved_mod_attrs):
                    setattr(mod, attr, orig_val)
                ob.update_tag()
                depsgraph.update()
    else:
        need_tri_raw = False
        if triangulate:
            if keep_quads:
                n_polys = len(ob.data.polygons)
                if n_polys > 0:
                    import numpy as np

                    loop_totals = np.empty(n_polys, dtype=np.int32)
                    ob.data.polygons.foreach_get("loop_total", loop_totals)
                    need_tri_raw = bool((loop_totals > 4).any())
            else:
                need_tri_raw = True
        if readonly and not need_tri_raw and ob.mode != "EDIT":
            return ob.data, False
        mesh_copy = ob.data.copy()

    if triangulate:
        need_tri = True
        if keep_quads:
            n_polys = len(mesh_copy.polygons)
            if n_polys == 0:
                need_tri = False
            else:
                import numpy as np

                loop_totals = np.empty(n_polys, dtype=np.int32)
                mesh_copy.polygons.foreach_get("loop_total", loop_totals)
                need_tri = bool((loop_totals > 4).any())

        if need_tri:
            if keep_normals:
                n_loops = len(mesh_copy.loops)
                if n_loops > 0:
                    import numpy as np

                    old_attr = mesh_copy.attributes.get(KEEP_NORMALS_ATTR)
                    if old_attr is not None:
                        mesh_copy.attributes.remove(old_attr)
                    cn = np.empty(n_loops * 3, dtype=np.float32)
                    mesh_copy.corner_normals.foreach_get("vector", cn)
                    keep_attr = mesh_copy.attributes.new(KEEP_NORMALS_ATTR, "FLOAT_VECTOR", "CORNER")
                    keep_attr.data.foreach_set("vector", cn)

            saved_render_col = getattr(mesh_copy.color_attributes, "render_color_index", -1)
            saved_active_col = getattr(mesh_copy.color_attributes, "active_color_index", -1)
            bm = bmesh.new()
            bm.from_mesh(mesh_copy)
            bm.normal_update()
            faces_to_tri = [f for f in bm.faces if len(f.verts) > 4] if keep_quads else bm.faces[:]
            if faces_to_tri:
                bmesh.ops.triangulate(
                    bm,
                    faces=faces_to_tri,
                    quad_method="SHORT_EDGE",
                    ngon_method="BEAUTY",
                )
            bm.to_mesh(mesh_copy)
            bm.free()
            n_ca = len(mesh_copy.color_attributes)
            if 0 <= saved_render_col < n_ca:
                mesh_copy.color_attributes.render_color_index = saved_render_col
            if 0 <= saved_active_col < n_ca:
                mesh_copy.color_attributes.active_color_index = saved_active_col

    return mesh_copy, True


# ---------------------------------------------------------------------------
# Material / Principled BSDF Helpers (Blender 5.0+ safe, no use_nodes warning)
# ---------------------------------------------------------------------------

def get_master_shader(mat: Material):
    """Exact port of bc_get_master_shader()."""
    ntree = mat.node_tree
    if ntree is None:
        return None
    for node in ntree.nodes:
        if node.bl_idname == "ShaderNodeBsdfPrincipled":
            return node
    return None


def get_diffuse_image(mat: Material):
    """Exact port of MaterialNode::get_diffuse_image()."""
    shader = get_master_shader(mat)
    if shader is None:
        return None
    in_socket = shader.inputs.get("Base Color")
    if in_socket is None or not in_socket.is_linked:
        return None
    link = in_socket.links[0]
    tex_node = link.from_node
    if tex_node is None or tex_node.bl_idname != "ShaderNodeTexImage":
        return None
    return tex_node.image


# ---------------------------------------------------------------------------
# Blender 5.0+ Layered Action / Channelbag Helpers
# ---------------------------------------------------------------------------

def get_assigned_fcurves(anim_data: AnimData | None) -> list[FCurve]:
    """Return list of FCurves for an AnimData's assigned action/slot in Blender 5.0+."""
    if anim_data is None or anim_data.action is None:
        return []
    action = anim_data.action
    # Blender 5.0+ layered actions
    if hasattr(action, "layers"):
        from bpy_extras import anim_utils
        slot = anim_data.action_slot
        if slot is None:
            # Fallback: try first suitable slot or first slot
            if len(action.slots) > 0:
                slot = action.slots[0]
            else:
                return []
        cbag = anim_utils.action_get_channelbag_for_slot(action, slot)
        if cbag is not None:
            return list(cbag.fcurves)
        return []
    # Fallback for older Blender 4.x
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    return []


def ensure_action_and_channelbag(id_block, action_name: str | None = None):
    """Ensure id_block has animation_data, an Action, an assigned Slot, and a Channelbag."""
    if id_block.animation_data is None:
        id_block.animation_data_create()
    adt = id_block.animation_data
    if adt.action is None:
        name = action_name or f"{id_block.name}Action"
        adt.action = bpy.data.actions.new(name=name)
    action = adt.action

    if hasattr(action, "layers"):
        from bpy_extras import anim_utils
        if adt.action_slot is None:
            slot = action.slots.new(id_type=id_block.id_type, name=id_block.name)
            adt.action_slot = slot
        cbag = anim_utils.action_ensure_channelbag_for_slot(action, adt.action_slot)
        return action, cbag
    return action, action


def create_fcurve_on_channelbag(cbag, data_path: str, array_index: int = 0):
    """Create or find an FCurve on a channelbag (Blender 5.0+) or legacy Action."""
    fcu = cbag.fcurves.find(data_path, index=array_index)
    if fcu is None:
        fcu = cbag.fcurves.new(data_path=data_path, index=array_index)
    return fcu


def assigned_action_has_keyframes(anim_data: AnimData | None) -> bool:
    for fcu in get_assigned_fcurves(anim_data):
        if len(fcu.keyframe_points) > 0:
            return True
    return False


_DEFAULT_REPORT_LIMIT: int = 5  # 0 means show all


def set_default_report_limit(limit: int) -> None:
    global _DEFAULT_REPORT_LIMIT
    _DEFAULT_REPORT_LIMIT = max(0, int(limit))


def report_capped(op, level: str, messages, limit: int | None = None, *, fallback: str = "") -> None:
    """Report up to ``limit`` messages on a Blender operator, summarizing any overflow."""
    eff_limit = _DEFAULT_REPORT_LIMIT if limit is None else int(limit)
    msgs = list(messages) if messages else []
    if not msgs:
        if fallback:
            op.report({level}, fallback)
        return
    if eff_limit <= 0:
        for msg in msgs:
            op.report({level}, msg)
        return
    for msg in msgs[:eff_limit]:
        op.report({level}, msg)
    if len(msgs) > eff_limit:
        noun = level.lower()
        op.report({level}, f"... and {len(msgs) - eff_limit} more {noun}(s)")


def check_target_collection_visibility(view_layer, target_collection) -> str | None:
    """Return a warning message if ``target_collection`` is excluded or hidden in ``view_layer``."""
    if view_layer is None or target_collection is None:
        return None
    root_lc = getattr(view_layer, "layer_collection", None)
    if root_lc is None:
        return None

    def _find(lc, ancestor_hidden: bool):
        is_hidden = ancestor_hidden or bool(lc.exclude) or bool(lc.hide_viewport) or bool(lc.collection.hide_viewport)
        if lc.collection == target_collection:
            return is_hidden
        for ch in lc.children:
            res = _find(ch, is_hidden)
            if res is not None:
                return res
        return None

    hidden = _find(root_lc, False)
    if hidden:
        return f"Imported into '{target_collection.name}', which is excluded/hidden in this view layer"
    return None


def resolve_duplicate_faces(
    verts,
    loop_verts,
    vcounts,
    face_mats,
    uv_arrays: list,
    col_arrays: list,
    norm_loops,
    mode: str = "KEEP",
):
    """Classify faces sharing identical sorted vertex sets (#26).

    - Exact duplicate (same cyclic winding AND identical material, UVs, colors,
      and corner normals within tolerance): always removed.
    - Opposite winding (double-sided pair):
      - KEEP: keep both by allocating the second face to unwelded vertex copies.
      - MERGE: keep one face and set ``double_sided_flags[prev_fi] = True``.
      - REMOVE: keep only the first face (no attribute).
    - Same winding with differing material, UVs, colors, or normals (overlay):
      - KEEP / MERGE: keep both on unwelded vertex copies.
      - REMOVE: keep only the first face.

    Returns ``(out_verts, out_loop_verts, keep_mask, double_sided_flags,
    double_sided_count, layered_kept, exact_dups_removed, extra_vert_sources)``.
    """
    import numpy as np

    n_faces = int(len(vcounts))
    empty_src = np.empty(0, dtype=np.int32)
    if n_faces <= 1:
        return (
            verts,
            loop_verts,
            np.ones(n_faces, dtype=bool),
            None,
            0,
            0,
            0,
            empty_src,
        )

    # Fast check for duplicate sorted vertex sets
    all_tri = bool((vcounts == 3).all())
    all_quad = (not all_tri) and bool((vcounts == 4).all())

    groups: list[list[int]] = []
    if all_tri:
        tris = loop_verts.reshape(n_faces, 3)
        sorted_f = np.ascontiguousarray(np.sort(tris, axis=1))
        s_view = sorted_f.view(np.dtype((np.void, sorted_f.dtype.itemsize * 3))).ravel()
        _, inv, counts = np.unique(s_view, return_inverse=True, return_counts=True)
        if not (counts > 1).any():
            return verts, loop_verts, np.ones(n_faces, dtype=bool), None, 0, 0, 0, empty_src
        dup_face_idx = np.flatnonzero(counts[inv] > 1)
        order = np.argsort(inv[dup_face_idx], kind="stable")
        dup_face_idx = dup_face_idx[order]
        dup_groups = inv[dup_face_idx]
        split_pts = np.flatnonzero(np.diff(dup_groups)) + 1
        groups = [g.tolist() for g in np.split(dup_face_idx, split_pts)]
    elif all_quad:
        quads = loop_verts.reshape(n_faces, 4)
        sorted_f = np.ascontiguousarray(np.sort(quads, axis=1))
        s_view = sorted_f.view(np.dtype((np.void, sorted_f.dtype.itemsize * 4))).ravel()
        _, inv, counts = np.unique(s_view, return_inverse=True, return_counts=True)
        if not (counts > 1).any():
            return verts, loop_verts, np.ones(n_faces, dtype=bool), None, 0, 0, 0, empty_src
        dup_face_idx = np.flatnonzero(counts[inv] > 1)
        order = np.argsort(inv[dup_face_idx], kind="stable")
        dup_face_idx = dup_face_idx[order]
        dup_groups = inv[dup_face_idx]
        split_pts = np.flatnonzero(np.diff(dup_groups)) + 1
        groups = [g.tolist() for g in np.split(dup_face_idx, split_pts)]
    else:
        lv_list = loop_verts.tolist()
        vc_list = vcounts.tolist()
        by_key: dict[tuple[int, ...], list[int]] = {}
        cur = 0
        for fi, vc in enumerate(vc_list):
            key = tuple(sorted(lv_list[cur : cur + vc]))
            cur += vc
            by_key.setdefault(key, []).append(fi)
        groups = [g for g in by_key.values() if len(g) > 1]
        if not groups:
            return verts, loop_verts, np.ones(n_faces, dtype=bool), None, 0, 0, 0, empty_src

    # Precompute loop start offsets for general polygon indexing
    loop_starts = np.empty(n_faces, dtype=np.int64)
    loop_starts[0] = 0
    if n_faces > 1:
        np.cumsum(vcounts[:-1], out=loop_starts[1:])

    def _face_winding_and_verts(fi: int) -> tuple[int, list[int]]:
        ls = int(loop_starts[fi])
        vc = int(vcounts[fi])
        vs = loop_verts[ls : ls + vc].tolist()
        min_i = min(range(vc), key=lambda k: vs[k])
        nxt = vs[(min_i + 1) % vc]
        prv = vs[(min_i - 1) % vc]
        return (1 if nxt < prv else 0), vs

    def _same_face_attrs(f0: int, v0: list[int], fk: int, vk: list[int]) -> bool:
        if face_mats is not None and int(face_mats[f0]) != int(face_mats[fk]):
            return False
        vc = len(v0)
        if vc != len(vk):
            return False
        try:
            shift = vk.index(v0[0])
        except ValueError:
            return False
        # Verify cyclic alignment matches
        for k in range(vc):
            if vk[(shift + k) % vc] != v0[k]:
                return False
        ls0 = int(loop_starts[f0])
        lsk = int(loop_starts[fk])
        perm = [lsk + ((shift + k) % vc) for k in range(vc)]
        sl0 = slice(ls0, ls0 + vc)
        for uv in uv_arrays:
            if float(np.abs(uv[sl0] - uv[perm]).max()) > 1e-4:
                return False
        for col in col_arrays:
            if float(np.abs(col[sl0] - col[perm]).max()) > 2e-3:
                return False
        if norm_loops is not None:
            if float(np.abs(norm_loops[sl0] - norm_loops[perm]).max()) > 1e-3:
                return False
        return True

    keep_mask = np.ones(n_faces, dtype=bool)
    ds_flags = np.zeros(n_faces, dtype=bool) if mode == "MERGE" else None
    layer_faces: list[list[int]] = []
    double_sided_count = 0
    layered_kept = 0
    exact_dups_removed = 0

    for grp in groups:
        # Track kept faces in this vertex-set group: list of (face_idx, winding, verts_list)
        kept_in_grp: list[tuple[int, int, list[int]]] = []
        for fi in grp:
            w, vs = _face_winding_and_verts(fi)
            is_exact_dup = False
            has_same_winding = False
            opp_fi = -1
            for prev_fi, prev_w, prev_vs in kept_in_grp:
                if prev_w == w:
                    has_same_winding = True
                    if _same_face_attrs(prev_fi, prev_vs, fi, vs):
                        is_exact_dup = True
                        break
                elif opp_fi < 0:
                    opp_fi = prev_fi
            if is_exact_dup:
                keep_mask[fi] = False
                exact_dups_removed += 1
                continue

            if not kept_in_grp:
                kept_in_grp.append((fi, w, vs))
                continue

            if not has_same_winding:
                # Opposite winding: double-sided pair
                if mode == "KEEP":
                    layer_slot = len(kept_in_grp)
                    kept_in_grp.append((fi, w, vs))
                    double_sided_count += 1
                    while len(layer_faces) < layer_slot:
                        layer_faces.append([])
                    layer_faces[layer_slot - 1].append(fi)
                elif mode == "MERGE":
                    if ds_flags is not None and opp_fi >= 0:
                        ds_flags[opp_fi] = True
                    keep_mask[fi] = False
                    double_sided_count += 1
                else:  # REMOVE
                    keep_mask[fi] = False
                    double_sided_count += 1
            else:
                # Same winding, differing material/UV/color/normal (overlay)
                if mode == "REMOVE":
                    keep_mask[fi] = False
                else:
                    layer_slot = len(kept_in_grp)
                    kept_in_grp.append((fi, w, vs))
                    layered_kept += 1
                    while len(layer_faces) < layer_slot:
                        layer_faces.append([])
                    layer_faces[layer_slot - 1].append(fi)

    out_loop_verts = loop_verts.copy() if layer_faces else loop_verts
    out_verts = verts
    extra_src_parts: list = []

    if layer_faces:
        n_base_verts = len(verts)
        vert_parts = [verts]
        cur_base = n_base_verts
        for lf in layer_faces:
            # Collect all loop indices belonging to faces in this layer
            lf_loop_idx_list: list[int] = []
            for fi in lf:
                ls = int(loop_starts[fi])
                vc = int(vcounts[fi])
                lf_loop_idx_list.extend(range(ls, ls + vc))
            lf_loop_idx = np.asarray(lf_loop_idx_list, dtype=np.int64)
            lf_verts = np.unique(out_loop_verts[lf_loop_idx])
            vert_parts.append(verts[lf_verts].copy())
            remap = np.arange(n_base_verts, dtype=np.int32)
            remap[lf_verts] = np.arange(cur_base, cur_base + len(lf_verts), dtype=np.int32)
            out_loop_verts[lf_loop_idx] = remap[out_loop_verts[lf_loop_idx]]
            extra_src_parts.append(lf_verts.astype(np.int32, copy=False))
            cur_base += len(lf_verts)
        out_verts = np.vstack(vert_parts)

    extra_src = np.concatenate(extra_src_parts) if extra_src_parts else empty_src
    if ds_flags is not None:
        ds_flags = ds_flags[keep_mask]
        if not ds_flags.any():
            ds_flags = None

    return (
        out_verts,
        out_loop_verts,
        keep_mask,
        ds_flags,
        double_sided_count,
        layered_kept,
        exact_dups_removed,
        extra_src,
    )
