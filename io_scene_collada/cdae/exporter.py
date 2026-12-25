# SPDX-FileCopyrightText: 2012 GarageGames, LLC (Torque3D, MIT)
# SPDX-FileCopyrightText: 2026 Blender5-Collada Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Experimental BeamNG Cached Collada (.cdae v31) exporter (StandardMesh only).

Builds a Torque3D/BeamNG v31 TSShape binary matching verified real .cdae files:
  - Raw little-endian <II header (version=31 | (124 << 16), headerSize)
  - MsgPack header dict with info, compression, bodysize, objectNames
  - Sequential MsgPack body (optionally Zstandard-compressed)
  - GPU-split vertices per unique (pos, normal, uv0, uv1, color), flipped UV V,
    sRGB ColorI bytes, MikkTSpace tangents, Quat16 conjugate node rotations, and
    per-material TSDrawPrimitive triangle lists.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from ..collada_utils import DOUBLE_SIDED_ATTR, KEEP_NORMALS_ATTR, flush_edit_mode_objects, get_mesh_copy
from .msgpack_lite import MsgPackWriter
from .reader import (
    DTYPE_DETAIL,
    DTYPE_NODE,
    DTYPE_OBJECT,
    DTYPE_OBJECT_STATE,
    DTYPE_PRIMITIVE,
    MESH_TYPE_STANDARD,
    PRIM_INDEXED,
    PRIM_NO_MATERIAL,
    PRIM_TYPE_TRIANGLES,
    SUPPORTED_CDAE_VERSION,
)

EXPORTER_VERSION = 124
_HEADER_INFO_BANNER = (
    "\r\n\r\n\r\nWelcome! This is a binary file :D\r\n"
    "Please read the docs at https://go.beamng.com/shapeMessagepackFileformat\r\n\r\n\r\n"
)
_NO_MAP = 0xFFFFFFFF
_DEFAULT_MAT_FLAGS = 3  # S_Wrap | T_Wrap


def zstd_available() -> bool:
    try:
        import zstandard  # noqa: F401
        return True
    except ImportError:
        return False


@dataclass
class CdaeExportSettings:
    filepath: str = ""
    use_selection: bool = False
    apply_modifiers: bool = True
    export_mesh_type: str = "view"
    keep_normals: bool = True
    compress: bool = False
    collection: str = ""


def _blender_quat_to_quat16(q: Quaternion) -> tuple[int, int, int, int]:
    """Convert Blender Quaternion(w, x, y, z) to Torque3D conjugate Quat16 (x, y, z, w int16)."""
    qn = q.normalized()
    # Torque3D QuatF is the conjugate of Blender's quaternion convention
    vals = (-qn.x, -qn.y, -qn.z, qn.w)
    return tuple(max(-32767, min(32767, int(round(v * 32767.0)))) for v in vals)  # type: ignore[return-value]


def _pack_vec(w: MsgPackWriter, count: int, elem_size: int, raw: bytes) -> None:
    w.write_int(count)
    w.write_int(elem_size)
    w.write_bin(raw)


def _pack_point3f(w: MsgPackWriter, pt: tuple[float, float, float]) -> None:
    w.write_array_header(3)
    w.write_float32(pt[0])
    w.write_float32(pt[1])
    w.write_float32(pt[2])


def _pack_box3f(w: MsgPackWriter, box: tuple[float, float, float, float, float, float]) -> None:
    w.write_array_header(6)
    for v in box:
        w.write_float32(v)


def _build_gpu_mesh_data(
    me,
    scale_mat: Matrix | None,
    global_mat_indices: dict[str, int],
    material_list: list[str],
    warnings: list[str] | None = None,
    mesh_name: str = "",
    slot_materials: list | None = None,
) -> dict | None:
    """Extract triangulated GPU-split vertex buffers, tangents, and TSDrawPrimitives from a Blender Mesh."""
    n_polys = len(me.polygons)
    if n_polys == 0:
        return None

    me.calc_loop_triangles()
    n_tris = len(me.loop_triangles)
    if n_tris == 0:
        return None

    n_verts = len(me.vertices)
    n_loops = len(me.loops)

    co = np.empty(n_verts * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(n_verts, 3)

    # Corner normals (prefer pre-triangulation kept normals if present)
    keep_attr = me.attributes.get(KEEP_NORMALS_ATTR)
    if (
        keep_attr is not None
        and keep_attr.domain == "CORNER"
        and keep_attr.data_type == "FLOAT_VECTOR"
        and len(keep_attr.data) == n_loops
    ):
        lnorms = np.empty(n_loops * 3, dtype=np.float32)
        keep_attr.data.foreach_get("vector", lnorms)
        lnorms = lnorms.reshape(n_loops, 3)
        me.attributes.remove(keep_attr)
        ln64 = lnorms.astype(np.float64)
        nlen = np.linalg.norm(ln64, axis=1, keepdims=True)
        lnorms = np.where(nlen > 1e-8, ln64 / np.maximum(nlen, 1e-8), ln64).astype(np.float32)
    else:
        lnorms = np.empty(n_loops * 3, dtype=np.float32)
        me.corner_normals.foreach_get("vector", lnorms)
        lnorms = lnorms.reshape(n_loops, 3)

    det_sign = 1.0
    s_np: np.ndarray | None = None
    if scale_mat is not None:
        r3_mat = scale_mat.to_3x3()
        det_sign = -1.0 if r3_mat.determinant() < 0.0 else 1.0
        s_np = np.array(r3_mat, dtype=np.float64)
        co = (co.astype(np.float64) @ s_np.T).astype(np.float32)
        n_mat = np.array(r3_mat.inverted_safe().transposed(), dtype=np.float64)
        ln = lnorms.astype(np.float64) @ n_mat.T
        nlen = np.linalg.norm(ln, axis=1, keepdims=True)
        lnorms = np.where(nlen > 1e-8, ln / np.maximum(nlen, 1e-8), ln).astype(np.float32)

    tri_loops = np.empty(n_tris * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("loops", tri_loops)
    tri_verts = np.empty(n_tris * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", tri_verts)
    tri_mat_slots = np.empty(n_tris, dtype=np.int32)
    me.loop_triangles.foreach_get("material_index", tri_mat_slots)

    # Map local material slots to global shape material list (honoring per-object material slots)
    slot_to_global: dict[int, int] = {}
    effective_mats = slot_materials if slot_materials is not None else list(me.materials)
    for slot_i, ma in enumerate(effective_mats):
        if ma is not None:
            mname = ma.name
            if mname not in global_mat_indices:
                global_mat_indices[mname] = len(material_list)
                material_list.append(mname)
            slot_to_global[slot_i] = global_mat_indices[mname]

    # UV0 & UV1 (flip V back to Torque3D top-left convention: 1.0 - v)
    n_uvs = len(me.uv_layers)
    has_uv0 = n_uvs > 0
    has_uv1 = n_uvs > 1
    if n_uvs > 2 and warnings is not None:
        label = mesh_name or me.name
        warnings.append(
            f"Mesh '{label}': .cdae supports at most 2 UV maps; skipped {n_uvs - 2} extra UV map(s)"
        )
    uv0_loops = np.zeros((n_loops, 2), dtype=np.float32)
    uv1_loops: np.ndarray | None = None
    tangents_loops = np.zeros((n_loops, 4), dtype=np.float32)
    tangents_loops[:, 0] = 1.0
    tangents_loops[:, 3] = 1.0

    if has_uv0:
        uv0_layer = me.uv_layers[0]
        uv0_raw = np.empty(n_loops * 2, dtype=np.float32)
        uv0_layer.data.foreach_get("uv", uv0_raw)
        uv0_loops = uv0_raw.reshape(n_loops, 2)
        uv0_loops[:, 1] = 1.0 - uv0_loops[:, 1]
        try:
            me.calc_tangents(uvmap=uv0_layer.name)
            t_vec = np.empty(n_loops * 3, dtype=np.float32)
            t_sign = np.empty(n_loops, dtype=np.float32)
            me.loops.foreach_get("tangent", t_vec)
            me.loops.foreach_get("bitangent_sign", t_sign)
            tangents_loops[:, :3] = t_vec.reshape(n_loops, 3)
            tangents_loops[:, 3] = t_sign
            me.free_tangents()
            if s_np is not None:
                t3 = tangents_loops[:, :3].astype(np.float64) @ s_np.T
                tlen = np.linalg.norm(t3, axis=1, keepdims=True)
                tangents_loops[:, :3] = np.where(tlen > 1e-8, t3 / np.maximum(tlen, 1e-8), t3).astype(np.float32)
                if det_sign < 0.0:
                    tangents_loops[:, 3] *= -1.0
        except Exception as exc:
            if warnings is not None:
                label = mesh_name or me.name
                warnings.append(
                    f"Mesh '{label}': tangent calculation failed ({exc}); "
                    f"wrote fallback tangents (normal maps may look wrong)"
                )

    if has_uv1:
        uv1_raw = np.empty(n_loops * 2, dtype=np.float32)
        me.uv_layers[1].data.foreach_get("uv", uv1_raw)
        uv1_loops = uv1_raw.reshape(n_loops, 2)
        uv1_loops[:, 1] = 1.0 - uv1_loops[:, 1]

    # Vertex colors (sRGB uint8 bytes matching Blender BYTE_COLOR color_srgb) (#63)
    col_loops: np.ndarray | None = None
    n_cols = len(me.color_attributes)
    if n_cols > 0:
        render_idx = getattr(me.color_attributes, "render_color_index", -1)
        if 0 <= render_idx < n_cols:
            ca = me.color_attributes[render_idx]
        else:
            ca = getattr(me.color_attributes, "active_color", None) or me.color_attributes[0]
        if n_cols > 1 and warnings is not None:
            label = mesh_name or me.name
            warnings.append(
                f"Mesh '{label}': .cdae supports at most 1 color attribute; "
                f"exported '{ca.name}' and skipped {n_cols - 1} other color attribute(s)"
            )
        if ca.domain in ("CORNER", "POINT") and ca.data_type in ("BYTE_COLOR", "FLOAT_COLOR"):
            is_point = ca.domain == "POINT"
            src_count = n_verts if is_point else n_loops
            c_raw = np.empty(src_count * 4, dtype=np.float32)
            if ca.data_type == "BYTE_COLOR":
                ca.data.foreach_get("color_srgb", c_raw)
                c_srgb = c_raw.reshape(src_count, 4)
            else:
                ca.data.foreach_get("color", c_raw)
                c_srgb = c_raw.reshape(src_count, 4)
                rgb = np.maximum(c_srgb[:, :3], np.float32(0.0))
                c_srgb[:, :3] = np.where(
                    rgb <= 0.0031308,
                    rgb * 12.92,
                    1.055 * np.power(rgb, 1.0 / 2.4) - 0.055,
                ).astype(np.float32, copy=False)
            c_u8 = np.clip(np.round(c_srgb * 255.0), 0, 255).astype(np.uint8)
            if is_point:
                lv = np.empty(n_loops, dtype=np.int32)
                me.loops.foreach_get("vertex_index", lv)
                col_loops = c_u8[lv]
            else:
                col_loops = c_u8

    # Gather per-triangle-corner arrays (length n_tris * 3)
    c_pos = co[tri_verts]
    c_norm = lnorms[tri_loops]
    c_uv0 = uv0_loops[tri_loops]
    c_tan = tangents_loops[tri_loops]
    c_uv1 = uv1_loops[tri_loops] if uv1_loops is not None else None
    c_col = col_loops[tri_loops] if col_loops is not None else None

    # Expand double_sided=True faces into reversed-winding back faces with flipped normals (#26)
    ds_attr = me.attributes.get(DOUBLE_SIDED_ATTR)
    if (
        ds_attr is not None
        and ds_attr.domain == "FACE"
        and ds_attr.data_type == "BOOLEAN"
        and len(ds_attr.data) == n_polys
    ):
        ds_poly = np.empty(n_polys, dtype=bool)
        ds_attr.data.foreach_get("value", ds_poly)
        if ds_poly.any():
            tri_poly_idx = np.empty(n_tris, dtype=np.int32)
            me.loop_triangles.foreach_get("polygon_index", tri_poly_idx)
            ds_tri = ds_poly[tri_poly_idx]
            if ds_tri.any():
                ds_idx = np.flatnonzero(ds_tri)
                c_pos = np.vstack([c_pos, c_pos.reshape(n_tris, 3, 3)[ds_idx][:, ::-1, :].reshape(-1, 3)])
                c_norm = np.vstack([c_norm, -c_norm.reshape(n_tris, 3, 3)[ds_idx][:, ::-1, :].reshape(-1, 3)])
                c_uv0 = np.vstack([c_uv0, c_uv0.reshape(n_tris, 3, 2)[ds_idx][:, ::-1, :].reshape(-1, 2)])
                tan_back = c_tan.reshape(n_tris, 3, 4)[ds_idx][:, ::-1, :].copy()
                tan_back[:, :, 3] *= -1.0
                c_tan = np.vstack([c_tan, tan_back.reshape(-1, 4)])
                if c_uv1 is not None:
                    c_uv1 = np.vstack([c_uv1, c_uv1.reshape(n_tris, 3, 2)[ds_idx][:, ::-1, :].reshape(-1, 2)])
                if c_col is not None:
                    c_col = np.vstack([c_col, c_col.reshape(n_tris, 3, 4)[ds_idx][:, ::-1, :].reshape(-1, 4)])
                tri_mat_slots = np.concatenate([tri_mat_slots, tri_mat_slots[ds_idx]])
                n_tris += int(ds_idx.size)

    # Exact float32 bit-level GPU vertex deduplication on (pos, normal, uv0, uv1, color),
    # matching Torque3D's ColladaAppMesh VertTupleMap equality (canonicalize -0.0 -> +0.0).
    def _canon_f32(arr: np.ndarray) -> np.ndarray:
        out = np.ascontiguousarray(arr, dtype="<f4")
        if (out == 0.0).any():
            out = out.copy()
            out[out == 0.0] = 0.0
        return out

    n_corners = n_tris * 3
    p_c = _canon_f32(c_pos)
    n_c = _canon_f32(c_norm)
    u0_c = _canon_f32(c_uv0)
    u1_c = _canon_f32(c_uv1) if c_uv1 is not None else None
    col_c = np.ascontiguousarray(c_col, dtype="<u1") if c_col is not None else None

    key_parts = [
        p_c.view(np.uint8).reshape(n_corners, 12),
        n_c.view(np.uint8).reshape(n_corners, 12),
        u0_c.view(np.uint8).reshape(n_corners, 8),
    ]
    if u1_c is not None:
        key_parts.append(u1_c.view(np.uint8).reshape(n_corners, 8))
    if col_c is not None:
        key_parts.append(col_c.reshape(n_corners, 4))

    key_bytes = np.ascontiguousarray(np.hstack(key_parts))
    row_width = key_bytes.shape[1]
    keys = key_bytes.view(np.dtype((np.void, row_width))).ravel()

    _, uniq_idx, inverse = np.unique(keys, return_index=True, return_inverse=True)
    # Preserve original appearance order for deterministic output
    order = np.argsort(uniq_idx)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))
    keep_corners = uniq_idx[order]
    corner_to_gpu = inv_order[inverse].astype(np.uint32)

    gpu_verts = np.ascontiguousarray(c_pos[keep_corners], dtype="<f4")
    gpu_norms = np.ascontiguousarray(c_norm[keep_corners], dtype="<f4")
    gpu_uv0 = np.ascontiguousarray(c_uv0[keep_corners], dtype="<f4")
    gpu_tan = np.ascontiguousarray(c_tan[keep_corners], dtype="<f4")
    gpu_uv1 = np.ascontiguousarray(c_uv1[keep_corners], dtype="<f4") if c_uv1 is not None else np.empty((0, 2), dtype="<f4")
    gpu_col = np.ascontiguousarray(c_col[keep_corners], dtype="<u1") if c_col is not None else np.empty((0, 4), dtype="<u1")

    # Group triangles by material slot into TSDrawPrimitives.
    # Flip Blender CCW front-face winding to Torque3D / BeamNG CW winding (colladaAppMesh.cpp:609-614).
    # When the baked residual transform has negative determinant (mirrored scale), vertex reflection
    # already converts CCW to CW, so keep the original vertex order.
    tri_corners = corner_to_gpu.reshape(n_tris, 3)
    tri_gpu = np.ascontiguousarray(tri_corners if det_sign < 0.0 else tri_corners[:, ::-1])
    unique_slots = np.unique(tri_mat_slots)
    prim_rows: list[tuple[int, int, int]] = []
    idx_chunks: list[np.ndarray] = []
    cur_start = 0

    for slot_val in unique_slots.tolist():
        mask = (tri_mat_slots == slot_val)
        slot_tris = tri_gpu[mask].ravel()
        if len(slot_tris) == 0:
            continue
        g_mat = slot_to_global.get(slot_val, -1)
        if g_mat >= 0:
            mat_bits = PRIM_TYPE_TRIANGLES | PRIM_INDEXED | g_mat
        else:
            mat_bits = PRIM_TYPE_TRIANGLES | PRIM_INDEXED | PRIM_NO_MATERIAL
        # Pack as signed int32 matching DTYPE_PRIMITIVE
        mat_i32 = struct.unpack("<i", struct.pack("<I", mat_bits & 0xFFFFFFFF))[0]
        prim_rows.append((cur_start, len(slot_tris), mat_i32))
        idx_chunks.append(slot_tris)
        cur_start += len(slot_tris)

    all_indices = np.concatenate(idx_chunks) if len(idx_chunks) > 1 else (idx_chunks[0] if idx_chunks else np.empty(0, dtype="<u4"))
    prims_arr = np.array(prim_rows, dtype=DTYPE_PRIMITIVE)

    bmin = gpu_verts.min(axis=0)
    bmax = gpu_verts.max(axis=0)
    center = (bmin + bmax) * 0.5
    radius = float(np.linalg.norm(gpu_verts - center, axis=1).max()) if len(gpu_verts) > 0 else 0.0

    return {
        "verts": gpu_verts,
        "tverts": gpu_uv0,
        "tverts2": gpu_uv1,
        "colors": gpu_col,
        "norms": gpu_norms,
        "tangents": gpu_tan,
        "primitives": prims_arr,
        "indices": np.ascontiguousarray(all_indices, dtype="<u4"),
        "bounds": (float(bmin[0]), float(bmin[1]), float(bmin[2]), float(bmax[0]), float(bmax[1]), float(bmax[2])),
        "center": (float(center[0]), float(center[1]), float(center[2])),
        "radius": radius,
        "num_tris": n_tris,
    }


class CdaeExporter:
    """Exports Blender scene mesh objects to BeamNG .cdae v31 (StandardMesh only)."""

    def __init__(self, context, settings: CdaeExportSettings) -> None:
        self.context = context
        self.scene = context.scene
        self.settings = settings
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def export_document(self) -> bool:
        flush_edit_mode_objects(self.context.view_layer)
        mesh_types = ("MESH", "CURVE", "FONT", "SURFACE", "META")
        if self.settings.collection:
            coll = bpy.data.collections.get(self.settings.collection)
            if coll is None:
                self.errors.append(f"Collection '{self.settings.collection}' not found")
                return False
            candidates = list(coll.all_objects)
            if self.settings.use_selection:
                sel_ptrs = {ob.as_pointer() for ob in self.context.selected_objects}
                mesh_obs = [ob for ob in candidates if ob.type in mesh_types and ob.as_pointer() in sel_ptrs]
            else:
                mesh_obs = [ob for ob in candidates if ob.type in mesh_types]
        elif self.settings.use_selection:
            mesh_obs = [ob for ob in self.context.selected_objects if ob.type in mesh_types]
        else:
            mesh_obs = [ob for ob in self.scene.objects if ob.type in mesh_types]

        if not mesh_obs:
            self.errors.append("No mesh objects to export")
            return False

        # Detect skinned meshes: .cdae export is StandardMesh-only, so warn and
        # temporarily switch referenced armatures to REST pose (#47).
        use_render = self.settings.export_mesh_type == "render"
        saved_arm_poses: list[tuple[bpy.types.Armature, str]] = []
        seen_arm_ptrs: set[int] = set()
        for ob in mesh_obs:
            arm_ob = None
            for mod in ob.modifiers:
                if (
                    mod.type == "ARMATURE"
                    and mod.object is not None
                    and mod.object.type == "ARMATURE"
                    and (mod.show_render if use_render else mod.show_viewport)
                ):
                    arm_ob = mod.object
                    break
            if arm_ob is None and ob.parent is not None and ob.parent.type == "ARMATURE":
                arm_ob = ob.parent
            if arm_ob is not None:
                self.warnings.append(
                    f"'{ob.name}' is skinned to '{arm_ob.name}'; "
                    f".cdae export is StandardMesh-only and writes it as a static mesh in rest pose"
                )
                arm_data = arm_ob.data
                if arm_data is not None and arm_data.as_pointer() not in seen_arm_ptrs:
                    seen_arm_ptrs.add(arm_data.as_pointer())
                    if arm_data.pose_position != "REST":
                        saved_arm_poses.append((arm_data, arm_data.pose_position))
                        arm_data.pose_position = "REST"
        if saved_arm_poses:
            self.context.view_layer.update()

        # Collect ancestor hierarchy nodes (Empty / Mesh / convertible parents)
        node_obs_set = set(mesh_obs)
        for ob in list(mesh_obs):
            p = ob.parent
            while p is not None and p not in node_obs_set:
                if p.type in ("EMPTY", *mesh_types):
                    node_obs_set.add(p)
                p = p.parent

        # Deterministic topological order (parents before children, alphabetical tie-break)
        def _depth(ob) -> int:
            d = 0
            p = ob.parent
            while p is not None and p in node_obs_set:
                d += 1
                p = p.parent
            return d

        node_obs = sorted(node_obs_set, key=lambda o: (_depth(o), o.name))
        ob_to_node_idx = {ob: i for i, ob in enumerate(node_obs)}

        names: list[str] = []
        name_to_idx: dict[str, int] = {}

        def _add_name(nm: str) -> int:
            idx = name_to_idx.get(nm)
            if idx is None:
                idx = len(names)
                names.append(nm)
                name_to_idx[nm] = idx
            return idx

        # Build nodes, default rotations/translations
        n_nodes = len(node_obs)
        nodes_arr = np.empty(n_nodes, dtype=DTYPE_NODE)
        def_rots = np.empty((n_nodes, 4), dtype="<i2")
        def_trans = np.empty((n_nodes, 3), dtype="<f4")
        rigid_worlds: dict[int, Matrix] = {}
        node_scales: dict[int, Matrix | None] = {}

        # Pre-compute parent/child/sibling links
        children_by_parent: dict[int, list[int]] = {}
        for i, ob in enumerate(node_obs):
            p_idx = ob_to_node_idx[ob.parent] if (ob.parent in ob_to_node_idx) else -1
            children_by_parent.setdefault(p_idx, []).append(i)

        first_child = [-1] * n_nodes
        next_sibling = [-1] * n_nodes
        for p_idx, ch_list in children_by_parent.items():
            if p_idx >= 0 and ch_list:
                first_child[p_idx] = ch_list[0]
            for k in range(len(ch_list) - 1):
                next_sibling[ch_list[k]] = ch_list[k + 1]

        # Compute export node/object names honoring beamng_dae_name with collision guard
        dae_name_counts: dict[str, int] = {}
        for ob in node_obs:
            raw_dae = ob.get("beamng_dae_name")
            if isinstance(raw_dae, str) and raw_dae.strip():
                key = raw_dae.strip()
                dae_name_counts[key] = dae_name_counts.get(key, 0) + 1
        cdae_export_names: dict[int, str] = {}
        used_export_names: set[str] = set()
        warned_dup_dae: set[str] = set()
        for i, ob in enumerate(node_obs):
            raw_dae = ob.get("beamng_dae_name")
            has_dae = isinstance(raw_dae, str) and bool(raw_dae.strip())
            base_nm = raw_dae.strip() if has_dae else ob.name
            if base_nm in used_export_names:
                if has_dae and base_nm not in warned_dup_dae:
                    warned_dup_dae.add(base_nm)
                    self.warnings.append(
                        f"Exported {dae_name_counts.get(base_nm, 2)} objects sharing BeamNG mesh name "
                        f"'{base_nm}'; BeamNG expects one origin-centered mesh per JBeam flexbody"
                    )
                cand = ob.name if ob.name not in used_export_names else f"{base_nm}_{len(used_export_names)}"
                used_export_names.add(cand)
                cdae_export_names[i] = cand
            else:
                used_export_names.add(base_nm)
                cdae_export_names[i] = base_nm

        for i, ob in enumerate(node_obs):
            p_idx = ob_to_node_idx[ob.parent] if (ob.parent in ob_to_node_idx) else -1
            mw_full = ob.matrix_world
            loc_w, rot_w, _scl_w = mw_full.decompose()
            rigid_w = Matrix.LocRotScale(loc_w, rot_w, None)

            # Express this node's rigid world transform relative to its parent's *quantized*
            # rigid world transform so Quat16 rounding on a parent doesn't amplify across child offsets.
            local_rigid = (rigid_worlds[p_idx].inverted() @ rigid_w) if p_idx >= 0 else rigid_w
            loc_l, rot_l, _ = local_rigid.decompose()
            def_trans[i] = (loc_l.x, loc_l.y, loc_l.z)
            q16 = _blender_quat_to_quat16(rot_l)
            def_rots[i] = q16

            q_rec = Quaternion((q16[3] / 32767.0, -q16[0] / 32767.0, -q16[1] / 32767.0, -q16[2] / 32767.0)).normalized()
            local_q = Matrix.Translation(Vector((float(def_trans[i][0]), float(def_trans[i][1]), float(def_trans[i][2])))) @ q_rec.to_matrix().to_4x4()
            rigid_q = (rigid_worlds[p_idx] @ local_q) if p_idx >= 0 else local_q
            rigid_worlds[i] = rigid_q

            # Only bake a residual transform when the full world matrix actually contains
            # scale, shear, or reflection (preserve exact untouched local vertices on rigid nodes).
            pure_res = (rigid_w.inverted() @ mw_full).to_3x3()
            is_rigid = all(
                abs(pure_res[r][c] - (1.0 if r == c else 0.0)) <= 1e-5
                for r in range(3)
                for c in range(3)
            )
            node_scales[i] = None if is_rigid else (rigid_q.inverted() @ mw_full)

            nodes_arr[i] = (
                _add_name(cdae_export_names[i]),
                p_idx,
                -1,  # first_object filled below
                first_child[i],
                next_sibling[i],
            )

        # Build meshes & objects
        depsgraph = self.context.evaluated_depsgraph_get()
        global_mat_indices: dict[str, int] = {}
        material_list: list[str] = []
        exported_meshes: list[dict] = []
        obj_rows: list[tuple[int, int, int, int, int, int]] = []
        obj_names: list[str] = []
        world_mins: list[np.ndarray] = []
        world_maxs: list[np.ndarray] = []
        total_tris = 0

        mesh_obs_set = set(mesh_obs)
        temp_meshes: list[bpy.types.Mesh] = []
        try:
            for ob in node_obs:
                if ob.type not in mesh_types or ob not in mesh_obs_set:
                    continue
                ni = ob_to_node_idx[ob]
                # On the default keep_normals=True path, keep quads intact for Blender's viewport
                # loop_triangles tessellator (triangulating only n-gons > 4 so calc_tangents works).
                # When keep_normals=False (legacy), triangulate all polygons via bmesh SHORT_EDGE.
                if self.settings.keep_normals:
                    me_copy, should_remove = get_mesh_copy(
                        depsgraph,
                        ob,
                        apply_modifiers=self.settings.apply_modifiers,
                        triangulate=True,
                        keep_normals=True,
                        keep_quads=True,
                        eval_mode=self.settings.export_mesh_type,
                        readonly=True,
                    )
                else:
                    needs_tri = (
                        ob.type != "MESH"
                        or self.settings.apply_modifiers
                        or any(p.loop_total > 3 for p in ob.data.polygons)
                    )
                    me_copy, should_remove = get_mesh_copy(
                        depsgraph,
                        ob,
                        apply_modifiers=self.settings.apply_modifiers,
                        triangulate=needs_tri,
                        keep_normals=False,
                        eval_mode=self.settings.export_mesh_type,
                        readonly=True,
                    )
                if should_remove:
                    temp_meshes.append(me_copy)
                exp_name = cdae_export_names[ni]
                # Object-linked slots override the mesh material in that slot. The evaluated mesh can
                # carry more slots than the object (Geometry Nodes instances), so start from its list.
                slot_mats = None
                if any(s.link == "OBJECT" for s in ob.material_slots):
                    slot_mats = list(me_copy.materials)
                    for si, s in enumerate(ob.material_slots):
                        if s.link == "OBJECT" and si < len(slot_mats):
                            slot_mats[si] = s.material
                mdata = _build_gpu_mesh_data(
                    me_copy,
                    node_scales[ni],
                    global_mat_indices,
                    material_list,
                    warnings=self.warnings,
                    mesh_name=exp_name,
                    slot_materials=slot_mats,
                )

                if mdata is None:
                    if ob.type != "MESH":
                        self.warnings.append(f"Skipped '{ob.name}' ({ob.type}): evaluated to empty mesh")
                    continue

                mesh_idx = len(exported_meshes)
                obj_idx = len(obj_rows)
                exported_meshes.append(mdata)
                obj_names.append(exp_name)
                total_tris += mdata["num_tris"]

                # Link object onto its node
                prev_first = int(nodes_arr[ni]["first_object"])
                nodes_arr[ni]["first_object"] = obj_idx
                obj_rows.append((_add_name(exp_name), 1, mesh_idx, ni, prev_first, -1))

                # Track world-space shape bounds (verts already have residual baked in)
                mw_r = np.array(rigid_worlds[ni], dtype=np.float64)
                w_pts = (mdata["verts"].astype(np.float64) @ mw_r[:3, :3].T) + mw_r[:3, 3]
                world_mins.append(w_pts.min(axis=0))
                world_maxs.append(w_pts.max(axis=0))
        finally:
            if temp_meshes:
                bpy.data.batch_remove(temp_meshes)
                temp_meshes.clear()
            if saved_arm_poses:
                for arm_data, orig_pos in saved_arm_poses:
                    arm_data.pose_position = orig_pos
                self.context.view_layer.update()

        if not exported_meshes:
            self.errors.append("No non-empty mesh geometry to export")
            return False

        detail_name_idx = _add_name("detail2")
        s_bmin = np.min(np.vstack(world_mins), axis=0)
        s_bmax = np.max(np.vstack(world_maxs), axis=0)
        s_center = (s_bmin + s_bmax) * 0.5
        s_radius = float(np.linalg.norm(s_bmax - s_bmin) * 0.5)
        s_bounds = (
            float(s_bmin[0]), float(s_bmin[1]), float(s_bmin[2]),
            float(s_bmax[0]), float(s_bmax[1]), float(s_bmax[2]),
        )

        objects_arr = np.array(obj_rows, dtype=DTYPE_OBJECT)
        obj_states_arr = np.array([(1.0, 0, 0)] * len(obj_rows), dtype=DTYPE_OBJECT_STATE)
        details_arr = np.array(
            [(detail_name_idx, 0, 0, 2.0, -1.0, -1.0, total_tris, 0, 0, 0, 0, 0.0, 0)],
            dtype=DTYPE_DETAIL,
        )

        # Serialize MsgPack body
        w = MsgPackWriter()
        w.write_float32(2.0)  # mSmallestVisibleSize
        w.write_int(0)        # mSmallestVisibleDL
        w.write_float32(s_radius)
        w.write_float32(s_radius)  # tubeRadius
        _pack_point3f(w, (float(s_center[0]), float(s_center[1]), float(s_center[2])))
        _pack_box3f(w, s_bounds)

        # 19 shape pack_vectors
        _pack_vec(w, len(nodes_arr), 20, nodes_arr.tobytes())
        _pack_vec(w, len(objects_arr), 24, objects_arr.tobytes())
        _pack_vec(w, 1, 4, struct.pack("<i", 0))
        _pack_vec(w, 1, 4, struct.pack("<i", 0))
        _pack_vec(w, 1, 4, struct.pack("<i", len(nodes_arr)))
        _pack_vec(w, 1, 4, struct.pack("<i", len(objects_arr)))
        _pack_vec(w, len(def_rots), 8, def_rots.tobytes())
        _pack_vec(w, len(def_trans), 12, def_trans.tobytes())
        # Empty animation vectors
        _pack_vec(w, 0, 8, b"")
        _pack_vec(w, 0, 12, b"")
        _pack_vec(w, 0, 4, b"")
        _pack_vec(w, 0, 12, b"")
        _pack_vec(w, 0, 12, b"")
        _pack_vec(w, 0, 8, b"")
        _pack_vec(w, 0, 12, b"")
        _pack_vec(w, 0, 8, b"")
        _pack_vec(w, len(obj_states_arr), 12, obj_states_arr.tobytes())
        _pack_vec(w, 0, 8, b"")  # triggers
        _pack_vec(w, len(details_arr), 52, details_arr.tobytes())

        # Names
        w.write_int(len(names))
        for nm in names:
            w.write_str(nm)

        # Meshes
        w.write_int(len(exported_meshes))
        for m in exported_meshes:
            w.write_int(MESH_TYPE_STANDARD)
            w.write_int(1)   # numFrames
            w.write_int(1)   # numMatFrames
            w.write_int(-1)  # parentMesh
            _pack_box3f(w, m["bounds"])
            _pack_point3f(w, m["center"])
            w.write_float32(m["radius"])
            _pack_vec(w, len(m["verts"]), 12, m["verts"].tobytes())
            _pack_vec(w, len(m["tverts"]), 8, m["tverts"].tobytes())
            _pack_vec(w, len(m["tverts2"]), 8, m["tverts2"].tobytes())
            _pack_vec(w, len(m["colors"]), 4, m["colors"].tobytes())
            _pack_vec(w, len(m["norms"]), 12, m["norms"].tobytes())
            _pack_vec(w, 0, 1, b"")  # encodedNorms (unused in real BeamNG v31 files)
            _pack_vec(w, len(m["primitives"]), 12, m["primitives"].tobytes())
            _pack_vec(w, len(m["indices"]), 4, m["indices"].tobytes())
            _pack_vec(w, len(m["tangents"]), 16, m["tangents"].tobytes())
            w.write_int(len(m["verts"]))  # vertsPerFrame
            w.write_int(0)                # meshFlags

        # Sequences (0)
        w.write_int(0)

        # Material list
        w.write_int(len(material_list))
        for mname in material_list:
            w.write_str(mname)
            w.write_int(_DEFAULT_MAT_FLAGS)
            w.write_int(0)        # reflectMap
            w.write_int(_NO_MAP)  # bumpMap
            w.write_int(_NO_MAP)  # detailMap
            w.write_float32(1.0)  # detailScale
            w.write_float32(1.0)  # reflectionAmount

        body_raw = w.getvalue()
        use_compression = False
        if self.settings.compress:
            try:
                import zstandard as zstd  # type: ignore[import-not-found]
                body_stored = zstd.ZstdCompressor(level=3).compress(body_raw)
                use_compression = True
            except ImportError:
                self.warnings.append("zstandard is unavailable; writing uncompressed .cdae")
                body_stored = body_raw
        else:
            body_stored = body_raw

        hw = MsgPackWriter()
        hw.write(
            {
                "info": _HEADER_INFO_BANNER,
                "compression": use_compression,
                "bodysize": len(body_stored),
                "objectNames": obj_names,
            }
        )
        header_bytes = hw.getvalue()
        version_val = (SUPPORTED_CDAE_VERSION & 0xFF) | ((EXPORTER_VERSION & 0xFFFF) << 16)
        file_bytes = struct.pack("<II", version_val, len(header_bytes)) + header_bytes + body_stored

        try:
            with open(self.settings.filepath, "wb") as f:
                f.write(file_bytes)
        except OSError as exc:
            self.errors.append(f"Failed to write .cdae file: {exc}")
            return False

        return True
