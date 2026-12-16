# SPDX-FileCopyrightText: 2026 Blender5-Collada Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""BeamNG Check v1: fast non-blocking pre-export linter for common silent failures (#20)."""

from __future__ import annotations

import re
import textwrap
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

_SNAKE_NAME_RE = re.compile(r"^[A-Za-z0-9_]+$")
_LOD_DIGITS_ONLY_RE = re.compile(r"_[0-9]+$")
_VALID_SPECIAL_NAMES = frozenset({"base00", "start01", "nulldetail"})


def _is_valid_beamng_name(name: str) -> bool:
    """Return True if ``name`` follows BeamNG lowercase snake_case + short uppercase acronyms/suffixes."""
    if not name or not _SNAKE_NAME_RE.match(name):
        return False
    parts = name.split("_")
    for i, tok in enumerate(parts):
        if not tok:
            continue
        if all(c.islower() or c.isdigit() for c in tok):
            continue
        # Allow standard BeamNG uppercase tokens after the prefix (e.g. _FL, _R, _T, _IFS, _V8, _4WD)
        if i > 0 and len(tok) <= 4 and all(c.isupper() or c.isdigit() for c in tok):
            continue
        return False
    return True


def _matches_saved_orig_matrix(ob, tol: float = 1e-4) -> bool:
    """Return True when ``ob.matrix_world`` still matches its imported ``beamng_orig_matrix``."""
    raw = ob.get("beamng_orig_matrix")
    if raw is None or len(raw) != 16:
        return False
    mw = ob.matrix_world
    for r in range(4):
        row = mw[r]
        base = r * 4
        for c in range(4):
            if abs(float(row[c]) - float(raw[base + c])) > tol:
                return False
    return True


@dataclass
class CheckFinding:
    check_id: str
    severity: str  # "ERROR", "WARNING", "INFO"
    message: str
    objects: list[str] = field(default_factory=list)


def _check_collider_geometry(me, scale=(1.0, 1.0, 1.0)) -> tuple[bool, float]:
    """Return (is_non_manifold, min_bbox_axis) for a collision mesh."""
    n_verts = len(me.vertices)
    n_polys = len(me.polygons)
    if n_verts == 0 or n_polys == 0:
        return True, 0.0

    co = np.empty(n_verts * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    pts = co.reshape(n_verts, 3)
    ext = (pts.max(axis=0) - pts.min(axis=0)) * np.abs(np.asarray(scale, dtype=np.float32))
    min_dim = float(ext.min())

    n_edges = len(me.edges)
    n_loops = len(me.loops)
    if n_edges == 0 or n_loops == 0:
        return True, min_dim
    edge_idx = np.empty(n_loops, dtype=np.int32)
    me.loops.foreach_get("edge_index", edge_idx)
    counts = np.bincount(edge_idx, minlength=n_edges)
    non_manifold = bool(np.any(counts != 2))
    return non_manifold, min_dim


def _check_duplicate_and_ds_faces(me) -> tuple[int, int]:
    """Vectorized fast count of (exact_duplicate_tris, opposite_winding_ds_tris)."""
    n_polys = len(me.polygons)
    if n_polys <= 1:
        return 0, 0
    loop_totals = np.empty(n_polys, dtype=np.int32)
    me.polygons.foreach_get("loop_total", loop_totals)
    if not bool((loop_totals == 3).all()):
        return 0, 0
    loop_verts = np.empty(n_polys * 3, dtype=np.int32)
    me.loops.foreach_get("vertex_index", loop_verts)
    tris = loop_verts.reshape(n_polys, 3)
    sorted_tris = np.sort(tris, axis=1)
    _, inv, counts = np.unique(sorted_tris, axis=0, return_inverse=True, return_counts=True)
    if not bool((counts > 1).any()):
        return 0, 0

    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    parity = (a < b).astype(np.int8) + (b < c).astype(np.int8) + (c < a).astype(np.int8)
    dup_idx = np.flatnonzero(counts[inv] > 1)
    order = np.argsort(inv[dup_idx], kind="stable")
    dup_idx = dup_idx[order]
    dup_groups = inv[dup_idx]
    splits = np.flatnonzero(np.diff(dup_groups)) + 1
    exact_dups = 0
    ds_pairs = 0
    for grp in np.split(dup_idx, splits):
        p_vals = parity[grp]
        n_pos = int((p_vals == 1).sum())
        n_neg = int((p_vals == 2).sum())
        if n_pos > 0 and n_neg > 0:
            ds_pairs += min(n_pos, n_neg)
            exact_dups += max(0, n_pos - 1) + max(0, n_neg - 1)
        else:
            exact_dups += len(grp) - 1
    return exact_dups, ds_pairs


def run_beamng_checks(
    objects: Iterable,
    *,
    keep_quads: bool = False,
    cdae_export: bool = False,
    ignored_ids: Iterable[str] = (),
) -> list[CheckFinding]:
    """Run all BeamNG Check v1 rules as pure functions over Blender objects (#20).

    Never mutates scene data or blocks export.
    """
    ignored = set(ignored_ids)
    mesh_obs = [ob for ob in objects if getattr(ob, "type", None) == "MESH" and ob.data is not None]
    findings: list[CheckFinding] = []

    missing_mat_obs: list[str] = []
    bad_name_obs: list[str] = []
    clash_names: dict[str, list[str]] = {}
    unapplied_obs: list[str] = []
    prop_origin_obs: list[str] = []
    ngon_obs: list[str] = []
    quad_obs: list[str] = []
    collider_nonmanifold_obs: list[str] = []
    collider_thin_obs: list[str] = []
    lod_suffix_obs: list[str] = []
    deform_multimat_obs: list[str] = []
    degen_obs: list[str] = []
    unexported_col_obs: list[str] = []
    dup_face_obs: list[str] = []
    many_ds_obs: list[str] = []
    jbeam_placed_obs: list[str] = []

    for ob in mesh_obs:
        name = ob.name
        raw_dae = ob.get("beamng_dae_name")
        export_name = raw_dae.strip() if (isinstance(raw_dae, str) and raw_dae.strip()) else name
        low = export_name.lower()
        me = ob.data
        is_jbeam_placed = bool(ob.get("beamng_placed")) and not bool(ob.get("beamng_at_origin"))
        is_jbeam_mesh = bool(ob.get("beamng_part")) and isinstance(raw_dae, str) and raw_dae.strip() == export_name
        if not is_jbeam_placed:
            clash_names.setdefault(low, []).append(name)
        else:
            jbeam_placed_obs.append(name)

        # 1. Missing material (won't render in BeamNG)
        mats = [s.material for s in getattr(ob, "material_slots", ()) if s.material is not None]
        if not mats and "colmesh" not in low:
            missing_mat_obs.append(name)

        # 2. Naming convention (lower snake_case + standard BeamNG uppercase tokens on exported name)
        if not _is_valid_beamng_name(export_name) and "colmesh" not in low:
            bad_name_obs.append(name)

        # 3. Unapplied transforms (non-identity rotation or scale, any rotation mode)
        # Skip flexbodies at their in-game JBeam transform and untouched stock .dae node transforms
        if not is_jbeam_placed and not _matches_saved_orig_matrix(ob):
            scl = ob.scale
            has_rot = abs(ob.matrix_basis.to_quaternion().angle) > 1e-4
            has_scl = abs(scl[0] - 1.0) > 1e-4 or abs(scl[1] - 1.0) > 1e-4 or abs(scl[2] - 1.0) > 1e-4
            if has_rot or has_scl:
                unapplied_obs.append(name)

        # 4. Prop with origin at 0,0,0 while geometry sits away from origin
        is_prop = (
            str(ob.get("beamng_kind", "")).lower() == "prop"
            or "steering" in low
            or "needle" in low
            or "pedal" in low
            or low.startswith("prop_")
            or "_prop" in low
        )
        if is_prop and len(me.vertices) > 0:
            loc = ob.location
            at_origin = abs(loc[0]) < 1e-4 and abs(loc[1]) < 1e-4 and abs(loc[2]) < 1e-4
            if at_origin:
                co = np.empty(len(me.vertices) * 3, dtype=np.float32)
                me.vertices.foreach_get("co", co)
                center = co.reshape(-1, 3).mean(axis=0)
                if float(np.linalg.norm(center)) > 0.1:
                    prop_origin_obs.append(name)

        # 5. N-gons (and quads if Keep Quads is off)
        n_polys = len(me.polygons)
        if n_polys > 0:
            lt = np.empty(n_polys, dtype=np.int32)
            me.polygons.foreach_get("loop_total", lt)
            if bool((lt > 4).any()):
                ngon_obs.append(name)
            elif not keep_quads and not cdae_export and bool((lt == 4).any()):
                quad_obs.append(name)

            # 9. Zero-area / degenerate faces
            areas = np.empty(n_polys, dtype=np.float32)
            me.polygons.foreach_get("area", areas)
            if bool((areas < 1e-8).any()):
                degen_obs.append(name)

        # 6. Collision meshes: non-manifold or thinner than 0.3 m
        if "colmesh" in low:
            non_man, min_dim = _check_collider_geometry(me, ob.scale)
            if non_man:
                collider_nonmanifold_obs.append(name)
            if min_dim < 0.3:
                collider_thin_obs.append(name)

        # 7. LOD suffix missing a letter before the number (e.g. body_200 instead of body_a200)
        # Exempt JBeam-referenced stock/mod mesh names (e.g. tire_01a_16x8_29)
        if (
            not is_jbeam_mesh
            and "colmesh" not in low
            and low not in _VALID_SPECIAL_NAMES
            and _LOD_DIGITS_ONLY_RE.search(low)
        ):
            lod_suffix_obs.append(name)

        # 8. Multi-material mesh in a deformGroup
        if len(mats) > 1 and (ob.get("beamng_deform_group") or "glass" in low or "light" in low):
            deform_multimat_obs.append(name)

        # 10. Vertex color layers that won't export
        col_attrs = list(getattr(me, "color_attributes", ()))
        if cdae_export and len(col_attrs) > 1:
            unexported_col_obs.append(name)
        elif any(a.domain not in ("CORNER", "POINT") or a.data_type not in ("BYTE_COLOR", "FLOAT_COLOR") for a in col_attrs):
            unexported_col_obs.append(name)

        # 11 & 12. Exact duplicate faces & heavy double-sided faces (#26)
        n_dup, n_ds = _check_duplicate_and_ds_faces(me)
        if n_dup > 0:
            dup_face_obs.append(name)
        if n_ds >= 10 and n_polys > 0 and (n_ds * 2) / n_polys >= 0.1:
            many_ds_obs.append(name)

    def _add(cid: str, sev: str, msg: str, obs: list[str]) -> None:
        if obs and cid not in ignored:
            findings.append(CheckFinding(check_id=cid, severity=sev, message=msg, objects=obs))

    _add(
        "missing_material",
        "ERROR",
        f"{len(missing_mat_obs)} mesh(es) have no material (invisible in BeamNG)",
        missing_mat_obs,
    )
    clashing = [nm for group in clash_names.values() if len(group) > 1 for nm in group]
    _add(
        "name_clash",
        "WARNING",
        f"{len(clashing)} object(s) have case-insensitive name clashes",
        clashing,
    )
    _add(
        "name_convention",
        "INFO",
        f"{len(bad_name_obs)} object(s) do not use lowercase snake_case naming",
        bad_name_obs,
    )
    _add(
        "unapplied_transform",
        "WARNING",
        f"{len(unapplied_obs)} mesh(es) have unapplied rotation or scale (Apply Transforms before export)",
        unapplied_obs,
    )
    _add(
        "prop_origin_zero",
        "WARNING",
        f"{len(prop_origin_obs)} prop mesh(es) have origin at (0,0,0) far from their geometry",
        prop_origin_obs,
    )
    _add(
        "ngons",
        "WARNING",
        f"{len(ngon_obs)} mesh(es) contain n-gons (triangulation may produce shading artifacts)",
        ngon_obs,
    )
    _add(
        "quads_without_keep_quads",
        "INFO",
        f"{len(quad_obs)} mesh(es) contain quads while Keep Quads is disabled",
        quad_obs,
    )
    _add(
        "collider_nonmanifold",
        "ERROR",
        f"{len(collider_nonmanifold_obs)} collision mesh(es) are non-manifold",
        collider_nonmanifold_obs,
    )
    _add(
        "collider_thin",
        "WARNING",
        f"{len(collider_thin_obs)} collision mesh(es) are thinner than 0.3 m",
        collider_thin_obs,
    )
    _add(
        "lod_suffix",
        "WARNING",
        f"{len(lod_suffix_obs)} object(s) end with '_<digits>' without a letter prefix (e.g. '_a200')",
        lod_suffix_obs,
    )
    _add(
        "deform_multi_material",
        "WARNING",
        f"{len(deform_multimat_obs)} deformable/glass/light mesh(es) use multiple materials",
        deform_multimat_obs,
    )
    _add(
        "degenerate_faces",
        "WARNING",
        f"{len(degen_obs)} mesh(es) contain zero-area / degenerate faces",
        degen_obs,
    )
    _add(
        "unexported_vertex_colors",
        "INFO",
        f"{len(unexported_col_obs)} mesh(es) have vertex color layers that will be skipped on export",
        unexported_col_obs,
    )
    _add(
        "exact_duplicate_faces",
        "WARNING",
        f"{len(dup_face_obs)} mesh(es) contain exact duplicate overlapping triangles",
        dup_face_obs,
    )
    _add(
        "many_double_sided_faces",
        "INFO",
        f"{len(many_ds_obs)} mesh(es) have many double-sided faces (check material doubleSided setting)",
        many_ds_obs,
    )
    _add(
        "jbeam_placed_export_hint",
        "INFO",
        f"{len(jbeam_placed_obs)} JBeam-placed flexbody(ies) sit at in-game transform — snap to Origin before .dae export",
        jbeam_placed_obs,
    )
    return findings


# ---------------------------------------------------------------------------
# Optional Blender UI panel & click-to-select operators (registered when bpy is loaded)
# ---------------------------------------------------------------------------

_LAST_CHECK_FINDINGS: list[CheckFinding] = []

try:
    import bpy as _bpy
    from bpy.props import BoolProperty, IntProperty
except ImportError:  # pure-Python unit tests without bpy
    _bpy = None  # type: ignore[assignment]


def _register_bpy_classes():
    bpy = _bpy
    assert bpy is not None

    class WM_OT_collada_beamng_check(bpy.types.Operator):
        """Run BeamNG Check v1 pre-export linter on the current scene or selection"""

        bl_idname = "wm.collada_beamng_check"
        bl_label = "Run BeamNG Check"

        selected_only: BoolProperty(name="Selection Only", default=False)
        cdae_export: BoolProperty(name="Check for .cdae Export", default=False)

        def execute(self, context):
            global _LAST_CHECK_FINDINGS
            obs = context.selected_objects if self.selected_only else context.scene.objects
            _LAST_CHECK_FINDINGS = run_beamng_checks(obs, cdae_export=self.cdae_export)
            if not _LAST_CHECK_FINDINGS:
                self.report({"INFO"}, "BeamNG Check: no issues found")
            else:
                self.report({"WARNING"}, f"BeamNG Check: {len(_LAST_CHECK_FINDINGS)} issue category(ies) found")
            return {"FINISHED"}

    class WM_OT_collada_beamng_check_select(bpy.types.Operator):
        """Select objects flagged by a BeamNG Check finding"""

        bl_idname = "wm.collada_beamng_check_select"
        bl_label = "Select Flagged Objects"
        bl_options = {"UNDO", "INTERNAL"}

        finding_index: IntProperty(default=-1)

        @classmethod
        def description(cls, context, properties):
            idx = getattr(properties, "finding_index", -1)
            if 0 <= idx < len(_LAST_CHECK_FINDINGS):
                f = _LAST_CHECK_FINDINGS[idx]
                preview = ", ".join(f.objects[:6])
                if len(f.objects) > 6:
                    preview += f", ... (+{len(f.objects) - 6} more)"
                return f"{f.message}\nObjects: {preview}" if preview else f.message
            return "Select objects flagged by a BeamNG Check finding"

        def execute(self, context):
            if not (0 <= self.finding_index < len(_LAST_CHECK_FINDINGS)):
                return {"CANCELLED"}
            finding = _LAST_CHECK_FINDINGS[self.finding_index]
            if context.mode != "OBJECT":
                try:
                    bpy.ops.object.mode_set(mode="OBJECT")
                except RuntimeError:
                    pass
            for ob in context.view_layer.objects:
                try:
                    ob.select_set(False)
                except RuntimeError:
                    pass
            first = None
            for nm in finding.objects:
                ob = bpy.data.objects.get(nm)
                if ob is not None and ob.name in context.view_layer.objects:
                    try:
                        ob.select_set(True)
                    except RuntimeError:
                        continue
                    if first is None:
                        first = ob
            if first is not None:
                context.view_layer.objects.active = first
            return {"FINISHED"}

    class VIEW3D_PT_collada_beamng_check(bpy.types.Panel):
        bl_label = "BeamNG Check"
        bl_idname = "VIEW3D_PT_collada_beamng_check"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Tool"
        bl_options = {"DEFAULT_CLOSED"}

        def draw(self, context):
            layout = self.layout
            row = layout.row(align=True)
            row.operator("wm.collada_beamng_check", text="Run Check", icon="CHECKMARK")
            if not _LAST_CHECK_FINDINGS:
                layout.label(text="No issues reported", icon="INFO")
                return
            region = getattr(context, "region", None)
            ui_scale = getattr(context.preferences.view, "ui_scale", 1.0) if getattr(context, "preferences", None) else 1.0
            avail_px = (region.width if region is not None else 260) / max(0.5, float(ui_scale))
            wrap_chars = max(22, int((avail_px - 54) / 6.8))
            for idx, f in enumerate(_LAST_CHECK_FINDINGS):
                icon = "CANCEL" if f.severity == "ERROR" else ("INFO" if f.severity == "INFO" else "ERROR")
                box = layout.box()
                col = box.column(align=True)
                lines = textwrap.wrap(f.message, width=wrap_chars) or [f.message]
                for li, line in enumerate(lines):
                    col.label(text=line, icon=icon if li == 0 else "BLANK1")
                act = box.row(align=True)
                op = act.operator(
                    "wm.collada_beamng_check_select",
                    text=f"Select ({len(f.objects)})",
                    icon="RESTRICT_SELECT_OFF",
                )
                op.finding_index = idx

    return (
        WM_OT_collada_beamng_check,
        WM_OT_collada_beamng_check_select,
        VIEW3D_PT_collada_beamng_check,
    )


_REGISTERED_CLASSES: tuple = ()


def register_check() -> None:
    global _REGISTERED_CLASSES
    import bpy

    if _REGISTERED_CLASSES:
        return
    _REGISTERED_CLASSES = _register_bpy_classes()
    for cls in _REGISTERED_CLASSES:
        bpy.utils.register_class(cls)


def unregister_check() -> None:
    global _REGISTERED_CLASSES
    import bpy

    for cls in reversed(_REGISTERED_CLASSES):
        bpy.utils.unregister_class(cls)
    _REGISTERED_CLASSES = ()
    _LAST_CHECK_FINDINGS.clear()
