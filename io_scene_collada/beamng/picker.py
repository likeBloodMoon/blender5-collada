# SPDX-FileCopyrightText: 2026 Blender5-Collada Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""BeamNG archive picker UI dialog and vehicle-config import orchestrator (bpy)."""

from __future__ import annotations

import json
import math
import os
import re
import zipfile
from typing import Any

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    IntProperty,
    StringProperty,
)
from mathutils import Euler, Matrix, Vector

from ..cdae.importer import CdaeImporter, CdaeImportSettings
from ..import_collada import DocumentImporter, ImportSettings
from .materials_ctx import BeamngMaterialContext
from .overlay import (
    JBEAM_BEAM_COUNT_PROP,
    JBEAM_BEAMS_PROP,
    JBEAM_NODE_COUNT_PROP,
    JBEAM_NODES_PROP,
    clear_overlay_cache,
    deserialize_jbeam_nodes,
    serialize_jbeam_beams,
    serialize_jbeam_nodes,
)
from .pbr_nodes import DEFAULT_GLASS_OPACITY, apply_paint_properties_to_object
from .resolve import (
    ResolvedConfig,
    ResolvedLight,
    ResolvedMesh,
    ResolvedNode,
    apply_node_transforms_pure,
    collect_available_skins,
    compute_prop_placement_pure,
    resolve_config,
)
from .skins_ui import SKIN_NONE_ID, sync_skin_ui_from_collection
from .tools_ui import (
    AT_ORIGIN_PROP,
    ORIG_MATRIX_PROP,
    PLACED_MATRIX_PROP,
    matrix_to_flat16,
)
from .source import (
    ConfigEntry,
    ModelFileEntry,
    VehicleSource,
    load_vehicle_source,
    read_zip_entry_bounded,
)

# Module-level references required by Blender for dynamic EnumProperty callbacks (spec 6.2)
_ENUM_VEHICLES_CACHE: list[tuple[str, str, str]] = []
_ENUM_CONFIGS_CACHE: list[tuple[str, str, str]] = []
_ENUM_SKINS_CACHE: list[tuple[str, str, str]] = []

_NO_CONFIG_ID = "__NONE__"
_SKIN_FROM_CONFIG_ID = "__CONFIG__"


# ---------------------------------------------------------------------------
# Helpers for Blender collections, LayerCollection exclusion, and layout
# ---------------------------------------------------------------------------

def _find_layer_collection(root_lc, target_coll):
    if root_lc.collection == target_coll:
        return root_lc
    for ch in root_lc.children:
        found = _find_layer_collection(ch, target_coll)
        if found is not None:
            return found
    return None


def _set_collection_excluded(context, coll, exclude: bool = True) -> None:
    lc = _find_layer_collection(context.view_layer.layer_collection, coll)
    if lc is not None:
        lc.exclude = exclude


_PLACEMENT_LIMIT = 1.0e6  # metres / degrees / scale factor; anything beyond is a broken JBeam value

# Prop rest-pose placement enabled for 1.8: explicit baseTranslation/baseTranslationGlobal*/baseRotationGlobal
# props use the JBeam frame; in-place .dae props preserve their baked position/rotation + node transforms.
PLACE_PROPS = True


def _placement_problem(rm: ResolvedMesh) -> str:
    """Return a short description when a flexbody's pos/rot/scale cannot be used (NaN, inf, absurdly large)."""
    for label, vals in (("pos", rm.placement_pos), ("rot", rm.placement_rot_deg), ("scale", rm.placement_scale)):
        for v in vals:
            if not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > _PLACEMENT_LIMIT:
                return f"{label} value {v!r}"
    return ""


def _build_flexbody_matrix(rm: ResolvedMesh, warnings: list[str] | None = None) -> Matrix | None:
    """Build the 4x4 BeamNG flexbody placement matrix (T · R_ZXY · S).

    Returns None (and records a warning) when the JBeam values are not usable, so the mesh is
    left at its .dae position instead of getting a NaN transform.

    BeamNG flexbody ``rot`` is applied Z -> X -> Y (Ry(ry) @ Rx(rx) @ Rz(rz)),
    matching Blender's ``Euler((rad(rx), rad(ry), rad(rz)), 'ZXY')``.
    """
    problem = _placement_problem(rm)
    if problem:
        if warnings is not None:
            warnings.append(
                f"Flexbody '{rm.name}' in part '{rm.part_name}' has an invalid {problem}; "
                "placement skipped, mesh left at its .dae position"
            )
        return None
    rx, ry, rz = rm.placement_rot_deg
    sx, sy, sz = rm.placement_scale
    rot_mat = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "ZXY").to_matrix().to_4x4()
    scale_mat = Matrix.Diagonal((sx, sy, sz, 1.0))
    return Matrix.Translation(rm.placement_pos) @ rot_mat @ scale_mat


def _apply_flexbody_to_orig(flex_mat: Matrix, orig_world: Matrix) -> Matrix:
    """Combine a BeamNG flexbody transform with a mesh's original .dae node transform.

    Torque3D ``FlexMesh::setInitialTransformation`` inverts non-zero ``.dae`` node translation
    while preserving node rotation and scale (e.g. ``us_semi`` wigwag and driveshaft spacer).
    """
    if orig_world.translation.length > 1e-4:
        eff_orig = orig_world.copy()
        eff_orig[0][3] = -orig_world[0][3]
        eff_orig[1][3] = -orig_world[1][3]
        eff_orig[2][3] = -orig_world[2][3]
        return flex_mat @ eff_orig
    return flex_mat @ orig_world


def _build_prop_placed_matrix(
    rm: ResolvedMesh, orig_world: Matrix, warnings: list[str] | None = None
) -> Matrix | None:
    """Build the 4x4 BeamNG prop rest-pose world matrix, preserving the .dae node's unit scale."""
    r9 = rm.prop_rot_mat3
    if r9 is None or len(r9) != 9:
        return None
    pl = rm.prop_placement
    for v in (*rm.placement_pos, *r9):
        if not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > _PLACEMENT_LIMIT:
            if warnings is not None:
                warnings.append(
                    f"Prop '{rm.name}' in part '{rm.part_name}' has an invalid placement value {v!r}; "
                    "placement skipped, mesh left at its .dae position"
                )
            return None

    orig_loc, orig_rot, orig_scl = orig_world.decompose()

    # Position: explicit baseTranslation/baseTranslationGlobal* overrides .dae position;
    # in-place props keep baked .dae translation plus part node transforms & rest delta.
    if pl is None or pl.has_explicit_pos:
        pos = Vector(rm.placement_pos)
    else:
        t_pos, _ = apply_node_transforms_pure(
            orig_loc.x,
            orig_loc.y,
            orig_loc.z,
            node_rotates=pl.node_rotates,
            node_offsets=pl.node_offsets,
            node_moves=pl.node_moves,
        )
        pos = Vector((
            t_pos[0] + pl.delta_pos[0],
            t_pos[1] + pl.delta_pos[1],
            t_pos[2] + pl.delta_pos[2],
        ))

    # Rotation: explicit baseRotationGlobal / translated prop uses r_base directly;
    # in-place props keep baked .dae rotation (plus nodeRotate* and rest dynamic rotation).
    if pl is None or pl.has_explicit_rot:
        rot4 = Matrix((
            (r9[0], r9[1], r9[2], 0.0),
            (r9[3], r9[4], r9[5], 0.0),
            (r9[6], r9[7], r9[8], 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ))
    else:
        rot4 = orig_rot.to_matrix().to_4x4()
        if pl.node_rotates:
            _, nt_rot_deg = apply_node_transforms_pure(
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, node_rotates=pl.node_rotates
            )
            nt_r4 = Euler(
                (math.radians(nt_rot_deg[0]), math.radians(nt_rot_deg[1]), math.radians(nt_rot_deg[2])),
                "ZXY",
            ).to_matrix().to_4x4()
            rot4 = nt_r4 @ rot4
        dr9 = pl.dyn_rot_mat3
        if dr9 is not None and len(dr9) == 9:
            dr4 = Matrix((
                (dr9[0], dr9[1], dr9[2], 0.0),
                (dr9[3], dr9[4], dr9[5], 0.0),
                (dr9[6], dr9[7], dr9[8], 0.0),
                (0.0, 0.0, 0.0, 1.0),
            ))
            rot4 = rot4 @ dr4

    scl4 = Matrix.Diagonal((orig_scl.x, orig_scl.y, orig_scl.z, 1.0))
    return Matrix.Translation(pos) @ rot4 @ scl4


def _create_beamng_light_objects(
    root_coll,
    lights: list[ResolvedLight],
) -> int:
    """Create optional Blender Spot/Point lights for JBeam SPOTLIGHT/POINTLIGHT props."""
    if not lights:
        return 0
    lights_coll = bpy.data.collections.new("Lights")
    root_coll.children.link(lights_coll)
    spot_align = Matrix.Rotation(math.radians(90.0), 4, "X")  # BeamNG +Y -> Blender -Z
    created = 0
    for idx, rl in enumerate(lights):
        r9 = rl.rot_mat3
        if len(r9) != 9 or any(not math.isfinite(v) for v in (*rl.pos, *r9)):
            continue
        label = f"{rl.part_name}_{rl.func or rl.kind.lower()}_{idx}"
        la = bpy.data.lights.new(name=label, type=rl.kind)
        la.color = rl.color
        la.energy = rl.brightness * 50.0 if (math.isfinite(rl.brightness) and rl.brightness > 0.0) else 0.0
        if math.isfinite(rl.range_m) and rl.range_m > 0.0:
            la.use_custom_distance = True
            la.cutoff_distance = rl.range_m
        la.use_shadow = rl.cast_shadows
        if rl.kind == "SPOT":
            outer = max(1.0, min(179.0, rl.outer_angle_deg))
            inner = max(0.0, min(outer, rl.inner_angle_deg))
            la.spot_size = math.radians(outer)
            la.spot_blend = max(0.0, min(1.0, 1.0 - (inner / outer)))
        ob = bpy.data.objects.new(name=label, object_data=la)
        lights_coll.objects.link(ob)
        rot4 = Matrix((
            (r9[0], r9[1], r9[2], 0.0),
            (r9[3], r9[4], r9[5], 0.0),
            (r9[6], r9[7], r9[8], 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ))
        if rl.kind == "SPOT":
            rot4 = rot4 @ spot_align
        ob.matrix_world = Matrix.Translation(rl.pos) @ rot4
        ob["beamng_part"] = rl.part_name
        ob["beamng_slot_path"] = rl.slot_path
        ob["beamng_kind"] = "light"
        if rl.func:
            ob["beamng_func"] = rl.func
        created += 1
    return created


def _material_name_matches(mat_name: str, target_name: str) -> bool:
    """Match a Blender material name (including optional .001 suffix) against a jbeam material name."""
    if not mat_name or not target_name:
        return False
    m_low = mat_name.strip().lower()
    t_low = target_name.strip().lower()
    if m_low == t_low:
        return True
    # Strip Blender numeric suffix (e.g. "disc_brake.001" -> "disc_brake")
    dot = m_low.rfind(".")
    if dot > 0 and m_low[dot + 1 :].isdigit():
        return m_low[:dot] == t_low
    return False


def _apply_material_overrides(
    ob,
    overrides: tuple[tuple[str, str], ...],
    mat_ctx: BeamngMaterialContext,
    *,
    dae_dir: str = "",
) -> None:
    """Apply BeamNG ``materialOverride`` pairs per-object so linked duplicates keep shared Mesh data."""
    if not overrides or not ob.material_slots:
        return
    for src_name, dst_name in overrides:
        if not src_name or not dst_name:
            continue
        for slot in ob.material_slots:
            cur_mat = slot.material
            if cur_mat is None:
                continue
            if _material_name_matches(cur_mat.name, src_name):
                dst_mat = mat_ctx.get_or_create_override_material(
                    dst_name, source_mat=cur_mat, dae_dir=dae_dir
                )
                slot.link = "OBJECT"
                slot.material = dst_mat


_CORNER_RE = re.compile(r"(?:^|[_\-/])(FL|FR|RL|RR)(?:[_\-/]|$)", re.IGNORECASE)
_FRONT_RE = re.compile(r"(?:^|[_\-/])(F|front)(?:[_\-/0-9]|$)", re.IGNORECASE)
_REAR_RE = re.compile(r"(?:^|[_\-/])(R|rear)(?:[_\-/0-9]|$)", re.IGNORECASE)
_LEFT_RE = re.compile(r"(?:^|[_\-/])(L|left)(?:[_\-/]|$)", re.IGNORECASE)
_RIGHT_RE = re.compile(r"(?:^|[_\-/])(R|right)(?:[_\-/]|$)", re.IGNORECASE)


def _infer_instance_side_tag(rm: ResolvedMesh, all_instances: list[ResolvedMesh]) -> str:
    """Infer a crisp Outliner label like 'FL', 'FR', 'RL', 'RR', 'L', 'R', or 'Spare' for repeated meshes."""
    if len(all_instances) <= 1:
        return ""
    hints = list(rm.groups) + [dst for _s, dst in rm.material_overrides] + [rm.part_name, rm.slot_path]
    # 0. Spare tire / spare wheel mounted on centerline should never be tagged as [R] or [L]
    if any("spare" in h.lower() for h in (rm.part_name, rm.slot_path, *rm.groups)):
        return "Spare"

    px, py, _pz = rm.placement_pos
    centered_x = rm.has_placement_transform and abs(px) < 0.03

    # 1. Explicit corner tokens in groups, material overrides, part name, or slot path
    if not centered_x:
        for h in hints:
            m = _CORNER_RE.search(h)
            if m:
                return m.group(1).upper()

    # 2. Combine front/rear cue with left/right cue (BeamNG: +X=Left, -X=Right, -Y=Front, +Y=Rear)
    side = ""
    if px > 0.03:
        side = "L"
    elif px < -0.03:
        side = "R"
    elif not centered_x:
        for h in hints:
            if _LEFT_RE.search(h):
                side = "L"
                break
            if _RIGHT_RE.search(h):
                side = "R"
                break

    axle = ""
    if not centered_x:
        for h in (rm.part_name, rm.slot_path, *rm.groups):
            if _FRONT_RE.search(h):
                axle = "F"
                break
            if _REAR_RE.search(h):
                axle = "R"
                break
        if not axle:
            same_part = [inst for inst in all_instances if inst.part_name == rm.part_name]
            ref_insts = same_part if len(same_part) > 1 else all_instances
            ys = [inst.placement_pos[1] for inst in ref_insts]
            if max(ys) - min(ys) > 0.2:
                if py < -0.05:
                    axle = "F"
                elif py > 0.05:
                    axle = "R"

    if axle and side:
        return f"{axle}{side}"
    return side or axle


def _create_linked_duplicate(
    orig_ob,
    target_coll,
    orig_slot_links: list[tuple[str, Any]] | None = None,
    *,
    obj_name: str = "",
):
    """Create a linked-duplicate object sharing ``orig_ob.data`` (Mesh datablock)."""
    dup = bpy.data.objects.new(name=obj_name or orig_ob.name, object_data=orig_ob.data)
    target_coll.objects.link(dup)
    # Restore only the pre-override per-object material slots from before instance 0 was overridden
    if orig_slot_links:
        for idx, (link_mode, mat) in enumerate(orig_slot_links):
            if idx < len(dup.material_slots) and link_mode == "OBJECT":
                dup.material_slots[idx].link = "OBJECT"
                dup.material_slots[idx].material = mat
    return dup


def _move_object_to_collection(ob, dst_coll) -> None:
    if dst_coll not in ob.users_collection:
        dst_coll.objects.link(ob)
    for c in list(ob.users_collection):
        if c != dst_coll:
            c.objects.unlink(ob)


def _ensure_subcollection(parent_coll, name: str, cache: dict[str, Any]) -> Any:
    existing = cache.get(name)
    if existing is not None:
        return existing
    coll = bpy.data.collections.new(name)
    parent_coll.children.link(coll)
    cache[name] = coll
    return coll


def _object_world_bbox(objs: list) -> tuple[Vector, Vector] | None:
    mins = Vector((math.inf, math.inf, math.inf))
    maxs = Vector((-math.inf, -math.inf, -math.inf))
    found = False
    for ob in objs:
        if ob.type != "MESH" or not ob.data or len(ob.data.vertices) == 0:
            continue
        mat = ob.matrix_world
        for corner in ob.bound_box:
            wc = mat @ Vector(corner)
            mins.x = min(mins.x, wc.x)
            mins.y = min(mins.y, wc.y)
            mins.z = min(mins.z, wc.z)
            maxs.x = max(maxs.x, wc.x)
            maxs.y = max(maxs.y, wc.y)
            maxs.z = max(maxs.z, wc.z)
            found = True
    return (mins, maxs) if found else None


def _spread_model_groups(context, groups: list[tuple[list, list]], gap: float = 0.5) -> None:
    """Lay out each imported model group's root objects on a grid without overlap."""
    if len(groups) <= 1:
        return
    context.view_layer.update()
    bboxes: list[tuple[Vector, Vector] | None] = [_object_world_bbox(all_obs) for _roots, all_obs in groups]
    max_w = 1.0
    max_d = 1.0
    for bb in bboxes:
        if bb is not None:
            max_w = max(max_w, bb[1].x - bb[0].x)
            max_d = max(max_d, bb[1].y - bb[0].y)

    cols = max(1, math.ceil(math.sqrt(len(groups))))
    step_x = max_w + gap
    step_y = max_d + gap

    for idx, ((roots, _all_obs), bb) in enumerate(zip(groups, bboxes)):
        col = idx % cols
        row = idx // cols
        cx = (bb[0].x + bb[1].x) * 0.5 if bb is not None else 0.0
        cy = (bb[0].y + bb[1].y) * 0.5 if bb is not None else 0.0
        dx = col * step_x - cx
        dy = row * step_y - cy
        for ob in roots:
            if ob.parent is None:
                ob.location.x += dx
                ob.location.y += dy
    context.view_layer.update()


def _detect_other_zip_meshes(src: VehicleSource, missing_names: list[str], *, cdae_mode: bool) -> set[str]:
    """Quickly check sibling vehicle zips in the same directory for cross-vehicle meshes."""
    if not missing_names:
        return set()
    other_found: set[str] = set()
    src_abs = src.path
    src_dir = os.path.dirname(src_abs) if src.is_zip else (src.vehicle_root_dir or "")
    remaining = set(missing_names)
    if not remaining or not src_dir or not os.path.isdir(src_dir):
        return other_found

    # Probe only sibling zips in src_dir whose stem matches a prefix of any missing mesh name
    candidate_stems: set[str] = set()
    for nm in remaining:
        parts = nm.split("_")
        if parts and parts[0]:
            candidate_stems.add(parts[0].lower())
        if len(parts) >= 2:
            candidate_stems.add(f"{parts[0]}_{parts[1]}".lower())

    for stem in sorted(candidate_stems):
        if stem == "common":
            continue
        cand_zip = os.path.join(src_dir, f"{stem}.zip")
        if not os.path.isfile(cand_zip) or os.path.abspath(cand_zip) == src_abs:
            continue
        try:
            sib = load_vehicle_source(cand_zip, index_dae_nodes=not cdae_mode)
            if cdae_mode:
                sib.ensure_cdae_nodes_indexed()
                sib_names = sib.all_cdae_mesh_names()
            else:
                sib_names = sib.all_dae_mesh_names()
            other_found |= (remaining & sib_names)
        except Exception:
            continue

    return other_found


def _find_config_entry(src: VehicleSource, config_spec: str) -> ConfigEntry | None:
    if not config_spec or config_spec == _NO_CONFIG_ID:
        return None
    norm_spec = config_spec.replace("\\", "/").strip().lstrip("/").lower()
    stem_spec = norm_spec[:-3] if norm_spec.endswith(".pc") else norm_spec
    for ce in src.all_configs:
        if ce.path.lower() == norm_spec:
            return ce
    for ce in src.all_configs:
        if ce.name.lower() == stem_spec or ce.path.rsplit("/", 1)[-1].lower() == norm_spec:
            return ce
    return None


def _build_part_mesh_slot_lookup(src: VehicleSource) -> dict[str, tuple[str, str]]:
    """Map every non-config mesh name referenced by any part in src to (part_name, slot_description)."""
    # First map slot_type -> friendly slot description from all parts' slot definitions
    st_to_desc: dict[str, str] = {}
    for part in src.part_index.parts.values():
        for sl in part.slots:
            if sl.description:
                st_to_desc.setdefault(sl.name, sl.description)
                for at in sl.allow_types:
                    st_to_desc.setdefault(at, sl.description)

    mesh_to_slot: dict[str, tuple[str, str]] = {}
    for part in src.part_index.parts.values():
        desc = ""
        for st in part.slot_types:
            if st in st_to_desc:
                desc = st_to_desc[st]
                break
        if not desc:
            desc = part.slot_types[0] if part.slot_types else "Other"
        for mref in part.meshes:
            if not mref.is_expr and mref.mesh not in mesh_to_slot:
                mesh_to_slot[mref.mesh] = (part.name, desc)
    return mesh_to_slot


def _import_single_model_from_source(
    context,
    src: VehicleSource,
    entry_path: str,
    target_coll,
    *,
    cdae_mode: bool,
    node_filter: set[str] | None,
    base_dae_settings: ImportSettings | None,
    base_cdae_settings: CdaeImportSettings | None,
    warnings_out: list[str],
    errors_out: list[str],
    beamng_mat_ctx: BeamngMaterialContext | None = None,
) -> tuple[bool, list, dict[str, list], list]:
    """Import one .dae or .cdae model from ``src`` into ``target_coll``.

    Returns (ok, mesh_objects, objects_by_node_name, root_objects).
    """
    if not cdae_mode:
        if src.is_zip:
            s = ImportSettings(
                filepath=src.path,
                import_units=base_dae_settings.import_units if base_dae_settings else False,
                custom_normals=base_dae_settings.custom_normals if base_dae_settings else True,
                fast_exact_normals=base_dae_settings.fast_exact_normals if base_dae_settings else False,
                sharp_edges_from_normals=base_dae_settings.sharp_edges_from_normals if base_dae_settings else False,
                sharp_angle_threshold=base_dae_settings.sharp_angle_threshold if base_dae_settings else math.radians(1.0),
                archive_mode="MAIN",
                double_sided_faces=base_dae_settings.double_sided_faces if base_dae_settings else "KEEP",
                node_filter=node_filter,
                archive_entry_filter=[entry_path],
                find_chains=base_dae_settings.find_chains if base_dae_settings else False,
                auto_connect=base_dae_settings.auto_connect if base_dae_settings else False,
                fix_orientation=base_dae_settings.fix_orientation if base_dae_settings else False,
                min_chain_length=base_dae_settings.min_chain_length if base_dae_settings else 0,
                keep_bind_info=base_dae_settings.keep_bind_info if base_dae_settings else False,
            )
        else:
            disk_fp = src.disk_paths.get(entry_path) or entry_path
            s = ImportSettings(
                filepath=disk_fp,
                import_units=base_dae_settings.import_units if base_dae_settings else False,
                custom_normals=base_dae_settings.custom_normals if base_dae_settings else True,
                fast_exact_normals=base_dae_settings.fast_exact_normals if base_dae_settings else False,
                sharp_edges_from_normals=base_dae_settings.sharp_edges_from_normals if base_dae_settings else False,
                sharp_angle_threshold=base_dae_settings.sharp_angle_threshold if base_dae_settings else math.radians(1.0),
                archive_mode="MAIN",
                double_sided_faces=base_dae_settings.double_sided_faces if base_dae_settings else "KEEP",
                node_filter=node_filter,
                find_chains=base_dae_settings.find_chains if base_dae_settings else False,
                auto_connect=base_dae_settings.auto_connect if base_dae_settings else False,
                fix_orientation=base_dae_settings.fix_orientation if base_dae_settings else False,
                min_chain_length=base_dae_settings.min_chain_length if base_dae_settings else 0,
                keep_bind_info=base_dae_settings.keep_bind_info if base_dae_settings else False,
            )
        imp = DocumentImporter(context, s)
        imp.target_collection = target_coll
        imp._beamng_mat_ctx = beamng_mat_ctx
        ok = imp.import_document()
        warnings_out.extend(imp.warnings)
        errors_out.extend(imp.errors)
        return ok, list(imp.imported_mesh_objects), dict(imp.imported_objects_by_node_name), list(imp.root_objects)

    # .cdae mode (in-memory read if inside a zip; direct read if loose on disk)
    cdae_bytes: bytes | None = None
    disk_fp = ""
    if src.is_zip:
        orig_name = src.zip_orig_name.get(entry_path)
        if orig_name is None:
            errors_out.append(f"CDAE entry '{entry_path}' not found in '{os.path.basename(src.path)}'")
            return False, [], {}, []
        try:
            with zipfile.ZipFile(src.path, "r") as zf:
                cdae_bytes = read_zip_entry_bounded(zf, orig_name)
        except ValueError as exc:
            errors_out.append(str(exc))
            return False, [], {}, []
    else:
        disk_fp = src.disk_paths.get(entry_path) or entry_path

    cs = CdaeImportSettings(
        filepath=disk_fp,
        lod_mode=base_cdae_settings.lod_mode if base_cdae_settings else "HIGHEST",
        import_collision=base_cdae_settings.import_collision if base_cdae_settings else False,
        normals_mode=base_cdae_settings.normals_mode if base_cdae_settings else "EXACT",
        merge_distance=base_cdae_settings.merge_distance if base_cdae_settings else 1e-5,
        sharp_angle_threshold=base_cdae_settings.sharp_angle_threshold if base_cdae_settings else math.radians(1.0),
        double_sided_faces=base_cdae_settings.double_sided_faces if base_cdae_settings else "KEEP",
        node_filter=node_filter,
        cdae_bytes=cdae_bytes,
        deselect_existing=False,
    )
    cimp = CdaeImporter(context, cs)
    cimp.target_collection = target_coll
    cimp._beamng_mat_ctx = beamng_mat_ctx
    ok = cimp.import_document()
    warnings_out.extend(cimp.warnings)
    errors_out.extend(cimp.errors)
    return ok, list(cimp.imported_mesh_objects), dict(cimp.imported_objects_by_node_name), list(cimp.root_objects)


def _collapse_warnings(raw_warnings: list[str], priority_first: list[str] | None = None) -> list[str]:
    """Place priority failure warnings first and collapse duplicate lines as '<msg> (xN)' (#55)."""
    ordered = list(priority_first or ()) + list(raw_warnings)
    counts: dict[str, int] = {}
    order: list[str] = []
    for msg in ordered:
        if msg not in counts:
            counts[msg] = 1
            order.append(msg)
        else:
            counts[msg] += 1
    return [f"{m} (×{counts[m]})" if counts[m] > 1 else m for m in order]


def _picker_unticked_warning(models, config_path: str, parts_mode: str) -> str:
    """Return an alert message when any config-needed model file is unticked in the picker dialog."""
    if config_path == _NO_CONFIG_ID or parts_mode == "ALL":
        return ""
    unticked = [it for it in models if getattr(it, "used_by_config", False) and not getattr(it, "selected", True)]
    if not unticked:
        return ""
    base_counts: dict[str, int] = {}
    for it in unticked:
        bk = os.path.basename(it.path).lower()
        base_counts[bk] = base_counts.get(bk, 0) + 1
    names = [
        (it.display_name or it.path) if base_counts.get(os.path.basename(it.path).lower(), 0) > 1 else os.path.basename(it.path)
        for it in unticked
    ]
    if len(names) == 1:
        return f"{names[0]} is unticked but this config needs it. Parts will be missing."
    if len(names) == 2:
        return f"{names[0]} and {names[1]} are unticked but this config needs them. Parts will be missing."
    return f"{', '.join(names[:2])} and {len(names) - 2} more are unticked but this config needs them. Parts will be missing."


def _collect_unticked_skipped(
    own_primary: set[str],
    own_file_map: dict[str, set[str]],
    selected_paths_set: set[str],
    own_primary_insts: dict[str, list[ResolvedMesh]],
) -> list[tuple[str, list[str], list[str]]]:
    """Find primary meshes that exist only in unticked archive model files.

    Returns ``[(entry_path, sorted_mesh_names, top_labels), ...]`` where labels are derived
    from the resolved slot tree (rolling descendant skipped slots up to their topmost skipped
    ancestor slot so major subsystems like Engine and Suspension surface first by total mesh
    count, falling back to part names when slot descriptions are empty).
    """
    ticked_primary: set[str] = set()
    for path_k in selected_paths_set:
        mnames = own_file_map.get(path_k)
        if mnames:
            ticked_primary.update(mnames & own_primary)
    unticked_only = own_primary - ticked_primary
    if not unticked_only:
        return []

    results: list[tuple[str, list[str], list[str]]] = []
    for path_k, mnames in sorted(own_file_map.items()):
        if path_k in selected_paths_set:
            continue
        sk = sorted(mnames & unticked_only)
        if not sk:
            continue

        # Map every skipped slot_path -> label (slot_description, falling back to part_name)
        # so child slots (e.g. Intake/Transmission under Engine) roll up to their topmost skipped ancestor.
        skipped_path_label: dict[str, str] = {}
        for m in sk:
            for rm in own_primary_insts.get(m, ()):
                sp = rm.slot_path.strip()
                if not sp or sp == "/":
                    continue
                lbl = rm.slot_description.strip() or rm.part_name.strip()
                if lbl and sp not in skipped_path_label:
                    skipped_path_label[sp] = lbl

        def _topmost_skipped_label(rm: ResolvedMesh, _path_map: dict[str, str] = skipped_path_label) -> str:
            sp = rm.slot_path.strip()
            if sp and sp != "/":
                best_sp = ""
                for cand_sp in _path_map:
                    if sp == cand_sp or sp.startswith(cand_sp):
                        if not best_sp or len(cand_sp) < len(best_sp):
                            best_sp = cand_sp
                if best_sp:
                    return _path_map[best_sp]
            return rm.slot_description.strip() or rm.part_name.strip()

        counts: dict[str, int] = {}
        for m in sk:
            seen_lbls: set[str] = set()
            for rm in own_primary_insts.get(m, ()):
                lbl = _topmost_skipped_label(rm)
                if lbl and lbl not in seen_lbls:
                    seen_lbls.add(lbl)
                    counts[lbl] = counts.get(lbl, 0) + 1
        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].lower()))
        labels = [k for k, _ in ordered[:3]]
        if len(ordered) > 3:
            labels.append("...")
        results.append((path_k, sk, labels))
    return results


def _format_unticked_entry(
    entry_path: str,
    meshes: list[str],
    labels: list[str],
    *,
    show_full_path: bool = False,
) -> str:
    fname = entry_path if show_full_path else os.path.basename(entry_path)
    noun = "mesh" if len(meshes) == 1 else "meshes"
    hint = f" ({', '.join(labels)})" if labels else ""
    return f"{len(meshes)} {noun} skipped: {fname} is unticked{hint}"


def _write_report_text_block(
    vehicle_name: str,
    config_name: str,
    src: VehicleSource,
    res: ResolvedConfig,
    own_count: int,
    common_count: int,
    warnings: list[str],
    glass_fallbacks: list[str] | None = None,
    unticked_skipped: list[tuple[str, list[str], list[str]]] | None = None,
    own_primary_insts: dict[str, list[ResolvedMesh]] | None = None,
) -> None:
    title = f"BeamNG import \u2013 {vehicle_name} {config_name}"
    txt = bpy.data.texts.get(title)
    if txt is None:
        txt = bpy.data.texts.new(title)
    txt.clear()

    lines = [
        f"BeamNG Vehicle Import Report: {vehicle_name} [{config_name}]",
        f"Source: {src.path}",
        f"Config: {res.pc_path}",
        f"Main part: {res.main_part or '(none)'}",
        f"Resolved parts: {len(res.parts)}",
        f"Imported meshes: {own_count + common_count} ({own_count} own, {common_count} common.zip)",
        f"Path keys: {res.path_keys_used}/{res.path_keys_total} used",
        "",
    ]
    if res.missing_parts:
        lines.append(f"Missing parts ({len(res.missing_parts)}):")
        for mp in res.missing_parts:
            lines.append(f"  - {mp}")
        lines.append("")
    if res.skipped_unbound_meshes:
        n_sk = len(res.skipped_unbound_meshes)
        lines.append(f"{n_sk} flexbodies skipped: no nodes in their groups:")
        for sm in res.skipped_unbound_meshes:
            grp_str = ", ".join(sm.groups) if sm.groups else "(none)"
            lines.append(f"  - {sm.name} (part: {sm.part_name}, groups: {grp_str})")
        lines.append("")
    unticked_lines_set: set[str] = set()
    if unticked_skipped:
        total_ut = sum(len(ms) for _p, ms, _lb in unticked_skipped)
        base_counts: dict[str, int] = {}
        for p, _ms, _lb in unticked_skipped:
            bk = os.path.basename(p).lower()
            base_counts[bk] = base_counts.get(bk, 0) + 1
        lines.append(f"Skipped meshes from unticked model files ({total_ut}):")
        for p, ms, lbs in unticked_skipped:
            show_full = base_counts.get(os.path.basename(p).lower(), 0) > 1
            entry_line = _format_unticked_entry(p, ms, lbs, show_full_path=show_full)
            unticked_lines_set.add(entry_line)
            lines.append(f"  - {entry_line}")
            for m in ms:
                insts = (own_primary_insts or {}).get(m, ())
                if insts:
                    rm0 = insts[0]
                    part_lbl = rm0.part_name or "(none)"
                    slot_lbl = rm0.slot_description or "(none)"
                    lines.append(f"      - {m} (part: {part_lbl}, slot: {slot_lbl})")
                else:
                    lines.append(f"      - {m}")
        lines.append("")
    if res.other_zip_meshes:
        lines.append(f"Meshes in other vehicle zips ({len(res.other_zip_meshes)}):")
        for om in res.other_zip_meshes:
            lines.append(f"  - {om}")
        lines.append("")
    if res.missing_meshes:
        lines.append(f"Missing meshes ({len(res.missing_meshes)}):")
        for mm in res.missing_meshes:
            lines.append(f"  - {mm}")
        lines.append("")
    if res.unused_path_keys:
        lines.append(f"Unused / stale slot path keys ({len(res.unused_path_keys)}):")
        for uk in res.unused_path_keys:
            lines.append(f"  - {uk}")
        lines.append("")
    if glass_fallbacks:
        lines.append(
            f"Translucent materials using default glass opacity ({DEFAULT_GLASS_OPACITY:g}) "
            f"({len(glass_fallbacks)}):"
        )
        for gm in glass_fallbacks:
            lines.append(f"  - {gm}")
        lines.append("")
    report_warnings = [w for w in warnings if w not in unticked_lines_set] if unticked_lines_set else warnings
    if report_warnings:
        lines.append(f"Warnings ({len(report_warnings)}):")
        for w in report_warnings:
            lines.append(f"  - {w}")
        lines.append("")

    txt.write("\n".join(lines))


def execute_beamng_import(
    context,
    *,
    filepath: str,
    cdae_mode: bool = False,
    beamng_config: str = "",
    beamng_parts_mode: str = "ALL",
    archive_models: str = "",
    use_common: bool = True,
    spread_out: bool = False,
    beamng_materials: str = "PBR",
    beamng_lights: str = "OFF",
    beamng_skin: str = "",
    beamng_import_lights: bool = False,
    base_dae_settings: ImportSettings | None = None,
    base_cdae_settings: CdaeImportSettings | None = None,
) -> tuple[bool, str, list[str], list[str]]:
    """Shared execution entry point for both interactive picker and scripted operator calls."""
    warnings: list[str] = []
    errors: list[str] = []

    alc = context.view_layer.active_layer_collection
    active_coll = alc.collection if alc is not None else context.scene.collection

    src = load_vehicle_source(filepath, index_dae_nodes=not cdae_mode)
    if cdae_mode:
        src.ensure_cdae_nodes_indexed()
    warnings.extend(src.warnings)

    models_list = src.cdae_models if cdae_mode else src.dae_models
    explicit_models = [p.strip() for p in archive_models.split(";") if p.strip()] if archive_models else []
    src_bname = os.path.basename(src.path)

    # Deselect existing objects once
    for ob in context.view_layer.objects:
        ob.select_set(False)

    # Validate explicit beamng_config instead of silently falling back to ALL
    ce: ConfigEntry | None = None
    if beamng_config and beamng_config != _NO_CONFIG_ID:
        ce = _find_config_entry(src, beamng_config)
        if ce is None:
            errors.append(f"BeamNG config '{beamng_config}' not found in '{src_bname}'")
            return False, "", warnings, errors

    # ---- Mode 1: No config / browsing models (e.g. common.zip or parts_mode == "ALL") ----
    if ce is None or beamng_parts_mode == "ALL":
        if explicit_models:
            want_ci = {p.replace("\\", "/").lstrip("/").lower() for p in explicit_models}
            selected = [m for m in models_list if m.path.lower() in want_ci]
            if not selected:
                errors.append(f"None of the selected models were found in '{src_bname}'")
                return False, "", warnings, errors
        else:
            selected = list(models_list)
            if not selected:
                kind = ".cdae" if cdae_mode else ".dae"
                errors.append(f"No {kind} files found in '{src_bname}'")
                return False, "", warnings, errors

        stem_counts: dict[str, int] = {}
        for m in selected:
            st = os.path.splitext(m.path.rsplit("/", 1)[-1])[0].lower()
            stem_counts[st] = stem_counts.get(st, 0) + 1

        common_src_m1: VehicleSource | None = None
        if use_common and src.common_path:
            common_src_m1 = load_vehicle_source(src.common_path, index_dae_nodes=False)

        pbr_mode = beamng_materials == "PBR"
        m1_skins: dict[str, str] = {}
        if beamng_skin and beamng_skin not in (_SKIN_FROM_CONFIG_ID, SKIN_NONE_ID, "NONE"):
            m1_skins["skin"] = beamng_skin.strip()
        groups: list[tuple[list, list]] = []
        total_meshes = 0
        any_ok = False
        with BeamngMaterialContext(
            src,
            common_src_m1,
            pbr_mode=pbr_mode,
            rename_uvs=pbr_mode,
            lights_mode=beamng_lights,
            active_skins=m1_skins,
        ) as mat_ctx:
            for m in selected:
                if len(selected) > 1:
                    stem = os.path.splitext(m.path.rsplit("/", 1)[-1])[0] or "Model"
                    if stem_counts.get(stem.lower(), 0) > 1 and "/" in m.path:
                        parent_seg = m.path.rsplit("/", 2)[-2]
                        cname = f"{parent_seg}_{stem}"
                    else:
                        cname = stem
                    target = bpy.data.collections.new(cname)
                    active_coll.children.link(target)
                else:
                    target = active_coll

                ok, mesh_obs, _by_node, roots = _import_single_model_from_source(
                    context,
                    src,
                    m.path,
                    target,
                    cdae_mode=cdae_mode,
                    node_filter=None,
                    base_dae_settings=base_dae_settings,
                    base_cdae_settings=base_cdae_settings,
                    warnings_out=warnings,
                    errors_out=errors,
                    beamng_mat_ctx=mat_ctx,
                )
                if ok:
                    any_ok = True
                    total_meshes += len(mesh_obs)
                    for ob in mesh_obs:
                        ob["beamng_source"] = f"{src_bname}:{m.path}"
                        if pbr_mode:
                            apply_paint_properties_to_object(ob, [])
                    groups.append((roots, mesh_obs))

            warnings.extend(mat_ctx.warnings)
            miss_warn = mat_ctx.format_missing_textures_warning()
            if miss_warn:
                warnings.append(miss_warn)

        if spread_out and len(groups) > 1:
            _spread_model_groups(context, groups)

        info = f"{src_bname}: imported {len(groups)} model(s), {total_meshes} mesh(es)"
        return any_ok, info, warnings, errors

    # ---- Mode 2: Vehicle configuration import (CONFIG or CONFIG_PLUS_HIDDEN) ----
    assert ce.pc is not None
    common_src: VehicleSource | None = None
    if use_common:
        if src.common_path:
            common_src = load_vehicle_source(src.common_path, index_dae_nodes=not cdae_mode)
            if cdae_mode:
                common_src.ensure_cdae_nodes_indexed()
        elif src_bname.lower() != "common.zip":
            warnings.append("Parts from common.zip are unavailable: configs will be incomplete")

    own_mesh_names = src.all_cdae_mesh_names() if cdae_mode else src.all_dae_mesh_names()
    common_mesh_names = (
        (common_src.all_cdae_mesh_names() if cdae_mode else common_src.all_dae_mesh_names())
        if common_src is not None
        else set()
    )
    common_parts = common_src.part_index.parts if common_src is not None else {}

    res = resolve_config(
        ce.pc,
        src.part_index.parts,
        common_parts,
        model_dir=ce.vehicle or None,
        own_meshes=own_mesh_names,
        common_meshes=common_mesh_names,
        other_zip_meshes=set(),
        fallback_on_missing_part=True,
    )

    # Check sibling zips for cross-vehicle meshes so they are reported as other_zip, not missing
    if res.missing_meshes:
        other_hits = _detect_other_zip_meshes(src, res.missing_meshes, cdae_mode=cdae_mode)
        if other_hits:
            res.other_zip_meshes = sorted(set(res.other_zip_meshes) | other_hits)
            res.missing_meshes = [m for m in res.missing_meshes if m not in other_hits]
            for rm in res.meshes:
                if rm.name in other_hits and rm.source_category == "missing":
                    rm.source_category = "other_zip"

    warnings.extend(res.warnings)

    # Group all resolved mesh instances by (source_category, mesh_name), keeping
    # primary instances separate from expression alternatives so repeated meshes
    # (e.g. left/right wheels, 4x tires, dual beacons) become linked duplicates.
    own_primary_insts: dict[str, list[ResolvedMesh]] = {}
    own_alt_insts: dict[str, list[ResolvedMesh]] = {}
    com_primary_insts: dict[str, list[ResolvedMesh]] = {}
    com_alt_insts: dict[str, list[ResolvedMesh]] = {}
    for rm in res.meshes:
        if rm.source_category == "own":
            bucket = own_alt_insts if rm.is_alternative else own_primary_insts
            bucket.setdefault(rm.name, []).append(rm)
        elif rm.source_category == "common":
            bucket = com_alt_insts if rm.is_alternative else com_primary_insts
            bucket.setdefault(rm.name, []).append(rm)

    # In CONFIG_PLUS_HIDDEN mode, keep unbound flexbody variants in Alternatives
    # instead of dropping them (matches BeamNG variant visibility).
    if beamng_parts_mode == "CONFIG_PLUS_HIDDEN" and res.skipped_unbound_meshes:
        for rm in res.skipped_unbound_meshes:
            if rm.source_category == "own" and rm.name not in own_primary_insts:
                own_alt_insts.setdefault(rm.name, []).append(rm)
            elif rm.source_category == "common" and rm.name not in com_primary_insts:
                com_alt_insts.setdefault(rm.name, []).append(rm)

    own_primary = set(own_primary_insts.keys())
    own_alt_expr = set(own_alt_insts.keys()) - own_primary
    com_primary = set(com_primary_insts.keys())
    com_alt_expr = set(com_alt_insts.keys()) - com_primary

    veh_name = ce.vehicle or os.path.splitext(src_bname)[0]
    root_coll = bpy.data.collections.new(f"{veh_name} [{ce.name}]")
    active_coll.children.link(root_coll)
    root_coll["beamng_vehicle"] = veh_name
    root_coll["beamng_config"] = ce.name
    root_coll["beamng_source_pc"] = ce.path
    root_coll["beamng_source_path"] = src.path
    root_coll["beamng_api_version"] = "1.8.0"
    if res.resolved_vars:
        try:
            root_coll["beamng_resolved_vars"] = json.dumps(res.resolved_vars, default=str)
        except Exception:
            pass
    if res.resolved_components:
        try:
            root_coll["beamng_resolved_components"] = json.dumps(res.resolved_components, default=str)
        except Exception:
            pass
    if res.nodes:
        root_coll[JBEAM_NODES_PROP] = serialize_jbeam_nodes(res.nodes)
        root_coll[JBEAM_NODE_COUNT_PROP] = len(res.nodes)
        if res.beams:
            root_coll[JBEAM_BEAMS_PROP] = serialize_jbeam_beams(res.nodes, res.beams)
            root_coll[JBEAM_BEAM_COUNT_PROP] = len(res.beams)
        clear_overlay_cache()

    sub_cache: dict[str, Any] = {}
    alt_sub_cache: dict[str, Any] = {}
    part_by_slot_path = {p.slot_path: p for p in res.parts}
    part_coll_cache: dict[tuple[str, str], Any] = {}

    def _get_needs_placement_coll():
        return _ensure_subcollection(root_coll, "Needs placement", sub_cache)

    def _tag_part_collection(coll, p_info, spath: str) -> None:
        coll["beamng_slot_path"] = spath
        coll["beamng_part_name"] = p_info.name if p_info is not None else ""
        coll["beamng_source_jbeam"] = p_info.file if p_info is not None else ""
        coll["beamng_source_pc"] = ce.path
        coll["beamng_config"] = ce.name
        if p_info is not None and any(abs(c) > 1e-6 for c in p_info.node_offset):
            coll["beamng_node_offset"] = list(p_info.node_offset)
        if p_info is not None and p_info.node_transforms:
            coll["beamng_node_transforms"] = json.dumps(p_info.node_transforms, sort_keys=True)
        if p_info is not None and p_info.slot_vars:
            try:
                coll["beamng_slot_vars"] = json.dumps(p_info.slot_vars, sort_keys=True, default=str)
            except Exception:
                pass

    def _get_part_collection(slot_path: str, *, under_needs_placement: bool = False):
        """Return (and lazily create) a per-part collection nested by slot path under root_coll."""
        bucket = "np" if under_needs_placement else "main"
        base_root = _get_needs_placement_coll() if under_needs_placement else root_coll
        key = (bucket, slot_path or "/")
        cached = part_coll_cache.get(key)
        if cached is not None:
            return cached

        # Build chain of ancestor slot paths: "/", "/slotA/", "/slotA/slotB/", ...
        segs = [s for s in (slot_path or "/").split("/") if s]
        parent_c = base_root
        cur_path = "/"
        for depth_i in range(len(segs) + 1):
            if depth_i > 0:
                cur_path = f"{cur_path}{segs[depth_i - 1]}/"
            ck = (bucket, cur_path)
            existing = part_coll_cache.get(ck)
            if existing is not None:
                parent_c = existing
                continue
            p_info = part_by_slot_path.get(cur_path)
            if depth_i == 0 and not segs:
                cname = p_info.name if p_info is not None else (veh_name or "main")
            elif p_info is not None:
                cname = p_info.name
            else:
                cname = segs[depth_i - 1]
            c = bpy.data.collections.new(cname)
            parent_c.children.link(c)
            _tag_part_collection(c, p_info, cur_path)
            part_coll_cache[ck] = c
            parent_c = c
        return parent_c

    def _get_alternatives_coll():
        c = _ensure_subcollection(root_coll, "Alternatives", sub_cache)
        _set_collection_excluded(context, c, True)
        return c

    def _get_alt_slot_coll(slot_desc: str):
        parent = _get_alternatives_coll()
        cname = slot_desc or "Other"
        c = _ensure_subcollection(parent, cname, alt_sub_cache)
        _set_collection_excluded(context, c, True)
        return c

    def _get_unreferenced_coll():
        c = _ensure_subcollection(root_coll, "Unreferenced", sub_cache)
        _set_collection_excluded(context, c, True)
        return c

    def _tag_object(
        ob, rm: ResolvedMesh | None, source_str: str, fallback_part: str = "", dae_name: str = ""
    ) -> None:
        ob["beamng_part"] = rm.part_name if rm else fallback_part
        ob["beamng_slot_path"] = rm.slot_path if rm else ""
        ob["beamng_config"] = ce.name
        ob["beamng_source"] = source_str
        if dae_name:
            ob["beamng_dae_name"] = dae_name
        elif rm and rm.name:
            ob["beamng_dae_name"] = rm.name
        if rm and rm.kind:
            ob["beamng_kind"] = rm.kind
        if rm and rm.groups:
            ob["beamng_groups"] = json.dumps(list(rm.groups))
        if rm and any(abs(c) > 1e-6 for c in rm.node_offset):
            ob["beamng_node_offset"] = list(rm.node_offset)
        if rm and (rm.needs_placement or rm.evaluated_modifiers or rm.modifiers):
            mods_payload = rm.evaluated_modifiers or rm.modifiers
            ob["beamng_modifiers"] = json.dumps(mods_payload, sort_keys=True)
        if rm and rm.has_placement_transform and (rm.kind == "flex" or (PLACE_PROPS and rm.kind == "prop")):
            ob["beamng_placed"] = True

    def _place_resolved_instances(
        orig_obs: list,
        instances: list[ResolvedMesh],
        src_tag: str,
        mat_ctx_cur: BeamngMaterialContext,
        *,
        dae_dir: str = "",
        pbr_active: bool = False,
        paints_list: list | None = None,
    ) -> list:
        """Place 1..N ResolvedMesh instances from imported template object(s) using linked duplicates."""
        if not orig_obs or not instances:
            return []
        # Snapshot world matrices, names, and pre-override object material slots before mutating instance 0
        orig_worlds = [ob.matrix_world.copy() for ob in orig_obs]
        orig_names = [ob.name for ob in orig_obs]
        orig_slot_snapshots = [[(s.link, s.material) for s in ob.material_slots] for ob in orig_obs]
        is_multi = len(instances) > 1
        created_dups: list = []
        for inst_idx, rm in enumerate(instances):
            is_placed_prop = (
                PLACE_PROPS
                and rm.kind == "prop"
                and rm.has_placement_transform
                and rm.prop_rot_mat3 is not None
            )
            if rm.is_alternative:
                dst_coll = _get_alternatives_coll()
            elif rm.kind == "prop" and not is_placed_prop:
                # Props whose idRef/idX/idY ref nodes are missing stay grouped under Needs placement
                dst_coll = _get_part_collection(rm.slot_path, under_needs_placement=True)
            else:
                dst_coll = _get_part_collection(rm.slot_path, under_needs_placement=False)

            flex_mat = (
                _build_flexbody_matrix(rm, warnings) if (rm.kind == "flex" and rm.has_placement_transform) else None
            )
            side_tag = _infer_instance_side_tag(rm, instances) if is_multi else ""

            for ob_idx, orig_ob in enumerate(orig_obs):
                true_dae_nm = rm.name or orig_names[ob_idx]
                desired_name = f"{true_dae_nm} [{side_tag}]" if side_tag else true_dae_nm
                if inst_idx == 0:
                    ob = orig_ob
                    if side_tag:
                        ob.name = desired_name
                    _move_object_to_collection(ob, dst_coll)
                else:
                    ob = _create_linked_duplicate(
                        orig_ob, dst_coll, orig_slot_snapshots[ob_idx], obj_name=desired_name
                    )
                    created_dups.append(ob)
                    if pbr_active:
                        apply_paint_properties_to_object(ob, paints_list or [])

                if flex_mat is not None:
                    if ob.parent is not None:
                        ob.parent = None
                    placed_mat = _apply_flexbody_to_orig(flex_mat, orig_worlds[ob_idx])
                    ob.matrix_world = placed_mat
                    ob[ORIG_MATRIX_PROP] = matrix_to_flat16(orig_worlds[ob_idx])
                    ob[PLACED_MATRIX_PROP] = matrix_to_flat16(placed_mat)
                    ob[AT_ORIGIN_PROP] = False
                elif is_placed_prop:
                    prop_mat = _build_prop_placed_matrix(rm, orig_worlds[ob_idx], warnings)
                    if prop_mat is not None:
                        if ob.parent is not None:
                            ob.parent = None
                        ob.matrix_world = prop_mat
                        ob[ORIG_MATRIX_PROP] = matrix_to_flat16(orig_worlds[ob_idx])
                        ob[PLACED_MATRIX_PROP] = matrix_to_flat16(prop_mat)
                        ob[AT_ORIGIN_PROP] = False
                    else:
                        if inst_idx > 0:
                            ob.matrix_world = orig_worlds[ob_idx]
                        ob[ORIG_MATRIX_PROP] = matrix_to_flat16(orig_worlds[ob_idx])
                else:
                    if inst_idx > 0:
                        ob.matrix_world = orig_worlds[ob_idx]
                    ob[ORIG_MATRIX_PROP] = matrix_to_flat16(orig_worlds[ob_idx])

                if rm.material_overrides:
                    _apply_material_overrides(ob, rm.material_overrides, mat_ctx_cur, dae_dir=dae_dir)

                _tag_object(ob, rm, src_tag, dae_name=true_dae_nm)
        return created_dups

    # Determine which own model files to import
    own_file_map = (
        src.cdae_files_for_meshes(own_primary | own_alt_expr)
        if cdae_mode
        else src.dae_files_for_meshes(own_primary | own_alt_expr)
    )
    if explicit_models:
        want_ci = {p.replace("\\", "/").lstrip("/").lower() for p in explicit_models}
        own_models_to_import = [m for m in models_list if m.path.lower() in want_ci]
        if not own_models_to_import:
            active_coll.children.unlink(root_coll)
            bpy.data.collections.remove(root_coll)
            errors.append(f"None of the selected models were found in '{src_bname}'")
            return False, "", warnings, errors
    elif beamng_parts_mode == "CONFIG_PLUS_HIDDEN":
        own_models_to_import = list(models_list)
    else:
        own_models_to_import = [m for m in models_list if m.path in own_file_map]

    part_slot_lookup = _build_part_mesh_slot_lookup(src) if beamng_parts_mode == "CONFIG_PLUS_HIDDEN" else {}

    imported_own_names: set[str] = set()
    imported_common_names: set[str] = set()
    groups_for_spread: list[tuple[list, list]] = []
    priority_warnings: list[str] = []

    pbr_mode = beamng_materials == "PBR"
    pc_paints = list(ce.pc.paints) if ce.pc is not None else []
    glass_fallbacks: list[str] = []

    available_skins = collect_available_skins(src.part_index.parts, common_parts)
    active_skins = dict(res.active_skins)
    sk_ovr = beamng_skin.strip() if isinstance(beamng_skin, str) else ""
    if sk_ovr in (SKIN_NONE_ID, "NONE"):
        active_skins.pop("skin", None)
    elif sk_ovr and sk_ovr != _SKIN_FROM_CONFIG_ID:
        active_skins["skin"] = sk_ovr

    root_coll["beamng_active_skins"] = json.dumps(active_skins, sort_keys=True)
    root_coll["beamng_available_skins"] = json.dumps(available_skins, sort_keys=True)
    root_coll["beamng_use_common"] = bool(use_common)
    root_coll["beamng_materials_mode"] = beamng_materials
    root_coll["beamng_lights_mode"] = beamng_lights

    with BeamngMaterialContext(
        src,
        common_src,
        pbr_mode=pbr_mode,
        rename_uvs=pbr_mode,
        lights_mode=beamng_lights,
        resolved_part_names=[p.name for p in res.parts],
        resolved_vars=res.resolved_vars,
        resolved_components=res.resolved_components,
        active_skins=active_skins,
    ) as mat_ctx:
        default_paint_names = (
            res.skin_default_colors
            if (any(res.skin_default_colors) and active_skins.get("skin") == res.active_skins.get("skin"))
            else ce.default_paint_names
        )
        if not any(default_paint_names):
            default_paint_names = ce.default_paint_names
        if pbr_mode and not pc_paints and any(default_paint_names):
            vinfo_obj = src.vehicles.get(ce.vehicle) if ce.vehicle else None
            pc_paints = mat_ctx.resolve_default_paints(
                default_paint_names,
                vehicle_info_paints=vinfo_obj.info_paints if vinfo_obj is not None else None,
            )
        root_coll["beamng_paints"] = json.dumps(
            [
                [
                    round(p.base_color_srgb[0], 5),
                    round(p.base_color_srgb[1], 5),
                    round(p.base_color_srgb[2], 5),
                    round(p.metallic, 4),
                    round(p.roughness, 4),
                    round(p.clearcoat, 4),
                    round(p.clearcoat_roughness, 4),
                ]
                for p in pc_paints[:3]
            ]
        )
        for m in own_models_to_import:
            want_here = own_file_map.get(m.path, set()) - imported_own_names
            if beamng_parts_mode == "CONFIG":
                if not want_here:
                    continue
                nf: set[str] | None = want_here
            else:
                nf = None
            model_stem = os.path.splitext(m.path.rsplit("/", 1)[-1])[0] or veh_name
            model_coll = _ensure_subcollection(root_coll, model_stem, sub_cache)

            err_before = len(errors)
            ok, mesh_obs, by_node, roots = _import_single_model_from_source(
                context,
                src,
                m.path,
                model_coll,
                cdae_mode=cdae_mode,
                node_filter=nf,
                base_dae_settings=base_dae_settings,
                base_cdae_settings=base_cdae_settings,
                warnings_out=warnings,
                errors_out=errors,
                beamng_mat_ctx=mat_ctx,
            )
            if not ok:
                reason = errors[err_before] if len(errors) > err_before else "import failed"
                n_want = len(want_here)
                priority_warnings.append(
                    f"Could not import {m.path} ({n_want} mesh(es)): {reason}"
                )
                if len(model_coll.objects) == 0 and len(model_coll.children) == 0:
                    root_coll.children.unlink(model_coll)
                    bpy.data.collections.remove(model_coll)
                    sub_cache.pop(model_stem, None)
                continue
            if pbr_mode:
                for ob in mesh_obs:
                    apply_paint_properties_to_object(ob, pc_paints)
            context.view_layer.update()
            model_roots = list(roots)
            model_all_obs = list(mesh_obs)
            m_dae_dir = m.path.rsplit("/", 1)[0] if "/" in m.path else ""

            for node_nm, obs in by_node.items():
                insts = own_primary_insts.get(node_nm) or own_alt_insts.get(node_nm)
                src_tag = f"{src_bname}:{m.path}"
                if insts:
                    imported_own_names.add(node_nm)
                    dups = _place_resolved_instances(
                        obs,
                        insts,
                        src_tag,
                        mat_ctx,
                        dae_dir=m_dae_dir,
                        pbr_active=pbr_mode,
                        paints_list=pc_paints,
                    )
                    if dups:
                        model_roots.extend(dups)
                        model_all_obs.extend(dups)
                elif beamng_parts_mode == "CONFIG_PLUS_HIDDEN":
                    slot_info = part_slot_lookup.get(node_nm)
                    for ob in obs:
                        if slot_info is not None:
                            p_nm, s_desc = slot_info
                            _tag_object(ob, None, src_tag, fallback_part=p_nm)
                            _move_object_to_collection(ob, _get_alt_slot_coll(s_desc))
                        else:
                            _tag_object(ob, None, src_tag, fallback_part="")
                            _move_object_to_collection(ob, _get_unreferenced_coll())
                else:
                    for ob in obs:
                        _tag_object(ob, None, src_tag)
            groups_for_spread.append((model_roots, model_all_obs))

            # Prune leftover childless wrapper Empties (e.g. base00/start01) whose meshes were placed
            for ob in list(model_coll.objects):
                if ob.type == "EMPTY" and len(ob.children) == 0 and "beamng_part" not in ob:
                    model_coll.objects.unlink(ob)
                    if ob.users == 0:
                        bpy.data.objects.remove(ob)

            # Remove empty model sub-collection once meshes are filed into part collections
            if len(model_coll.objects) == 0 and len(model_coll.children) == 0:
                root_coll.children.unlink(model_coll)
                bpy.data.collections.remove(model_coll)
                sub_cache.pop(model_stem, None)

        # Import common.zip meshes referenced by the config (1.7 places flexbodies; 1.8 places props)
        if common_src is not None and (com_primary or com_alt_expr):
            com_file_map = (
                common_src.cdae_files_for_meshes(com_primary | com_alt_expr)
                if cdae_mode
                else common_src.dae_files_for_meshes(com_primary | com_alt_expr)
            )
            com_bname = os.path.basename(common_src.path)
            for com_entry in sorted(com_file_map.keys()):
                want_here = com_file_map[com_entry] - imported_common_names
                if not want_here:
                    continue
                tmp_coll = bpy.data.collections.new("_beamng_common_tmp")
                root_coll.children.link(tmp_coll)
                err_before = len(errors)
                ok, mesh_obs, by_node, roots = _import_single_model_from_source(
                    context,
                    common_src,
                    com_entry,
                    tmp_coll,
                    cdae_mode=cdae_mode,
                    node_filter=want_here,
                    base_dae_settings=base_dae_settings,
                    base_cdae_settings=base_cdae_settings,
                    warnings_out=warnings,
                    errors_out=errors,
                    beamng_mat_ctx=mat_ctx,
                )
                if not ok:
                    reason = errors[err_before] if len(errors) > err_before else "import failed"
                    priority_warnings.append(
                        f"Could not import {com_entry} ({len(want_here)} mesh(es)): {reason}"
                    )
                    if len(tmp_coll.objects) == 0 and len(tmp_coll.children) == 0:
                        root_coll.children.unlink(tmp_coll)
                        bpy.data.collections.remove(tmp_coll)
                    continue
                if pbr_mode:
                    for ob in mesh_obs:
                        apply_paint_properties_to_object(ob, pc_paints)
                context.view_layer.update()
                com_dae_dir = com_entry.rsplit("/", 1)[0] if "/" in com_entry else ""
                for node_nm, obs in by_node.items():
                    insts = com_primary_insts.get(node_nm) or com_alt_insts.get(node_nm)
                    src_tag = f"{com_bname}:{com_entry}"
                    if insts:
                        imported_common_names.add(node_nm)
                        _place_resolved_instances(
                            obs,
                            insts,
                            src_tag,
                            mat_ctx,
                            dae_dir=com_dae_dir,
                            pbr_active=pbr_mode,
                            paints_list=pc_paints,
                        )
                    else:
                        np_coll = _get_needs_placement_coll()
                        for ob in obs:
                            _tag_object(ob, None, src_tag)
                            _move_object_to_collection(ob, np_coll)
                # Remove childless wrapper Empties and temporary staging collection
                for ob in list(tmp_coll.objects):
                    if ob.type == "EMPTY" and len(ob.children) == 0 and "beamng_part" not in ob:
                        tmp_coll.objects.unlink(ob)
                        if ob.users == 0:
                            bpy.data.objects.remove(ob)
                if len(tmp_coll.objects) == 0 and len(tmp_coll.children) == 0:
                    root_coll.children.unlink(tmp_coll)
                    bpy.data.collections.remove(tmp_coll)
                else:
                    np_coll = _get_needs_placement_coll()
                    for ob in list(tmp_coll.objects):
                        _move_object_to_collection(ob, np_coll)
                    root_coll.children.unlink(tmp_coll)
                    bpy.data.collections.remove(tmp_coll)

        warnings.extend(mat_ctx.warnings)
        miss_warn = mat_ctx.format_missing_textures_warning()
        if miss_warn:
            warnings.append(miss_warn)
        glass_fallbacks = list(mat_ctx.glass_fallback_materials)

    if spread_out and len(groups_for_spread) > 1:
        _spread_model_groups(context, groups_for_spread)

    # Compare expected primary meshes against objects actually created (#55)
    expected_primary = set(com_primary)
    unticked_skipped: list[tuple[str, list[str], list[str]]] = []
    if explicit_models:
        selected_paths_set = {m.path for m in own_models_to_import}
        for path_k, mnames in own_file_map.items():
            if path_k in selected_paths_set:
                expected_primary.update(mnames & own_primary)
        unticked_skipped = _collect_unticked_skipped(
            own_primary, own_file_map, selected_paths_set, own_primary_insts
        )
        if unticked_skipped:
            ut_base_counts: dict[str, int] = {}
            for p, _ms, _lb in unticked_skipped:
                bk = os.path.basename(p).lower()
                ut_base_counts[bk] = ut_base_counts.get(bk, 0) + 1
            for p, ms, lbs in unticked_skipped:
                show_full = ut_base_counts.get(os.path.basename(p).lower(), 0) > 1
                priority_warnings.append(_format_unticked_entry(p, ms, lbs, show_full_path=show_full))
    else:
        expected_primary.update(own_primary)
    unloaded_primary = sorted(expected_primary - (imported_own_names | imported_common_names))
    if unloaded_primary and not priority_warnings:
        preview = ", ".join(unloaded_primary[:5])
        if len(unloaded_primary) > 5:
            preview += f", ... (+{len(unloaded_primary) - 5} more)"
        priority_warnings.append(
            f"{len(unloaded_primary)} resolved mesh(es) failed to load: {preview}"
        )

    # Put load failures first and collapse repeated identical warning lines (#55)
    warnings = _collapse_warnings(warnings, priority_warnings)

    total_imp = len(imported_own_names) + len(imported_common_names)
    if total_imp == 0 and len(root_coll.objects) == 0 and len(root_coll.children) == 0:
        active_coll.children.unlink(root_coll)
        bpy.data.collections.remove(root_coll)
        errors.append(f"{veh_name} {ce.name}: no matching meshes found in selected model(s)")
        return False, "", warnings, errors

    lights_created = _create_beamng_light_objects(root_coll, res.lights) if beamng_import_lights else 0

    sync_skin_ui_from_collection(context.scene, root_coll)

    _write_report_text_block(
        veh_name,
        ce.name,
        src,
        res,
        len(imported_own_names),
        len(imported_common_names),
        warnings,
        glass_fallbacks=glass_fallbacks,
        unticked_skipped=unticked_skipped,
        own_primary_insts=own_primary_insts,
    )

    total_missing = len(res.missing_meshes) + len(unloaded_primary)
    summary = (
        f"{veh_name} {ce.name}: {len(res.parts)} parts, {total_imp} meshes "
        f"({len(imported_own_names)} {src_bname}, {len(imported_common_names)} common.zip), "
        f"{total_missing} missing"
    )
    if unticked_skipped:
        if len(unticked_skipped) == 1:
            p0, ms0, lbs0 = unticked_skipped[0]
            summary += f", {_format_unticked_entry(p0, ms0, lbs0)}"
        else:
            total_ut = sum(len(ms) for _p, ms, _lb in unticked_skipped)
            ut_base_counts_s: dict[str, int] = {}
            for p, _ms, _lb in unticked_skipped:
                bk = os.path.basename(p).lower()
                ut_base_counts_s[bk] = ut_base_counts_s.get(bk, 0) + 1
            fnames = [
                p if ut_base_counts_s.get(os.path.basename(p).lower(), 0) > 1 else os.path.basename(p)
                for p, _ms, _lb in unticked_skipped
            ]
            noun = "mesh" if total_ut == 1 else "meshes"
            summary += f", {total_ut} {noun} skipped: {', '.join(fnames)} unticked"
    if lights_created:
        summary += f", {lights_created} light(s)"
    if res.skipped_unbound_meshes:
        if beamng_parts_mode == "CONFIG_PLUS_HIDDEN":
            summary += f", {len(res.skipped_unbound_meshes)} unbound flexbodies in Alternatives"
        else:
            summary += f", {len(res.skipped_unbound_meshes)} flexbodies skipped: no nodes in their groups"
    if res.other_zip_meshes:
        summary += f", {len(res.other_zip_meshes)} in other vehicle zip(s)"
    return True, summary, warnings, errors


# ---------------------------------------------------------------------------
# Picker UI PropertyGroup, UIList, and Operators
# ---------------------------------------------------------------------------

class BeamNGModelItem(bpy.types.PropertyGroup):
    path: StringProperty(name="Path")
    display_name: StringProperty(name="Model")
    size_label: StringProperty(name="Size")
    status_label: StringProperty(name="Status")
    selected: BoolProperty(name="Import", default=True)
    used_by_config: BoolProperty(name="Used", default=False)


class COLLADA_UL_beamng_models(bpy.types.UIList):
    bl_idname = "COLLADA_UL_beamng_models"

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "selected", text="")
        row.label(text=item.display_name)
        sub = row.row(align=True)
        sub.alignment = "RIGHT"
        if item.status_label:
            sub.label(text=item.status_label)
        sub.label(text=item.size_label)

    def filter_items(self, context, data, propname):
        items = getattr(data, propname)
        flt = getattr(data, "model_filter", "").strip().lower()
        flags = []
        for it in items:
            if not flt or flt in it.path.lower() or flt in it.display_name.lower():
                flags.append(self.bitflag_filter_item)
            else:
                flags.append(0)
        return flags, []


def _format_size(size_bytes: int) -> str:
    if size_bytes >= 1_000_000:
        return f"{size_bytes / 1_000_000:.1f} MB"
    if size_bytes >= 1_000:
        return f"{size_bytes / 1_000:.0f} KB"
    return f"{size_bytes} B"


def _get_vehicle_items(self, context):
    global _ENUM_VEHICLES_CACHE
    items: list[tuple[str, str, str]] = []
    if self.filepath and os.path.exists(self.filepath):
        src = load_vehicle_source(self.filepath, index_dae_nodes=False)
        for vname in sorted(src.vehicles.keys(), key=str.lower):
            items.append((vname, vname, f"Vehicle '{vname}'"))
    if not items:
        items.append(("__NONE__", "(none)", "No BeamNG vehicle folder detected"))
    _ENUM_VEHICLES_CACHE = items
    return _ENUM_VEHICLES_CACHE


def _get_config_items(self, context):
    global _ENUM_CONFIGS_CACHE
    items: list[tuple[str, str, str]] = [
        (_NO_CONFIG_ID, "(all parts, no config)", "Import selected models without filtering by a .pc config"),
    ]
    if self.filepath and os.path.exists(self.filepath):
        src = load_vehicle_source(self.filepath, index_dae_nodes=False)
        vinfo = src.vehicles.get(self.vehicle_name)
        configs = vinfo.configs if vinfo is not None else src.all_configs
        for ce in configs:
            tip = ce.config_type if ce.config_type else ce.path
            items.append((ce.path, ce.name, tip))
    _ENUM_CONFIGS_CACHE = items
    return _ENUM_CONFIGS_CACHE


def _get_skin_items(self, context):
    global _ENUM_SKINS_CACHE
    items: list[tuple[str, str, str]] = [
        (_SKIN_FROM_CONFIG_ID, "(From config)", "Use whatever livery skin the selected .pc config specifies"),
        (SKIN_NONE_ID, "Normal Color (No Skin)", "Import base paint with no livery skin"),
    ]
    if self.filepath and os.path.exists(self.filepath):
        src = load_vehicle_source(self.filepath, index_dae_nodes=False)
        avail = collect_available_skins(src.part_index.parts)
        for val, lbl, pname in avail.get("skin", ()):
            items.append((val, lbl, f"{pname} (.skin.{val})"))
    _ENUM_SKINS_CACHE = items
    return _ENUM_SKINS_CACHE


def _update_model_ticks_for_config(op) -> None:
    if not op.filepath or not os.path.exists(op.filepath):
        return
    cdae_mode = bool(op.cdae_mode)
    src = load_vehicle_source(op.filepath, index_dae_nodes=not cdae_mode)
    if cdae_mode:
        src.ensure_cdae_nodes_indexed()

    if op.config_path == _NO_CONFIG_ID or op.parts_mode == "ALL":
        for item in op.models:
            item.used_by_config = False
            item.status_label = ""
        return

    ce = _find_config_entry(src, op.config_path)
    if ce is None or ce.pc is None:
        return

    common_src = None
    if op.use_common and src.common_path:
        common_src = load_vehicle_source(src.common_path, index_dae_nodes=False)
    common_parts = common_src.part_index.parts if common_src is not None else {}
    own_names = src.all_cdae_mesh_names() if cdae_mode else src.all_dae_mesh_names()
    res = resolve_config(
        ce.pc,
        src.part_index.parts,
        common_parts,
        model_dir=ce.vehicle or None,
        own_meshes=own_names,
        common_meshes=set(),
        other_zip_meshes=set(),
    )
    used_names = {m.name for m in res.meshes if m.source_category == "own"}
    used_files = (
        set(src.cdae_files_for_meshes(used_names).keys())
        if cdae_mode
        else set(src.dae_files_for_meshes(used_names).keys())
    )
    for item in op.models:
        used = item.path in used_files
        item.used_by_config = used
        item.selected = used or op.parts_mode == "CONFIG_PLUS_HIDDEN"
        item.status_label = "(used by config)" if used else "(not used)"


def _on_vehicle_changed(self, context):
    global _SUPPRESS_PICKER_UPDATES
    if _SUPPRESS_PICKER_UPDATES or not self.filepath or not os.path.exists(self.filepath):
        return
    src = load_vehicle_source(self.filepath, index_dae_nodes=False)
    default_ce = src.default_config_for_vehicle(self.vehicle_name)
    _SUPPRESS_PICKER_UPDATES = True
    try:
        self.config_path = default_ce.path if default_ce is not None else _NO_CONFIG_ID
    finally:
        _SUPPRESS_PICKER_UPDATES = False
    _update_model_ticks_for_config(self)


def _on_config_or_mode_changed(self, context):
    if _SUPPRESS_PICKER_UPDATES:
        return
    _update_model_ticks_for_config(self)


class WM_OT_collada_beamng_select_models(bpy.types.Operator):
    """Select or deselect all visible models in the BeamNG archive picker"""

    bl_idname = "wm.collada_beamng_select_models"
    bl_label = "Select Models"
    bl_options = {"INTERNAL"}

    select_all: BoolProperty(default=True)

    def execute(self, context):
        global _ACTIVE_PICKER_OP
        op = _ACTIVE_PICKER_OP
        if op is not None:
            try:
                flt = op.model_filter.strip().lower()
                for it in op.models:
                    if not flt or flt in it.path.lower() or flt in it.display_name.lower():
                        it.selected = self.select_all
            except ReferenceError:
                _ACTIVE_PICKER_OP = None
        return {"FINISHED"}


_ACTIVE_PICKER_OP: Any = None
_SUPPRESS_PICKER_UPDATES: bool = False


class WM_OT_collada_beamng_picker(bpy.types.Operator):
    """Choose BeamNG vehicle configuration and models to import from an archive or folder (experimental)"""

    bl_idname = "wm.collada_beamng_picker"
    bl_label = "Import BeamNG Archive [Experimental]"
    bl_options = {"UNDO", "INTERNAL"}

    filepath: StringProperty(options={"HIDDEN"})
    cdae_mode: BoolProperty(default=False, options={"HIDDEN"})

    # Forwarded base import settings
    import_units: BoolProperty(default=False, options={"HIDDEN"})
    custom_normals: BoolProperty(default=True, options={"HIDDEN"})
    fast_exact_normals: BoolProperty(default=False, options={"HIDDEN"})
    sharp_edges_from_normals: BoolProperty(default=False, options={"HIDDEN"})
    sharp_angle_threshold: bpy.props.FloatProperty(default=math.radians(1.0), options={"HIDDEN"})
    double_sided_faces: StringProperty(default="KEEP", options={"HIDDEN"})
    fix_orientation: BoolProperty(default=False, options={"HIDDEN"})
    find_chains: BoolProperty(default=False, options={"HIDDEN"})
    auto_connect: BoolProperty(default=False, options={"HIDDEN"})
    min_chain_length: IntProperty(default=0, min=0, options={"HIDDEN"})
    keep_bind_info: BoolProperty(default=False, options={"HIDDEN"})
    legacy_decomposed_order: BoolProperty(default=False, options={"HIDDEN"})
    cdae_lod_mode: StringProperty(default="HIGHEST", options={"HIDDEN"})
    cdae_import_collision: BoolProperty(default=False, options={"HIDDEN"})
    cdae_normals_mode: StringProperty(default="EXACT", options={"HIDDEN"})
    cdae_merge_distance: bpy.props.FloatProperty(default=1e-5, options={"HIDDEN"})

    vehicle_name: EnumProperty(
        name="Vehicle",
        items=_get_vehicle_items,
        update=_on_vehicle_changed,
    )
    config_path: EnumProperty(
        name="Config",
        items=_get_config_items,
        update=_on_config_or_mode_changed,
    )
    parts_mode: EnumProperty(
        name="Parts",
        items=(
            ("CONFIG", "Only this config", "Import only meshes used by the resolved config"),
            (
                "CONFIG_PLUS_HIDDEN",
                "Config + other parts hidden",
                "Import everything, putting non-config meshes into excluded Alternatives collections",
            ),
            ("ALL", "Everything", "Import all selected models without config filtering"),
        ),
        default="CONFIG",
        update=_on_config_or_mode_changed,
    )
    use_common: BoolProperty(
        name="Use parts from common.zip",
        description="Resolve slots and load shared meshes from sibling common.zip",
        default=True,
        update=_on_config_or_mode_changed,
    )
    model_filter: StringProperty(
        name="Filter",
        description="Filter models by path substring",
        default="",
    )
    spread_out: BoolProperty(
        name="Spread selected models out side by side",
        description="Lay out each imported model on a grid instead of stacking at the origin",
        default=False,
    )
    materials_mode: EnumProperty(
        name="BeamNG Materials",
        description="How to build BeamNG v1.5 materials from *.materials.json",
        items=(
            ("PBR", "Full PBR", "Build shared 'BeamNG v1.5 Material' PBR node group with paints, AO, normal, clearcoat, and glass"),
            ("BASE_COLOR", "Base color only", "Connect only the base color map (1.5.5 behaviour)"),
        ),
        default="PBR",
    )
    lights_mode: EnumProperty(
        name="Lights",
        description="Which jbeam glowMap material state to use for light placeholder materials",
        items=(
            ("OFF", "Off", "Use each glowMap's 'off' material"),
            ("ON", "On", "Use each glowMap's 'on' material (lit headlights/taillights)"),
        ),
        default="OFF",
    )
    skin_override: EnumProperty(
        name="Skin",
        description="Override the livery skin on import (can also be switched live afterwards in Shader Editor / Tool panel)",
        items=_get_skin_items,
    )
    beamng_import_lights: BoolProperty(
        name="Import Light Props",
        description="Create Blender Spot/Point lights for JBeam SPOTLIGHT/POINTLIGHT props",
        default=False,
    )
    models: CollectionProperty(type=BeamNGModelItem)
    active_model_index: IntProperty(default=0)
    common_status: StringProperty(default="", options={"HIDDEN"})

    def _load_saved_choices(self, context) -> dict[str, Any]:
        raw = getattr(context.scene, "collada_beamng_last_choices", "")
        if not raw:
            return {}
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data.get(os.path.basename(self.filepath).lower(), {})
        except Exception:
            pass
        return {}

    def _save_choices(self, context) -> None:
        raw = getattr(context.scene, "collada_beamng_last_choices", "")
        try:
            data = json.loads(raw) if raw else {}
            if not isinstance(data, dict):
                data = {}
        except Exception:
            data = {}
        data[os.path.basename(self.filepath).lower()] = {
            "vehicle_name": self.vehicle_name,
            "config_path": self.config_path,
            "parts_mode": self.parts_mode,
            "use_common": bool(self.use_common),
            "spread_out": bool(self.spread_out),
            "materials_mode": self.materials_mode,
            "lights_mode": self.lights_mode,
            "skin_override": self.skin_override,
            "selected_models": [it.path for it in self.models if it.selected],
        }
        try:
            context.scene.collada_beamng_last_choices = json.dumps(data)
        except Exception:
            pass

    def invoke(self, context, event):
        global _ACTIVE_PICKER_OP, _SUPPRESS_PICKER_UPDATES
        _ACTIVE_PICKER_OP = self

        cdae_mode = bool(self.cdae_mode)
        src = load_vehicle_source(self.filepath, index_dae_nodes=not cdae_mode)
        if cdae_mode:
            src.ensure_cdae_nodes_indexed()

        self.common_status = f"found: {src.common_path}" if src.common_path else "not found"

        # Populate CollectionProperty strictly in invoke() (spec 6.2)
        self.models.clear()
        model_entries: list[ModelFileEntry] = src.cdae_models if cdae_mode else src.dae_models
        prefix_strip = f"vehicles/{next(iter(src.vehicles))}/" if len(src.vehicles) == 1 else ""
        for entry in sorted(model_entries, key=lambda e: (e.folder.lower(), e.path.lower())):
            it = self.models.add()
            it.path = entry.path
            disp = entry.path
            if prefix_strip and disp.lower().startswith(prefix_strip.lower()):
                disp = disp[len(prefix_strip) :]
            it.display_name = disp
            it.size_label = _format_size(entry.size_bytes)
            it.selected = len(model_entries) <= 8  # Don't pre-tick all 183 models in common.zip

        saved = self._load_saved_choices(context)

        _SUPPRESS_PICKER_UPDATES = True
        try:
            veh_keys = sorted(src.vehicles.keys(), key=str.lower)
            if veh_keys:
                if saved.get("vehicle_name") in veh_keys:
                    self.vehicle_name = saved["vehicle_name"]
                else:
                    self.vehicle_name = veh_keys[0]

                default_ce = src.default_config_for_vehicle(self.vehicle_name)
                valid_cfgs = {_NO_CONFIG_ID} | {c.path for c in src.vehicles[self.vehicle_name].configs}
                if saved.get("config_path") in valid_cfgs:
                    self.config_path = saved["config_path"]
                elif default_ce is not None:
                    self.config_path = default_ce.path
                else:
                    self.config_path = _NO_CONFIG_ID
            else:
                self.vehicle_name = "__NONE__"
                self.config_path = _NO_CONFIG_ID

            if saved.get("parts_mode") in ("CONFIG", "CONFIG_PLUS_HIDDEN", "ALL"):
                self.parts_mode = saved["parts_mode"]
            else:
                self.parts_mode = "CONFIG" if self.config_path != _NO_CONFIG_ID else "ALL"

            if "use_common" in saved:
                self.use_common = bool(saved["use_common"])
            if "spread_out" in saved:
                self.spread_out = bool(saved["spread_out"])
            if saved.get("materials_mode") in ("PBR", "BASE_COLOR"):
                self.materials_mode = saved["materials_mode"]
            if saved.get("lights_mode") in ("OFF", "ON"):
                self.lights_mode = saved["lights_mode"]
            valid_skins = {it[0] for it in _get_skin_items(self, context)}
            if saved.get("skin_override") in valid_skins:
                self.skin_override = saved["skin_override"]
            else:
                self.skin_override = _SKIN_FROM_CONFIG_ID
        finally:
            _SUPPRESS_PICKER_UPDATES = False

        _update_model_ticks_for_config(self)
        if self.config_path == _NO_CONFIG_ID and isinstance(saved.get("selected_models"), list):
            sel_set = set(saved["selected_models"])
            for it in self.models:
                it.selected = it.path in sel_set

        return context.window_manager.invoke_props_dialog(self, width=540)

    def cancel(self, context):
        global _ACTIVE_PICKER_OP
        if _ACTIVE_PICKER_OP is self:
            _ACTIVE_PICKER_OP = None

    def draw(self, context):
        layout = self.layout
        bname = os.path.basename(self.filepath)
        layout.label(text=f"Import from {bname} [Experimental]", icon="FILE_ARCHIVE")

        if len(_ENUM_VEHICLES_CACHE) > 1:
            row = layout.row(align=True)
            row.prop(self, "vehicle_name")
            row.prop(self, "config_path")
        elif _ENUM_VEHICLES_CACHE and _ENUM_VEHICLES_CACHE[0][0] != "__NONE__":
            row = layout.row(align=True)
            row.label(text=f"Vehicle: {self.vehicle_name}")
            row.prop(self, "config_path")

        if self.config_path != _NO_CONFIG_ID:
            row = layout.row()
            row.prop(self, "parts_mode", expand=True)
            layout.label(
                text="Flexbodies and props are placed from jbeam",
                icon="INFO",
            )

        row = layout.row(align=True)
        row.prop(self, "use_common")
        row.label(text=f"({self.common_status})")

        box = layout.box()
        hdr = box.row(align=True)
        hdr.label(text=f"Models in archive ({len(self.models)})", icon="MESH_DATA")
        hdr.prop(self, "model_filter", text="", icon="VIEWZOOM")
        op_all = hdr.operator("wm.collada_beamng_select_models", text="All")
        op_all.select_all = True
        op_none = hdr.operator("wm.collada_beamng_select_models", text="None")
        op_none.select_all = False

        box.template_list(
            "COLLADA_UL_beamng_models",
            "",
            self,
            "models",
            self,
            "active_model_index",
            rows=min(max(len(self.models), 3), 10),
        )

        row = layout.row(align=True)
        row.prop(self, "materials_mode")
        row.prop(self, "lights_mode")
        layout.prop(self, "skin_override")
        row_opts = layout.row(align=True)
        row_opts.prop(self, "spread_out")
        row_opts.prop(self, "beamng_import_lights")

        unticked_warn = _picker_unticked_warning(self.models, self.config_path, self.parts_mode)
        if unticked_warn:
            warn_row = layout.row()
            warn_row.alert = True
            warn_row.label(text=unticked_warn, icon="ERROR")

    def execute(self, context):
        global _ACTIVE_PICKER_OP
        try:
            selected_list = [it.path for it in self.models if it.selected]
            if len(self.models) > 0 and not selected_list:
                self.report({"ERROR"}, "No models selected to import")
                return {"CANCELLED"}
            self._save_choices(context)
            selected_paths = ";".join(selected_list)

            base_dae = ImportSettings(
                filepath=self.filepath,
                import_units=self.import_units,
                custom_normals=self.custom_normals,
                fast_exact_normals=self.fast_exact_normals,
                sharp_edges_from_normals=self.sharp_edges_from_normals,
                sharp_angle_threshold=self.sharp_angle_threshold,
                double_sided_faces=self.double_sided_faces,
                fix_orientation=self.fix_orientation,
                find_chains=self.find_chains,
                auto_connect=self.auto_connect,
                min_chain_length=self.min_chain_length,
                keep_bind_info=self.keep_bind_info,
                legacy_decomposed_order=self.legacy_decomposed_order,
            )
            base_cdae = CdaeImportSettings(
                filepath=self.filepath,
                lod_mode=self.cdae_lod_mode,
                import_collision=self.cdae_import_collision,
                normals_mode=self.cdae_normals_mode,
                merge_distance=self.cdae_merge_distance,
                sharp_angle_threshold=self.sharp_angle_threshold,
                double_sided_faces=self.double_sided_faces,
            )

            ok, summary, warnings, errors = execute_beamng_import(
                context,
                filepath=self.filepath,
                cdae_mode=bool(self.cdae_mode),
                beamng_config="" if self.config_path == _NO_CONFIG_ID else self.config_path,
                beamng_parts_mode=self.parts_mode,
                archive_models=selected_paths,
                use_common=bool(self.use_common),
                spread_out=bool(self.spread_out),
                beamng_materials=self.materials_mode,
                beamng_lights=self.lights_mode,
                beamng_skin="" if self.skin_override == _SKIN_FROM_CONFIG_ID else self.skin_override,
                beamng_import_lights=bool(self.beamng_import_lights),
                base_dae_settings=base_dae,
                base_cdae_settings=base_cdae,
            )

            from ..collada_utils import report_capped

            report_capped(self, "WARNING", warnings)

            if ok:
                if summary:
                    self.report({"INFO"}, summary)
                return {"FINISHED"}
            report_capped(self, "ERROR", errors, fallback="BeamNG archive import failed")
            return {"CANCELLED"}
        finally:
            if _ACTIVE_PICKER_OP is self:
                _ACTIVE_PICKER_OP = None


class WM_OT_collada_beamng_import_part(bpy.types.Operator):
    """Public API: import a single BeamNG part into a tagged part collection"""

    bl_idname = "wm.collada_beamng_import_part"
    bl_label = "Import BeamNG Part"
    bl_options = {"UNDO"}

    filepath: StringProperty(name="Vehicle Archive or Folder", default="")
    part_name: StringProperty(name="Part Name", default="")
    slot_path: StringProperty(name="Slot Path", default="/")
    config_name: StringProperty(name="Config Name", default="")
    source_pc: StringProperty(name="Source .pc", default="")
    parent_collection: StringProperty(name="Parent Collection", default="")
    cdae_mode: BoolProperty(name="Use .cdae", default=False)
    use_common: BoolProperty(name="Use common.zip", default=True)
    beamng_materials: EnumProperty(
        name="BeamNG Materials",
        items=(("PBR", "Full PBR", ""), ("BASE_COLOR", "Base color only", "")),
        default="PBR",
    )
    beamng_lights: EnumProperty(
        name="Lights",
        items=(("OFF", "Off", ""), ("ON", "On", "")),
        default="OFF",
    )

    def execute(self, context):
        if not self.filepath or not os.path.exists(self.filepath):
            self.report({"ERROR"}, "Vehicle source path does not exist")
            return {"CANCELLED"}
        if not self.part_name:
            self.report({"ERROR"}, "No part_name specified")
            return {"CANCELLED"}

        cdae_mode = bool(self.cdae_mode)
        src = load_vehicle_source(self.filepath, index_dae_nodes=not cdae_mode)
        if cdae_mode:
            src.ensure_cdae_nodes_indexed()
        common_src = (
            load_vehicle_source(src.common_path, index_dae_nodes=not cdae_mode)
            if (self.use_common and src.common_path)
            else None
        )
        if common_src is not None and cdae_mode:
            common_src.ensure_cdae_nodes_indexed()

        part = src.part_index.parts.get(self.part_name)
        from_common = False
        if part is None and common_src is not None:
            part = common_src.part_index.parts.get(self.part_name)
            from_common = part is not None
        if part is None:
            self.report({"ERROR"}, f"Part '{self.part_name}' not found")
            return {"CANCELLED"}

        parent_coll = bpy.data.collections.get(self.parent_collection) if self.parent_collection else None
        if parent_coll is None:
            alc = context.view_layer.active_layer_collection
            parent_coll = alc.collection if alc is not None else context.scene.collection

        part_coll = bpy.data.collections.new(self.part_name)
        parent_coll.children.link(part_coll)
        part_coll["beamng_slot_path"] = self.slot_path or "/"
        part_coll["beamng_part_name"] = part.name
        part_coll["beamng_source_jbeam"] = part.file
        part_coll["beamng_source_pc"] = self.source_pc
        part_coll["beamng_config"] = self.config_name

        from .expr import eval_bool_expr, eval_mesh_expr
        from .resolve import (
            _eval_group_names,
            _eval_node_transform_opts,
            _evaluate_modifiers,
            _merge_node_transform_opts,
            _parse_material_overrides,
            apply_node_transforms_pure,
            dedup_part_slots,
            merge_part_components,
        )

        # Locate the ancestor vehicle root collection to inherit resolved vars & components
        def _find_vehicle_root(start_coll):
            if start_coll is None:
                return None
            if start_coll.get("beamng_vehicle"):
                return start_coll
            parent_map: dict[Any, Any] = {}
            stack = [context.scene.collection]
            while stack:
                cur = stack.pop()
                for ch in cur.children:
                    parent_map[ch] = cur
                    stack.append(ch)
            cur = start_coll
            while cur is not None:
                if cur.get("beamng_vehicle"):
                    return cur
                cur = parent_map.get(cur)
            return None

        veh_root = _find_vehicle_root(parent_coll)
        part_vars: dict[str, Any] = {}
        part_components: dict[str, Any] = {}
        if veh_root is not None:
            raw_rv = veh_root.get("beamng_resolved_vars")
            if isinstance(raw_rv, str) and raw_rv:
                try:
                    loaded_rv = json.loads(raw_rv)
                    if isinstance(loaded_rv, dict):
                        part_vars.update(loaded_rv)
                except Exception:
                    pass
            raw_rc = veh_root.get("beamng_resolved_components")
            if isinstance(raw_rc, str) and raw_rc:
                try:
                    loaded_rc = json.loads(raw_rc)
                    if isinstance(loaded_rc, dict):
                        part_components.update(loaded_rc)
                except Exception:
                    pass
        elif self.config_name:
            # Standalone import_part without an imported vehicle root: fall back to .pc vars if available
            ce_match = next((c for c in src.all_configs if c.name == self.config_name and c.pc is not None), None)
            if ce_match is not None and ce_match.pc is not None:
                part_vars.update(ce_match.pc.vars)

        # Apply part's own variable defaults without clobbering vehicle/.pc overrides
        for vd in part.variables:
            if vd.default is not None and vd.name not in part_vars:
                part_vars[vd.name] = vd.default
        if part.components:
            merge_part_components(part_components, part.components)

        # Inherit parent collection's slot-scoped variables and node transforms
        slot_vars_cur: dict[str, Any] = {}
        parent_sv_json = parent_coll.get("beamng_slot_vars") if parent_coll is not None else None
        if isinstance(parent_sv_json, str) and parent_sv_json:
            try:
                loaded_sv = json.loads(parent_sv_json)
                if isinstance(loaded_sv, dict):
                    slot_vars_cur.update(loaded_sv)
            except Exception:
                pass

        base_nt_opts: dict[str, Any] = {}
        parent_nt_json = parent_coll.get("beamng_node_transforms") if parent_coll is not None else None
        if isinstance(parent_nt_json, str) and parent_nt_json:
            try:
                parsed_nt = json.loads(parent_nt_json)
                if isinstance(parsed_nt, dict):
                    base_nt_opts = parsed_nt
            except Exception:
                base_nt_opts = {}
        if not base_nt_opts:
            parent_off_raw = parent_coll.get("beamng_node_offset") if parent_coll is not None else None
            if parent_off_raw is not None and len(parent_off_raw) >= 3:
                base_nt_opts["nodeOffset"] = {
                    "x": float(parent_off_raw[0]),
                    "y": float(parent_off_raw[1]),
                    "z": float(parent_off_raw[2]),
                }

        # Look up the parent part's slot definition for slot_path and merge its modifiers (nodeOffset/nodeMove/variables)
        segs = [s for s in (self.slot_path or "").split("/") if s]
        target_slot_name = segs[-1] if segs else ""
        parent_part_name = str(parent_coll.get("beamng_part_name") or "") if parent_coll is not None else ""
        if target_slot_name and parent_part_name:
            parent_part = src.part_index.parts.get(parent_part_name)
            if parent_part is None and common_src is not None:
                parent_part = common_src.part_index.parts.get(parent_part_name)
            if parent_part is not None:
                deduped_slots, _ = dedup_part_slots(parent_part.slots)
                for sdef in deduped_slots:
                    if sdef.name == target_slot_name and isinstance(sdef.modifiers, dict):
                        raw_sv = sdef.modifiers.get("variables")
                        if isinstance(raw_sv, dict) and raw_sv:
                            slot_vars_cur.update(raw_sv)
                        base_nt_opts = _merge_node_transform_opts(base_nt_opts, sdef.modifiers)
                        break

        if slot_vars_cur:
            part_vars.update(slot_vars_cur)
            try:
                part_coll["beamng_slot_vars"] = json.dumps(slot_vars_cur, sort_keys=True, default=str)
            except Exception:
                pass
        if base_nt_opts:
            try:
                part_coll["beamng_node_transforms"] = json.dumps(base_nt_opts, sort_keys=True)
            except Exception:
                pass

        known_meshes = (src.all_cdae_mesh_names() if cdae_mode else src.all_dae_mesh_names()) | (
            (common_src.all_cdae_mesh_names() if cdae_mode else common_src.all_dae_mesh_names())
            if common_src is not None
            else set()
        )

        # Resolve part-level meshes with placement transforms, linked duplicates, groups, $= exprs, and materialOverride
        part_mesh_insts: dict[str, list[ResolvedMesh]] = {}
        warnings: list[str] = []
        errors: list[str] = []
        if segs and not base_nt_opts and not parent_part_name:
            warnings.append(
                "No parent collection given: slot offsets from parent parts were not applied, "
                "the part may be misplaced."
            )
        # Build node lookup from vehicle root (for prop placement via idRef/idX/idY) plus this part's own nodes
        part_nodes_by_id: dict[str, ResolvedNode] = {}
        if veh_root is not None:
            raw_nodes = veh_root.get(JBEAM_NODES_PROP, "")
            if isinstance(raw_nodes, str) and raw_nodes:
                for nid, npos, npart in deserialize_jbeam_nodes(raw_nodes):
                    part_nodes_by_id[nid] = ResolvedNode(
                        id=nid, pos=npos, part_name=npart, slot_path=""
                    )
        p_nt_rots, p_nt_offs, p_nt_moves, _p_ign = _eval_node_transform_opts(
            base_nt_opts, part_vars, part_components, warnings
        )
        for ndef in part.nodes:
            if ndef.modifiers and "disable" in ndef.modifiers:
                if eval_bool_expr(ndef.modifiers.get("disable"), part_vars, part_components):
                    continue
            from .expr import eval_modifier_expr, resolve_jbeam_string

            nid = resolve_jbeam_string(ndef.id, part_vars, part_components) if ndef.id.startswith("$") else ndef.id
            if not nid:
                continue
            nx, _ = eval_modifier_expr(ndef.x, part_vars, part_components)
            ny, _ = eval_modifier_expr(ndef.y, part_vars, part_components)
            nz, _ = eval_modifier_expr(ndef.z, part_vars, part_components)
            if nx is None or ny is None or nz is None:
                continue
            if ndef.modifiers:
                merged_n = _merge_node_transform_opts(base_nt_opts, ndef.modifiers)
                n_rots, n_offs, n_moves, _ = _eval_node_transform_opts(
                    merged_n, part_vars, part_components, warnings
                )
            else:
                n_rots, n_offs, n_moves = p_nt_rots, p_nt_offs, p_nt_moves
            f_npos, _ = apply_node_transforms_pure(
                float(nx), float(ny), float(nz),
                node_rotates=n_rots, node_offsets=n_offs, node_moves=n_moves,
            )
            part_nodes_by_id[nid] = ResolvedNode(
                id=nid, pos=f_npos, part_name=part.name, slot_path=self.slot_path or "/"
            )

        for mref in part.meshes:
            if not mref.mesh:
                continue
            if isinstance(mref.modifiers, dict) and "disable" in mref.modifiers:
                if eval_bool_expr(mref.modifiers.get("disable"), part_vars, part_components):
                    continue
            eval_mods = _evaluate_modifiers(
                mref.modifiers, part_vars, part_components, warnings, mesh_name=mref.mesh, part_name=part.name
            )
            merged_nt = _merge_node_transform_opts(base_nt_opts, mref.modifiers) if mref.modifiers else base_nt_opts
            m_rots, m_offs, m_moves, _ign = _eval_node_transform_opts(
                merged_nt, part_vars, part_components, warnings
            )
            raw_pos = eval_mods.get("pos") if isinstance(eval_mods.get("pos"), dict) else None
            raw_rot = eval_mods.get("rot") if isinstance(eval_mods.get("rot"), dict) else None
            raw_scale = eval_mods.get("scale") if isinstance(eval_mods.get("scale"), dict) else None
            px0 = float(raw_pos.get("x", 0.0)) if raw_pos else 0.0
            py0 = float(raw_pos.get("y", 0.0)) if raw_pos else 0.0
            pz0 = float(raw_pos.get("z", 0.0)) if raw_pos else 0.0
            rx0 = float(raw_rot.get("x", 0.0)) if raw_rot else 0.0
            ry0 = float(raw_rot.get("y", 0.0)) if raw_rot else 0.0
            rz0 = float(raw_rot.get("z", 0.0)) if raw_rot else 0.0
            sx0 = float(raw_scale.get("x", 1.0)) if raw_scale else 1.0
            sy0 = float(raw_scale.get("y", 1.0)) if raw_scale else 1.0
            sz0 = float(raw_scale.get("z", 1.0)) if raw_scale else 1.0
            prop_rot_mat3: tuple[float, ...] | None = None
            prop_placement = None
            if mref.kind == "flex":
                f_pos, f_rot = apply_node_transforms_pure(
                    px0, py0, pz0, rx0, ry0, rz0,
                    node_rotates=m_rots, node_offsets=m_offs, node_moves=m_moves,
                )
                f_scale = (sx0, sy0, sz0)
                has_xf = (
                    any(abs(c) > 1e-6 for c in f_pos)
                    or any(abs(c) > 1e-6 for c in f_rot)
                    or any(abs(c - 1.0) > 1e-6 for c in f_scale)
                )
            elif mref.kind == "prop" and PLACE_PROPS:
                prop_placement = compute_prop_placement_pure(
                    mref.raw_row if isinstance(mref.raw_row, dict) else {},
                    mref.modifiers if isinstance(mref.modifiers, dict) else {},
                    part_nodes_by_id,
                    part_vars,
                    part_components,
                    node_rotates=m_rots,
                    node_offsets=m_offs,
                    node_moves=m_moves,
                    warnings=warnings,
                )
                if prop_placement is not None:
                    f_pos = prop_placement.pos
                    prop_rot_mat3 = prop_placement.rot_mat3
                    f_rot, f_scale, has_xf = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), True
                else:
                    f_pos, f_rot, f_scale, has_xf = (px0, py0, pz0), (rx0, ry0, rz0), (sx0, sy0, sz0), False
            else:
                f_pos, f_rot, f_scale, has_xf = (px0, py0, pz0), (rx0, ry0, rz0), (sx0, sy0, sz0), False

            mat_overrides = _parse_material_overrides(
                mref.modifiers.get("materialOverride") if isinstance(mref.modifiers, dict) else None,
                part_vars,
                part_components,
                warnings,
                mesh_name=mref.mesh,
                part_name=part.name,
            )
            raw_grps = mref.raw_row.get("[group]:") if isinstance(mref.raw_row, dict) else None
            m_groups = _eval_group_names(raw_grps, part_vars, part_components)

            if mref.is_expr:
                cands, is_multi, expr_warns = eval_mesh_expr(
                    mref.mesh, part_vars, part_components, known_meshes
                )
                warnings.extend(expr_warns)
                resolved_names = cands[:1] if (is_multi and cands) else cands
            else:
                resolved_names = [mref.mesh]

            for resolved_nm in resolved_names:
                rm_item = ResolvedMesh(
                    name=resolved_nm,
                    kind=mref.kind,
                    part_name=part.name,
                    slot_path=self.slot_path or "/",
                    slot_description="",
                    modifiers=mref.modifiers,
                    evaluated_modifiers=eval_mods,
                    placement_pos=f_pos,
                    placement_rot_deg=f_rot,
                    placement_scale=f_scale,
                    has_placement_transform=has_xf,
                    prop_rot_mat3=prop_rot_mat3,
                    prop_placement=prop_placement,
                    material_overrides=mat_overrides,
                    groups=m_groups,
                    from_expression=mref.is_expr,
                    raw_expression=mref.mesh if mref.is_expr else "",
                )
                part_mesh_insts.setdefault(resolved_nm, []).append(rm_item)

        mesh_names = set(part_mesh_insts.keys())
        if not mesh_names:
            return {"FINISHED"}

        pbr_mode = self.beamng_materials == "PBR"
        with BeamngMaterialContext(
            src,
            common_src,
            pbr_mode=pbr_mode,
            rename_uvs=pbr_mode,
            lights_mode=self.beamng_lights,
            resolved_part_names=[part.name],
        ) as mat_ctx:
            target_sources = [common_src, src] if from_common and common_src is not None else [src, common_src]
            imported_names: set[str] = set()
            for cur_src in target_sources:
                if cur_src is None:
                    continue
                rem = mesh_names - imported_names
                if not rem:
                    break
                fmap = cur_src.cdae_files_for_meshes(rem) if cdae_mode else cur_src.dae_files_for_meshes(rem)
                for entry_path, want in fmap.items():
                    ok, _obs, by_node, _roots = _import_single_model_from_source(
                        context,
                        cur_src,
                        entry_path,
                        part_coll,
                        cdae_mode=cdae_mode,
                        node_filter=want,
                        base_dae_settings=None,
                        base_cdae_settings=None,
                        warnings_out=warnings,
                        errors_out=errors,
                        beamng_mat_ctx=mat_ctx,
                    )
                    if ok:
                        if pbr_mode:
                            for ob in _obs:
                                apply_paint_properties_to_object(ob, [])
                        context.view_layer.update()
                        src_tag = f"{os.path.basename(cur_src.path)}:{entry_path}"
                        cur_dae_dir = entry_path.rsplit("/", 1)[0] if "/" in entry_path else ""
                        for nm, obs in by_node.items():
                            imported_names.add(nm)
                            insts = part_mesh_insts.get(nm) or []
                            if not insts:
                                for ob in obs:
                                    ob["beamng_part"] = part.name
                                    ob["beamng_slot_path"] = self.slot_path or "/"
                                    ob["beamng_config"] = self.config_name
                                    ob["beamng_source"] = src_tag
                                continue
                            orig_worlds = [ob.matrix_world.copy() for ob in obs]
                            orig_names = [ob.name for ob in obs]
                            orig_slot_snaps = [[(s.link, s.material) for s in ob.material_slots] for ob in obs]
                            is_multi_p = len(insts) > 1
                            for inst_idx, rm in enumerate(insts):
                                flex_mat = (
                                    _build_flexbody_matrix(rm, warnings)
                                    if (rm.kind == "flex" and rm.has_placement_transform)
                                    else None
                                )
                                is_placed_prop = (
                                    PLACE_PROPS
                                    and rm.kind == "prop"
                                    and rm.has_placement_transform
                                    and rm.prop_rot_mat3 is not None
                                )
                                side_tag = _infer_instance_side_tag(rm, insts) if is_multi_p else ""
                                for ob_idx, orig_ob in enumerate(obs):
                                    true_dae_nm = rm.name or nm or orig_names[ob_idx]
                                    desired_name = f"{true_dae_nm} [{side_tag}]" if side_tag else true_dae_nm
                                    if inst_idx == 0:
                                        ob = orig_ob
                                        if side_tag:
                                            ob.name = desired_name
                                    else:
                                        ob = _create_linked_duplicate(
                                            orig_ob, part_coll, orig_slot_snaps[ob_idx], obj_name=desired_name
                                        )
                                        if pbr_mode:
                                            apply_paint_properties_to_object(ob, [])
                                    if flex_mat is not None:
                                        if ob.parent is not None:
                                            ob.parent = None
                                        placed_mat = _apply_flexbody_to_orig(flex_mat, orig_worlds[ob_idx])
                                        ob.matrix_world = placed_mat
                                        ob[ORIG_MATRIX_PROP] = matrix_to_flat16(orig_worlds[ob_idx])
                                        ob[PLACED_MATRIX_PROP] = matrix_to_flat16(placed_mat)
                                        ob[AT_ORIGIN_PROP] = False
                                        ob["beamng_placed"] = True
                                    elif is_placed_prop:
                                        prop_mat = _build_prop_placed_matrix(rm, orig_worlds[ob_idx], warnings)
                                        if prop_mat is not None:
                                            if ob.parent is not None:
                                                ob.parent = None
                                            ob.matrix_world = prop_mat
                                            ob[ORIG_MATRIX_PROP] = matrix_to_flat16(orig_worlds[ob_idx])
                                            ob[PLACED_MATRIX_PROP] = matrix_to_flat16(prop_mat)
                                            ob[AT_ORIGIN_PROP] = False
                                            ob["beamng_placed"] = True
                                        else:
                                            if inst_idx > 0:
                                                ob.matrix_world = orig_worlds[ob_idx]
                                            ob[ORIG_MATRIX_PROP] = matrix_to_flat16(orig_worlds[ob_idx])
                                    else:
                                        if inst_idx > 0:
                                            ob.matrix_world = orig_worlds[ob_idx]
                                        ob[ORIG_MATRIX_PROP] = matrix_to_flat16(orig_worlds[ob_idx])
                                    if rm.material_overrides:
                                        _apply_material_overrides(
                                            ob, rm.material_overrides, mat_ctx, dae_dir=cur_dae_dir
                                        )
                                    ob["beamng_part"] = part.name
                                    ob["beamng_slot_path"] = self.slot_path or "/"
                                    ob["beamng_config"] = self.config_name
                                    ob["beamng_source"] = src_tag
                                    ob["beamng_dae_name"] = true_dae_nm
                                    ob["beamng_kind"] = rm.kind
                                    if rm.groups:
                                        ob["beamng_groups"] = json.dumps(list(rm.groups))

        from ..collada_utils import report_capped

        report_capped(self, "WARNING", _collapse_warnings(warnings))
        if errors and not any(part_coll.all_objects):
            report_capped(self, "ERROR", errors)
            return {"CANCELLED"}
        return {"FINISHED"}


class WM_OT_collada_beamng_remove_part(bpy.types.Operator):
    """Public API: remove a BeamNG part collection (and children) matched by custom properties"""

    bl_idname = "wm.collada_beamng_remove_part"
    bl_label = "Remove BeamNG Part"
    bl_options = {"UNDO"}

    slot_path: StringProperty(name="Slot Path", default="")
    part_name: StringProperty(name="Part Name", default="")
    root_collection: StringProperty(name="Root Collection", default="")

    def execute(self, context):
        if not self.slot_path and not self.part_name:
            self.report({"ERROR"}, "Specify slot_path or part_name")
            return {"CANCELLED"}

        roots = (
            [bpy.data.collections[self.root_collection]]
            if self.root_collection and self.root_collection in bpy.data.collections
            else [context.scene.collection]
        )

        def _find_matches(parent):
            matches = []
            for ch in list(parent.children):
                sp = str(ch.get("beamng_slot_path", ""))
                pn = str(ch.get("beamng_part_name", ""))
                sp_ok = (not self.slot_path) or (sp == self.slot_path)
                pn_ok = (not self.part_name) or (pn == self.part_name)
                if sp_ok and pn_ok and (sp or pn):
                    matches.append((parent, ch))
                else:
                    matches.extend(_find_matches(ch))
            return matches

        def _delete_coll_tree(parent, coll):
            for ch in list(coll.children):
                _delete_coll_tree(coll, ch)
            for ob in list(coll.objects):
                coll.objects.unlink(ob)
                if ob.users == 0:
                    bpy.data.objects.remove(ob)
            parent.children.unlink(coll)
            if coll.users == 0:
                bpy.data.collections.remove(coll)

        removed = 0
        for r in roots:
            for parent, coll in _find_matches(r):
                _delete_coll_tree(parent, coll)
                removed += 1

        if removed == 0:
            self.report({"WARNING"}, "No matching BeamNG part collection found")
            return {"CANCELLED"}
        return {"FINISHED"}


PICKER_CLASSES = (
    BeamNGModelItem,
    COLLADA_UL_beamng_models,
    WM_OT_collada_beamng_select_models,
    WM_OT_collada_beamng_picker,
    WM_OT_collada_beamng_import_part,
    WM_OT_collada_beamng_remove_part,
)


def register_picker() -> None:
    for cls in PICKER_CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.collada_beamng_last_choices = StringProperty(
        name="BeamNG Last Archive Choices",
        default="",
        options={"HIDDEN"},
    )


def unregister_picker() -> None:
    if hasattr(bpy.types.Scene, "collada_beamng_last_choices"):
        del bpy.types.Scene.collada_beamng_last_choices
    for cls in reversed(PICKER_CLASSES):
        bpy.utils.unregister_class(cls)
