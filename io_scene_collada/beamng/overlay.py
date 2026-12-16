# SPDX-FileCopyrightText: 2026 Blender5-Collada Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Toggleable GPU-drawn JBeam node & beam debug overlay for 3D Viewports."""

from __future__ import annotations

import json
from typing import Any

from .resolve import ResolvedBeam, ResolvedNode

# Compact JSON custom properties stored on imported BeamNG vehicle root collections:
#   beamng_jbeam_nodes: [[node_id, x, y, z, part_name] or [node_id, x, y, z, part_name, [groups...]], ...]
#   beamng_jbeam_beams: [[node_idx1, node_idx2], ...]
JBEAM_NODES_PROP = "beamng_jbeam_nodes"
JBEAM_NODE_COUNT_PROP = "beamng_jbeam_node_count"
JBEAM_BEAMS_PROP = "beamng_jbeam_beams"
JBEAM_BEAM_COUNT_PROP = "beamng_jbeam_beam_count"

_COLOR_NODE_DEFAULT = (0.12, 0.88, 1.0, 0.92)
_COLOR_NODE_PART = (1.0, 0.55, 0.10, 1.0)
_COLOR_NODE_GROUP = (0.20, 1.0, 0.30, 1.0)
_COLOR_BEAM_DEFAULT = (0.15, 0.85, 0.55, 0.42)
_COLOR_BEAM_PART = (1.0, 0.60, 0.15, 0.80)
_COLOR_BEAM_GROUP = (0.25, 1.0, 0.35, 0.92)
_MAX_LABELS = 250


def serialize_jbeam_nodes(nodes: list[ResolvedNode]) -> str:
    """Serialize resolved JBeam nodes (including groups) into compact JSON."""
    payload = []
    for n in nodes:
        if n.groups:
            payload.append([n.id, round(n.pos[0], 5), round(n.pos[1], 5), round(n.pos[2], 5), n.part_name, list(n.groups)])
        else:
            payload.append([n.id, round(n.pos[0], 5), round(n.pos[1], 5), round(n.pos[2], 5), n.part_name])
    return json.dumps(payload, separators=(",", ":"))


def serialize_jbeam_beams(nodes: list[ResolvedNode], beams: list[ResolvedBeam]) -> str:
    """Serialize resolved JBeam beams as compact index pairs referencing ``nodes``."""
    if not nodes or not beams:
        return "[]"
    idx_by_id = {n.id: i for i, n in enumerate(nodes)}
    pairs: list[list[int]] = []
    for b in beams:
        i1 = idx_by_id.get(b.id1)
        i2 = idx_by_id.get(b.id2)
        if i1 is not None and i2 is not None and i1 != i2:
            pairs.append([i1, i2])
    return json.dumps(pairs, separators=(",", ":"))


def deserialize_jbeam_nodes_rich(
    raw: str,
) -> list[tuple[str, tuple[float, float, float], str, frozenset[str]]]:
    """Parse ``beamng_jbeam_nodes`` JSON into ``(id, (x, y, z), part_name, groups)`` tuples."""
    if not raw or not isinstance(raw, str):
        return []
    try:
        data = json.loads(raw)
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    out: list[tuple[str, tuple[float, float, float], str, frozenset[str]]] = []
    for item in data:
        if isinstance(item, list) and len(item) >= 4:
            try:
                nid = str(item[0])
                pos = (float(item[1]), float(item[2]), float(item[3]))
                part = str(item[4]) if len(item) >= 5 else ""
                grps = (
                    frozenset(str(g) for g in item[5] if isinstance(g, str) and g)
                    if (len(item) >= 6 and isinstance(item[5], list))
                    else frozenset()
                )
                out.append((nid, pos, part, grps))
            except (TypeError, ValueError):
                continue
    return out


def deserialize_jbeam_nodes(raw: str) -> list[tuple[str, tuple[float, float, float], str]]:
    """Parse ``beamng_jbeam_nodes`` JSON into ``(id, (x, y, z), part_name)`` tuples."""
    return [(nid, pos, part) for nid, pos, part, _grps in deserialize_jbeam_nodes_rich(raw)]


def deserialize_jbeam_beams(raw: str, node_count: int) -> list[tuple[int, int]]:
    """Parse ``beamng_jbeam_beams`` JSON into valid ``(idx1, idx2)`` index pairs."""
    if not raw or not isinstance(raw, str) or node_count <= 1:
        return []
    try:
        data = json.loads(raw)
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    out: list[tuple[int, int]] = []
    for item in data:
        if isinstance(item, list) and len(item) >= 2:
            try:
                i1, i2 = int(item[0]), int(item[1])
                if 0 <= i1 < node_count and 0 <= i2 < node_count and i1 != i2:
                    out.append((i1, i2))
            except (TypeError, ValueError):
                continue
    return out


# ---------------------------------------------------------------------------
# Blender GPU Draw Handler & UI Panel
# ---------------------------------------------------------------------------

_DRAW_HANDLER_3D: Any = None
_DRAW_HANDLER_2D: Any = None
_NODES_CACHE: dict[int, tuple[str, list[tuple[str, tuple[float, float, float], str, frozenset[str]]]]] = {}
_BEAMS_CACHE: dict[int, tuple[str, int, list[tuple[int, int]]]] = {}
_REGISTERED_CLASSES: tuple = ()


def _iter_visible_collections(scene, view_layer=None):
    """Yield visible, non-excluded collections in ``scene`` (respects Outliner exclude & viewport hide)."""
    if view_layer is not None and getattr(view_layer, "layer_collection", None) is not None:
        def _walk_lc(lc):
            if lc.exclude or lc.hide_viewport or lc.collection.hide_viewport:
                return
            yield lc.collection
            for ch in lc.children:
                yield from _walk_lc(ch)

        yield from _walk_lc(view_layer.layer_collection)
        return

    def _walk_coll(coll):
        if coll.hide_viewport:
            return
        yield coll
        for ch in coll.children:
            yield from _walk_coll(ch)

    yield from _walk_coll(scene.collection)


def collect_scene_jbeam_data(
    scene, view_layer=None
) -> tuple[
    list[tuple[str, tuple[float, float, float], str, frozenset[str]]],
    list[tuple[int, int]],
]:
    """Gather all JBeam nodes (with groups) and offset-adjusted beam index pairs in ``scene``."""
    all_nodes: list[tuple[str, tuple[float, float, float], str, frozenset[str]]] = []
    all_beams: list[tuple[int, int]] = []
    seen_ptrs: set[int] = set()
    for coll in _iter_visible_collections(scene, view_layer=view_layer):
        ptr = coll.as_pointer()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        raw_nodes = coll.get(JBEAM_NODES_PROP)
        if not isinstance(raw_nodes, str) or not raw_nodes:
            continue
        cached_n = _NODES_CACHE.get(ptr)
        if cached_n is not None and cached_n[0] == raw_nodes:
            c_nodes = cached_n[1]
        else:
            c_nodes = deserialize_jbeam_nodes_rich(raw_nodes)
            _NODES_CACHE[ptr] = (raw_nodes, c_nodes)
        base_idx = len(all_nodes)
        all_nodes.extend(c_nodes)

        raw_beams = coll.get(JBEAM_BEAMS_PROP)
        if isinstance(raw_beams, str) and raw_beams and len(c_nodes) > 1:
            cached_b = _BEAMS_CACHE.get(ptr)
            if cached_b is not None and cached_b[0] == raw_beams and cached_b[1] == len(c_nodes):
                c_beams = cached_b[2]
            else:
                c_beams = deserialize_jbeam_beams(raw_beams, len(c_nodes))
                _BEAMS_CACHE[ptr] = (raw_beams, len(c_nodes), c_beams)
            if base_idx == 0:
                all_beams.extend(c_beams)
            else:
                all_beams.extend((i1 + base_idx, i2 + base_idx) for i1, i2 in c_beams)

    if len(_NODES_CACHE) > len(seen_ptrs) + 8:
        for stale in list(_NODES_CACHE.keys()):
            if stale not in seen_ptrs:
                _NODES_CACHE.pop(stale, None)
                _BEAMS_CACHE.pop(stale, None)
    return all_nodes, all_beams


def collect_scene_jbeam_nodes(scene, view_layer=None) -> list[tuple[str, tuple[float, float, float], str]]:
    """Gather all JBeam nodes stored on visible vehicle collections linked in ``scene``."""
    rich, _beams = collect_scene_jbeam_data(scene, view_layer=view_layer)
    return [(nid, pos, part) for nid, pos, part, _grps in rich]


def _get_active_beamng_part(context) -> str:
    ob = getattr(context, "active_object", None)
    if ob is not None:
        part = ob.get("beamng_part")
        if isinstance(part, str) and part:
            return part
    return ""


def _get_active_beamng_groups(context) -> frozenset[str]:
    ob = getattr(context, "active_object", None)
    if ob is None:
        return frozenset()
    raw = ob.get("beamng_groups")
    if isinstance(raw, str) and raw:
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                return frozenset(str(g) for g in data if isinstance(g, str) and g)
        except Exception:
            pass
    return frozenset()


def _draw_jbeam_overlay_3d() -> None:
    import bpy
    import gpu
    from gpu_extras.batch import batch_for_shader

    context = bpy.context
    scene = getattr(context, "scene", None)
    if scene is None:
        return
    show_nodes = bool(getattr(scene, "collada_beamng_show_nodes", False))
    show_beams = bool(getattr(scene, "collada_beamng_show_beams", False))
    if not (show_nodes or show_beams):
        return

    nodes, beams = collect_scene_jbeam_data(scene, getattr(context, "view_layer", None))
    if not nodes:
        return

    active_part = _get_active_beamng_part(context)
    active_groups = _get_active_beamng_groups(context)
    bound_only = bool(getattr(scene, "collada_beamng_bound_group_only", False)) and bool(active_groups)
    active_only = bool(getattr(scene, "collada_beamng_nodes_active_only", False)) and bool(active_part)
    point_size = float(getattr(scene, "collada_beamng_node_size", 6.0))
    xray = bool(getattr(scene, "collada_beamng_nodes_xray", True))

    # Classify each node: 2 = bound group match, 1 = active part match, 0 = regular
    node_tier: list[int] = [0] * len(nodes)
    reg_pts: list[tuple[float, float, float]] = []
    part_pts: list[tuple[float, float, float]] = []
    grp_pts: list[tuple[float, float, float]] = []

    for idx, (_nid, pos, part, grps) in enumerate(nodes):
        in_grp = bool(active_groups and (grps & active_groups))
        in_part = bool(active_part and part == active_part)
        if in_grp:
            node_tier[idx] = 2
            grp_pts.append(pos)
        elif in_part and not bound_only:
            node_tier[idx] = 1
            part_pts.append(pos)
        elif not bound_only and not active_only:
            reg_pts.append(pos)

    prev_depth = gpu.state.depth_test_get()
    prev_blend = gpu.state.blend_get()
    try:
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("NONE" if xray else "LESS_EQUAL")

        # 1. Draw JBeam Beams wireframe (behind nodes)
        if show_beams and beams:
            reg_lines: list[tuple[float, float, float]] = []
            part_lines: list[tuple[float, float, float]] = []
            grp_lines: list[tuple[float, float, float]] = []
            for i1, i2 in beams:
                t1, t2 = node_tier[i1], node_tier[i2]
                p1, p2 = nodes[i1][1], nodes[i2][1]
                if t1 == 2 and t2 == 2:
                    grp_lines.append(p1)
                    grp_lines.append(p2)
                elif bound_only:
                    continue
                elif t1 >= 1 and t2 >= 1:
                    part_lines.append(p1)
                    part_lines.append(p2)
                elif not active_only:
                    reg_lines.append(p1)
                    reg_lines.append(p2)

            if reg_lines or part_lines or grp_lines:
                use_polyline = False
                try:
                    line_shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
                    use_polyline = True
                except ValueError:
                    line_shader = gpu.shader.from_builtin("UNIFORM_COLOR")
                line_shader.bind()
                if use_polyline and context.region is not None:
                    line_shader.uniform_float("viewportSize", (context.region.width, context.region.height))
                for verts, col, width in (
                    (reg_lines, _COLOR_BEAM_DEFAULT, 1.25),
                    (part_lines, _COLOR_BEAM_PART, 1.75),
                    (grp_lines, _COLOR_BEAM_GROUP, 2.25),
                ):
                    if not verts:
                        continue
                    if use_polyline:
                        line_shader.uniform_float("lineWidth", width)
                    line_shader.uniform_float("color", col)
                    batch_for_shader(line_shader, "LINES", {"pos": verts}).draw(line_shader)

        # 2. Draw JBeam Node points
        if show_nodes and (reg_pts or part_pts or grp_pts):
            try:
                pt_shader = gpu.shader.from_builtin("POINT_UNIFORM_COLOR")
            except ValueError:
                pt_shader = gpu.shader.from_builtin("UNIFORM_COLOR")
            pt_shader.bind()
            if reg_pts:
                gpu.state.point_size_set(point_size)
                pt_shader.uniform_float("color", _COLOR_NODE_DEFAULT)
                batch_for_shader(pt_shader, "POINTS", {"pos": reg_pts}).draw(pt_shader)
            if part_pts:
                gpu.state.point_size_set(point_size + 1.5)
                pt_shader.uniform_float("color", _COLOR_NODE_PART)
                batch_for_shader(pt_shader, "POINTS", {"pos": part_pts}).draw(pt_shader)
            if grp_pts:
                gpu.state.point_size_set(point_size + 2.5)
                pt_shader.uniform_float("color", _COLOR_NODE_GROUP)
                batch_for_shader(pt_shader, "POINTS", {"pos": grp_pts}).draw(pt_shader)
    finally:
        gpu.state.point_size_set(1.0)
        gpu.state.depth_test_set(prev_depth)
        gpu.state.blend_set(prev_blend)


def _draw_jbeam_overlay_2d() -> None:
    import blf
    import bpy
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    from mathutils import Vector

    context = bpy.context
    scene = getattr(context, "scene", None)
    if scene is None:
        return
    if not getattr(scene, "collada_beamng_show_nodes", False):
        return
    if not getattr(scene, "collada_beamng_show_node_labels", False):
        return

    region = context.region
    rv3d = context.region_data
    if region is None or rv3d is None:
        return

    nodes, _beams = collect_scene_jbeam_data(scene, getattr(context, "view_layer", None))
    if not nodes:
        return

    active_part = _get_active_beamng_part(context)
    active_groups = _get_active_beamng_groups(context)
    bound_only = bool(getattr(scene, "collada_beamng_bound_group_only", False)) and bool(active_groups)
    active_only = bool(getattr(scene, "collada_beamng_nodes_active_only", False)) and bool(active_part)

    font_id = 0
    blf.size(font_id, 11)
    drawn = 0
    for nid, pos, part, grps in nodes:
        in_grp = bool(active_groups and (grps & active_groups))
        in_part = bool(active_part and part == active_part)
        if bound_only and not in_grp:
            continue
        if active_only and not (in_grp or in_part):
            continue
        p2d = location_3d_to_region_2d(region, rv3d, Vector(pos))
        if p2d is None:
            continue
        if not (0.0 <= p2d.x <= region.width and 0.0 <= p2d.y <= region.height):
            continue
        if in_grp:
            blf.color(font_id, 0.35, 1.0, 0.45, 1.0)
        elif in_part:
            blf.color(font_id, 1.0, 0.72, 0.25, 1.0)
        else:
            blf.color(font_id, 0.75, 0.96, 1.0, 0.9)
        blf.position(font_id, p2d.x + 5.0, p2d.y + 4.0, 0.0)
        blf.draw(font_id, nid)
        drawn += 1
        if drawn >= _MAX_LABELS:
            break


def _sync_overlay_handlers(enabled: bool) -> None:
    global _DRAW_HANDLER_3D, _DRAW_HANDLER_2D
    import bpy

    if enabled:
        if _DRAW_HANDLER_3D is None:
            _DRAW_HANDLER_3D = bpy.types.SpaceView3D.draw_handler_add(
                _draw_jbeam_overlay_3d, (), "WINDOW", "POST_VIEW"
            )
        if _DRAW_HANDLER_2D is None:
            _DRAW_HANDLER_2D = bpy.types.SpaceView3D.draw_handler_add(
                _draw_jbeam_overlay_2d, (), "WINDOW", "POST_PIXEL"
            )
    else:
        if _DRAW_HANDLER_3D is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(_DRAW_HANDLER_3D, "WINDOW")
            except Exception:
                pass
            _DRAW_HANDLER_3D = None
        if _DRAW_HANDLER_2D is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(_DRAW_HANDLER_2D, "WINDOW")
            except Exception:
                pass
            _DRAW_HANDLER_2D = None


def _tag_view3d_redraw(context) -> None:
    wm = getattr(context, "window_manager", None)
    if wm is None:
        return
    for win in wm.windows:
        scr = win.screen
        if scr is None:
            continue
        for area in scr.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _any_overlay_enabled(scene) -> bool:
    return bool(getattr(scene, "collada_beamng_show_nodes", False)) or bool(
        getattr(scene, "collada_beamng_show_beams", False)
    )


def _on_overlay_prop_update(self, context) -> None:
    _sync_overlay_handlers(_any_overlay_enabled(self))
    _tag_view3d_redraw(context)


def clear_overlay_cache() -> None:
    _NODES_CACHE.clear()
    _BEAMS_CACHE.clear()


try:
    from bpy.app.handlers import persistent as _persistent
except ImportError:  # pure-Python unit tests without bpy
    def _persistent(fn):  # type: ignore[misc]
        return fn


@_persistent
def _on_load_pre(_dummy) -> None:
    clear_overlay_cache()
    _sync_overlay_handlers(False)


@_persistent
def _on_load_post(_dummy) -> None:
    import bpy

    clear_overlay_cache()
    any_enabled = any(_any_overlay_enabled(sc) for sc in bpy.data.scenes)
    _sync_overlay_handlers(any_enabled)


def _build_overlay_classes():
    import bpy

    class VIEW3D_PT_collada_beamng_nodes(bpy.types.Panel):
        bl_label = "BeamNG JBeam Overlay"
        bl_idname = "VIEW3D_PT_collada_beamng_nodes"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Tool"
        bl_options = {"DEFAULT_CLOSED"}

        def draw(self, context):
            layout = self.layout
            scene = context.scene
            nodes, beams = collect_scene_jbeam_data(scene, getattr(context, "view_layer", None))
            row = layout.row(align=True)
            row.prop(scene, "collada_beamng_show_nodes", text="Nodes", toggle=True, icon="EMPTY_DATA")
            row.prop(scene, "collada_beamng_show_beams", text="Beams", toggle=True, icon="MESH_GRID")
            if not nodes:
                layout.label(text="No imported JBeam data in scene", icon="INFO")
                return
            layout.label(text=f"Nodes: {len(nodes)}  |  Beams: {len(beams)}", icon="DOT")
            active_groups = _get_active_beamng_groups(context)
            if active_groups:
                grp_cnt = sum(1 for _nid, _p, _pn, grps in nodes if grps & active_groups)
                grp_preview = ", ".join(sorted(active_groups)[:2])
                if len(active_groups) > 2:
                    grp_preview += f" (+{len(active_groups) - 2})"
                layout.label(text=f"Bound [{grp_preview}]: {grp_cnt} node(s)", icon="GROUP_VERTEX")
            active_part = _get_active_beamng_part(context)
            if active_part:
                part_cnt = sum(1 for _nid, _p, pn, _g in nodes if pn == active_part)
                layout.label(text=f"Part ({active_part}): {part_cnt} node(s)")
            col = layout.column(align=True)
            col.active = _any_overlay_enabled(scene)
            col.prop(scene, "collada_beamng_node_size")
            col.prop(scene, "collada_beamng_nodes_xray")
            col.prop(scene, "collada_beamng_show_node_labels")
            col.prop(scene, "collada_beamng_bound_group_only")
            col.prop(scene, "collada_beamng_nodes_active_only")

    return (VIEW3D_PT_collada_beamng_nodes,)


def register_overlay() -> None:
    global _REGISTERED_CLASSES
    import bpy
    from bpy.props import BoolProperty, FloatProperty

    if _REGISTERED_CLASSES:
        return

    bpy.types.Scene.collada_beamng_show_nodes = BoolProperty(
        name="Show JBeam Nodes",
        description="Draw imported BeamNG JBeam nodes as a GPU debug overlay in the 3D Viewport",
        default=False,
        update=_on_overlay_prop_update,
    )
    bpy.types.Scene.collada_beamng_show_beams = BoolProperty(
        name="Show JBeam Beams",
        description="Draw imported BeamNG JBeam beams wireframe cage in the 3D Viewport (like Ctrl+B in-game)",
        default=False,
        update=_on_overlay_prop_update,
    )
    bpy.types.Scene.collada_beamng_node_size = FloatProperty(
        name="Point Size",
        description="Screen-space size of JBeam node points in pixels",
        default=6.0,
        min=2.0,
        max=16.0,
        update=_on_overlay_prop_update,
    )
    bpy.types.Scene.collada_beamng_nodes_xray = BoolProperty(
        name="X-Ray (Through Mesh)",
        description="Draw JBeam nodes and beams in front of meshes so alignment can be checked through geometry",
        default=True,
        update=_on_overlay_prop_update,
    )
    bpy.types.Scene.collada_beamng_show_node_labels = BoolProperty(
        name="Show Node IDs",
        description="Draw JBeam node ID text labels next to visible nodes (capped for viewport speed)",
        default=False,
        update=_on_overlay_prop_update,
    )
    bpy.types.Scene.collada_beamng_bound_group_only = BoolProperty(
        name="Bound Group Only",
        description="Isolate only JBeam nodes and beams belonging to the active mesh's [group]: binding",
        default=False,
        update=_on_overlay_prop_update,
    )
    bpy.types.Scene.collada_beamng_nodes_active_only = BoolProperty(
        name="Active Part Only",
        description="Show only JBeam nodes and beams belonging to the active object's BeamNG part",
        default=False,
        update=_on_overlay_prop_update,
    )

    _REGISTERED_CLASSES = _build_overlay_classes()
    for cls in _REGISTERED_CLASSES:
        bpy.utils.register_class(cls)

    if _on_load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_on_load_pre)
    if _on_load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_load_post)

    # Sync draw handlers immediately if scenes are accessible, else defer past _RestrictData startup
    try:
        if any(_any_overlay_enabled(sc) for sc in bpy.data.scenes):
            _sync_overlay_handlers(True)
    except AttributeError:
        def _deferred_overlay_sync():
            try:
                if any(_any_overlay_enabled(sc) for sc in bpy.data.scenes):
                    _sync_overlay_handlers(True)
            except Exception:
                pass
            return None

        bpy.app.timers.register(_deferred_overlay_sync, first_interval=0.0)


def unregister_overlay() -> None:
    global _REGISTERED_CLASSES
    import bpy

    _sync_overlay_handlers(False)
    clear_overlay_cache()
    if _on_load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_load_pre)
    if _on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load_post)
    for cls in reversed(_REGISTERED_CLASSES):
        bpy.utils.unregister_class(cls)
    _REGISTERED_CLASSES = ()
    for prop in (
        "collada_beamng_nodes_active_only",
        "collada_beamng_bound_group_only",
        "collada_beamng_show_node_labels",
        "collada_beamng_nodes_xray",
        "collada_beamng_node_size",
        "collada_beamng_show_beams",
        "collada_beamng_show_nodes",
    ):
        if hasattr(bpy.types.Scene, prop):
            delattr(bpy.types.Scene, prop)
