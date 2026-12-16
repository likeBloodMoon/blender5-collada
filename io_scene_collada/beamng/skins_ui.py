# SPDX-FileCopyrightText: 2026 Blender5-Collada Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Live BeamNG skin switcher & paint color controls (Shader Editor, Material Properties, 3D View)."""

from __future__ import annotations

import json
import os
from typing import Any

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    StringProperty,
)

from .materials_ctx import BeamngMaterialContext
from .pbr_nodes import apply_paint_properties_to_object
from .resolve import PcPaint
from .source import load_vehicle_source

SKIN_NONE_ID = "__NONE__"

# Module-level dynamic EnumProperty caches (required by Blender to avoid dangling pointers)
_LIVERY_ITEMS_CACHE: list[tuple[str, str, str]] = []
_INTERIOR_ITEMS_CACHE: list[tuple[str, str, str]] = []
_SUPPRESS_UI_UPDATES: bool = False
_REGISTERED_CLASSES: tuple = ()


def _iter_scene_collections(root_coll):
    yield root_coll
    for ch in root_coll.children:
        yield from _iter_scene_collections(ch)


def find_target_vehicle_collection(context) -> Any | None:
    """Find the imported BeamNG vehicle root collection for the active object, material, or scene."""
    scene = getattr(context, "scene", None)
    if scene is None:
        return None

    # Build list of all vehicle root collections in the active scene
    veh_colls = [
        c
        for c in _iter_scene_collections(scene.collection)
        if c.get("beamng_vehicle") and c.get("beamng_source_path")
    ]
    if not veh_colls:
        return None

    # 1. Prefer the vehicle collection containing the active object
    active_ob = getattr(context, "active_object", None)
    if active_ob is not None:
        for vc in veh_colls:
            if active_ob.name in vc.all_objects:
                return vc

    # 2. In Shader Editor / Material Properties, prefer the vehicle using the active material
    active_mat = getattr(context, "material", None)
    if active_mat is None:
        space = getattr(context, "space_data", None)
        if space is not None and getattr(space, "type", "") == "NODE_EDITOR":
            id_from = getattr(space, "id", None)
            if id_from is not None and getattr(id_from, "bl_rna", None) and id_from.bl_rna.identifier == "Material":
                active_mat = id_from
    if active_mat is not None:
        mat_ptr = active_mat.as_pointer()
        for vc in veh_colls:
            for ob in vc.all_objects:
                for sl in getattr(ob, "material_slots", ()):
                    if sl.material is not None and sl.material.as_pointer() == mat_ptr:
                        return vc

    # 3. Fall back to first imported BeamNG vehicle in the scene
    return veh_colls[0]


def _load_json_dict(coll, key: str) -> dict[str, Any]:
    raw = coll.get(key)
    if not isinstance(raw, str) or not raw:
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _load_paints_from_collection(coll) -> list[PcPaint]:
    raw = coll.get("beamng_paints")
    if not isinstance(raw, str) or not raw:
        return [PcPaint(), PcPaint(), PcPaint()]
    try:
        data = json.loads(raw)
    except Exception:
        return [PcPaint(), PcPaint(), PcPaint()]
    out: list[PcPaint] = []
    if isinstance(data, list):
        for item in data[:3]:
            if isinstance(item, list) and len(item) >= 7:
                out.append(
                    PcPaint(
                        base_color_srgb=(float(item[0]), float(item[1]), float(item[2])),
                        metallic=float(item[3]),
                        roughness=float(item[4]),
                        clearcoat=float(item[5]),
                        clearcoat_roughness=float(item[6]),
                    )
                )
    while len(out) < 3:
        out.append(PcPaint())
    return out


def _save_paints_to_collection(coll, paints: list[PcPaint]) -> None:
    payload = [
        [
            round(p.base_color_srgb[0], 5),
            round(p.base_color_srgb[1], 5),
            round(p.base_color_srgb[2], 5),
            round(p.metallic, 4),
            round(p.roughness, 4),
            round(p.clearcoat, 4),
            round(p.clearcoat_roughness, 4),
        ]
        for p in paints[:3]
    ]
    coll["beamng_paints"] = json.dumps(payload)


def apply_paints_to_vehicle_collection(root_coll, paints: list[PcPaint]) -> int:
    """Update beamng_paint1..3 & PBR attributes on every mesh object in ``root_coll``."""
    _save_paints_to_collection(root_coll, paints)
    updated = 0
    for ob in root_coll.all_objects:
        if ob.type == "MESH":
            apply_paint_properties_to_object(ob, paints)
            updated += 1
    return updated


def apply_skins_to_vehicle_collection(
    root_coll,
    active_skins: dict[str, str],
) -> tuple[bool, int, str]:
    """Rebuild materials in ``root_coll`` in-place for ``active_skins`` (empty dict = Normal Color).

    Returns ``(ok, rebuilt_material_count, message)``.
    """
    src_path = str(root_coll.get("beamng_source_path", ""))
    if not src_path or not os.path.exists(src_path):
        return False, 0, f"Vehicle source archive not found: {src_path}"

    use_common = bool(root_coll.get("beamng_use_common", True))
    pbr_mode = str(root_coll.get("beamng_materials_mode", "PBR")) == "PBR"
    lights_mode = str(root_coll.get("beamng_lights_mode", "OFF"))
    veh_name = str(root_coll.get("beamng_vehicle", ""))
    dae_dir = f"vehicles/{veh_name}" if veh_name else ""

    src = load_vehicle_source(src_path, index_dae_nodes=False)
    common_src = (
        load_vehicle_source(src.common_path, index_dae_nodes=False)
        if (use_common and src.common_path)
        else None
    )

    clean_skins = {
        k.strip(): v.strip()
        for k, v in active_skins.items()
        if isinstance(k, str) and isinstance(v, str) and v.strip() and v.strip() != SKIN_NONE_ID
    }
    root_coll["beamng_active_skins"] = json.dumps(clean_skins, sort_keys=True)

    # Collect unique materials referenced by objects in this vehicle collection
    mats_by_ptr: dict[int, Any] = {}
    part_names: list[str] = []
    seen_parts: set[str] = set()
    for ob in root_coll.all_objects:
        pn = ob.get("beamng_part")
        if isinstance(pn, str) and pn and pn not in seen_parts:
            seen_parts.add(pn)
            part_names.append(pn)
        for sl in getattr(ob, "material_slots", ()):
            ma = sl.material
            if ma is not None:
                mats_by_ptr[ma.as_pointer()] = ma

    rebuilt = 0
    with BeamngMaterialContext(
        src,
        common_src,
        pbr_mode=pbr_mode,
        rename_uvs=pbr_mode,
        lights_mode=lights_mode,
        resolved_part_names=part_names,
        active_skins=clean_skins,
    ) as mat_ctx:
        for ma in mats_by_ptr.values():
            base_name = str(ma.get("beamng_base_material") or ma.name)
            was_skinned = bool(ma.get("beamng_active_skin_mat"))
            new_skin_target = mat_ctx.resolve_skin_target(base_name, ma.name)
            # Only rebuild materials affected by old or new skin (keeps switching fast!)
            if was_skinned or new_skin_target is not None:
                if mat_ctx.rebuild_material_in_place(ma, dae_dir=dae_dir):
                    rebuilt += 1

    # Re-tag objects so EEVEE / Cycles refreshes immediately
    for ob in root_coll.all_objects:
        if ob.type == "MESH":
            ob.update_tag()

    skin_desc = ", ".join(f"{k}={v}" for k, v in sorted(clean_skins.items())) or "Normal Color"
    return True, rebuilt, f"Applied skin ({skin_desc}): updated {rebuilt} material(s)"


def sync_skin_ui_from_collection(scene, root_coll) -> None:
    """Populate the scene's live skin & paint UI properties from ``root_coll`` without triggering callbacks."""
    global _SUPPRESS_UI_UPDATES
    if scene is None or root_coll is None or not hasattr(scene, "collada_beamng_ui_target"):
        return
    _SUPPRESS_UI_UPDATES = True
    try:
        scene.collada_beamng_ui_target = root_coll.name
        active_skins = _load_json_dict(root_coll, "beamng_active_skins")
        avail = _load_json_dict(root_coll, "beamng_available_skins")

        # Refresh enum caches before setting enum values
        _build_slot_enum_items(avail, "skin", is_livery=True)
        _build_slot_enum_items(avail, "skin_interior", is_livery=False)

        liv_val = str(active_skins.get("skin", "") or "")
        valid_liv = {it[0] for it in _LIVERY_ITEMS_CACHE}
        scene.collada_beamng_livery_skin = liv_val if liv_val in valid_liv else SKIN_NONE_ID

        int_val = str(active_skins.get("skin_interior", "") or "")
        valid_int = {it[0] for it in _INTERIOR_ITEMS_CACHE}
        scene.collada_beamng_interior_skin = int_val if int_val in valid_int else SKIN_NONE_ID

        paints = _load_paints_from_collection(root_coll)
        for idx, p in enumerate(paints[:3], start=1):
            setattr(scene, f"collada_beamng_paint{idx}_color", p.base_color_srgb)
            setattr(scene, f"collada_beamng_paint{idx}_metallic", p.metallic)
            setattr(scene, f"collada_beamng_paint{idx}_roughness", p.roughness)
            setattr(scene, f"collada_beamng_paint{idx}_clearcoat", p.clearcoat)
    finally:
        _SUPPRESS_UI_UPDATES = False


def _build_slot_enum_items(
    avail: dict[str, Any], slot_key: str, *, is_livery: bool
) -> list[tuple[str, str, str]]:
    global _LIVERY_ITEMS_CACHE, _INTERIOR_ITEMS_CACHE
    if is_livery:
        items: list[tuple[str, str, str]] = [
            (SKIN_NONE_ID, "Normal Color (No Skin)", "Use base vehicle paint with no livery skin"),
        ]
    else:
        items = [
            (SKIN_NONE_ID, "Default Interior", "Use default interior material"),
        ]
    entries = avail.get(slot_key)
    if isinstance(entries, list):
        seen: set[str] = {SKIN_NONE_ID}
        for entry in entries:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                val = str(entry[0])
                lbl = str(entry[1])
                part = str(entry[2]) if len(entry) >= 3 else val
                if val and val not in seen:
                    seen.add(val)
                    items.append((val, lbl, f"{part} ({slot_key}.{val})"))
    if is_livery:
        _LIVERY_ITEMS_CACHE = items
        return _LIVERY_ITEMS_CACHE
    _INTERIOR_ITEMS_CACHE = items
    return _INTERIOR_ITEMS_CACHE


def _get_livery_enum_items(self, context):
    vc = find_target_vehicle_collection(context) if context is not None else None
    avail = _load_json_dict(vc, "beamng_available_skins") if vc is not None else {}
    return _build_slot_enum_items(avail, "skin", is_livery=True)


def _get_interior_enum_items(self, context):
    vc = find_target_vehicle_collection(context) if context is not None else None
    avail = _load_json_dict(vc, "beamng_available_skins") if vc is not None else {}
    return _build_slot_enum_items(avail, "skin_interior", is_livery=False)


def _on_skin_dropdown_changed(self, context) -> None:
    if _SUPPRESS_UI_UPDATES or context is None:
        return
    vc = find_target_vehicle_collection(context)
    if vc is None:
        return
    if getattr(self, "collada_beamng_ui_target", "") != vc.name:
        # Active vehicle changed without syncing UI first — sync instead of overwriting it with stale values
        sync_skin_ui_from_collection(self, vc)
        return
    active = _load_json_dict(vc, "beamng_active_skins")
    liv = getattr(self, "collada_beamng_livery_skin", SKIN_NONE_ID)
    if liv and liv != SKIN_NONE_ID:
        active["skin"] = liv
    else:
        active.pop("skin", None)
    int_sk = getattr(self, "collada_beamng_interior_skin", SKIN_NONE_ID)
    if int_sk and int_sk != SKIN_NONE_ID:
        active["skin_interior"] = int_sk
    else:
        active.pop("skin_interior", None)
    apply_skins_to_vehicle_collection(vc, active)


def _on_paint_ui_changed(self, context) -> None:
    if _SUPPRESS_UI_UPDATES or context is None:
        return
    vc = find_target_vehicle_collection(context)
    if vc is None:
        return
    if getattr(self, "collada_beamng_ui_target", "") != vc.name:
        # Active vehicle changed without syncing UI first — sync instead of overwriting it with stale values
        sync_skin_ui_from_collection(self, vc)
        return
    old_paints = _load_paints_from_collection(vc)
    new_paints: list[PcPaint] = []
    for idx in (1, 2, 3):
        col = getattr(self, f"collada_beamng_paint{idx}_color")
        met = float(getattr(self, f"collada_beamng_paint{idx}_metallic"))
        rgh = float(getattr(self, f"collada_beamng_paint{idx}_roughness"))
        cc = float(getattr(self, f"collada_beamng_paint{idx}_clearcoat"))
        ccr = old_paints[idx - 1].clearcoat_roughness if idx - 1 < len(old_paints) else 0.05
        new_paints.append(
            PcPaint(
                base_color_srgb=(float(col[0]), float(col[1]), float(col[2])),
                metallic=met,
                roughness=rgh,
                clearcoat=cc,
                clearcoat_roughness=ccr,
            )
        )
    apply_paints_to_vehicle_collection(vc, new_paints)


def _draw_beamng_skin_panel(layout, context) -> None:
    scene = context.scene
    vc = find_target_vehicle_collection(context)
    if vc is None:
        layout.label(text="No imported BeamNG vehicle in scene", icon="INFO")
        return

    veh = str(vc.get("beamng_vehicle", vc.name))
    cfg = str(vc.get("beamng_config", ""))
    hdr = layout.row(align=True)
    hdr.label(text=f"{veh} [{cfg}]" if cfg else veh, icon="AUTO")
    hdr.operator("wm.collada_beamng_sync_skin_ui", text="", icon="FILE_REFRESH")

    avail = _load_json_dict(vc, "beamng_available_skins")
    active = _load_json_dict(vc, "beamng_active_skins")

    # Show quick warning & lock stale controls if UI target differs from the currently selected vehicle
    ui_synced = getattr(scene, "collada_beamng_ui_target", "") == vc.name
    if not ui_synced:
        row_sync = layout.row()
        row_sync.operator("wm.collada_beamng_sync_skin_ui", text="Load Vehicle Skin & Paints", icon="IMPORT")

    box_sk = layout.box()
    box_sk.enabled = ui_synced
    box_sk.label(text="Skins", icon="MATERIAL")
    box_sk.prop(scene, "collada_beamng_livery_skin", text="Livery")
    if avail.get("skin_interior"):
        box_sk.prop(scene, "collada_beamng_interior_skin", text="Interior")
    cur_liv = active.get("skin", "")
    if cur_liv:
        box_sk.label(text=f"Active: .skin.{cur_liv}", icon="CHECKMARK")
    else:
        box_sk.label(text="Active: Normal Color (Base Paint)", icon="COLOR")

    box_p = layout.box()
    box_p.enabled = ui_synced
    box_p.label(text="Paint Colors (Base & Colorable Skins)", icon="COLOR")
    for idx in (1, 2, 3):
        row = box_p.row(align=True)
        row.prop(scene, f"collada_beamng_paint{idx}_color", text=f"Paint {idx}")
    box_p.prop(scene, "collada_beamng_show_paint_pbr", text="Finish (Metallic / Roughness / Coat)", toggle=True)
    if getattr(scene, "collada_beamng_show_paint_pbr", False):
        for idx in (1, 2, 3):
            sub = box_p.box()
            sub.label(text=f"Paint {idx} Finish")
            sub.prop(scene, f"collada_beamng_paint{idx}_metallic", text="Metallic")
            sub.prop(scene, f"collada_beamng_paint{idx}_roughness", text="Roughness")
            sub.prop(scene, f"collada_beamng_paint{idx}_clearcoat", text="Clearcoat")


def _build_skin_ui_classes():
    class WM_OT_collada_beamng_set_skin(bpy.types.Operator):
        """Apply a BeamNG skin (or empty string for Normal Color) to an imported vehicle collection"""

        bl_idname = "wm.collada_beamng_set_skin"
        bl_label = "Set BeamNG Vehicle Skin"
        bl_options = {"UNDO"}

        vehicle_collection: StringProperty(name="Vehicle Collection", default="")
        skin_slot: StringProperty(name="Skin Slot", default="skin")
        skin_value: StringProperty(name="Skin Value", default="")

        def execute(self, context):
            vc = (
                bpy.data.collections.get(self.vehicle_collection)
                if self.vehicle_collection
                else find_target_vehicle_collection(context)
            )
            if vc is None:
                self.report({"ERROR"}, "No imported BeamNG vehicle collection found")
                return {"CANCELLED"}
            active = _load_json_dict(vc, "beamng_active_skins")
            slot = self.skin_slot.strip() or "skin"
            val = self.skin_value.strip()
            if val and val != SKIN_NONE_ID:
                active[slot] = val
            else:
                active.pop(slot, None)
            ok, _cnt, msg = apply_skins_to_vehicle_collection(vc, active)
            if not ok:
                self.report({"ERROR"}, msg)
                return {"CANCELLED"}
            sync_skin_ui_from_collection(context.scene, vc)
            self.report({"INFO"}, msg)
            return {"FINISHED"}

    class WM_OT_collada_beamng_sync_skin_ui(bpy.types.Operator):
        """Sync the BeamNG Skin & Paint controls from the active vehicle"""

        bl_idname = "wm.collada_beamng_sync_skin_ui"
        bl_label = "Sync BeamNG Skin & Paint"
        bl_options = {"INTERNAL"}

        def execute(self, context):
            vc = find_target_vehicle_collection(context)
            if vc is None:
                return {"CANCELLED"}
            sync_skin_ui_from_collection(context.scene, vc)
            return {"FINISHED"}

    class NODE_PT_collada_beamng_skin(bpy.types.Panel):
        bl_label = "BeamNG Skin & Paint"
        bl_idname = "NODE_PT_collada_beamng_skin"
        bl_space_type = "NODE_EDITOR"
        bl_region_type = "UI"
        bl_category = "BeamNG"

        @classmethod
        def poll(cls, context):
            space = getattr(context, "space_data", None)
            return space is not None and getattr(space, "tree_type", "") == "ShaderNodeTree"

        def draw(self, context):
            _draw_beamng_skin_panel(self.layout, context)

    class MATERIAL_PT_collada_beamng_skin(bpy.types.Panel):
        bl_label = "BeamNG Skin & Paint"
        bl_idname = "MATERIAL_PT_collada_beamng_skin"
        bl_space_type = "PROPERTIES"
        bl_region_type = "WINDOW"
        bl_context = "material"
        bl_options = {"DEFAULT_CLOSED"}

        @classmethod
        def poll(cls, context):
            return find_target_vehicle_collection(context) is not None

        def draw(self, context):
            _draw_beamng_skin_panel(self.layout, context)

    class VIEW3D_PT_collada_beamng_skin(bpy.types.Panel):
        bl_label = "BeamNG Skin & Paint"
        bl_idname = "VIEW3D_PT_collada_beamng_skin"
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Tool"
        bl_options = {"DEFAULT_CLOSED"}

        def draw(self, context):
            _draw_beamng_skin_panel(self.layout, context)

    return (
        WM_OT_collada_beamng_set_skin,
        WM_OT_collada_beamng_sync_skin_ui,
        NODE_PT_collada_beamng_skin,
        MATERIAL_PT_collada_beamng_skin,
        VIEW3D_PT_collada_beamng_skin,
    )


def register_skins_ui() -> None:
    global _REGISTERED_CLASSES

    if _REGISTERED_CLASSES:
        return

    bpy.types.Scene.collada_beamng_ui_target = StringProperty(default="", options={"HIDDEN"})
    bpy.types.Scene.collada_beamng_livery_skin = EnumProperty(
        name="Livery Skin",
        description="Switch between Normal Color (base paint) and any BeamNG livery skin in the vehicle archive",
        items=_get_livery_enum_items,
        update=_on_skin_dropdown_changed,
    )
    bpy.types.Scene.collada_beamng_interior_skin = EnumProperty(
        name="Interior Skin",
        description="Switch between BeamNG interior skins in the vehicle archive",
        items=_get_interior_enum_items,
        update=_on_skin_dropdown_changed,
    )
    bpy.types.Scene.collada_beamng_show_paint_pbr = BoolProperty(
        name="Show Paint PBR Sliders",
        default=False,
    )
    for idx in (1, 2, 3):
        setattr(
            bpy.types.Scene,
            f"collada_beamng_paint{idx}_color",
            FloatVectorProperty(
                name=f"Paint {idx}",
                subtype="COLOR_GAMMA",
                size=3,
                min=0.0,
                max=1.0,
                default=(1.0, 1.0, 1.0),
                update=_on_paint_ui_changed,
            ),
        )
        setattr(
            bpy.types.Scene,
            f"collada_beamng_paint{idx}_metallic",
            FloatProperty(name="Metallic", min=0.0, max=1.0, default=0.0, update=_on_paint_ui_changed),
        )
        setattr(
            bpy.types.Scene,
            f"collada_beamng_paint{idx}_roughness",
            FloatProperty(name="Roughness", min=0.0, max=1.0, default=0.5, update=_on_paint_ui_changed),
        )
        setattr(
            bpy.types.Scene,
            f"collada_beamng_paint{idx}_clearcoat",
            FloatProperty(name="Clearcoat", min=0.0, max=1.0, default=0.0, update=_on_paint_ui_changed),
        )

    _REGISTERED_CLASSES = _build_skin_ui_classes()
    for cls in _REGISTERED_CLASSES:
        bpy.utils.register_class(cls)


def unregister_skins_ui() -> None:
    global _REGISTERED_CLASSES

    for cls in reversed(_REGISTERED_CLASSES):
        bpy.utils.unregister_class(cls)
    _REGISTERED_CLASSES = ()
    props = [
        "collada_beamng_ui_target",
        "collada_beamng_livery_skin",
        "collada_beamng_interior_skin",
        "collada_beamng_show_paint_pbr",
    ]
    for idx in (1, 2, 3):
        props.extend([
            f"collada_beamng_paint{idx}_color",
            f"collada_beamng_paint{idx}_metallic",
            f"collada_beamng_paint{idx}_roughness",
            f"collada_beamng_paint{idx}_clearcoat",
        ])
    for prop in props:
        if hasattr(bpy.types.Scene, prop):
            delattr(bpy.types.Scene, prop)
