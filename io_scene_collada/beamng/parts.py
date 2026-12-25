# SPDX-FileCopyrightText: 2026 Blender5-Collada Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""BeamNG jbeam table parser and part index (pure Python, no bpy)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .lenient_json import JbeamError, parse

# Prop/slot columns whose normal data values are dicts, not row-local modifier dicts
_DICT_VALUED_COLUMNS = frozenset({
    "description",
    "baseRotation",
    "rotation",
    "translation",
    "baseTranslation",
    "baseTranslationGlobal",
    "baseTranslationGlobalElastic",
    "baseTranslationGlobalRigid",
    "translationGlobal",
    "translationOffset",
    "baseRotationGlobal",
    "rotationGlobal",
    "lightColor",
    "lightAttenuation",
})

# BeamNG wheel sections that generate runtime wheel/hub/hubcap node groups
# (matches lua/common/jbeam/sections/wheels.lua:15)
_WHEEL_SECTIONS = (
    "wheels",
    "monoHubWheels",
    "hubWheelsTSV",
    "hubWheelsTSI",
    "hubWheels",
    "pressureWheels",
)

_NON_MESH_PROPS = frozenset({"SPOTLIGHT", "POINTLIGHT"})


@dataclass
class SlotDef:
    name: str
    default: str
    description: str
    allow_types: list[str] = field(default_factory=list)
    deny_types: list[str] = field(default_factory=list)
    fmt: int = 1
    modifiers: dict[str, Any] = field(default_factory=dict)


@dataclass
class MeshRef:
    kind: str  # "flex" or "prop"
    mesh: str
    is_expr: bool
    modifiers: dict[str, Any] = field(default_factory=dict)
    raw_row: dict[str, Any] = field(default_factory=dict)


@dataclass
class NodeDef:
    id: str
    x: Any
    y: Any
    z: Any
    groups: tuple[str, ...] = ()
    modifiers: dict[str, Any] = field(default_factory=dict)


@dataclass
class BeamDef:
    id1: str
    id2: str
    disable: Any = False


@dataclass
class WheelGroupDef:
    groups: tuple[str, ...] = ()
    hub_groups: tuple[str, ...] = ()
    hubcap_groups: tuple[str, ...] = ()
    num_rays: Any = None
    disable: Any = False


@dataclass
class VarDef:
    name: str
    var_type: str = "range"
    default: Any = None
    min_val: Any = None
    max_val: Any = None


@dataclass
class PartDef:
    name: str
    file: str
    slot_types: list[str]
    title: str = ""
    slots: list[SlotDef] = field(default_factory=list)
    meshes: list[MeshRef] = field(default_factory=list)
    light_props: list[MeshRef] = field(default_factory=list)
    nodes: list[NodeDef] = field(default_factory=list)
    beams: list[BeamDef] = field(default_factory=list)
    wheel_groups: list[WheelGroupDef] = field(default_factory=list)
    variables: list[VarDef] = field(default_factory=list)
    components: dict[str, Any] = field(default_factory=dict)
    glow_map: dict[str, dict[str, str]] = field(default_factory=dict)
    raw_slot_type: Any = None
    skin_name: str = ""
    global_skin: str = ""
    skin_type: str = ""
    default_colors: tuple[str, str, str] = ("", "", "")

    def is_skin_part(self) -> bool:
        """Return True if this part is a BeamNG skin part (matches licenseplatesSkins.lua)."""
        for st in self.slot_types:
            if st == "paint_design" or "skin_" in st:
                return True
        return False

    def skin_slot_and_value(self) -> tuple[str, str] | None:
        """Return ``(skin_slot, skin_value)`` for skin parts (``skin_slot='skin'`` for global liveries)."""
        if not self.is_skin_part():
            return None
        slot = self.skin_type.strip() if self.skin_type else ""
        if not slot:
            for st in self.slot_types:
                if st == "paint_design" or "skin_" in st:
                    slot = st
                    break
        if not slot or slot == "paint_design":
            slot = "skin"
        val = (self.skin_name or self.global_skin or "").strip()
        return (slot, val)


def parse_jbeam_table(
    tbl: Any,
    *,
    allow_inline_trailing_dict: bool = True,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Parse a jbeam section table into ``(row_dict, effective_modifiers)`` tuples.

    Rules:
      - Row 0 is the header (list of column names).
      - Dict rows update the running modifier dict for all following data rows.
      - List rows are mapped by header column index (never fixed column positions).
      - A trailing dict at the end of a data row applies only to that row (skipped when
        the column at that index is legitimately a dict-valued prop column).
    """
    if not isinstance(tbl, list) or not tbl or not isinstance(tbl[0], list):
        return []
    header = [str(h) for h in tbl[0]]
    n_hdr = len(header)
    running_mods: dict[str, Any] = {}
    out: list[tuple[dict[str, Any], dict[str, Any]]] = []

    for raw_row in tbl[1:]:
        if isinstance(raw_row, dict):
            for k, v in raw_row.items():
                if v == "":
                    running_mods.pop(k, None)
                else:
                    running_mods[k] = v
            continue
        if not isinstance(raw_row, list) or not raw_row:
            continue

        row_mods = dict(running_mods)
        data_end = len(raw_row)
        if allow_inline_trailing_dict and isinstance(raw_row[-1], dict):
            last_idx = len(raw_row) - 1
            col_name = header[last_idx] if last_idx < n_hdr else None
            if col_name is None or col_name not in _DICT_VALUED_COLUMNS:
                for k, v in raw_row[-1].items():
                    if v == "":
                        row_mods.pop(k, None)
                    else:
                        row_mods[k] = v
                data_end -= 1

        row_dict: dict[str, Any] = {}
        for idx in range(data_end):
            key = header[idx] if idx < n_hdr else f"_{idx}"
            row_dict[key] = raw_row[idx]
        out.append((row_dict, row_mods))

    return out


def dedup_part_slots(slots: list[SlotDef]) -> tuple[list[SlotDef], list[str]]:
    """Deduplicate slots with repeated names inside one part (last occurrence wins).

    Isolated as a single function per spec section 4.3. Matches BeamNG's
    lua/common/jbeam/slotSystem.lua where all rows are walked and later entries
    overwrite earlier ones in chosenPartsTree / slotPartMap.
    """
    last_idx: dict[str, int] = {}
    for idx, slot in enumerate(slots):
        last_idx[slot.name] = idx
    kept: list[SlotDef] = []
    dups: list[str] = []
    for idx, slot in enumerate(slots):
        if last_idx[slot.name] == idx:
            kept.append(slot)
        else:
            dups.append(slot.name)
    return kept, dups


def _vec3_differs(val: Any, default_xyz: tuple[float, float, float], eps: float = 1e-6) -> bool:
    if val is None or val == "":
        return False
    if isinstance(val, str):
        return True  # expression or non-numeric string
    if isinstance(val, dict):
        for axis, target in zip(("x", "y", "z"), default_xyz):
            comp = val.get(axis, target)
            if isinstance(comp, str):
                return True
            try:
                if abs(float(comp) - target) > eps:
                    return True
            except (TypeError, ValueError, OverflowError):
                return True
        return False
    if isinstance(val, (list, tuple)):
        for idx, target in enumerate(default_xyz):
            if idx >= len(val):
                continue
            comp = val[idx]
            if isinstance(comp, str):
                return True
            try:
                if abs(float(comp) - target) > eps:
                    return True
            except (TypeError, ValueError, OverflowError):
                return True
        return False
    return False


def _is_node_transform_key(key: str) -> bool:
    """Return True for BeamNG node transform or row-disable modifier keys."""
    if key in ("ignoreNodeOffset", "disable"):
        return True
    if key.startswith(("nodeOffset", "nodeMove", "nodeRotate")):
        return True
    return False


def _extract_groups_tuple(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str):
        s = raw.strip()
        return (s,) if s else ()
    if isinstance(raw, list):
        return tuple(str(g).strip() for g in raw if isinstance(g, str) and g.strip())
    return ()


def has_non_identity_modifiers(mods: dict[str, Any]) -> bool:
    """Return True if effective flexbody/prop modifiers include non-identity pos/rot/scale or offsets."""
    if not mods:
        return False
    if _vec3_differs(mods.get("pos"), (0.0, 0.0, 0.0)):
        return True
    if _vec3_differs(mods.get("rot"), (0.0, 0.0, 0.0)):
        return True
    if _vec3_differs(mods.get("scale"), (1.0, 1.0, 1.0)):
        return True
    for k, v in mods.items():
        if k.startswith(("nodeOffset", "nodeMove", "nodeRotate")):
            if _vec3_differs(v, (0.0, 0.0, 0.0)):
                return True
    return False


def _normalize_slot_types(raw: Any) -> list[str]:
    if isinstance(raw, str):
        return [raw] if raw else []
    if isinstance(raw, list):
        return [str(x) for x in raw if isinstance(x, str) and x]
    return []


def extract_part_def(part_name: str, part_data: dict[str, Any], source_file: str) -> PartDef:
    """Convert a parsed jbeam part dict into a normalized PartDef."""
    raw_st = part_data.get("slotType")
    slot_types = _normalize_slot_types(raw_st)

    info = part_data.get("information")
    title = ""
    if isinstance(info, dict) and isinstance(info.get("name"), str):
        title = info["name"]

    slots: list[SlotDef] = []
    if isinstance(part_data.get("slots"), list):
        for row, mods in parse_jbeam_table(part_data["slots"]):
            sname = row.get("type")
            if not isinstance(sname, str) or not sname:
                continue
            default = row.get("default")
            default_s = default if isinstance(default, str) else ""
            desc = row.get("description")
            desc_s = desc if isinstance(desc, str) else sname
            slots.append(
                SlotDef(
                    name=sname,
                    default=default_s,
                    description=desc_s,
                    allow_types=[sname],
                    deny_types=[],
                    fmt=1,
                    modifiers=mods,
                )
            )
    if isinstance(part_data.get("slots2"), list):
        for row, mods in parse_jbeam_table(part_data["slots2"]):
            sname = row.get("name")
            if not isinstance(sname, str) or not sname:
                continue
            default = row.get("default")
            default_s = default if isinstance(default, str) else ""
            desc = row.get("description")
            desc_s = desc if isinstance(desc, str) else sname
            allow = row.get("allowTypes")
            deny = row.get("denyTypes")
            slots.append(
                SlotDef(
                    name=sname,
                    default=default_s,
                    description=desc_s,
                    allow_types=list(allow) if isinstance(allow, list) else [],
                    deny_types=list(deny) if isinstance(deny, list) else [],
                    fmt=2,
                    modifiers=mods,
                )
            )

    meshes: list[MeshRef] = []
    if isinstance(part_data.get("flexbodies"), list):
        for row, mods in parse_jbeam_table(part_data["flexbodies"]):
            m = row.get("mesh")
            if isinstance(m, str) and m:
                meshes.append(
                    MeshRef(
                        kind="flex",
                        mesh=m,
                        is_expr=m.startswith("$"),
                        modifiers=mods,
                        raw_row=row,
                    )
                )
    light_props: list[MeshRef] = []
    if isinstance(part_data.get("props"), list):
        for row, mods in parse_jbeam_table(part_data["props"]):
            m = row.get("mesh")
            if isinstance(m, str) and m:
                if m in _NON_MESH_PROPS:
                    light_props.append(
                        MeshRef(
                            kind="light",
                            mesh=m,
                            is_expr=False,
                            modifiers=mods,
                            raw_row=row,
                        )
                    )
                else:
                    meshes.append(
                        MeshRef(
                            kind="prop",
                            mesh=m,
                            is_expr=m.startswith("$"),
                            modifiers=mods,
                            raw_row=row,
                        )
                    )

    nodes: list[NodeDef] = []
    if isinstance(part_data.get("nodes"), list):
        for row, mods in parse_jbeam_table(part_data["nodes"]):
            nid = row.get("id")
            if not isinstance(nid, str) or not nid:
                continue
            px = row.get("posX")
            py = row.get("posY")
            pz = row.get("posZ")
            if px is None or py is None or pz is None:
                continue
            nt_mods = {k: v for k, v in mods.items() if _is_node_transform_key(k)}
            nodes.append(
                NodeDef(
                    id=nid,
                    x=px,
                    y=py,
                    z=pz,
                    groups=_extract_groups_tuple(mods.get("group")),
                    modifiers=nt_mods,
                )
            )

    beams: list[BeamDef] = []
    if isinstance(part_data.get("beams"), list):
        for row, mods in parse_jbeam_table(part_data["beams"]):
            id1 = row.get("id1:")
            id2 = row.get("id2:")
            if not isinstance(id1, str) or not isinstance(id2, str) or not id1 or not id2:
                continue
            dis = mods.get("disable", False)
            if dis is True:
                continue
            beams.append(BeamDef(id1=id1, id2=id2, disable=dis))

    wheel_groups: list[WheelGroupDef] = []
    for ws in _WHEEL_SECTIONS:
        if isinstance(part_data.get(ws), list):
            for row, mods in parse_jbeam_table(part_data[ws]):
                dis = mods.get("disable", False)
                if dis is True:
                    continue
                g_raw = row.get("group") if row.get("group") else mods.get("group")
                hg_raw = row.get("hubGroup") if row.get("hubGroup") else mods.get("hubGroup")
                hcg_raw = row.get("hubcapGroup") if row.get("hubcapGroup") else mods.get("hubcapGroup")
                g_tup = _extract_groups_tuple(g_raw)
                hg_tup = _extract_groups_tuple(hg_raw)
                hcg_tup = _extract_groups_tuple(hcg_raw)
                if g_tup or hg_tup or hcg_tup:
                    nr = row.get("numRays") if "numRays" in row else mods.get("numRays")
                    wheel_groups.append(
                        WheelGroupDef(
                            groups=g_tup,
                            hub_groups=hg_tup,
                            hubcap_groups=hcg_tup,
                            num_rays=nr,
                            disable=dis,
                        )
                    )

    variables: list[VarDef] = []
    if isinstance(part_data.get("variables"), list):
        for row, _mods in parse_jbeam_table(part_data["variables"]):
            vname = row.get("name")
            if not isinstance(vname, str) or not vname:
                continue
            variables.append(
                VarDef(
                    name=vname,
                    var_type=str(row.get("type", "range")),
                    default=row.get("default"),
                    min_val=row.get("min"),
                    max_val=row.get("max"),
                )
            )

    raw_comp = part_data.get("components")
    components = dict(raw_comp) if isinstance(raw_comp, dict) else {}

    glow_map: dict[str, dict[str, str]] = {}
    raw_glow = part_data.get("glowMap")
    if isinstance(raw_glow, dict):
        for mat_key, gval in raw_glow.items():
            if not isinstance(mat_key, str) or not mat_key.strip() or not isinstance(gval, dict):
                continue
            entry_map: dict[str, str] = {}
            for state in ("off", "on", "on_intense"):
                sv = gval.get(state)
                if isinstance(sv, str) and sv.strip():
                    entry_map[state] = sv.strip()
            if entry_map:
                glow_map[mat_key.strip()] = entry_map

    raw_skin_name = part_data.get("skinName")
    raw_global_skin = part_data.get("globalSkin")
    raw_skin_type = part_data.get("skinType")
    skin_name = raw_skin_name.strip() if isinstance(raw_skin_name, str) else ""
    global_skin = raw_global_skin.strip() if isinstance(raw_global_skin, str) else ""
    skin_type = raw_skin_type.strip() if isinstance(raw_skin_type, str) else ""
    dc1 = part_data.get("default_color")
    dc2 = part_data.get("default_color_2")
    dc3 = part_data.get("default_color_3")
    default_colors = (
        dc1.strip() if isinstance(dc1, str) else "",
        dc2.strip() if isinstance(dc2, str) else "",
        dc3.strip() if isinstance(dc3, str) else "",
    )

    return PartDef(
        name=part_name,
        file=source_file,
        slot_types=slot_types,
        title=title,
        slots=slots,
        meshes=meshes,
        light_props=light_props,
        nodes=nodes,
        beams=beams,
        wheel_groups=wheel_groups,
        variables=variables,
        components=components,
        glow_map=glow_map,
        raw_slot_type=raw_st,
        skin_name=skin_name,
        global_skin=global_skin,
        skin_type=skin_type,
        default_colors=default_colors,
    )


class PartIndex:
    """Collection of parsed BeamNG jbeam parts."""

    def __init__(self) -> None:
        self.parts: dict[str, PartDef] = {}
        self.dup_parts: list[tuple[str, str, str]] = []
        self.jbeam_ok: int = 0
        self.jbeam_fail: list[tuple[str, str]] = []

    def add_jbeam_text(self, text: str, source_file: str) -> bool:
        try:
            doc = parse(text)
        except JbeamError as exc:
            self.jbeam_fail.append((source_file, str(exc)))
            return False
        if not isinstance(doc, dict):
            self.jbeam_fail.append((source_file, f"top-level {type(doc).__name__}"))
            return False
        self.jbeam_ok += 1
        for part_name, part_val in doc.items():
            if not isinstance(part_val, dict):
                continue
            if part_name in self.parts:
                self.dup_parts.append((part_name, source_file, self.parts[part_name].file))
            self.parts[part_name] = extract_part_def(part_name, part_val, source_file)
        return True
