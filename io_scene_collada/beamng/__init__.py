# SPDX-FileCopyrightText: 2026 Blender5-Collada Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""BeamNG.drive vehicle archive indexing, jbeam/.pc parsing, and config resolution.

All modules in this package except ``picker.py`` are pure Python (no ``bpy`` dependency)
so they can be unit-tested and run directly with standard Python.
"""

from __future__ import annotations

from .expr import eval_mesh_expr, eval_modifier_expr, extract_string_literals
from .lenient_json import JbeamError, parse
from .parts import (
    BeamDef,
    MeshRef,
    NodeDef,
    PartDef,
    PartIndex,
    SlotDef,
    VarDef,
    dedup_part_slots,
    has_non_identity_modifiers,
    parse_jbeam_table,
)
from .resolve import (
    PcConfig,
    PropPlacement,
    ResolvedBeam,
    ResolvedConfig,
    ResolvedLight,
    ResolvedMesh,
    ResolvedNode,
    ResolvedPart,
    apply_node_transforms_pure,
    choose_default_config,
    choose_main_part,
    collect_available_skins,
    compute_prop_placement_pure,
    merge_part_components,
    parse_pc,
    resolve_config,
    resolve_missing_part_fallback,
)
from .source import (
    ConfigEntry,
    ModelFileEntry,
    VehicleInfo,
    VehicleSource,
    clear_source_cache,
    extract_dae_node_names,
    load_vehicle_source,
)

__all__ = [
    "BeamDef",
    "ConfigEntry",
    "JbeamError",
    "MeshRef",
    "ModelFileEntry",
    "NodeDef",
    "PartDef",
    "PartIndex",
    "PcConfig",
    "PropPlacement",
    "ResolvedBeam",
    "ResolvedConfig",
    "ResolvedLight",
    "ResolvedMesh",
    "ResolvedNode",
    "ResolvedPart",
    "SlotDef",
    "VarDef",
    "VehicleInfo",
    "VehicleSource",
    "apply_node_transforms_pure",
    "choose_default_config",
    "choose_main_part",
    "collect_available_skins",
    "clear_source_cache",
    "compute_prop_placement_pure",
    "dedup_part_slots",
    "eval_mesh_expr",
    "eval_modifier_expr",
    "extract_dae_node_names",
    "extract_string_literals",
    "has_non_identity_modifiers",
    "load_vehicle_source",
    "merge_part_components",
    "parse",
    "parse_jbeam_table",
    "parse_pc",
    "resolve_config",
    "resolve_missing_part_fallback",
]
