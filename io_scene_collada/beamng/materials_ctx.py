# SPDX-FileCopyrightText: 2026 Blender5-Collada Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared material table, texture lookup, and per-import material reuse for BeamNG imports."""

from __future__ import annotations

import hashlib
import os
import urllib.parse
import uuid
import zipfile
from typing import TYPE_CHECKING

import bpy

from ..beamng_materials import (
    BeamngMaterialSpec,
    alt_image_refs,
    iter_material_lookup_keys,
    lookup_material_spec,
    parse_beamng_materials_and_specs,
)
from .expr import eval_string_expr
from .lenient_json import parse as loads_lenient_json
from .pbr_nodes import apply_beamng_invis_material, apply_beamng_pbr_material
from .resolve import PcPaint, parse_paint_library
from .source import VehicleSource, _is_ignored_entry, _norm_path, load_vehicle_source, read_zip_entry_bounded

if TYPE_CHECKING:
    from bpy.types import Image, Material

_MAX_ZIP_ENTRY_BYTES = 1024 * 1024 * 1024       # 1 GiB per entry
_MAX_ZIP_TOTAL_BYTES = 4 * 1024 * 1024 * 1024   # 4 GiB total per import
_MAX_ZIP_RATIO = 100.0
_ZIP_RATIO_THRESHOLD_BYTES = 16 * 1024 * 1024

_IMPORT_TOKEN_PROP = "_beamng_import_token"
_ARCHIVE_ID_PROP = "beamng_archive_id"


def _archive_identity(path: str) -> str:
    """Return a short opaque identity hash for an archive (normcase abspath + size + mtime_ns)."""
    norm = os.path.normcase(os.path.abspath(path))
    try:
        st = os.stat(norm)
        payload = f"{norm}\0{st.st_size}\0{st.st_mtime_ns}"
    except OSError:
        payload = norm
    return hashlib.sha1(payload.encode("utf-8", errors="surrogateescape")).hexdigest()[:16]


class BeamngMaterialContext:
    """Shared material & texture context across all passes of one BeamNG vehicle import.

    - Builds one material table from every ``*.materials.json`` in the vehicle source
      and in ``common.zip`` (vehicle entries win on name clashes).
    - Resolves textures in the vehicle source first, then ``common.zip``.
    - Reuses materials created within this import by name (guarded by a per-import
      custom property token so pre-existing user materials are never reused).
    - Collects missing textures referenced in ``*.materials.json`` so the caller can
      emit a single summary warning per import.
    """

    def __init__(
        self,
        vehicle_src: VehicleSource,
        common_src: VehicleSource | None = None,
        *,
        pbr_mode: bool = True,
        rename_uvs: bool = False,
        lights_mode: str = "OFF",
        resolved_part_names: list[str] | None = None,
        resolved_vars: dict | None = None,
        resolved_components: dict | None = None,
        active_skins: dict[str, str] | None = None,
    ) -> None:
        self.sources: list[VehicleSource] = [vehicle_src]
        if common_src is not None and common_src.path != vehicle_src.path:
            self.sources.append(common_src)

        self.pbr_mode: bool = pbr_mode
        self.rename_uvs: bool = rename_uvs
        self.lights_mode: str = lights_mode
        self._resolved_part_names: list[str] = list(resolved_part_names) if resolved_part_names else []
        self._resolved_vars: dict = dict(resolved_vars) if resolved_vars else {}
        self._resolved_components: dict = dict(resolved_components) if resolved_components else {}
        self.active_skins: dict[str, str] = {
            k.strip(): v.strip() for k, v in (active_skins or {}).items() if isinstance(k, str) and isinstance(v, str) and v.strip()
        }
        self.import_token: str = uuid.uuid4().hex
        self.mat_maps: dict[str, list[str]] = {}
        self.mat_specs: dict[str, BeamngMaterialSpec] = {}
        self.glow_map: dict[str, dict[str, str]] = {}
        self.paint_library: dict[str, PcPaint] = {}
        self.warnings: list[str] = []
        self.missing_textures: list[str] = []
        self._missing_seen: set[str] = set()
        self.glass_fallback_materials: list[str] = []
        self._materials_by_name: dict[str, Material] = {}
        self._images_by_key: dict[tuple[int, str, str], Image] = {}
        self._archive_ids: dict[int, str] = {}
        self._alpha_cache: dict[int, bool] = {}
        self._open_zips: dict[int, zipfile.ZipFile] = {}
        self._bytes_read: int = 0
        self._probed_sibling_vehs: set[str] = set()

        # Pre-build deterministic basename index per source
        self._by_basename: list[dict[str, list[str]]] = []
        for src in self.sources:
            by_bn: dict[str, list[str]] = {}
            for norm in sorted(src.entries.keys()):
                if _is_ignored_entry(norm):
                    continue
                bn = norm.rsplit("/", 1)[-1].lower()
                by_bn.setdefault(bn, []).append(norm)
            self._by_basename.append(by_bn)

    def __enter__(self) -> BeamngMaterialContext:
        self._load_all_materials_json()
        self._load_glow_maps()
        self._load_paint_libraries()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        for zf in self._open_zips.values():
            try:
                zf.close()
            except Exception:
                pass
        self._open_zips.clear()

    def _get_zip(self, src_idx: int, src: VehicleSource) -> zipfile.ZipFile:
        zf = self._open_zips.get(src_idx)
        if zf is None:
            zf = zipfile.ZipFile(src.path, "r")
            self._open_zips[src_idx] = zf
        return zf

    def _read_entry_bytes(self, src_idx: int, src: VehicleSource, norm_path: str) -> bytes:
        if src.is_zip:
            orig_name = src.zip_orig_name.get(norm_path)
            if orig_name is None:
                return b""
            zf = self._get_zip(src_idx, src)
            data = read_zip_entry_bounded(
                zf,
                orig_name,
                max_entry_bytes=_MAX_ZIP_ENTRY_BYTES,
                max_total_bytes=_MAX_ZIP_TOTAL_BYTES,
                bytes_read=self._bytes_read,
                ratio_threshold_bytes=_ZIP_RATIO_THRESHOLD_BYTES,
                max_ratio=_MAX_ZIP_RATIO,
            )
            self._bytes_read += len(data)
            return data

        disk_path = src.disk_paths.get(norm_path)
        if not disk_path or not os.path.isfile(disk_path):
            return b""
        with open(disk_path, "rb") as f:
            return f.read()

    def _scan_source_materials(
        self, src_idx: int, src: VehicleSource
    ) -> tuple[dict[str, list[str]], dict[str, BeamngMaterialSpec]]:
        mat_entries: list[str] = []
        for norm in src.entries:
            if _is_ignored_entry(norm):
                continue
            bname = norm.rsplit("/", 1)[-1].lower()
            if bname.endswith(".materials.json"):
                mat_entries.append(norm)
        # Shallowest first, then alphabetical
        mat_entries.sort(key=lambda p: (p.count("/"), p.lower()))

        merged: dict[str, list[str]] = {}
        specs: dict[str, BeamngMaterialSpec] = {}
        for norm in mat_entries:
            try:
                raw = self._read_entry_bytes(src_idx, src, norm)
                if not raw:
                    continue
                text = raw.decode("utf-8", errors="replace")
                parsed, parsed_specs = parse_beamng_materials_and_specs(text, include_specs=self.pbr_mode)
                for k, refs in parsed.items():
                    cur = merged.setdefault(k, [])
                    for r in refs:
                        if r not in cur:
                            cur.append(r)
                for k, sp in parsed_specs.items():
                    if k not in specs:
                        specs[k] = sp
            except Exception as exc:
                self.warnings.append(f"Could not parse '{norm}': {exc}")
        return merged, specs

    def _load_all_materials_json(self) -> None:
        # Load common.zip first, then overwrite any clashing keys with vehicle entries.
        combined: dict[str, list[str]] = {}
        combined_specs: dict[str, BeamngMaterialSpec] = {}
        if len(self.sources) > 1:
            com_maps, com_specs = self._scan_source_materials(1, self.sources[1])
            combined.update(com_maps)
            combined_specs.update(com_specs)
        veh_maps, veh_specs = self._scan_source_materials(0, self.sources[0])
        combined.update(veh_maps)
        combined_specs.update(veh_specs)
        self.mat_maps = combined
        self.mat_specs = combined_specs

    def _load_glow_maps(self) -> None:
        """Collect jbeam glowMap entries: config's resolved parts first, then vehicle zip, then common.zip."""
        gm: dict[str, dict[str, str]] = {}

        def _add_part_glow(part) -> None:
            for mat_key, state_map in part.glow_map.items():
                k = mat_key.strip().lower()
                if k and k not in gm:
                    gm[k] = dict(state_map)

        # 1. Active config's resolved parts first
        if self._resolved_part_names:
            veh_parts = self.sources[0].part_index.parts
            com_parts = self.sources[1].part_index.parts if len(self.sources) > 1 else {}
            for pname in self._resolved_part_names:
                p = veh_parts.get(pname) or com_parts.get(pname)
                if p is not None and p.glow_map:
                    _add_part_glow(p)

        # 2. All jbeam parts in vehicle zip, then 3. all jbeam parts in common.zip
        for src in self.sources:
            for p in sorted(src.part_index.parts.values(), key=lambda x: (x.file.lower(), x.name.lower())):
                if p.glow_map:
                    _add_part_glow(p)

        self.glow_map = gm

    def resolve_glow_target(self, *names: str) -> str | None:
        """If any of ``names`` is a jbeam glowMap placeholder, return the mapped real material name."""
        if not self.glow_map:
            return None
        for cand in iter_material_lookup_keys(*names):
            entry = self.glow_map.get(cand)
            if entry is not None:
                order = ("on", "on_intense", "off") if self.lights_mode == "ON" else ("off", "on", "on_intense")
                for st_key in order:
                    raw = entry.get(st_key)
                    if not raw:
                        continue
                    if isinstance(raw, str) and raw.strip().startswith("$="):
                        val = eval_string_expr(raw, self._resolved_vars, self._resolved_components)
                        if val:
                            return val
                        continue
                    return raw
        return None

    def _load_paint_libraries(self) -> None:
        """Load *.paintLibrary.json from common.zip / vehicles/common/ (and vehicle source if any)."""
        lib: dict[str, PcPaint] = {}
        # Scan common first, then vehicle (so vehicle overrides if both define a paint)
        order = list(reversed(range(len(self.sources))))
        for src_idx in order:
            src = self.sources[src_idx]
            entries = [
                norm
                for norm in sorted(src.entries.keys())
                if not _is_ignored_entry(norm) and norm.lower().endswith(".paintlibrary.json")
            ]
            for norm in entries:
                try:
                    raw = self._read_entry_bytes(src_idx, src, norm)
                    if not raw:
                        continue
                    doc = loads_lenient_json(raw.decode("utf-8", errors="replace"))
                    lib.update(parse_paint_library(doc))
                except Exception as exc:
                    self.warnings.append(f"Could not parse paint library '{norm}': {exc}")
        self.paint_library = lib

    def resolve_default_paints(
        self,
        paint_names: tuple[str, str, str],
        *,
        vehicle_info_paints: dict | None = None,
    ) -> list[PcPaint]:
        """Resolve defaultPaintName1..3 via paint libraries (and vehicle info.json paints)."""
        if not any(paint_names):
            return []
        pool: dict[str, PcPaint] = dict(self.paint_library)
        if vehicle_info_paints:
            pool.update(parse_paint_library(vehicle_info_paints))

        resolved: list[PcPaint] = []
        missing: list[str] = []
        for nm in paint_names:
            if not nm:
                resolved.append(PcPaint())
                continue
            hit = pool.get(nm.strip().lower())
            if hit is not None:
                resolved.append(hit)
            else:
                resolved.append(PcPaint())
                if nm not in missing:
                    missing.append(nm)
        if missing:
            self.warnings.append(
                f"Default paint(s) not found in paint library (using white): {', '.join(missing)}"
            )
        return resolved

    def resolve_skin_target(self, *names: str) -> str | None:
        """Resolve an active BeamNG skin material key (e.g. ``covet.skin.custom`` or ``etk800_interior.skin_interior.beige``)."""
        if not self.active_skins:
            return None
        base_keys = list(iter_material_lookup_keys(*names))
        if not base_keys:
            return None
        # Check exact <base>.<slot>.<val> first (slot-specific skins and global .skin.<val>)
        for s_slot, s_val in self.active_skins.items():
            if not s_val:
                continue
            slot_low = s_slot.strip().lower() or "skin"
            val_low = s_val.strip().lower()
            for bk in base_keys:
                cand = f"{bk}.{slot_low}.{val_low}"
                if (self.pbr_mode and cand in self.mat_specs) or cand in self.mat_maps:
                    return cand
            # Fallback: strip trailing '_main' if a .dae names the base material '<veh>_main'
            for bk in base_keys:
                if bk.endswith("_main") and len(bk) > 5:
                    cand = f"{bk[:-5]}.{slot_low}.{val_low}"
                    if (self.pbr_mode and cand in self.mat_specs) or cand in self.mat_maps:
                        return cand
        return None

    def apply_material(self, ma: Material, *names: str, dae_dir: str = "") -> bool:
        """Apply full v1.5 PBR node tree (or invisible lamp/dummy shader) if applicable."""
        if names and names[0] and not ma.get("beamng_base_material"):
            ma["beamng_base_material"] = names[0]
        if "invis" in iter_material_lookup_keys(*names):
            apply_beamng_invis_material(ma)
            return True
        glow_target = self.resolve_glow_target(*names)
        if glow_target is not None:
            ma["beamng_glow_source"] = glow_target
            if glow_target.strip().lower() == "invis":
                apply_beamng_invis_material(ma)
                return True
        skin_target = self.resolve_skin_target(*names) if glow_target is None else None
        if skin_target is not None:
            ma["beamng_active_skin_mat"] = skin_target
        elif "beamng_active_skin_mat" in ma:
            del ma["beamng_active_skin_mat"]
        if not self.pbr_mode or not self.mat_specs:
            return False
        primary_target = glow_target or skin_target
        lookup_names = (primary_target, *names) if primary_target is not None else names
        spec = lookup_material_spec(self.mat_specs, *lookup_names)
        if spec is None or not spec.is_v15:
            return False
        apply_beamng_pbr_material(ma, spec, self, dae_dir=dae_dir)
        return True

    def rebuild_material_in_place(self, ma: Material, *, dae_dir: str = "") -> bool:
        """Rebuild an existing Blender material's shader graph for ``self.active_skins`` (or normal base paint)."""
        base_name = str(ma.get("beamng_base_material") or ma.name)
        if self.apply_material(ma, base_name, ma.name, dae_dir=dae_dir):
            return True
        # Base-color-only fallback if material is not v1.5 PBR
        skin_target = self.resolve_skin_target(base_name, ma.name)
        lookup = (skin_target, base_name, ma.name) if skin_target else (base_name, ma.name)
        tex_refs: list[str] = []
        for key in iter_material_lookup_keys(*lookup):
            refs = self.mat_maps.get(key)
            if refs:
                tex_refs = refs
                break
        if not tex_refs:
            return False
        ma.use_nodes = True
        nt = ma.node_tree
        if nt is None:
            return False
        nt.nodes.clear()
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out_node = nt.nodes.new("ShaderNodeOutputMaterial")
        out_node.location = (300, 0)
        nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
        for ref in tex_refs:
            ima = self.load_texture(ref, dae_dir=dae_dir, colorspace="sRGB")
            if ima is not None:
                tn = nt.nodes.new("ShaderNodeTexImage")
                tn.image = ima
                tn.location = (-320, 0)
                nt.links.new(tn.outputs["Color"], bsdf.inputs["Base Color"])
                return True
        return False

    def get_or_create_override_material(
        self,
        dst_name: str,
        *,
        source_mat: Material | None = None,
        dae_dir: str = "",
    ) -> Material:
        """Return (or create) a replacement Blender material for jbeam ``materialOverride``."""
        reused = self.get_reusable_material(dst_name)
        if reused is not None:
            return reused

        glow_target = self.resolve_glow_target(dst_name)
        skin_target = self.resolve_skin_target(dst_name) if glow_target is None else None
        primary_target = glow_target or skin_target
        lookup_names = (primary_target, dst_name) if primary_target is not None else (dst_name,)
        has_spec = bool(self.pbr_mode and lookup_material_spec(self.mat_specs, *lookup_names) is not None)
        tex_refs: list[str] = []
        if not has_spec:
            for key in iter_material_lookup_keys(*lookup_names):
                refs = self.mat_maps.get(key)
                if refs:
                    tex_refs = refs
                    break

        if not has_spec and not tex_refs and glow_target is None and skin_target is None and source_mat is not None:
            ma = source_mat.copy()
            ma.name = dst_name
            self.register_material(dst_name, ma)
            return ma

        ma = bpy.data.materials.new(name=dst_name)
        ma.use_nodes = True
        self.register_material(dst_name, ma)
        if self.apply_material(ma, dst_name, dae_dir=dae_dir):
            return ma

        if tex_refs and ma.node_tree is not None:
            bsdf = next((n for n in ma.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is not None:
                loaded_img = None
                for ref in tex_refs:
                    loaded_img = self.load_texture(ref, dae_dir=dae_dir, colorspace="sRGB")
                    if loaded_img is not None:
                        break
                if loaded_img is not None:
                    tex_node = ma.node_tree.nodes.new("ShaderNodeTexImage")
                    tex_node.image = loaded_img
                    ma.node_tree.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
                else:
                    self.record_missing_textures(tex_refs)
        return ma

    def record_glass_fallback(self, mat_name: str) -> None:
        if mat_name not in self.glass_fallback_materials:
            self.glass_fallback_materials.append(mat_name)

    def get_reusable_material(self, mat_name: str) -> Material | None:
        """Return a material already created in this import, never a pre-existing user material."""
        ma = self._materials_by_name.get(mat_name)
        if ma is None:
            return None
        try:
            if ma.get(_IMPORT_TOKEN_PROP) == self.import_token:
                return ma
        except ReferenceError:
            self._materials_by_name.pop(mat_name, None)
        return None

    def register_material(self, mat_name: str, ma: Material) -> None:
        """Tag a newly created material as owned by this import and cache it for reuse."""
        ma[_IMPORT_TOKEN_PROP] = self.import_token
        self._materials_by_name[mat_name] = ma

    def _resolve_in_source(
        self,
        src_idx: int,
        src: VehicleSource,
        raw_uri: str,
        *,
        dae_dir: str = "",
    ) -> str | None:
        raw = urllib.parse.unquote(raw_uri.strip())
        if raw.lower().startswith("file:///"):
            raw = raw[8:]
        elif raw.lower().startswith("file://"):
            raw = raw[7:]
        raw = raw.replace("\\", "/")
        bname = raw.rsplit("/", 1)[-1]

        def _try(path_str: str) -> str | None:
            norm = _norm_path(path_str)
            if not norm:
                return None
            if norm in src.entries:
                return norm
            return src.entries_ci.get(norm.lower())

        candidates: list[str] = []
        if dae_dir:
            candidates.append(f"{dae_dir}/{raw}")
        candidates.append(raw)

        if bname:
            if dae_dir:
                candidates.append(f"{dae_dir}/{bname}")
            candidates.append(bname)
            for sub in ("textures", "Textures", "images", "Images", "maps"):
                if dae_dir:
                    candidates.append(f"{dae_dir}/{sub}/{bname}")
                candidates.append(f"{sub}/{bname}")

        for cand in candidates:
            hit = _try(cand)
            if hit is not None:
                return hit

        if bname:
            matches = self._by_basename[src_idx].get(bname.lower())
            if matches:
                return matches[0]
        return None

    def _maybe_add_sibling_vehicle_source(self, raw_ref: str) -> int | None:
        """Lazily mount a sibling <vehicle>.zip (or folder) when raw_ref names vehicles/<other>/... (#56)."""
        norm = _norm_path(urllib.parse.unquote(raw_ref))
        parts = norm.split("/")
        if len(parts) < 3 or parts[0].lower() != "vehicles":
            return None
        veh = parts[1].lower()
        if not veh or veh in ("common", ".") or veh in self._probed_sibling_vehs:
            return None
        self._probed_sibling_vehs.add(veh)

        primary = self.sources[0]
        search_dirs: list[str] = []
        if primary.is_zip:
            search_dirs.append(os.path.dirname(primary.path))
        elif primary.vehicle_root_dir:
            search_dirs.append(primary.vehicle_root_dir)
        else:
            parent = os.path.dirname(primary.path)
            if parent:
                search_dirs.append(parent)

        existing_paths = {os.path.normcase(os.path.abspath(s.path)) for s in self.sources}
        cand_path: str | None = None
        for sdir in search_dirs:
            if not sdir or not os.path.isdir(sdir):
                continue
            zpath = os.path.join(sdir, f"{veh}.zip")
            if os.path.isfile(zpath):
                cand_path = zpath
                break
            fpath = os.path.join(sdir, veh)
            if os.path.isdir(fpath):
                cand_path = fpath
                break
        if cand_path is None or os.path.normcase(os.path.abspath(cand_path)) in existing_paths:
            return None
        try:
            sib_src = load_vehicle_source(cand_path, index_dae_nodes=False)
        except Exception:
            return None

        src_idx = len(self.sources)
        self.sources.append(sib_src)
        by_bn: dict[str, list[str]] = {}
        for entry_norm in sorted(sib_src.entries.keys()):
            if _is_ignored_entry(entry_norm):
                continue
            bn = entry_norm.rsplit("/", 1)[-1].lower()
            by_bn.setdefault(bn, []).append(entry_norm)
        self._by_basename.append(by_bn)
        return src_idx

    def load_texture(self, raw_ref: str, *, dae_dir: str = "", colorspace: str = "sRGB") -> Image | None:
        """Look up and load a texture from the vehicle source, common.zip, or a referenced sibling vehicle zip."""
        refs = alt_image_refs(raw_ref)
        if not refs:
            return None

        def _search_source(src_idx: int) -> Image | None:
            src = self.sources[src_idx]
            for ref in refs:
                norm_entry = self._resolve_in_source(src_idx, src, ref, dae_dir=dae_dir)
                if norm_entry is None:
                    continue

                cache_key = (src_idx, norm_entry, colorspace)
                cached = self._images_by_key.get(cache_key)
                if cached is not None:
                    try:
                        _ = cached.name
                        return cached
                    except ReferenceError:
                        self._images_by_key.pop(cache_key, None)

                img = self._load_source_image(src_idx, src, norm_entry, colorspace=colorspace)
                if img is not None:
                    self._images_by_key[cache_key] = img
                    return img
            return None

        for src_idx in range(len(self.sources)):
            img = _search_source(src_idx)
            if img is not None:
                return img

        sib_idx = self._maybe_add_sibling_vehicle_source(raw_ref)
        if sib_idx is not None:
            return _search_source(sib_idx)
        return None

    def _load_source_image(
        self, src_idx: int, src: VehicleSource, norm_entry: str, *, colorspace: str = "sRGB"
    ) -> Image | None:
        if not src.is_zip:
            disk_path = src.disk_paths.get(norm_entry)
            if not disk_path or not os.path.isfile(disk_path):
                return None
            try:
                norm_disk = os.path.normcase(os.path.abspath(disk_path))
                for ex in bpy.data.images:
                    ex_fp = bpy.path.abspath(ex.filepath)
                    if ex_fp and os.path.normcase(os.path.abspath(ex_fp)) == norm_disk:
                        if ex.colorspace_settings.name == colorspace:
                            return ex
                img = bpy.data.images.load(disk_path, check_existing=False)
                if colorspace != "sRGB":
                    img.colorspace_settings.name = colorspace
                return img
            except Exception as exc:
                self.warnings.append(f"Could not decode texture '{norm_entry}': {exc}")
                return None

        archive_id = self._archive_ids.get(src_idx)
        if archive_id is None:
            archive_id = _archive_identity(src.path)
            self._archive_ids[src_idx] = archive_id
        target_fp = f"//{os.path.basename(src.path)}/{norm_entry}"
        for ex in bpy.data.images:
            if (
                ex.filepath == target_fp
                and ex.colorspace_settings.name == colorspace
                and ex.has_data
                and ex.get(_ARCHIVE_ID_PROP) == archive_id
            ):
                return ex

        try:
            data = self._read_entry_bytes(src_idx, src, norm_entry)
        except Exception as exc:
            self.warnings.append(f"Could not read archive texture '{norm_entry}': {exc}")
            return None
        if not data:
            self.warnings.append(f"Archive texture is empty: {norm_entry}")
            return None

        name = norm_entry.rsplit("/", 1)[-1] or "Image"
        img = None
        try:
            img = bpy.data.images.new(name, 8, 8)
            img.filepath = target_fp
            img[_ARCHIVE_ID_PROP] = archive_id
            img.pack(data=data, data_len=len(data))
            img.source = "FILE"
            if colorspace != "sRGB":
                img.colorspace_settings.name = colorspace
            px_len = len(img.pixels)
            if not img.has_data or px_len == 0:
                raise RuntimeError("image data could not be decoded")
            return img
        except Exception as exc:
            self.warnings.append(f"Could not decode archive texture '{norm_entry}': {exc}")
            if img is not None:
                try:
                    bpy.data.images.remove(img)
                except Exception:
                    pass
            return None

    def record_missing_textures(self, refs: list[str]) -> None:
        for ref in refs:
            key = ref.replace("\\", "/").strip().lower()
            if key and key not in self._missing_seen:
                self._missing_seen.add(key)
                self.missing_textures.append(ref)

    def format_missing_textures_warning(self, max_names: int = 5) -> str | None:
        n = len(self.missing_textures)
        if n == 0:
            return None
        preview_list = [os.path.basename(r.replace("\\", "/")) or r for r in self.missing_textures[:max_names]]
        preview = ", ".join(preview_list)
        if n > max_names:
            preview += f", ... (+{n - max_names} more)"
        return f"{n} texture(s) named in *.materials.json missing from vehicle and common archives: {preview}"
