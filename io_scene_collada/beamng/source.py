# SPDX-FileCopyrightText: 2026 Blender5-Collada Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Read-only BeamNG vehicle archive / folder scanner and session cache (pure Python, no bpy).

Never writes to or extracts from the BeamNG install directory; all zip access is strictly
read-only (``zipfile.ZipFile(path, "r")``).
"""

from __future__ import annotations

import os
import re
import zipfile
from dataclasses import dataclass, field
from typing import Any

from .lenient_json import JbeamError, parse
from .parts import PartIndex
from .resolve import PcConfig, choose_default_config, parse_pc

_NODE_TAG_RE = re.compile(rb"<node\b([^>]*)>")
_ATTR_NAME_RE = re.compile(rb'\bname="([^"]*)"')
_ATTR_ID_RE = re.compile(rb'\bid="([^"]*)"')
_INST_NAME_RE = re.compile(rb'<instance_geometry\b[^>]*?\bname="([^"]*)"')

_MAX_TEXT_ENTRY_BYTES = 64 * 1024 * 1024  # 64 MiB safety cap for json/jbeam/pc
_MAX_ZIP_ENTRIES = 50_000
_MAX_ZIP_ENTRY_BYTES = 1 * 1024 * 1024 * 1024       # 1 GiB
_MAX_ZIP_TOTAL_BYTES = 4 * 1024 * 1024 * 1024       # 4 GiB
_ZIP_RATIO_THRESHOLD_BYTES = 50 * 1024 * 1024       # 50 MB
_MAX_ZIP_RATIO = 200.0
_ZIP_READ_CHUNK_BYTES = 1024 * 1024                 # 1 MiB streaming chunk


def read_zip_entry_bounded(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo | str,
    *,
    max_entry_bytes: int = _MAX_ZIP_ENTRY_BYTES,
    max_total_bytes: int | None = _MAX_ZIP_TOTAL_BYTES,
    bytes_read: int = 0,
    ratio_threshold_bytes: int = _ZIP_RATIO_THRESHOLD_BYTES,
    max_ratio: float = _MAX_ZIP_RATIO,
) -> bytes:
    """Read a zip entry while streaming under hard byte and compression-ratio caps.

    Enforces limits both from the zip header and during actual decompression so
    spoofed headers cannot blow up memory.
    """
    zi = zf.getinfo(info) if isinstance(info, str) else info
    file_size = zi.file_size
    if file_size > max_entry_bytes:
        raise ValueError(
            f"Archive entry '{zi.filename}' exceeds uncompressed limit ({file_size} > {max_entry_bytes} bytes)"
        )
    if max_total_bytes is not None and bytes_read + file_size > max_total_bytes:
        raise ValueError(
            f"Archive total uncompressed size exceeds limit at '{zi.filename}'"
        )
    comp_size = max(zi.compress_size, 1)
    if file_size > ratio_threshold_bytes:
        ratio = file_size / comp_size
        if ratio > max_ratio:
            raise ValueError(
                f"Archive entry '{zi.filename}' exceeds compression ratio limit "
                f"({ratio:.1f}x > {max_ratio:.0f}x for {file_size} bytes)"
            )

    hard_cap = max_entry_bytes
    if max_total_bytes is not None:
        hard_cap = min(hard_cap, max(0, max_total_bytes - bytes_read))
    ratio_cap = max(ratio_threshold_bytes, int(comp_size * max_ratio))
    stream_cap = min(hard_cap, ratio_cap)

    chunks: list[bytes] = []
    total = 0
    with zf.open(zi, "r") as fp:
        while True:
            remaining = stream_cap - total
            chunk = fp.read(min(_ZIP_READ_CHUNK_BYTES, remaining + 1))
            if not chunk:
                break
            total += len(chunk)
            if total > hard_cap:
                raise ValueError(
                    f"Archive entry '{zi.filename}' exceeded uncompressed size limit during read"
                )
            if total > ratio_threshold_bytes and (total / comp_size) > max_ratio:
                raise ValueError(
                    f"Archive entry '{zi.filename}' exceeds compression ratio limit during read"
                )
            chunks.append(chunk)
    if not chunks:
        return b""
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _norm_path(raw: str) -> str:
    s = raw.replace("\\", "/")
    parts: list[str] = []
    for seg in s.split("/"):
        if not seg or seg == ".":
            continue
        if seg == "..":
            if parts:
                parts.pop()
            continue
        parts.append(seg)
    return "/".join(parts)


def _is_ignored_entry(norm: str) -> bool:
    parts = norm.split("/")
    if any(p == "__MACOSX" for p in parts):
        return True
    return parts[-1].startswith("._")


def extract_dae_node_names(dae_bytes: bytes) -> set[str]:
    """Fast scan of `<node>` `name` attributes (falling back to `id`) in any attribute order.

    Also includes `<instance_geometry name=...>` for compatibility, matching spec section 4.7.
    """
    names: set[str] = set()
    for attrs in _NODE_TAG_RE.findall(dae_bytes):
        m = _ATTR_NAME_RE.search(attrs) or _ATTR_ID_RE.search(attrs)
        if m:
            names.add(m.group(1).decode("utf-8", errors="replace"))
    for inst_m in _INST_NAME_RE.findall(dae_bytes):
        names.add(inst_m.decode("utf-8", errors="replace"))
    return names


@dataclass
class ConfigEntry:
    path: str          # normalized path inside archive or relative to root
    name: str          # stem, e.g. "13s_M"
    vehicle: str       # vehicle model folder name, e.g. "covet"
    config_type: str = ""  # from info_<config>.json "Config Type" (tooltip)
    pc: PcConfig | None = None
    default_paint_names: tuple[str, str, str] = ("", "", "")


@dataclass
class ModelFileEntry:
    path: str          # normalized path inside archive or relative to root
    size_bytes: int
    ext: str           # ".dae" or ".cdae"
    folder: str        # relative folder grouping ("" for root)
    vehicle: str       # detected vehicle folder if under vehicles/<model>/, else ""
    node_names: set[str] | None = None  # lazily populated or pre-indexed


@dataclass
class VehicleInfo:
    name: str
    default_pc: str | None = None
    configs: list[ConfigEntry] = field(default_factory=list)
    jbeam_files: list[str] = field(default_factory=list)
    default_paint_names: tuple[str, str, str] = ("", "", "")
    info_paints: dict[str, Any] = field(default_factory=dict)


class VehicleSource:
    """Read-only index over a BeamNG vehicle .zip archive or a loose vehicle folder on disk."""

    def __init__(self, path: str, *, is_zip: bool, vehicle_root_dir: str | None = None) -> None:
        self.path = os.path.abspath(path)
        self.is_zip = is_zip
        self.vehicle_root_dir = vehicle_root_dir  # for loose files: parent vehicles/ dir if found
        self.entries: dict[str, int] = {}         # norm_path -> size_bytes
        self.entries_ci: dict[str, str] = {}      # lower -> norm_path
        self.zip_orig_name: dict[str, str] = {}   # norm_path -> raw zip filename
        self.disk_paths: dict[str, str] = {}      # norm_path -> abs path on disk (loose mode)

        self.vehicles: dict[str, VehicleInfo] = {}
        self.part_index = PartIndex()
        self.dae_models: list[ModelFileEntry] = []
        self.cdae_models: list[ModelFileEntry] = []
        self.all_configs: list[ConfigEntry] = []
        self.common_path: str | None = None
        self.common_is_zip: bool = False
        self.warnings: list[str] = []

        self._dae_nodes_indexed: bool = False
        self._cdae_nodes_indexed: bool = False
        self._mesh_to_dae: dict[str, list[str]] = {}
        self._mesh_to_cdae: dict[str, list[str]] = {}
        self._zip_bytes_read: int = 0

    def scan(self, *, index_dae_nodes: bool = True) -> None:
        if self.is_zip:
            self._scan_zip(index_dae_nodes=index_dae_nodes)
        else:
            self._scan_loose_folder(index_dae_nodes=index_dae_nodes)
        self._locate_common()

    def _detect_vehicle_for_path(self, norm: str) -> str:
        parts = norm.split("/")
        if len(parts) >= 3 and parts[0].lower() == "vehicles":
            return parts[1]
        if not self.is_zip and self.vehicles:
            return next(iter(self.vehicles.keys()))
        return ""

    def _read_entry_bytes(
        self, zf: zipfile.ZipFile | None, norm: str, *, max_bytes: int = _MAX_ZIP_ENTRY_BYTES
    ) -> bytes:
        if self.is_zip:
            assert zf is not None
            data = read_zip_entry_bounded(
                zf,
                self.zip_orig_name[norm],
                max_entry_bytes=max_bytes,
                bytes_read=self._zip_bytes_read,
            )
            self._zip_bytes_read += len(data)
            return data
        with open(self.disk_paths[norm], "rb") as f:
            return f.read()

    def _scan_zip(self, *, index_dae_nodes: bool) -> None:
        with zipfile.ZipFile(self.path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > _MAX_ZIP_ENTRIES:
                raise ValueError(
                    f"Archive contains {len(infos)} entries, exceeding the {_MAX_ZIP_ENTRIES}-entry limit"
                )
            for info in sorted(infos, key=lambda i: i.filename):
                if info.is_dir():
                    continue
                norm = _norm_path(info.filename)
                if not norm or _is_ignored_entry(norm):
                    continue
                if norm not in self.entries:
                    self.entries[norm] = info.file_size
                    self.entries_ci[norm.lower()] = norm
                    self.zip_orig_name[norm] = info.filename
            self._parse_entries(zf, index_dae_nodes=index_dae_nodes)

    def _scan_loose_folder(self, *, index_dae_nodes: bool) -> None:
        base_dir = self.path if os.path.isdir(self.path) else os.path.dirname(self.path)
        # Walk up up to 4 levels to see if we sit inside a `vehicles/<model>` tree
        cur = base_dir
        veh_dir = None
        for _ in range(4):
            parent = os.path.dirname(cur)
            if os.path.basename(parent).lower() == "vehicles":
                veh_dir = parent
                break
            if not parent or parent == cur:
                break
            cur = parent
        self.vehicle_root_dir = veh_dir
        model_name = os.path.basename(cur if veh_dir else base_dir)
        scan_root = cur if veh_dir else base_dir
        prefix = f"vehicles/{model_name}"

        def _record_file(abs_p: str) -> None:
            rel = os.path.relpath(abs_p, scan_root)
            norm = _norm_path(f"{prefix}/{rel}")
            if not norm or _is_ignored_entry(norm):
                return
            try:
                sz = os.path.getsize(abs_p)
            except OSError:
                sz = 0
            self.entries[norm] = sz
            self.entries_ci[norm.lower()] = norm
            self.disk_paths[norm] = abs_p

        if veh_dir is None:
            # Outside a `vehicles/<model>/` tree: scan only direct files in base_dir
            # (non-recursive) so opening a loose file on Desktop/Downloads never walks subtrees.
            try:
                with os.scandir(scan_root) as it:
                    files = sorted(
                        (e.path for e in it if e.is_file(follow_symlinks=False)),
                        key=str.lower,
                    )
            except OSError:
                files = []
            for abs_p in files:
                _record_file(abs_p)
        else:
            # Inside `vehicles/<model>/`: allow bounded recursion (depth <= 3) for standard
            # vehicle subdirs (e.g. 3wheel/, tires/, skins/) without runaway walks.
            max_depth = 3
            for root, dirs, files in os.walk(scan_root):
                rel_dir = os.path.relpath(root, scan_root)
                depth = 0 if rel_dir == "." else rel_dir.count(os.sep) + 1
                if depth >= max_depth:
                    dirs[:] = []
                else:
                    dirs[:] = sorted(d for d in dirs if d != "__MACOSX" and not d.startswith("."))
                for fn in sorted(files):
                    _record_file(os.path.join(root, fn))
        self._parse_entries(None, index_dae_nodes=index_dae_nodes)

    def _parse_entries(self, zf: zipfile.ZipFile | None, *, index_dae_nodes: bool) -> None:
        info_json_by_vehicle: dict[str, dict[str, Any]] = {}
        config_info_by_key: dict[tuple[str, str], dict[str, Any]] = {}

        for norm, size_bytes in sorted(self.entries.items()):
            low = norm.lower()
            ext = os.path.splitext(low)[1]
            veh = self._detect_vehicle_for_path(norm)
            folder = norm.rsplit("/", 1)[0] if "/" in norm else ""

            if ext == ".jbeam":
                if size_bytes > _MAX_TEXT_ENTRY_BYTES:
                    self.warnings.append(f"Skipped oversized jbeam '{norm}'")
                    continue
                if veh:
                    vinfo = self.vehicles.setdefault(veh, VehicleInfo(name=veh))
                    vinfo.jbeam_files.append(norm)
                raw = self._read_entry_bytes(zf, norm, max_bytes=_MAX_TEXT_ENTRY_BYTES)
                self.part_index.add_jbeam_text(raw.decode("utf-8", errors="replace"), norm)

            elif ext == ".pc":
                if size_bytes > _MAX_TEXT_ENTRY_BYTES:
                    continue
                raw = self._read_entry_bytes(zf, norm, max_bytes=_MAX_TEXT_ENTRY_BYTES)
                stem = os.path.splitext(norm.rsplit("/", 1)[-1])[0]
                try:
                    pc_obj = parse_pc(raw.decode("utf-8", errors="replace"), norm)
                except (JbeamError, ValueError) as exc:
                    self.warnings.append(f"Could not parse config '{norm}': {exc}")
                    continue
                ce = ConfigEntry(path=norm, name=stem, vehicle=veh, pc=pc_obj)
                self.all_configs.append(ce)
                if veh:
                    self.vehicles.setdefault(veh, VehicleInfo(name=veh)).configs.append(ce)

            elif ext == ".json":
                bname = low.rsplit("/", 1)[-1]
                if bname == "info.json" and veh and size_bytes <= _MAX_TEXT_ENTRY_BYTES:
                    try:
                        doc = parse(
                            self._read_entry_bytes(zf, norm, max_bytes=_MAX_TEXT_ENTRY_BYTES).decode(
                                "utf-8", errors="replace"
                            )
                        )
                        if isinstance(doc, dict):
                            info_json_by_vehicle[veh] = doc
                    except JbeamError:
                        pass
                elif bname.startswith("info_") and veh and size_bytes <= _MAX_TEXT_ENTRY_BYTES:
                    cfg_key = bname[5:-5]  # strip "info_" and ".json"
                    try:
                        doc = parse(
                            self._read_entry_bytes(zf, norm, max_bytes=_MAX_TEXT_ENTRY_BYTES).decode(
                                "utf-8", errors="replace"
                            )
                        )
                        if isinstance(doc, dict):
                            config_info_by_key[(veh.lower(), cfg_key)] = doc
                    except JbeamError:
                        pass

            elif ext == ".dae":
                nodes = extract_dae_node_names(self._read_entry_bytes(zf, norm)) if index_dae_nodes else None
                entry = ModelFileEntry(
                    path=norm,
                    size_bytes=size_bytes,
                    ext=".dae",
                    folder=folder,
                    vehicle=veh,
                    node_names=nodes,
                )
                self.dae_models.append(entry)
                if nodes is not None:
                    for nm in nodes:
                        self._mesh_to_dae.setdefault(nm, []).append(norm)

            elif ext == ".cdae":
                self.cdae_models.append(
                    ModelFileEntry(
                        path=norm,
                        size_bytes=size_bytes,
                        ext=".cdae",
                        folder=folder,
                        vehicle=veh,
                        node_names=None,
                    )
                )

        if index_dae_nodes:
            self._dae_nodes_indexed = True

        # Attach info.json default_pc, defaultPaintName1..3, and info_<config>.json metadata
        def _extract_paint_names(d: dict[str, Any] | None) -> tuple[str, str, str]:
            if not isinstance(d, dict):
                return ("", "", "")
            vals: list[str] = []
            for key in ("defaultPaintName1", "defaultPaintName2", "defaultPaintName3"):
                v = d.get(key)
                vals.append(v.strip() if isinstance(v, str) and v.strip() else "")
            return (vals[0], vals[1], vals[2])

        for veh_name, vinfo in self.vehicles.items():
            idict = info_json_by_vehicle.get(veh_name)
            if idict:
                if isinstance(idict.get("default_pc"), str) and idict["default_pc"].strip():
                    vinfo.default_pc = idict["default_pc"].strip()
                vinfo.default_paint_names = _extract_paint_names(idict)
                if isinstance(idict.get("paints"), dict):
                    vinfo.info_paints = dict(idict["paints"])
            vinfo.configs.sort(key=lambda c: c.name.lower())
            for ce in vinfo.configs:
                cinfo = config_info_by_key.get((veh_name.lower(), ce.name.lower()))
                if cinfo and isinstance(cinfo.get("Config Type"), str):
                    ce.config_type = cinfo["Config Type"]
                c_paints = _extract_paint_names(cinfo)
                ce.default_paint_names = (
                    c_paints[0] or vinfo.default_paint_names[0],
                    c_paints[1] or vinfo.default_paint_names[1],
                    c_paints[2] or vinfo.default_paint_names[2],
                )

        # Remove vehicle folders that have neither jbeam nor configs (e.g. stray subdirs)
        for vname in [k for k, v in self.vehicles.items() if not v.jbeam_files and not v.configs]:
            del self.vehicles[vname]

    def _locate_common(self) -> None:
        if self.is_zip:
            if os.path.basename(self.path).lower() == "common.zip":
                self.common_path = None
                return
            sibling = os.path.join(os.path.dirname(self.path), "common.zip")
            if os.path.isfile(sibling):
                self.common_path = sibling
                self.common_is_zip = True
                return
        else:
            if self.vehicle_root_dir:
                c_dir = os.path.join(self.vehicle_root_dir, "common")
                if os.path.isdir(c_dir):
                    self.common_path = c_dir
                    self.common_is_zip = False
                    return
                c_zip = os.path.join(self.vehicle_root_dir, "common.zip")
                if os.path.isfile(c_zip):
                    self.common_path = c_zip
                    self.common_is_zip = True
                    return
        if _BEAMNG_INSTALL_DIR:
            c_path, c_is_zip = resolve_beamng_install_common(_BEAMNG_INSTALL_DIR)
            if c_path is not None:
                self.common_path = c_path
                self.common_is_zip = c_is_zip

    def ensure_dae_nodes_indexed(self) -> None:
        if self._dae_nodes_indexed:
            return
        zf = zipfile.ZipFile(self.path, "r") if self.is_zip else None
        try:
            for entry in self.dae_models:
                if entry.node_names is None:
                    entry.node_names = extract_dae_node_names(self._read_entry_bytes(zf, entry.path))
                for nm in entry.node_names:
                    self._mesh_to_dae.setdefault(nm, []).append(entry.path)
            self._dae_nodes_indexed = True
        finally:
            if zf is not None:
                zf.close()

    def ensure_cdae_nodes_indexed(self) -> None:
        if self._cdae_nodes_indexed:
            return
        import struct
        from ..cdae.msgpack_lite import MsgPackError, MsgPackReader
        from ..cdae.reader import CdaeError, SUPPORTED_CDAE_VERSION, read_cdae_bytes

        def _read_cdae_header_names(fh) -> set[str] | None:
            head8 = fh.read(8)
            if len(head8) != 8:
                return None
            ver_val, hsz = struct.unpack_from("<II", head8, 0)
            if (ver_val & 0xFF) != SUPPORTED_CDAE_VERSION or not (0 < hsz <= 4 * 1024 * 1024):
                return None
            hdr = MsgPackReader(fh.read(hsz)).read(zero_copy_bin=False)
            if isinstance(hdr, dict) and isinstance(hdr.get("objectNames"), list):
                obj_names = [s for s in hdr["objectNames"] if isinstance(s, str) and s]
                if obj_names:
                    return set(obj_names)
            return None

        zf = zipfile.ZipFile(self.path, "r") if self.is_zip else None
        try:
            for entry in self.cdae_models:
                if entry.node_names is None:
                    names: set[str] | None = None
                    # Fast path: read only the small MsgPack header for `objectNames`
                    try:
                        if self.is_zip:
                            assert zf is not None
                            with zf.open(self.zip_orig_name[entry.path], "r") as fh:
                                names = _read_cdae_header_names(fh)
                        else:
                            with open(self.disk_paths[entry.path], "rb") as fh:
                                names = _read_cdae_header_names(fh)
                    except (MsgPackError, OSError, ValueError):
                        names = None

                    if names is None:
                        try:
                            shape = read_cdae_bytes(self._read_entry_bytes(zf, entry.path))
                            names = set()
                            for obj in shape.objects:
                                ni = int(obj["name_index"])
                                if 0 <= ni < len(shape.names) and shape.names[ni]:
                                    names.add(shape.names[ni])
                            for node in shape.nodes:
                                ni = int(node["name_index"])
                                if 0 <= ni < len(shape.names) and shape.names[ni]:
                                    names.add(shape.names[ni])
                        except (CdaeError, Exception):
                            names = set()
                    entry.node_names = names
                for nm in entry.node_names:
                    self._mesh_to_cdae.setdefault(nm, []).append(entry.path)
            self._cdae_nodes_indexed = True
        finally:
            if zf is not None:
                zf.close()

    def all_dae_mesh_names(self) -> set[str]:
        self.ensure_dae_nodes_indexed()
        return set(self._mesh_to_dae.keys())

    def all_cdae_mesh_names(self) -> set[str]:
        self.ensure_cdae_nodes_indexed()
        return set(self._mesh_to_cdae.keys())

    def dae_files_for_meshes(self, mesh_names: set[str]) -> dict[str, set[str]]:
        """Map each .dae path to the subset of ``mesh_names`` it contains."""
        self.ensure_dae_nodes_indexed()
        result: dict[str, set[str]] = {}
        for nm in mesh_names:
            for dae_path in self._mesh_to_dae.get(nm, ()):
                result.setdefault(dae_path, set()).add(nm)
        return result

    def cdae_files_for_meshes(self, mesh_names: set[str]) -> dict[str, set[str]]:
        """Map each .cdae path to the subset of ``mesh_names`` it contains."""
        self.ensure_cdae_nodes_indexed()
        result: dict[str, set[str]] = {}
        for nm in mesh_names:
            for cdae_path in self._mesh_to_cdae.get(nm, ()):
                result.setdefault(cdae_path, set()).add(nm)
        return result

    def default_config_for_vehicle(self, vehicle_name: str) -> ConfigEntry | None:
        vinfo = self.vehicles.get(vehicle_name)
        if not vinfo or not vinfo.configs:
            return None
        chosen_path = choose_default_config([c.path for c in vinfo.configs], vinfo.default_pc)
        if chosen_path is None:
            return None
        for ce in vinfo.configs:
            if ce.path == chosen_path:
                return ce
        return vinfo.configs[0]

    def has_picker_choices(self, *, cdae_mode: bool = False) -> bool:
        """True when an interactive import should open the BeamNG picker dialog (spec 3.1)."""
        has_valid_configs = len(self.all_configs) > 0 and self.part_index.jbeam_ok > 0
        if not self.is_zip:
            return has_valid_configs
        models = self.cdae_models if cdae_mode else self.dae_models
        return len(models) > 1 or has_valid_configs


# Bounded LRU session cache for zip archives keyed by (abs_path, size, mtime_ns).
# Loose folders are not cached so edits to .jbeam/.pc files on disk are always picked up.
_MAX_SOURCE_CACHE = 16
_SOURCE_CACHE: dict[tuple[str, int, int], VehicleSource] = {}
_BEAMNG_INSTALL_DIR: str = ""


def set_beamng_install_dir(path: str) -> None:
    global _BEAMNG_INSTALL_DIR
    new_dir = path.strip() if path else ""
    if new_dir != _BEAMNG_INSTALL_DIR:
        # Cached vehicles remember whether common.zip was found; forget them so a newly set
        # (or changed) BeamNG folder applies to the next import without restarting Blender.
        _SOURCE_CACHE.clear()
    _BEAMNG_INSTALL_DIR = new_dir


def resolve_beamng_install_common(install_dir: str) -> tuple[str | None, bool]:
    """Resolve common.zip (or common/ folder) from a user-configured BeamNG install path (#15)."""
    if not install_dir:
        return None, False
    base = os.path.abspath(install_dir)
    if not os.path.isdir(base):
        return None, False
    for rel, is_zip in (
        (os.path.join("content", "vehicles", "common.zip"), True),
        (os.path.join("vehicles", "common.zip"), True),
        ("common.zip", True),
        (os.path.join("content", "vehicles", "common"), False),
        (os.path.join("vehicles", "common"), False),
    ):
        cand = os.path.join(base, rel)
        if is_zip and os.path.isfile(cand):
            return cand, True
        if not is_zip and os.path.isdir(cand):
            return cand, False
    return None, False


_DETECT_CACHE: dict[str, tuple[bool, str]] = {}


def clear_detect_cache() -> None:
    _DETECT_CACHE.clear()


def detect_beamng_install(install_dir: str) -> tuple[bool, str]:
    """Validate a BeamNG install folder and return (ok, human_status) (#15, cached per path #95)."""
    if not install_dir or not install_dir.strip():
        return False, "Not set (uses common.zip next to opened vehicle archives)"
    base = os.path.abspath(install_dir.strip())
    cached = _DETECT_CACHE.get(base)
    if cached is not None:
        return cached
    if not os.path.isdir(base):
        res = (False, "Folder does not exist")
        _DETECT_CACHE[base] = res
        return res
    c_path, _ = resolve_beamng_install_common(base)
    if c_path is None:
        res = (False, "common.zip not found under content/vehicles/ or vehicles/")
        _DETECT_CACHE[base] = res
        return res
    ver = ""
    vpath = os.path.join(base, "version.txt")
    if os.path.isfile(vpath):
        try:
            with open(vpath, encoding="utf-8", errors="replace") as f:
                ver = f.readline().strip()
        except OSError:
            pass
    res = (True, (f"Detected BeamNG.drive {ver}" if ver else f"Found {os.path.basename(c_path)}"))
    _DETECT_CACHE[base] = res
    return res


def source_cache_count() -> int:
    return len(_SOURCE_CACHE)


def clear_source_cache() -> None:
    _SOURCE_CACHE.clear()


def _cache_key(path: str) -> tuple[str, int, int]:
    abs_p = os.path.abspath(path)
    try:
        st = os.stat(abs_p)
        return (abs_p, st.st_size, st.st_mtime_ns)
    except OSError:
        return (abs_p, 0, 0)


def load_vehicle_source(path: str, *, index_dae_nodes: bool = True) -> VehicleSource:
    """Load (or return cached) VehicleSource for a .zip archive or loose file/folder."""
    abs_p = os.path.abspath(path)
    is_zip = os.path.isfile(abs_p) and os.path.splitext(abs_p)[1].lower() in (".zip", ".zae", ".kmz")
    if not is_zip:
        src = VehicleSource(abs_p, is_zip=False)
        src.scan(index_dae_nodes=index_dae_nodes)
        return src
    key = _cache_key(abs_p)
    cached = _SOURCE_CACHE.pop(key, None)
    if cached is not None:
        _SOURCE_CACHE[key] = cached
        if index_dae_nodes:
            cached.ensure_dae_nodes_indexed()
        return cached
    src = VehicleSource(abs_p, is_zip=True)
    src.scan(index_dae_nodes=index_dae_nodes)
    while len(_SOURCE_CACHE) >= _MAX_SOURCE_CACHE:
        _SOURCE_CACHE.pop(next(iter(_SOURCE_CACHE)))
    _SOURCE_CACHE[key] = src
    return src
