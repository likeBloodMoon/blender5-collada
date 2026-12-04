# SPDX-FileCopyrightText: 2009-2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Animation library reading, F-curve population, and object/joint animation import."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import TYPE_CHECKING

import bpy
from mathutils import Euler, Matrix, Vector

from ..collada_utils import (
    create_fcurve_on_channelbag,
    dae_flat_to_matrix,
    ensure_action_and_channelbag,
    fov_to_focallength,
)
from .xml_parse import (
    _find_child,
    _find_children,
    _parse_floats,
    _parse_strings,
    _slice_accessor_array,
    _strip_ns,
    _uri_to_local_id,
)

if TYPE_CHECKING:
    from bpy.types import Object

@dataclass
class _AnimChannelData:
    target: str
    times: list[float]
    values: list[float]
    stride: int
    interps: list[str]
    in_tangents: list[float]
    out_tangents: list[float]


class AnimationMixin:
    def _read_library_animations(self, lib: ET.Element) -> None:
        for anim in _find_children(lib, "animation"):
            self._read_animation_elem(anim)

    def _read_animation_elem(self, anim: ET.Element) -> None:
        # Recurse nested <animation> elements
        for sub in _find_children(anim, "animation"):
            self._read_animation_elem(sub)

        float_sources: dict[str, tuple[list[float], int]] = {}
        name_sources: dict[str, list[str]] = {}
        for src in _find_children(anim, "source"):
            sid = src.attrib.get("id", "")
            stride = 1
            acc = None
            tc = _find_child(src, "technique_common")
            if tc is not None:
                acc = _find_child(tc, "accessor")
                if acc is not None and "stride" in acc.attrib:
                    try:
                        stride = int(acc.attrib["stride"])
                    except ValueError:
                        self.warnings.append(
                            f"Invalid stride '{acc.attrib['stride']}' in animation source '{sid}'"
                        )
                        continue
            if stride <= 0:
                self.warnings.append(f"Invalid stride {stride} in animation source '{sid}'")
                continue
            fa = _find_child(src, "float_array")
            if fa is not None:
                floats_raw = _parse_floats(fa.text)
                float_sources[sid] = (
                    _slice_accessor_array(floats_raw, acc, stride, self.warnings, f"animation source '{sid}'"),
                    stride,
                )
            na = _find_child(src, "Name_array")
            if na is None:
                na = _find_child(src, "IDREF_array")
            if na is not None:
                names_raw = _parse_strings(na.text)
                name_sources[sid] = _slice_accessor_array(
                    names_raw, acc, stride, self.warnings, f"animation source '{sid}'"
                )

        samplers: dict[str, dict[str, str]] = {}
        for samp in _find_children(anim, "sampler"):
            sid = samp.attrib.get("id", "")
            smap: dict[str, str] = {}
            for inp in _find_children(samp, "input"):
                smap[inp.attrib.get("semantic", "")] = _uri_to_local_id(inp.attrib.get("source"))
            samplers[sid] = smap

        for ch in _find_children(anim, "channel"):
            samp_id = _uri_to_local_id(ch.attrib.get("source"))
            target = ch.attrib.get("target", "")
            smap = samplers.get(samp_id)
            if not smap or not target:
                continue
            times, _ = float_sources.get(smap.get("INPUT", ""), ([], 1))
            values, stride = float_sources.get(smap.get("OUTPUT", ""), ([], 1))
            interps = name_sources.get(smap.get("INTERPOLATION", ""), [])
            in_tan, _ = float_sources.get(smap.get("IN_TANGENT", ""), ([], 2))
            out_tan, _ = float_sources.get(smap.get("OUT_TANGENT", ""), ([], 2))
            if times and values:
                self.animations.append(
                    _AnimChannelData(
                        target=target,
                        times=times,
                        values=values,
                        stride=stride,
                        interps=interps,
                        in_tangents=in_tan,
                        out_tangents=out_tan,
                    )
                )

    def _apply_animations(self) -> None:
        if not self.animations:
            return
        fps = self.scene.render.fps / self.scene.render.fps_base

        joint_decomposed: dict[str, list[tuple[str, str, _AnimChannelData]]] = {}

        for ch in self.animations:
            if "/" not in ch.target:
                continue
            target_id, prop_part = ch.target.split("/", 1)
            axis_part = ""
            if "." in prop_part:
                prop_name, axis_part = prop_part.split(".", 1)
            else:
                prop_name = prop_part

            # Check if target is a joint node
            if target_id in self.joint_arm_by_id:
                ob_arm = self.joint_arm_by_id[target_id]
                bname = self.joint_bone_name_by_id[target_id]
                jnode = self.joint_elem_by_id[target_id]
                if ch.stride == 16:
                    self._apply_joint_matrix_animation(ob_arm, bname, jnode, ch, fps)
                else:
                    joint_decomposed.setdefault(target_id, []).append((prop_name, axis_part, ch))
                continue

            # Check if target is an object node
            ob = self.object_by_node_id.get(target_id)
            if ob is not None:
                if ch.stride == 16:
                    self._apply_object_matrix_animation(ob, ch, fps)
                else:
                    self._apply_decomposed_animation(
                        ob, "", prop_name, axis_part, ch, fps, node_elem=self.node_elem_by_id.get(target_id)
                    )
                continue

            # Check camera
            if target_id in self.cameras_by_id:
                cam = self.cameras_by_id[target_id]
                _, cbag = ensure_action_and_channelbag(cam)
                if prop_name == "xfov":
                    fcu = create_fcurve_on_channelbag(cbag, "lens", 0)
                    vals = [
                        fov_to_focallength(math.radians(max(1e-4, min(179.9999, v))), cam.sensor_width)
                        for v in ch.values
                    ]
                    self._populate_fcurve(fcu, ch.times, vals, ch.interps, fps)
                elif prop_name == "znear":
                    fcu = create_fcurve_on_channelbag(cbag, "clip_start", 0)
                    self._populate_fcurve(fcu, ch.times, ch.values, ch.interps, fps)
                elif prop_name == "zfar":
                    fcu = create_fcurve_on_channelbag(cbag, "clip_end", 0)
                    self._populate_fcurve(fcu, ch.times, ch.values, ch.interps, fps)
                elif prop_name == "xmag":
                    fcu = create_fcurve_on_channelbag(cbag, "ortho_scale", 0)
                    self._populate_fcurve(fcu, ch.times, [v * 2.0 for v in ch.values], ch.interps, fps)
                continue

            # Check light
            if target_id in self.lights_by_id:
                la = self.lights_by_id[target_id]
                _, cbag = ensure_action_and_channelbag(la)
                if prop_name == "color":
                    axis_idx = {"R": 0, "G": 1, "B": 2}.get(axis_part.upper(), -1)
                    if axis_idx >= 0:
                        fcu = create_fcurve_on_channelbag(cbag, "color", axis_idx)
                        self._populate_fcurve(fcu, ch.times, ch.values, ch.interps, fps)
                elif prop_name in ("falloff_angle", "fall_off_angle"):
                    fcu = create_fcurve_on_channelbag(cbag, "spot_size", 0)
                    self._populate_fcurve(fcu, ch.times, [math.radians(v) for v in ch.values], ch.interps, fps)
                elif prop_name in ("falloff_exponent", "fall_off_exponent"):
                    fcu = create_fcurve_on_channelbag(cbag, "spot_blend", 0)
                    self._populate_fcurve(fcu, ch.times, ch.values, ch.interps, fps)

        for target_id, ch_items in joint_decomposed.items():
            self._apply_joint_decomposed_animations(
                self.joint_arm_by_id[target_id],
                self.joint_bone_name_by_id[target_id],
                self.joint_elem_by_id[target_id],
                ch_items,
                fps,
            )

    def _populate_fcurve(
        self,
        fcu,
        times: list[float],
        values: list[float],
        interps: list[str],
        fps: float,
        in_tan: list[float] | None = None,
        out_tan: list[float] | None = None,
        is_angle: bool = False,
    ) -> None:
        count = min(len(times), len(values))
        if count <= 0:
            return
        start = len(fcu.keyframe_points)
        fcu.keyframe_points.add(count)
        for i in range(count):
            kp = fcu.keyframe_points[start + i]
            kp.co = (times[i] * fps, values[i])
            interp = interps[i] if i < len(interps) else "LINEAR"
            if interp == "BEZIER":
                kp.interpolation = "BEZIER"
                if in_tan and 2 * i + 1 < len(in_tan):
                    hy = math.radians(in_tan[2 * i + 1]) if is_angle else in_tan[2 * i + 1]
                    kp.handle_left = (in_tan[2 * i] * fps, hy)
                if out_tan and 2 * i + 1 < len(out_tan):
                    hy = math.radians(out_tan[2 * i + 1]) if is_angle else out_tan[2 * i + 1]
                    kp.handle_right = (out_tan[2 * i] * fps, hy)
            elif interp == "STEP":
                kp.interpolation = "CONSTANT"
            else:
                kp.interpolation = "LINEAR"
        fcu.update()

    def _apply_object_matrix_animation(self, ob: Object, ch: _AnimChannelData, fps: float) -> None:
        count = min(len(ch.times), len(ch.values) // 16)
        if count == 0:
            return
        _, cbag = ensure_action_and_channelbag(ob)
        ob.rotation_mode = "QUATERNION"
        locs: list[list[float]] = [[], [], []]
        quats: list[list[float]] = [[], [], [], []]
        scales: list[list[float]] = [[], [], []]
        times = ch.times[:count]
        for i in range(count):
            m = dae_flat_to_matrix(ch.values[i * 16:(i + 1) * 16])
            loc, quat, scale = m.decompose()
            for a in range(3):
                locs[a].append(loc[a])
                scales[a].append(scale[a])
            for a in range(4):
                quats[a].append(quat[a])

        for a in range(4):
            fcu = create_fcurve_on_channelbag(cbag, "rotation_quaternion", a)
            self._populate_fcurve(fcu, times, quats[a], ch.interps, fps)
        for a in range(3):
            fcu = create_fcurve_on_channelbag(cbag, "location", a)
            self._populate_fcurve(fcu, times, locs[a], ch.interps, fps)
        for a in range(3):
            fcu = create_fcurve_on_channelbag(cbag, "scale", a)
            self._populate_fcurve(fcu, times, scales[a], ch.interps, fps)

    def _apply_joint_matrix_animation(
        self, ob_arm: Object, bname: str, jnode: ET.Element, ch: _AnimChannelData, fps: float
    ) -> None:
        count = min(len(ch.times), len(ch.values) // 16)
        if count == 0:
            return
        bone = ob_arm.data.bones.get(bname)
        pchan = ob_arm.pose.bones.get(bname)
        if bone is None or pchan is None:
            return
        _, cbag = ensure_action_and_channelbag(ob_arm)
        pchan.rotation_mode = "QUATERNION"

        # Compute rest matrices (AnimationImporter::apply_matrix_curves formula: iR @ M @ iR_dae @ R)
        rest_local = self._read_node_matrix(jnode)
        rest = bone.matrix_local.copy()
        parent_rest = bone.parent.matrix_local.copy() if bone.parent else Matrix.Identity(4)
        try:
            irest = rest.inverted()
            iparent_rest_local = (parent_rest @ rest_local).inverted()
        except ValueError:
            self.warnings.append(f"Bone '{bname}': singular rest matrix in matrix animation; skipped")
            return

        prefix = f'pose.bones["{bpy.utils.escape_identifier(bname)}"].'
        locs: list[list[float]] = [[], [], []]
        quats: list[list[float]] = [[], [], [], []]
        scales: list[list[float]] = [[], [], []]
        times = ch.times[:count]

        for i in range(count):
            matfra = dae_flat_to_matrix(ch.values[i * 16:(i + 1) * 16])
            temp = parent_rest @ matfra
            mat = irest @ temp @ iparent_rest_local @ rest
            loc, quat, scale = mat.decompose()
            for a in range(3):
                locs[a].append(loc[a])
                scales[a].append(scale[a])
            for a in range(4):
                quats[a].append(quat[a])

        for a in range(4):
            fcu = create_fcurve_on_channelbag(cbag, f"{prefix}rotation_quaternion", a)
            self._populate_fcurve(fcu, times, quats[a], ch.interps, fps)
        for a in range(3):
            fcu = create_fcurve_on_channelbag(cbag, f"{prefix}location", a)
            self._populate_fcurve(fcu, times, locs[a], ch.interps, fps)
        for a in range(3):
            fcu = create_fcurve_on_channelbag(cbag, f"{prefix}scale", a)
            self._populate_fcurve(fcu, times, scales[a], ch.interps, fps)

    def _apply_joint_decomposed_animations(
        self,
        ob_arm: Object,
        bname: str,
        jnode: ET.Element,
        ch_items: list[tuple[str, str, _AnimChannelData]],
        fps: float,
    ) -> None:
        """Convert decomposed COLLADA joint-local channels into Blender pose-bone basis (#61)."""
        bone = ob_arm.data.bones.get(bname)
        if bone is None:
            return
        rest = bone.matrix_local.copy()
        parent_rest = bone.parent.matrix_local.copy() if bone.parent else Matrix.Identity(4)

        # Base local T/R/S from the joint node's own elements (fallback for unanimated axes)
        base_loc = [0.0, 0.0, 0.0]
        base_rot = [0.0, 0.0, 0.0]
        base_scale = [1.0, 1.0, 1.0]
        for child in jnode:
            tag = _strip_ns(child.tag)
            if tag == "translate":
                vals = _parse_floats(child.text)
                if len(vals) >= 3:
                    base_loc = [vals[0], vals[1], vals[2]]
            elif tag == "scale":
                vals = _parse_floats(child.text)
                if len(vals) >= 3:
                    base_scale = [vals[0], vals[1], vals[2]]
            elif tag == "rotate":
                vals = _parse_floats(child.text)
                if len(vals) >= 4:
                    ax = Vector((abs(vals[0]), abs(vals[1]), abs(vals[2])))
                    ang = math.radians(vals[3])
                    if ax.x >= ax.y and ax.x >= ax.z and ax.x > 0.5:
                        base_rot[0] = ang
                    elif ax.y >= ax.x and ax.y >= ax.z and ax.y > 0.5:
                        base_rot[1] = ang
                    elif ax.z > 0.5:
                        base_rot[2] = ang

        rest_local = Matrix.LocRotScale(Vector(base_loc), Euler(base_rot, "XYZ"), Vector(base_scale))
        try:
            irest = rest.inverted()
            iparent_rest_local = (parent_rest @ rest_local).inverted()
        except ValueError:
            return

        axis_map = {"X": 0, "Y": 1, "Z": 2}
        # Map (kind, axis) -> (times, values, interps)
        tracks: dict[tuple[str, int], tuple[list[float], list[float], list[str]]] = {}
        all_times_set: set[float] = set()
        for prop_name, axis_part, ch in ch_items:
            kind, rot_axis = self._resolve_transform_sid(jnode, prop_name)
            if kind in ("location", "scale"):
                if ch.stride == 3:
                    count3 = min(len(ch.times), len(ch.values) // 3)
                    t3 = ch.times[:count3]
                    all_times_set.update(t3)
                    for a in range(3):
                        tracks[(kind, a)] = (t3, [ch.values[i * 3 + a] for i in range(count3)], ch.interps)
                else:
                    a = axis_map.get(axis_part.upper(), 0)
                    cnt = min(len(ch.times), len(ch.values))
                    all_times_set.update(ch.times[:cnt])
                    tracks[(kind, a)] = (ch.times[:cnt], ch.values[:cnt], ch.interps)
            elif kind == "rotation" and rot_axis >= 0:
                cnt = min(len(ch.times), len(ch.values))
                all_times_set.update(ch.times[:cnt])
                tracks[("rotation", rot_axis)] = (
                    ch.times[:cnt],
                    [math.radians(v) for v in ch.values[:cnt]],
                    ch.interps,
                )

        if not all_times_set:
            return
        all_times = sorted(all_times_set)

        def _sample(ts: list[float], vs: list[float], t: float) -> float:
            if not ts:
                return 0.0
            if t <= ts[0] or len(ts) == 1:
                return vs[0]
            if t >= ts[-1]:
                return vs[-1]
            for j in range(len(ts) - 1):
                t0, t1 = ts[j], ts[j + 1]
                if t0 <= t <= t1:
                    if t1 == t0:
                        return vs[j]
                    u = (t - t0) / (t1 - t0)
                    return vs[j] + (vs[j + 1] - vs[j]) * u
            return vs[-1]

        locs: list[list[float]] = [[], [], []]
        euls: list[list[float]] = [[], [], []]
        scales: list[list[float]] = [[], [], []]
        prev_eul: Euler | None = None
        for t in all_times:
            loc_t = [
                _sample(*tracks[("location", a)][:2], t) if ("location", a) in tracks else base_loc[a]
                for a in range(3)
            ]
            rot_t = [
                _sample(*tracks[("rotation", a)][:2], t) if ("rotation", a) in tracks else base_rot[a]
                for a in range(3)
            ]
            scl_t = [
                _sample(*tracks[("scale", a)][:2], t) if ("scale", a) in tracks else base_scale[a]
                for a in range(3)
            ]
            matfra = Matrix.LocRotScale(Vector(loc_t), Euler(rot_t, "XYZ"), Vector(scl_t))
            mat = irest @ parent_rest @ matfra @ iparent_rest_local @ rest
            p_loc, p_quat, p_scale = mat.decompose()
            p_eul = p_quat.to_euler("XYZ", prev_eul) if prev_eul is not None else p_quat.to_euler("XYZ")
            prev_eul = p_eul
            for a in range(3):
                locs[a].append(p_loc[a])
                euls[a].append(p_eul[a])
                scales[a].append(p_scale[a])

        _, cbag = ensure_action_and_channelbag(ob_arm)
        pchan = ob_arm.pose.bones.get(bname)
        if pchan is not None:
            pchan.rotation_mode = "XYZ"
        prefix = f'pose.bones["{bpy.utils.escape_identifier(bname)}"].'
        interps = ["LINEAR"] * len(all_times)

        has_loc = any(k == "location" for k, _ in tracks)
        has_rot = any(k == "rotation" for k, _ in tracks)
        has_scl = any(k == "scale" for k, _ in tracks)
        if has_loc:
            for a in range(3):
                fcu = create_fcurve_on_channelbag(cbag, f"{prefix}location", a)
                self._populate_fcurve(fcu, all_times, locs[a], interps, fps)
        if has_rot:
            for a in range(3):
                fcu = create_fcurve_on_channelbag(cbag, f"{prefix}rotation_euler", a)
                self._populate_fcurve(fcu, all_times, euls[a], interps, fps, is_angle=True)
        if has_scl:
            for a in range(3):
                fcu = create_fcurve_on_channelbag(cbag, f"{prefix}scale", a)
                self._populate_fcurve(fcu, all_times, scales[a], interps, fps)

    def _resolve_transform_sid(self, node_elem: ET.Element | None, prop_name: str) -> tuple[str, int]:
        """Resolve a transform sid on node_elem to (kind, rot_axis_idx) for third-party DCCs."""
        if node_elem is not None:
            for child in node_elem:
                if child.attrib.get("sid") == prop_name:
                    tag = _strip_ns(child.tag)
                    if tag == "translate":
                        return ("location", -1)
                    if tag == "scale":
                        return ("scale", -1)
                    if tag == "rotate":
                        vals = _parse_floats(child.text)
                        if len(vals) >= 3:
                            ax = Vector((abs(vals[0]), abs(vals[1]), abs(vals[2])))
                            if ax.x >= ax.y and ax.x >= ax.z and ax.x > 0.5:
                                return ("rotation", 0)
                            if ax.y >= ax.x and ax.y >= ax.z and ax.y > 0.5:
                                return ("rotation", 1)
                            if ax.z > 0.5:
                                return ("rotation", 2)
        if prop_name in ("location", "translate"):
            return ("location", -1)
        if prop_name == "scale":
            return ("scale", -1)
        if prop_name in ("rotationX", "rotateX"):
            return ("rotation", 0)
        if prop_name in ("rotationY", "rotateY"):
            return ("rotation", 1)
        if prop_name in ("rotationZ", "rotateZ"):
            return ("rotation", 2)
        return ("", -1)

    def _apply_decomposed_animation(
        self,
        ob: Object,
        prefix: str,
        prop_name: str,
        axis_part: str,
        ch: _AnimChannelData,
        fps: float,
        node_elem: ET.Element | None = None,
    ) -> None:
        _, cbag = ensure_action_and_channelbag(ob)
        axis_map = {"X": 0, "Y": 1, "Z": 2}
        kind, rot_axis = self._resolve_transform_sid(node_elem, prop_name)
        if kind == "location":
            if ch.stride == 3:
                count3 = min(len(ch.times), len(ch.values) // 3)
                times3 = ch.times[:count3]
                for a in range(3):
                    vals = [ch.values[i * 3 + a] for i in range(count3)]
                    fcu = create_fcurve_on_channelbag(cbag, f"{prefix}location", a)
                    self._populate_fcurve(fcu, times3, vals, ch.interps, fps)
            else:
                a = axis_map.get(axis_part.upper(), 0)
                fcu = create_fcurve_on_channelbag(cbag, f"{prefix}location", a)
                self._populate_fcurve(
                    fcu, ch.times, ch.values, ch.interps, fps, ch.in_tangents, ch.out_tangents
                )
        elif kind == "scale":
            if ch.stride == 3:
                count3 = min(len(ch.times), len(ch.values) // 3)
                times3 = ch.times[:count3]
                for a in range(3):
                    vals = [ch.values[i * 3 + a] for i in range(count3)]
                    fcu = create_fcurve_on_channelbag(cbag, f"{prefix}scale", a)
                    self._populate_fcurve(fcu, times3, vals, ch.interps, fps)
            else:
                a = axis_map.get(axis_part.upper(), 0)
                fcu = create_fcurve_on_channelbag(cbag, f"{prefix}scale", a)
                self._populate_fcurve(
                    fcu, ch.times, ch.values, ch.interps, fps, ch.in_tangents, ch.out_tangents
                )
        elif kind == "rotation" and rot_axis >= 0:
            vals = [math.radians(v) for v in ch.values]
            fcu = create_fcurve_on_channelbag(cbag, f"{prefix}rotation_euler", rot_axis)
            self._populate_fcurve(
                fcu, ch.times, vals, ch.interps, fps, ch.in_tangents, ch.out_tangents, is_angle=True
            )
