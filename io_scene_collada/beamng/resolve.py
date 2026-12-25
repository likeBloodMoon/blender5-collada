# SPDX-FileCopyrightText: 2026 Blender5-Collada Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""BeamNG vehicle configuration (.pc) parser and part/mesh resolver (pure Python, no bpy)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any

from .expr import (
    eval_bool_expr,
    eval_mesh_expr,
    eval_modifier_expr,
    eval_slot_var_expr,
    resolve_jbeam_string,
)
from .lenient_json import parse
from .parts import (
    PartDef,
    SlotDef,
    dedup_part_slots,
    has_non_identity_modifiers,
)

_NODE_TRANSFORM_KEY_RE = re.compile(r"^(nodeRotate|nodeOffset|nodeMove)(\d*)$")
_SLOT_FLEX_MOD_KEYS = frozenset({"pos", "rot", "scale", "materialOverride"})
MAX_RESOLVED_PARTS = 5000


def _merge_slot_flex_opts(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """Propagate slot-level flexbody modifiers (pos/rot/scale/materialOverride).

    Matches ``lua/common/jbeam/slotSystem.lua:89-117, 262-263``, which merges slotOptions
    down the slot tree and inserts them as a modifier dict at row 2 of each child section.
    """
    out = dict(base)
    for k, v in extra.items():
        if k not in _SLOT_FLEX_MOD_KEYS:
            continue
        if v == "" or v is None:
            out.pop(k, None)
        elif isinstance(v, dict):
            prev = out.get(k)
            out[k] = {**prev, **v} if isinstance(prev, dict) else dict(v)
        else:
            out[k] = v
    return out


def _merge_flex_row_mods(slot_flex: dict[str, Any], row_mods: dict[str, Any]) -> dict[str, Any]:
    """Apply slot-inherited flexbody modifiers as defaults underneath row-level modifiers."""
    if not slot_flex:
        return row_mods
    if not row_mods:
        return dict(slot_flex)
    out = dict(slot_flex)
    for k, v in row_mods.items():
        if v == "":
            out.pop(k, None)
        else:
            out[k] = v
    return out


def _bng_quat_from_euler(rx: float, ry: float, rz: float) -> tuple[float, float, float, float]:
    """BeamNG utils.lua setQuatFromEuler (radians, ZXY parametrization)."""
    hx, hy, hz = rx * 0.5, ry * 0.5, rz * 0.5
    sx, cx = math.sin(hx), math.cos(hx)
    sy, cy = math.sin(hy), math.cos(hy)
    sz, cz = math.sin(hz), math.cos(hz)
    return (
        cz * sx * cy - sz * cx * sy,
        cz * cx * sy + sz * sx * cy,
        sz * cx * cy + cz * sx * sy,
        cz * cx * cy - sz * sx * sy,
    )


def _bng_quat_to_euler(q: tuple[float, float, float, float]) -> tuple[float, float, float]:
    """BeamNG utils.lua quatToEuler (radians)."""
    x, y, z, w = q
    xx, yy, zz, ww = x * x, y * y, z * z, w * w
    cxsy = 2.0 * (w * y - x * z)
    cxcy = ww - xx - yy + zz
    cx = math.sqrt(cxsy * cxsy + cxcy * cxcy)
    ex = math.atan2(2.0 * (y * z + w * x), cx)
    if cx < 1e-7:
        return (ex, 0.0, math.atan2(2.0 * (x * y + w * z), ww + xx - yy - zz))
    return (ex, math.atan2(cxsy, cxcy), math.atan2(2.0 * (w * z - x * y), ww - xx + yy - zz))


def _bng_quat_mul(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    """BeamNG mathlib.lua LuaQuat:setMulXYZW(a, b)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by + ay * bw + az * bx - ax * bz,
        aw * bz + az * bw + ax * by - ay * bx,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _bng_vec_rotate(
    v: tuple[float, float, float], q: tuple[float, float, float, float]
) -> tuple[float, float, float]:
    """BeamNG mathlib.lua LuaVec3:setRotate(q, v) (Torque3D conjugate convention)."""
    vx, vy, vz = v
    qx, qy, qz, qw = q
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx - tx * qw + (qy * tz - qz * ty),
        vy - ty * qw + (qz * tx - qx * tz),
        vz - tz * qw + (qx * ty - qy * tx),
    )


def _merge_node_transform_opts(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """Merge BeamNG slot/row node transform dicts (matching slotSystem.lua tableMerge)."""
    out = dict(base)
    for k, v in extra.items():
        if k == "ignoreNodeOffset":
            out[k] = v
            continue
        if not _NODE_TRANSFORM_KEY_RE.match(k):
            continue
        if v == "" or v is None:
            out.pop(k, None)
        elif isinstance(v, dict):
            prev = out.get(k)
            out[k] = {**prev, **v} if isinstance(prev, dict) else dict(v)
    return out


def _safe_eval_float(
    val: Any,
    vars_dict: dict[str, Any],
    components_dict: dict[str, Any],
    warnings: list[str] | None,
    default: float = 0.0,
) -> float:
    """Safely evaluate a JBeam numeric value or expression to a finite float.

    Returns ``default`` and appends a warning on overflow or non-finite values.
    """
    if val is None or val == "":
        return default
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        try:
            f = float(val)
        except OverflowError:
            if warnings is not None:
                warnings.append(f"Numeric value {val!r} overflowed float range; using {default}")
            return default
        if not math.isfinite(f):
            if warnings is not None:
                warnings.append(f"Non-finite numeric value {val!r}; using {default}")
            return default
        return f
    num, w = eval_modifier_expr(val, vars_dict, components_dict)
    if w and warnings is not None:
        warnings.append(w)
    if num is None:
        return default
    try:
        f = float(num)
    except OverflowError:
        if warnings is not None:
            warnings.append(f"Evaluated value {val!r} overflowed float range; using {default}")
        return default
    if not math.isfinite(f):
        if warnings is not None:
            warnings.append(f"Evaluated value {val!r} is not finite; using {default}")
        return default
    return f


def _eval_node_transform_opts(
    opts: dict[str, Any],
    vars_dict: dict[str, Any],
    components_dict: dict[str, Any],
    warnings: list[str],
) -> tuple[
    dict[int, tuple[float, float, float, float, float, float]],
    dict[int, tuple[float, float, float]],
    dict[int, tuple[float, float, float]],
    bool,
]:
    """Evaluate all nodeRotate*, nodeOffset*, nodeMove* entries in ``opts``."""
    ignore_off = bool(opts.get("ignoreNodeOffset"))
    rots: dict[int, tuple[float, float, float, float, float, float]] = {}
    offs: dict[int, tuple[float, float, float]] = {}
    moves: dict[int, tuple[float, float, float]] = {}

    def _ev_f(val: Any, default: float = 0.0) -> float:
        return _safe_eval_float(val, vars_dict, components_dict, warnings, default)

    for key, val in opts.items():
        m = _NODE_TRANSFORM_KEY_RE.match(key)
        if not m or not isinstance(val, dict):
            continue
        kind, idx_s = m.group(1), m.group(2)
        idx = int(idx_s) if idx_s else 0
        if kind == "nodeRotate":
            rots[idx] = (
                _ev_f(val.get("x")),
                _ev_f(val.get("y")),
                _ev_f(val.get("z")),
                _ev_f(val.get("px")),
                _ev_f(val.get("py")),
                _ev_f(val.get("pz")),
            )
        elif kind == "nodeOffset" and not ignore_off:
            offs[idx] = (_ev_f(val.get("x")), _ev_f(val.get("y")), _ev_f(val.get("z")))
        elif kind == "nodeMove":
            moves[idx] = (_ev_f(val.get("x")), _ev_f(val.get("y")), _ev_f(val.get("z")))

    return rots, offs, moves, ignore_off


def apply_node_transforms_pure(
    x: float,
    y: float,
    z: float,
    rx: float = 0.0,
    ry: float = 0.0,
    rz: float = 0.0,
    *,
    node_rotates: dict[int, tuple[float, float, float, float, float, float]] | None = None,
    node_offsets: dict[int, tuple[float, float, float]] | None = None,
    node_moves: dict[int, tuple[float, float, float]] | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Apply BeamNG nodeRotate*/nodeOffset*/nodeMove* in index order (matches utils.lua).

    ``nodeOffset.x`` is multiplied by ``sign(x)`` (0 when ``x == 0``), so flexbodies
    without ``pos`` (or with ``pos.x == 0``) receive no X mirroring — matching the game.
    """
    rots = node_rotates or {}
    offs = node_offsets or {}
    moves = node_moves or {}
    all_indices = sorted(set(rots.keys()) | set(offs.keys()) | set(moves.keys()))
    if not all_indices:
        return (x, y, z), (rx, ry, rz)

    pos_x_sign = 1.0 if x > 0.0 else (-1.0 if x < 0.0 else 0.0)
    cache_rot = (0.0, 0.0, 0.0, 1.0)
    cache_has_rot = bool(rots)
    cpx = cpy = cpz = 0.0

    for idx in all_indices:
        if idx in rots:
            orx, ory, orz, px, py, pz = rots[idx]
            q_op = _bng_quat_from_euler(math.radians(-orx), math.radians(-ory), math.radians(-orz))
            rpx, rpy, rpz = _bng_vec_rotate((px, py, pz), q_op)
            dx, dy, dz = _bng_vec_rotate((px - rpx, py - rpy, pz - rpz), cache_rot)
            cpx += dx
            cpy += dy
            cpz += dz
            cache_rot = _bng_quat_mul(q_op, cache_rot)

        if idx in offs:
            ox, oy, oz = offs[idx]
            dx, dy, dz = _bng_vec_rotate((pos_x_sign * ox, oy, oz), cache_rot)
            cpx += dx
            cpy += dy
            cpz += dz

        if idx in moves:
            mx, my, mz = moves[idx]
            dx, dy, dz = _bng_vec_rotate((mx, my, mz), cache_rot)
            cpx += dx
            cpy += dy
            cpz += dz

    if cache_has_rot:
        nx, ny, nz = _bng_vec_rotate((x, y, z), cache_rot)
        q_flex = _bng_quat_from_euler(math.radians(-rx), math.radians(-ry), math.radians(-rz))
        q_out = _bng_quat_mul(cache_rot, q_flex)
        ex, ey, ez = _bng_quat_to_euler(q_out)
        return (
            (nx + cpx, ny + cpy, nz + cpz),
            (math.degrees(-ex), math.degrees(-ey), math.degrees(-ez)),
        )
    return (x + cpx, y + cpy, z + cpz), (rx, ry, rz)


def _mat3_mul(
    a: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
    b: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    return (
        (
            a[0][0] * b[0][0] + a[0][1] * b[1][0] + a[0][2] * b[2][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1] + a[0][2] * b[2][1],
            a[0][0] * b[0][2] + a[0][1] * b[1][2] + a[0][2] * b[2][2],
        ),
        (
            a[1][0] * b[0][0] + a[1][1] * b[1][0] + a[1][2] * b[2][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1] + a[1][2] * b[2][1],
            a[1][0] * b[0][2] + a[1][1] * b[1][2] + a[1][2] * b[2][2],
        ),
        (
            a[2][0] * b[0][0] + a[2][1] * b[1][0] + a[2][2] * b[2][0],
            a[2][0] * b[0][1] + a[2][1] * b[1][1] + a[2][2] * b[2][1],
            a[2][0] * b[0][2] + a[2][1] * b[1][2] + a[2][2] * b[2][2],
        ),
    )


def _rot3_x(rad: float) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    c, s = math.cos(rad), math.sin(rad)
    return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))


def _rot3_y(rad: float) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    c, s = math.cos(rad), math.sin(rad)
    return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))


def _rot3_z(rad: float) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    c, s = math.cos(rad), math.sin(rad)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


@dataclass
class PropPlacement:
    """Resolved BeamNG prop rest-pose placement (pure Python, no bpy)."""

    pos: tuple[float, float, float]
    rot_mat3: tuple[float, ...]
    has_explicit_pos: bool
    has_explicit_rot: bool
    delta_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    dyn_rot_mat3: tuple[float, ...] | None = None
    node_rotates: dict[int, tuple[float, float, float, float, float, float]] = field(default_factory=dict)
    node_offsets: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    node_moves: dict[int, tuple[float, float, float]] = field(default_factory=dict)


def _translation_world_to_prop_axis(
    trans: tuple[float, float, float],
    ref_pos: tuple[float, float, float],
    ref_x_pos: tuple[float, float, float],
    ref_y_pos: tuple[float, float, float],
) -> tuple[float, float, float] | None:
    """Convert global translation vector into prop basis coordinates (matches meshs.lua:12-26)."""
    nx = (ref_x_pos[0] - ref_pos[0], ref_x_pos[1] - ref_pos[1], ref_x_pos[2] - ref_pos[2])
    ny = (ref_y_pos[0] - ref_pos[0], ref_y_pos[1] - ref_pos[1], ref_y_pos[2] - ref_pos[2])
    nz_raw = (
        ny[1] * nx[2] - ny[2] * nx[1],
        ny[2] * nx[0] - ny[0] * nx[2],
        ny[0] * nx[1] - ny[1] * nx[0],
    )
    lz = math.sqrt(nz_raw[0] * nz_raw[0] + nz_raw[1] * nz_raw[1] + nz_raw[2] * nz_raw[2])
    if lz <= 1e-8:
        return None
    nz = (nz_raw[0] / lz, nz_raw[1] / lz, nz_raw[2] / lz)
    yz = (ny[1] * nz[2] - ny[2] * nz[1], ny[2] * nz[0] - ny[0] * nz[2], ny[0] * nz[1] - ny[1] * nz[0])
    zx = (nz[1] * nx[2] - nz[2] * nx[1], nz[2] * nx[0] - nz[0] * nx[2], nz[0] * nx[1] - nz[1] * nx[0])
    xy = (nx[1] * ny[2] - nx[2] * ny[1], nx[2] * ny[0] - nx[0] * ny[2], nx[0] * ny[1] - nx[1] * ny[0])
    det = nx[0] * yz[0] + nx[1] * yz[1] + nx[2] * yz[2]
    if abs(det) <= 1e-10:
        return None
    return (
        (trans[0] * yz[0] + trans[1] * yz[1] + trans[2] * yz[2]) / det,
        (trans[0] * zx[0] + trans[1] * zx[1] + trans[2] * zx[2]) / det,
        (trans[0] * xy[0] + trans[1] * xy[1] + trans[2] * xy[2]) / det,
    )


def compute_prop_placement_pure(
    raw_row: dict[str, Any],
    modifiers: dict[str, Any],
    nodes_by_id: dict[str, ResolvedNode],
    vars_dict: dict[str, Any],
    components_dict: dict[str, Any],
    *,
    node_rotates: dict[int, tuple[float, float, float, float, float, float]] | None = None,
    node_offsets: dict[int, tuple[float, float, float]] | None = None,
    node_moves: dict[int, tuple[float, float, float]] | None = None,
    warnings: list[str] | None = None,
) -> PropPlacement | None:
    """Compute BeamNG JBeam prop rest-pose placement (matches meshs.lua + stock vehicle data).

    Distinguishes explicit placement (``baseTranslation`` / ``baseTranslationGlobal*`` /
    ``baseRotationGlobal``) from in-place-modelled props whose baked ``.dae`` node position
    and orientation should be preserved (shifted only by ``nodeRotate*``/``nodeOffset*``/
    ``nodeMove*``, ``translationOffset``, and rest-pose dynamic offsets).

    Returns ``None`` when required ref nodes (``idRef:``, ``idX:``, ``idY:``) are missing or
    degenerate (and no global ``baseTranslationGlobal*`` + ``baseRotationGlobal`` pair is given).
    """
    def _ev_f(val: Any, default: float = 0.0) -> float:
        return _safe_eval_float(val, vars_dict, components_dict, warnings, default)

    def _ev_vec(d: Any) -> tuple[float, float, float]:
        if not isinstance(d, dict):
            return (0.0, 0.0, 0.0)
        return (_ev_f(d.get("x")), _ev_f(d.get("y")), _ev_f(d.get("z")))

    def _ev_nid(key: str) -> str | None:
        raw = raw_row.get(key)
        if not isinstance(raw, str) or not raw.strip():
            return None
        s = raw.strip()
        return resolve_jbeam_string(s, vars_dict, components_dict) if s.startswith("$") else s

    mods = modifiers if isinstance(modifiers, dict) else {}
    btg_raw = (
        mods.get("baseTranslationGlobal")
        or mods.get("baseTranslationGlobalElastic")
        or mods.get("baseTranslationGlobalRigid")
        or raw_row.get("baseTranslationGlobal")
        or raw_row.get("baseTranslationGlobalElastic")
        or raw_row.get("baseTranslationGlobalRigid")
    )
    bt_raw = mods.get("baseTranslation") if isinstance(mods.get("baseTranslation"), dict) else raw_row.get("baseTranslation")
    brg_raw = mods.get("baseRotationGlobal") or raw_row.get("baseRotationGlobal")

    id_ref = _ev_nid("idRef:")
    id_x = _ev_nid("idX:")
    id_y = _ev_nid("idY:")
    n_ref = nodes_by_id.get(id_ref) if id_ref else None
    n_x = nodes_by_id.get(id_x) if id_x else None
    n_y = nodes_by_id.get(id_y) if id_y else None

    has_basis = False
    vx = vy = nx = ny = nz = (0.0, 0.0, 0.0)
    b_prop: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    if n_ref is not None and n_x is not None and n_y is not None:
        pr, px, py = n_ref.pos, n_x.pos, n_y.pos
        vx = (px[0] - pr[0], px[1] - pr[1], px[2] - pr[2])
        vy = (py[0] - pr[0], py[1] - pr[1], py[2] - pr[2])
        lx = math.sqrt(vx[0] * vx[0] + vx[1] * vx[1] + vx[2] * vx[2])
        ly = math.sqrt(vy[0] * vy[0] + vy[1] * vy[1] + vy[2] * vy[2])
        if lx > 1e-8 and ly > 1e-8:
            nx = (vx[0] / lx, vx[1] / lx, vx[2] / lx)
            ny0 = (vy[0] / ly, vy[1] / ly, vy[2] / ly)
            # BeamNG meshs.lua:15: nz = normalize(ny x nx)
            nz_raw = (
                ny0[1] * nx[2] - ny0[2] * nx[1],
                ny0[2] * nx[0] - ny0[0] * nx[2],
                ny0[0] * nx[1] - ny0[1] * nx[0],
            )
            lz = math.sqrt(nz_raw[0] * nz_raw[0] + nz_raw[1] * nz_raw[1] + nz_raw[2] * nz_raw[2])
            if lz > 1e-8:
                nz = (nz_raw[0] / lz, nz_raw[1] / lz, nz_raw[2] / lz)
                # Orthogonalize ny = nx x nz so det([nx, nz, ny]) = +1
                ny = (
                    nx[1] * nz[2] - nx[2] * nz[1],
                    nx[2] * nz[0] - nx[0] * nz[2],
                    nx[0] * nz[1] - nx[1] * nz[0],
                )
                b_prop = (
                    (nx[0], nz[0], ny[0]),
                    (nx[1], nz[1], ny[1]),
                    (nx[2], nz[2], ny[2]),
                )
                has_basis = True

    if not has_basis and not (isinstance(btg_raw, dict) and isinstance(brg_raw, dict)):
        return None

    has_btg = isinstance(btg_raw, dict)
    has_bt = isinstance(bt_raw, dict)
    has_brg = isinstance(brg_raw, dict)
    has_explicit_pos = has_btg or has_bt
    has_explicit_rot = has_brg or has_btg or has_bt

    # 1. Rest-pose base position
    delta_x = delta_y = delta_z = 0.0
    if has_btg:
        gx, gy, gz = _ev_vec(btg_raw)
        prop_pos, _ = apply_node_transforms_pure(
            gx, gy, gz,
            node_rotates=node_rotates,
            node_offsets=node_offsets,
            node_moves=node_moves,
        )
    elif has_bt:
        assert n_ref is not None
        pr = n_ref.pos
        btx, bty, btz = _ev_vec(bt_raw)
        # Empirically verified on stock vehicles (pickup, md_series): baseTranslation uses unit meters
        prop_pos = (
            pr[0] + btx * nx[0] + bty * ny[0] + btz * nz[0],
            pr[1] + btx * nx[1] + bty * ny[1] + btz * nz[1],
            pr[2] + btx * nx[2] + bty * ny[2] + btz * nz[2],
        )
    else:
        assert n_ref is not None
        prop_pos = n_ref.pos

    to_raw = mods.get("translationOffset") if isinstance(mods.get("translationOffset"), dict) else raw_row.get("translationOffset")
    if has_basis and isinstance(to_raw, dict):
        tox, toy, toz = _ev_vec(to_raw)
        ox = tox * nx[0] + toy * ny[0] + toz * nz[0]
        oy = tox * nx[1] + toy * ny[1] + toz * nz[1]
        oz = tox * nx[2] + toy * ny[2] + toz * nz[2]
        prop_pos = (prop_pos[0] + ox, prop_pos[1] + oy, prop_pos[2] + oz)
        delta_x += ox
        delta_y += oy
        delta_z += oz

    # 2. Rest-pose base rotation
    if has_brg:
        grx, gry, grz = _ev_vec(brg_raw)
        # Verified against 26 stock BeamNG props (median error 0.13° vs 35.1°):
        # Torque3D YZX intrinsic maps to column-vector Rx(-x) @ Rz(-z) @ Ry(-y) = (Ry(y)@Rz(z)@Rx(x))^T
        r_base = _mat3_mul(
            _mat3_mul(_rot3_x(math.radians(-grx)), _rot3_z(math.radians(-grz))),
            _rot3_y(math.radians(-gry)),
        )
    else:
        br_raw = mods.get("baseRotation") if isinstance(mods.get("baseRotation"), dict) else raw_row.get("baseRotation")
        brx, bry, brz = _ev_vec(br_raw)
        # Torque3D intrinsic (-X, -Z, +Y) in column-vector convention = Ry(-y) @ Rz(-z) @ Rx(+x)
        r_local = _mat3_mul(
            _mat3_mul(_rot3_y(math.radians(-bry)), _rot3_z(math.radians(-brz))),
            _rot3_x(math.radians(brx)),
        )
        r_base = _mat3_mul(b_prop, r_local)

    # 3. Rest-pose dynamic offset (val = 0 -> clamp(0, min, max) + offset)
    p_min = _ev_f(raw_row.get("min"), 0.0)
    p_max = _ev_f(raw_row.get("max"), 100.0)
    p_offset = _ev_f(raw_row.get("offset"), 0.0)
    data_val = min(max(0.0, p_min), p_max) + p_offset
    dyn_rot_flat9: tuple[float, ...] | None = None
    if abs(data_val) > 1e-8:
        rot_raw = raw_row.get("rotation")
        if isinstance(rot_raw, dict):
            rx, ry, rz = _ev_vec(rot_raw)
            if abs(rx) > 1e-8 or abs(ry) > 1e-8 or abs(rz) > 1e-8:
                # meshs.lua:155: prop rotation euler order is -X -Z -Y intrinsic
                r_dyn = _mat3_mul(
                    _mat3_mul(_rot3_y(math.radians(-ry * data_val)), _rot3_z(math.radians(-rz * data_val))),
                    _rot3_x(math.radians(-rx * data_val)),
                )
                r_base = _mat3_mul(r_base, r_dyn)
                dyn_rot_flat9 = (
                    r_dyn[0][0], r_dyn[0][1], r_dyn[0][2],
                    r_dyn[1][0], r_dyn[1][1], r_dyn[1][2],
                    r_dyn[2][0], r_dyn[2][1], r_dyn[2][2],
                )
        trans_raw = raw_row.get("translation")
        tg_raw = raw_row.get("translationGlobal")
        if has_basis and isinstance(tg_raw, dict) and n_ref is not None and n_x is not None and n_y is not None:
            tg = _ev_vec(tg_raw)
            conv = _translation_world_to_prop_axis(tg, n_ref.pos, n_x.pos, n_y.pos)
            if conv is not None:
                trans_raw = {"x": conv[0], "y": conv[1], "z": conv[2]}
        if has_basis and isinstance(trans_raw, dict):
            tx, ty, tz = _ev_vec(trans_raw)
            if abs(tx) > 1e-8 or abs(ty) > 1e-8 or abs(tz) > 1e-8:
                if bool(mods.get("translationUseMeters") or raw_row.get("translationUseMeters")):
                    bx_v, by_v = nx, ny
                else:
                    bx_v, by_v = vx, vy
                ddx = (tx * bx_v[0] + ty * by_v[0] + tz * nz[0]) * data_val
                ddy = (tx * bx_v[1] + ty * by_v[1] + tz * nz[1]) * data_val
                ddz = (tx * bx_v[2] + ty * by_v[2] + tz * nz[2]) * data_val
                prop_pos = (prop_pos[0] + ddx, prop_pos[1] + ddy, prop_pos[2] + ddz)
                delta_x += ddx
                delta_y += ddy
                delta_z += ddz

    rot_flat9 = (
        r_base[0][0], r_base[0][1], r_base[0][2],
        r_base[1][0], r_base[1][1], r_base[1][2],
        r_base[2][0], r_base[2][1], r_base[2][2],
    )
    return PropPlacement(
        pos=prop_pos,
        rot_mat3=rot_flat9,
        has_explicit_pos=has_explicit_pos,
        has_explicit_rot=has_explicit_rot,
        delta_pos=(delta_x, delta_y, delta_z),
        dyn_rot_mat3=dyn_rot_flat9,
        node_rotates=dict(node_rotates) if node_rotates else {},
        node_offsets=dict(node_offsets) if node_offsets else {},
        node_moves=dict(node_moves) if node_moves else {},
    )


def compute_prop_transform_pure(
    raw_row: dict[str, Any],
    modifiers: dict[str, Any],
    nodes_by_id: dict[str, ResolvedNode],
    vars_dict: dict[str, Any],
    components_dict: dict[str, Any],
    *,
    node_rotates: dict[int, tuple[float, float, float, float, float, float]] | None = None,
    node_offsets: dict[int, tuple[float, float, float]] | None = None,
    node_moves: dict[int, tuple[float, float, float]] | None = None,
    warnings: list[str] | None = None,
) -> tuple[tuple[float, float, float], tuple[float, ...]] | None:
    """Compute BeamNG JBeam prop rest-pose ``(world_pos, rot_mat3_flat9)`` (matches meshs.lua).

    Returns ``None`` when required ref nodes (``idRef:``, ``idX:``, ``idY:``) are missing or degenerate.
    """
    pl = compute_prop_placement_pure(
        raw_row,
        modifiers,
        nodes_by_id,
        vars_dict,
        components_dict,
        node_rotates=node_rotates,
        node_offsets=node_offsets,
        node_moves=node_moves,
        warnings=warnings,
    )
    if pl is None:
        return None
    return pl.pos, pl.rot_mat3


def _parse_light_color(raw: Any) -> tuple[float, float, float]:
    """Parse BeamNG lightColor dict (0-255) or #RRGGBBAA hex string into linear-ish 0..1 RGB (meshs.lua:28-38)."""
    if isinstance(raw, dict):
        try:
            r = float(raw.get("r", 255)) / 255.0
            g = float(raw.get("g", 255)) / 255.0
            b = float(raw.get("b", 255)) / 255.0
            if not (math.isfinite(r) and math.isfinite(g) and math.isfinite(b)):
                return (1.0, 1.0, 1.0)
            return (min(max(r, 0.0), 1.0), min(max(g, 0.0), 1.0), min(max(b, 0.0), 1.0))
        except (TypeError, ValueError, OverflowError):
            return (1.0, 1.0, 1.0)
    if isinstance(raw, str):
        s = raw.strip().lstrip("#")
        if len(s) >= 6:
            try:
                r = int(s[0:2], 16) / 255.0
                g = int(s[2:4], 16) / 255.0
                b = int(s[4:6], 16) / 255.0
                return (r, g, b)
            except ValueError:
                pass
    return (1.0, 1.0, 1.0)


def _parse_material_overrides(
    raw: Any,
    vars_dict: dict[str, Any] | None = None,
    components_dict: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
    *,
    mesh_name: str = "",
    part_name: str = "",
) -> tuple[tuple[str, str], ...]:
    """Parse BeamNG ``materialOverride`` (list of ``[src_mat, dst_mat]`` pairs), evaluating $= / $var."""
    if raw is None or raw == "":
        return ()
    target_label = f"Flexbody '{mesh_name}' in part '{part_name}'" if (mesh_name or part_name) else "Flexbody"
    if not isinstance(raw, list):
        if warnings is not None:
            warnings.append(
                f"{target_label} has invalid materialOverride "
                f"(expected list of [source, target] pairs, got {type(raw).__name__})"
            )
        return ()
    if not raw:
        return ()
    if len(raw) == 2 and isinstance(raw[0], str) and isinstance(raw[1], str):
        if warnings is not None:
            warnings.append(
                f"{target_label} has invalid materialOverride: flat pair {raw!r} "
                "must be a list of [source, target] string pairs"
            )
        return ()
    vdict = vars_dict or {}
    cdict = components_dict or {}
    pairs: list[tuple[str, str]] = []
    warned_bad_entry = False
    for item in raw:
        if (
            isinstance(item, (list, tuple))
            and len(item) >= 2
            and isinstance(item[0], str)
            and isinstance(item[1], str)
        ):
            src = resolve_jbeam_string(item[0], vdict, cdict)
            dst = resolve_jbeam_string(item[1], vdict, cdict)
            if src and dst and not src.startswith("$") and not dst.startswith("$"):
                pairs.append((src, dst))
        elif warnings is not None and not warned_bad_entry:
            warnings.append(
                f"{target_label} has invalid materialOverride entry {item!r} "
                "(expected [source, target] string pair)"
            )
            warned_bad_entry = True
    return tuple(pairs)


def _eval_group_names(
    raw_groups: tuple[str, ...] | list[Any] | str | None,
    vars_dict: dict[str, Any],
    components_dict: dict[str, Any],
) -> tuple[str, ...]:
    """Evaluate any $., $=, or $var placeholders inside node, wheel, or flexbody group lists."""
    if not raw_groups:
        return ()
    if isinstance(raw_groups, str):
        items: Any = (raw_groups,)
    elif isinstance(raw_groups, (list, tuple)):
        items = raw_groups
    else:  # a number, bool or dict where a group list belongs: malformed JBeam, treat as "no groups"
        return ()
    out: list[str] = []
    for g in items:
        if not isinstance(g, str) or not g.strip():
            continue
        ev = resolve_jbeam_string(g, vars_dict, components_dict) if g.strip().startswith("$") else g.strip()
        if ev:
            out.append(ev)
    return tuple(out)


@dataclass
class PcPaint:
    base_color_srgb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    metallic: float = 0.0
    roughness: float = 0.5
    clearcoat: float = 0.0
    clearcoat_roughness: float = 0.05


def srgb_to_linear(c: float) -> float:
    """Convert a single sRGB channel [0..1] to linear light (IEC 61966-2-1)."""
    v = max(0.0, float(c))
    if v <= 0.04045:
        return v / 12.92
    return ((v + 0.055) / 1.055) ** 2.4


def _parse_single_paint_dict(item: dict[str, Any]) -> PcPaint:
    bc = item.get("baseColor")
    if isinstance(bc, (list, tuple)) and len(bc) >= 3:
        try:
            c0, c1, c2 = float(bc[0]), float(bc[1]), float(bc[2])
            if math.isfinite(c0) and math.isfinite(c1) and math.isfinite(c2):
                rgb = (max(0.0, c0), max(0.0, c1), max(0.0, c2))
            else:
                rgb = (1.0, 1.0, 1.0)
        except (TypeError, ValueError, OverflowError):
            rgb = (1.0, 1.0, 1.0)
    else:
        rgb = (1.0, 1.0, 1.0)

    def _f(key: str, default: float) -> float:
        val = item.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            try:
                f = float(val)
            except OverflowError:
                return default
            if not math.isfinite(f):
                return default
            return max(0.0, min(1.0, f))
        return default

    return PcPaint(
        base_color_srgb=rgb,
        metallic=_f("metallic", 0.0),
        roughness=_f("roughness", 0.5),
        clearcoat=_f("clearcoat", 0.0),
        clearcoat_roughness=_f("clearcoatRoughness", 0.05),
    )


def _parse_pc_paints(raw_paints: Any) -> list[PcPaint]:
    if not isinstance(raw_paints, list):
        return []
    out: list[PcPaint] = []
    for item in raw_paints[:3]:
        if isinstance(item, dict):
            out.append(_parse_single_paint_dict(item))
    return out


def parse_paint_library(doc: Any) -> dict[str, PcPaint]:
    """Parse a BeamNG *.paintLibrary.json (or info.json 'paints' dict) into {lower_name: PcPaint}."""
    out: dict[str, PcPaint] = {}

    def _walk(node: Any, key_hint: str = "") -> None:
        if isinstance(node, list):
            for item in node:
                _walk(item)
        elif isinstance(node, dict):
            if isinstance(node.get("baseColor"), (list, tuple)) and len(node["baseColor"]) >= 3:
                paint = _parse_single_paint_dict(node)
                nm = node.get("name")
                if isinstance(nm, str) and nm.strip():
                    out[nm.strip().lower()] = paint
                if key_hint and key_hint.strip().lower() not in out:
                    out[key_hint.strip().lower()] = paint
                return
            for k, v in node.items():
                if isinstance(v, (dict, list)):
                    _walk(v, key_hint=str(k) if isinstance(k, str) else "")

    _walk(doc)
    return out


@dataclass
class PcConfig:
    path: str
    fmt: int | None
    model: str | None
    main_part_name: str | None
    main_part_path: str | None
    by_name: dict[str, str] = field(default_factory=dict)
    by_path: dict[str, str] = field(default_factory=dict)
    vars: dict[str, Any] = field(default_factory=dict)
    paints: list[PcPaint] = field(default_factory=list)
    is_legacy: bool = False


@dataclass
class ResolvedPart:
    name: str
    slot_path: str
    slot_name: str
    slot_description: str
    from_common: bool
    file: str
    node_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    node_transforms: dict[str, Any] = field(default_factory=dict)
    slot_vars: dict[str, Any] = field(default_factory=dict)


@dataclass
class ResolvedNode:
    id: str
    pos: tuple[float, float, float]
    part_name: str
    slot_path: str
    groups: tuple[str, ...] = ()


@dataclass
class ResolvedBeam:
    id1: str
    id2: str
    part_name: str
    slot_path: str


@dataclass
class ResolvedLight:
    kind: str  # "SPOT" or "POINT"
    func: str
    part_name: str
    slot_path: str
    pos: tuple[float, float, float]
    rot_mat3: tuple[float, ...]
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    inner_angle_deg: float = 40.0
    outer_angle_deg: float = 45.0
    range_m: float = 10.0
    brightness: float = 1.0
    cast_shadows: bool = False


@dataclass
class ResolvedMesh:
    name: str
    kind: str  # "flex" or "prop"
    part_name: str
    slot_path: str
    slot_description: str
    modifiers: dict[str, Any] = field(default_factory=dict)
    evaluated_modifiers: dict[str, Any] = field(default_factory=dict)
    node_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    placement_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    placement_rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    placement_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    has_placement_transform: bool = False
    prop_rot_mat3: tuple[float, ...] | None = None
    prop_placement: PropPlacement | None = None
    material_overrides: tuple[tuple[str, str], ...] = ()
    groups: tuple[str, ...] = ()
    needs_placement: bool = False
    source_category: str = "missing"  # "own", "common", "other_zip", "missing"
    from_expression: bool = False
    is_alternative: bool = False
    raw_expression: str = ""


@dataclass
class ResolvedConfig:
    pc_path: str
    main_part: str | None
    parts: list[ResolvedPart] = field(default_factory=list)
    meshes: list[ResolvedMesh] = field(default_factory=list)
    lights: list[ResolvedLight] = field(default_factory=list)
    skipped_unbound_meshes: list[ResolvedMesh] = field(default_factory=list)
    nodes: list[ResolvedNode] = field(default_factory=list)
    beams: list[ResolvedBeam] = field(default_factory=list)
    wheel_groups: list[str] = field(default_factory=list)
    missing_parts: list[str] = field(default_factory=list)
    missing_meshes: list[str] = field(default_factory=list)
    other_zip_meshes: list[str] = field(default_factory=list)
    unused_path_keys: list[str] = field(default_factory=list)
    path_keys_used: int = 0
    path_keys_total: int = 0
    cycles: int = 0
    expr_count: int = 0
    duplicate_slot_warnings: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    resolved_vars: dict[str, Any] = field(default_factory=dict)
    resolved_components: dict[str, Any] = field(default_factory=dict)
    active_skins: dict[str, str] = field(default_factory=dict)
    skin_default_colors: tuple[str, str, str] = ("", "", "")

    def primary_mesh_names(self) -> set[str]:
        return {m.name for m in self.meshes if not m.is_alternative and m.source_category != "missing"}

    def alternative_mesh_names(self) -> set[str]:
        return {m.name for m in self.meshes if m.is_alternative and m.source_category != "missing"}


def parse_pc(text: str, path: str = "") -> PcConfig:
    """Parse a BeamNG .pc file (format 2 or legacy flat slot map)."""
    doc = parse(text)
    if not isinstance(doc, dict):
        raise ValueError(f"Expected dict in .pc file '{path}', got {type(doc).__name__}")

    raw_vars = doc.get("vars")
    vars_dict = dict(raw_vars) if isinstance(raw_vars, dict) else {}
    paints_list = _parse_pc_paints(doc.get("paints"))

    if "parts" not in doc or not isinstance(doc.get("parts"), dict):
        # Legacy .pc: the top-level dict IS the slot map (minus 'vars')
        by_name: dict[str, str] = {}
        by_path: dict[str, str] = {}
        for k, v in doc.items():
            if k == "vars" or not isinstance(v, str):
                continue
            if k.startswith("/"):
                by_path[k] = v
            else:
                by_name[k] = v
        return PcConfig(
            path=path,
            fmt=doc.get("format") if isinstance(doc.get("format"), int) else None,
            model=doc.get("model") if isinstance(doc.get("model"), str) else None,
            main_part_name=None,
            main_part_path=None,
            by_name=by_name,
            by_path=by_path,
            vars=vars_dict,
            paints=paints_list,
            is_legacy=True,
        )

    parts_map = doc["parts"]
    by_name = {}
    by_path = {}
    for k, v in parts_map.items():
        if not isinstance(v, str):
            continue
        if k.startswith("/"):
            by_path[k] = v
        else:
            by_name[k] = v

    mpn = doc.get("mainPartName")
    mpp = doc.get("mainPartPath")
    return PcConfig(
        path=path,
        fmt=doc.get("format") if isinstance(doc.get("format"), int) else None,
        model=doc.get("model") if isinstance(doc.get("model"), str) else None,
        main_part_name=mpn if isinstance(mpn, str) and mpn else None,
        main_part_path=mpp if isinstance(mpp, str) and mpp else None,
        by_name=by_name,
        by_path=by_path,
        vars=vars_dict,
        paints=paints_list,
        is_legacy=False,
    )


def resolve_missing_part_fallback(
    slot: SlotDef,
    missing_choice: str,
    pool: dict[str, PartDef],
) -> str | None:
    """Decide what part to use when a .pc names a part that does not exist in the pool.

    Isolated per spec section 4.5. Verified against BeamNG lua/common/jbeam/slotSystem.lua:347-363:
    BeamNG resets the slot to ``slot.default`` (or leaves it empty if default is empty/missing).
    """
    _ = missing_choice
    if slot.default and slot.default != "none" and slot.default in pool:
        return slot.default
    return None


def merge_part_components(target: dict[str, Any], source: dict[str, Any]) -> None:
    """Recursively merge a part's ``components`` dict into ``target`` in pre-order walk order.

    Isolated per spec section 4.6. Matches BeamNG lua/common/jbeam/variables.lua:442-470
    (``unifyJournalC`` pre-order DFS + ``tableMergeRecursiveArray``).
    """
    for k, v in source.items():
        if isinstance(v, dict):
            existing = target.get(k)
            if isinstance(existing, dict):
                merge_part_components(existing, v)
            else:
                fresh: dict[str, Any] = {}
                merge_part_components(fresh, v)
                target[k] = fresh
        else:
            target[k] = v


def choose_default_config(config_paths: list[str], default_pc_name: str | None) -> str | None:
    """Choose the default .pc config for a vehicle.

    Isolated per spec section 3.2 & Open Question 4. Verified against
    lua/ge/extensions/core/vehicles.lua:716-718 (uses info.json ``default_pc`` if present,
    otherwise the first config discovered; we use alphabetical order for determinism).
    """
    if not config_paths:
        return None
    if default_pc_name:
        target = default_pc_name.lower()
        target_pc = target if target.endswith(".pc") else f"{target}.pc"
        for cp in config_paths:
            bname = cp.rsplit("/", 1)[-1].lower()
            if bname == target_pc or bname[:-3] == target:
                return cp
    return sorted(config_paths, key=lambda p: p.lower())[0]


def choose_main_part(
    pc: PcConfig | None,
    vehicle_parts: dict[str, PartDef],
    all_pool: dict[str, PartDef],
    model_dir: str | None,
) -> str | None:
    """Select the root/main part for a vehicle configuration (spec section 4.4)."""
    if pc is not None and pc.main_part_name and pc.main_part_name in all_pool:
        return pc.main_part_name

    mains = [pn for pn, p in vehicle_parts.items() if "main" in p.slot_types]
    if model_dir:
        prefix = f"vehicles/{model_dir.lower()}/"
        in_dir = [pn for pn in mains if vehicle_parts[pn].file.lower().startswith(prefix)]
    else:
        in_dir = []
    cands = in_dir or mains
    if not cands:
        return None
    if model_dir and model_dir in cands:
        return model_dir
    return sorted(cands)[0]


def _evaluate_modifiers(
    mods: dict[str, Any],
    vars_dict: dict[str, Any],
    components_dict: dict[str, Any],
    warnings: list[str],
    *,
    mesh_name: str = "",
    part_name: str = "",
) -> dict[str, Any]:
    """Evaluate $= / $. / $var placeholders in flexbody/prop modifiers (pos/rot/scale, breakGroup, name, etc.)."""
    if not mods:
        return {}
    out: dict[str, Any] = {}
    target_label = f"Flexbody '{mesh_name}' in part '{part_name}'" if (mesh_name or part_name) else "Flexbody"
    defaults = {
        "pos": {"x": 0.0, "y": 0.0, "z": 0.0},
        "rot": {"x": 0.0, "y": 0.0, "z": 0.0},
        "scale": {"x": 1.0, "y": 1.0, "z": 1.0},
    }
    for key, val in mods.items():
        if key in defaults and not (isinstance(val, str) and val.strip().startswith("$")):
            if isinstance(val, dict):
                ev_vec: dict[str, float] = {}
                for axis, default_f in defaults[key].items():
                    raw_comp = val.get(axis, default_f)
                    num, warn = eval_modifier_expr(raw_comp, vars_dict, components_dict)
                    if warn:
                        warnings.append(warn)
                    ev_vec[axis] = default_f if num is None else num
                if key == "scale" and any(math.isfinite(v) and v == 0.0 for v in ev_vec.values()):
                    warnings.append(
                        f"{target_label} has zero scale component "
                        f"({ev_vec['x']}, {ev_vec['y']}, {ev_vec['z']})"
                    )
                out[key] = ev_vec
            else:
                if val is not None and val != "":
                    warnings.append(
                        f"{target_label} has invalid {key} (expected dict, got {type(val).__name__})"
                    )
                out[key] = val
        elif key != "disable" and isinstance(val, str) and val.strip().startswith("$"):
            ev_s = resolve_jbeam_string(val, vars_dict, components_dict)
            out[key] = ev_s if ev_s is not None else val
        elif key != "materialOverride" and isinstance(val, list):
            out[key] = [
                (resolve_jbeam_string(item, vars_dict, components_dict) or item)
                if isinstance(item, str) and item.strip().startswith("$")
                else item
                for item in val
            ]
        else:
            out[key] = val
    return out


def resolve_config(
    pc: PcConfig,
    vehicle_parts: dict[str, PartDef],
    common_parts: dict[str, PartDef] | None = None,
    *,
    model_dir: str | None = None,
    own_meshes: set[str] | None = None,
    common_meshes: set[str] | None = None,
    other_zip_meshes: set[str] | None = None,
    fallback_on_missing_part: bool = True,
) -> ResolvedConfig:
    """Walk the BeamNG slot tree for ``pc`` and resolve all parts, expressions, and meshes."""
    pool: dict[str, PartDef] = {}
    if common_parts:
        pool.update(common_parts)
    pool.update(vehicle_parts)

    own_set = own_meshes or set()
    common_set = common_meshes or set()
    other_set = other_zip_meshes or set()
    known_meshes = own_set | common_set | other_set

    if model_dir is None and pc.path.count("/") >= 2:
        parts_seg = pc.path.split("/")
        if parts_seg[0].lower() == "vehicles":
            model_dir = parts_seg[1]

    main_part = choose_main_part(pc, vehicle_parts, pool, model_dir)
    result = ResolvedConfig(
        pc_path=pc.path,
        main_part=main_part,
        path_keys_total=len(pc.by_path),
    )

    used_path_keys: set[str] = set()
    active_parts: dict[str, int] = {}
    part_cap_hit = False
    walked_parts: list[tuple[PartDef, str, str, str, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    components: dict[str, Any] = {}
    vars_dict: dict[str, Any] = {}

    def _walk(
        part_name: str,
        slot_path: str,
        slot_name: str,
        slot_desc: str,
        depth: int = 0,
        inherited_vars: dict[str, Any] | None = None,
        inherited_nt_opts: dict[str, Any] | None = None,
        inherited_flex_mods: dict[str, Any] | None = None,
        slot_recursion: dict[str, int] | None = None,
        allow_reentry: bool = False,
    ) -> None:
        nonlocal part_cap_hit
        if not part_name or part_name == "none":
            return
        if len(result.parts) >= MAX_RESOLVED_PARTS:
            if not part_cap_hit:
                part_cap_hit = True
                result.warnings.append(
                    f"Slot tree too large; stopped after {MAX_RESOLVED_PARTS} parts at '{slot_path}'"
                )
            return
        part = pool.get(part_name)
        if part is None:
            if part_name not in result.missing_parts:
                result.missing_parts.append(part_name)
            return

        if active_parts.get(part_name, 0) > 0 and not allow_reentry:
            result.cycles += 1
            result.warnings.append(
                f"Cycle detected: part '{part_name}' already active in ancestor chain at '{slot_path}'"
            )
            return
        if depth > 50:
            result.cycles += 1
            result.warnings.append(
                f"Slot tree depth limit (50) exceeded at '{slot_path}' (part '{part_name}')"
            )
            return
        cur_vars = dict(inherited_vars) if inherited_vars else {}
        cur_nt_opts = dict(inherited_nt_opts) if inherited_nt_opts else {}
        cur_flex_mods = dict(inherited_flex_mods) if inherited_flex_mods else {}
        cur_rec_map = dict(slot_recursion) if slot_recursion else {}
        active_parts[part_name] = active_parts.get(part_name, 0) + 1
        try:
            from_common = (part_name not in vehicle_parts) and (common_parts is not None and part_name in common_parts)
            result.parts.append(
                ResolvedPart(
                    name=part_name,
                    slot_path=slot_path,
                    slot_name=slot_name,
                    slot_description=slot_desc,
                    from_common=from_common,
                    file=part.file,
                    slot_vars=dict(cur_vars),
                )
            )
            walked_parts.append((part, slot_path, slot_name, slot_desc, cur_vars, cur_nt_opts, cur_flex_mods))

            # Collect variables defaults and merge components in pre-order DFS walk order
            for vd in part.variables:
                if vd.default is not None:
                    vars_dict[vd.name] = vd.default
            if part.components:
                merge_part_components(components, part.components)

            deduped_slots, dup_names = dedup_part_slots(part.slots)
            for dup in dup_names:
                result.duplicate_slot_warnings.append(f"Part '{part_name}' defines duplicate slot '{dup}' (kept last)")

            for slot in deduped_slots:
                slot_mods = slot.modifiers if isinstance(slot.modifiers, dict) else {}
                raw_max_rec = slot_mods.get("maxRecursion")
                max_rec = (
                    int(raw_max_rec)
                    if isinstance(raw_max_rec, (int, float)) and not isinstance(raw_max_rec, bool) and raw_max_rec > 0
                    else 0
                )
                next_rec_level = cur_rec_map.get(slot.name, 0) + 1
                if max_rec > 0 and next_rec_level > max_rec:
                    continue

                spath = f"{slot_path}{slot.name}/"
                if spath in pc.by_path:
                    chosen = pc.by_path[spath]
                    used_path_keys.add(spath)
                elif slot.name in pc.by_name:
                    chosen = pc.by_name[slot.name]
                else:
                    chosen = slot.default

                if not chosen or chosen == "none":
                    continue

                # Push slot-scoped variables (#57), node transforms, and slot-level flexbody modifiers.
                # Pass 1 evaluates against parent scope so recursive updates like "$prefix": "$= $prefix + 1"
                # advance cleanly; Pass 2 resolves any sibling references within the same slot variables dict.
                raw_svars = slot_mods.get("variables")
                if isinstance(raw_svars, dict) and raw_svars:
                    eval_env = {**vars_dict, **pc.vars, **cur_vars}
                    child_vars = dict(cur_vars)
                    pending_svars: dict[str, Any] = {}
                    for vk, vv in raw_svars.items():
                        ev = eval_slot_var_expr(vv, eval_env, components)
                        child_vars[vk] = ev
                        if isinstance(ev, str) and ev == vv and vv.strip().startswith("$"):
                            pending_svars[vk] = vv
                    if pending_svars:
                        eval_env2 = {**eval_env, **child_vars}
                        for vk, vv in pending_svars.items():
                            child_vars[vk] = eval_slot_var_expr(vv, eval_env2, components)
                else:
                    child_vars = cur_vars
                child_nt_opts = _merge_node_transform_opts(cur_nt_opts, slot_mods)
                child_flex_mods = _merge_slot_flex_opts(cur_flex_mods, slot_mods)
                if max_rec > 0:
                    child_rec_map = {**cur_rec_map, slot.name: next_rec_level}
                    child_allow_reentry = True
                else:
                    child_rec_map = cur_rec_map
                    child_allow_reentry = False

                if chosen not in pool:
                    if chosen not in result.missing_parts:
                        result.missing_parts.append(chosen)
                    if fallback_on_missing_part:
                        fb = resolve_missing_part_fallback(slot, chosen, pool)
                        if fb:
                            result.warnings.append(
                                f"Missing part '{chosen}' in slot '{slot.name}'; falling back to default '{fb}'"
                            )
                            _walk(
                                fb,
                                spath,
                                slot.name,
                                slot.description,
                                depth + 1,
                                child_vars,
                                child_nt_opts,
                                child_flex_mods,
                                child_rec_map,
                                child_allow_reentry,
                            )
                    continue

                _walk(
                    chosen,
                    spath,
                    slot.name,
                    slot.description,
                    depth + 1,
                    child_vars,
                    child_nt_opts,
                    child_flex_mods,
                    child_rec_map,
                    child_allow_reentry,
                )
        finally:
            rem_cnt = active_parts.get(part_name, 1) - 1
            if rem_cnt <= 0:
                active_parts.pop(part_name, None)
            else:
                active_parts[part_name] = rem_cnt

    if main_part:
        _walk(main_part, "/", "main", "Main")

    # Apply .pc user variable overrides on top of part variable defaults
    vars_dict.update(pc.vars)

    result.path_keys_used = len(used_path_keys)
    result.unused_path_keys = sorted(set(pc.by_path) - used_path_keys)

    def _classify(mesh_name: str) -> str:
        if mesh_name in own_set:
            return "own"
        if mesh_name in common_set:
            return "common"
        if mesh_name in other_set:
            return "other_zip"
        return "missing"

    missing_seen: set[str] = set()
    other_seen: set[str] = set()
    nodes_by_id: dict[str, ResolvedNode] = {}
    populated_node_groups: set[str] = set()
    wheel_groups_set: set[str] = set()
    part_eval_state: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any], bool]] = []

    # Pass 1: Resolve all JBeam nodes and runtime wheel groups across all parts so props
    # and flexbody group-binding checks see the complete vehicle node graph.
    for p_idx, (part, slot_path, _slot_name, _slot_desc, p_slot_vars, p_nt_opts, p_flex_mods) in enumerate(walked_parts):
        # Slot-scoped variables (#57) are visible to this part's subtree without leaking to siblings
        part_vars = {**vars_dict, **p_slot_vars} if p_slot_vars else vars_dict
        p_rots, p_offs, p_moves, _p_ign = _eval_node_transform_opts(p_nt_opts, part_vars, components, result.warnings)
        # Summary translation offset for ResolvedPart.node_offset (1.6 compatibility)
        p_ox = sum(v[0] for v in p_offs.values()) + sum(v[0] for v in p_moves.values())
        p_oy = sum(v[1] for v in p_offs.values()) + sum(v[1] for v in p_moves.values())
        p_oz = sum(v[2] for v in p_offs.values()) + sum(v[2] for v in p_moves.values())
        p_offset = (p_ox, p_oy, p_oz)
        result.parts[p_idx].node_offset = p_offset
        if p_nt_opts:
            result.parts[p_idx].node_transforms = dict(p_nt_opts)
        has_part_nt = bool(p_rots or p_offs or p_moves)
        part_eval_state.append((part_vars, p_nt_opts, p_flex_mods, has_part_nt))

        # Resolve JBeam nodes for this part (used by the node debug overlay and prop placement)
        for ndef in part.nodes:
            if ndef.modifiers and "disable" in ndef.modifiers:
                if eval_bool_expr(ndef.modifiers.get("disable"), part_vars, components):
                    continue
            nid = (
                resolve_jbeam_string(ndef.id, part_vars, components)
                if ndef.id.startswith("$")
                else ndef.id
            )
            if not nid:
                continue
            nx, w1 = eval_modifier_expr(ndef.x, part_vars, components)
            ny, w2 = eval_modifier_expr(ndef.y, part_vars, components)
            nz, w3 = eval_modifier_expr(ndef.z, part_vars, components)
            for w in (w1, w2, w3):
                if w:
                    result.warnings.append(w)
            if nx is None or ny is None or nz is None:
                continue
            if ndef.modifiers:
                merged_n = _merge_node_transform_opts(p_nt_opts, ndef.modifiers)
                n_rots, n_offs, n_moves, _ = _eval_node_transform_opts(merged_n, part_vars, components, result.warnings)
            else:
                n_rots, n_offs, n_moves = p_rots, p_offs, p_moves
            final_npos, _ = apply_node_transforms_pure(
                float(nx), float(ny), float(nz),
                node_rotates=n_rots,
                node_offsets=n_offs,
                node_moves=n_moves,
            )
            n_groups = _eval_group_names(ndef.groups, part_vars, components)
            nodes_by_id[nid] = ResolvedNode(
                id=nid,
                pos=final_npos,
                part_name=part.name,
                slot_path=slot_path,
                groups=n_groups,
            )

        # Collect runtime-generated wheel/hub/hubcap node groups from resolved wheel sections
        for wg in part.wheel_groups:
            if wg.disable and eval_bool_expr(wg.disable, part_vars, components):
                continue
            if wg.num_rays is not None and wg.num_rays != "":
                nr_num, _ = eval_modifier_expr(wg.num_rays, part_vars, components)
                if nr_num is not None and nr_num <= 0:
                    continue
            wheel_groups_set.update(_eval_group_names(wg.groups, part_vars, components))
            wheel_groups_set.update(_eval_group_names(wg.hub_groups, part_vars, components))
            wheel_groups_set.update(_eval_group_names(wg.hubcap_groups, part_vars, components))

    for rn in nodes_by_id.values():
        populated_node_groups.update(rn.groups)
    result.wheel_groups = sorted(wheel_groups_set)
    has_vehicle_nodes = bool(nodes_by_id or wheel_groups_set)
    populated_groups = populated_node_groups | wheel_groups_set

    # Pass 2: Resolve flexbodies and props (using complete vehicle nodes_by_id and wheel groups)
    for p_idx, (part, slot_path, _slot_name, slot_desc, _p_slot_vars, _p_nt_opts, _p_flex_mods) in enumerate(walked_parts):
        part_vars, p_nt_opts, p_flex_mods, has_part_nt = part_eval_state[p_idx]

        for mref in part.meshes:
            # Honor BeamNG tableSchema.lua disableRow (disable == true or $= expression == true)
            if isinstance(mref.modifiers, dict) and "disable" in mref.modifiers:
                if eval_bool_expr(mref.modifiers.get("disable"), part_vars, components):
                    continue
            eff_mods = (
                _merge_flex_row_mods(p_flex_mods, mref.modifiers)
                if mref.kind == "flex" and p_flex_mods
                else mref.modifiers
            )
            eval_mods = _evaluate_modifiers(
                eff_mods, part_vars, components, result.warnings, mesh_name=mref.mesh, part_name=part.name
            )
            merged_m = _merge_node_transform_opts(p_nt_opts, eff_mods) if eff_mods else p_nt_opts
            m_rots, m_offs, m_moves, ignore_off = _eval_node_transform_opts(
                merged_m, part_vars, components, result.warnings
            )
            mesh_ox = sum(v[0] for v in m_offs.values()) + sum(v[0] for v in m_moves.values())
            mesh_oy = sum(v[1] for v in m_offs.values()) + sum(v[1] for v in m_moves.values())
            mesh_oz = sum(v[2] for v in m_offs.values()) + sum(v[2] for v in m_moves.values())
            mesh_off = (mesh_ox, mesh_oy, mesh_oz)

            # Compute exact placement transform for flexbodies and props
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
            prop_placement: PropPlacement | None = None
            if mref.kind == "flex":
                final_pos, final_rot = apply_node_transforms_pure(
                    px0, py0, pz0, rx0, ry0, rz0,
                    node_rotates=m_rots,
                    node_offsets=m_offs,
                    node_moves=m_moves,
                )
                final_scale = (sx0, sy0, sz0)
                has_xform = (
                    any(abs(c) > 1e-6 for c in final_pos)
                    or any(abs(c) > 1e-6 for c in final_rot)
                    or any(abs(c - 1.0) > 1e-6 for c in final_scale)
                )
            elif mref.kind == "prop":
                prop_placement = compute_prop_placement_pure(
                    mref.raw_row if isinstance(mref.raw_row, dict) else {},
                    mref.modifiers if isinstance(mref.modifiers, dict) else {},
                    nodes_by_id,
                    part_vars,
                    components,
                    node_rotates=m_rots,
                    node_offsets=m_offs,
                    node_moves=m_moves,
                    warnings=result.warnings,
                )
                if prop_placement is not None:
                    final_pos = prop_placement.pos
                    prop_rot_mat3 = prop_placement.rot_mat3
                    final_rot = (0.0, 0.0, 0.0)
                    final_scale = (1.0, 1.0, 1.0)
                    has_xform = True
                else:
                    final_pos = (px0, py0, pz0)
                    final_rot = (rx0, ry0, rz0)
                    final_scale = (sx0, sy0, sz0)
                    has_xform = False
            else:
                final_pos = (px0, py0, pz0)
                final_rot = (rx0, ry0, rz0)
                final_scale = (sx0, sy0, sz0)
                has_xform = False

            mat_overrides = (
                _parse_material_overrides(
                    eff_mods.get("materialOverride"),
                    part_vars,
                    components,
                    result.warnings,
                    mesh_name=mref.mesh,
                    part_name=part.name,
                )
                if isinstance(eff_mods, dict)
                else ()
            )
            raw_grps = (
                (mref.raw_row.get("[group]:") or mref.raw_row.get("group"))
                if isinstance(mref.raw_row, dict)
                else None
            )
            if not raw_grps and isinstance(eff_mods, dict):
                raw_grps = eff_mods.get("group")
            m_groups = _eval_group_names(raw_grps, part_vars, components)

            # Match BeamNG lua/common/jbeam/sections/meshs.lua:245-313: skip flexbodies
            # whose bound node groups contain 0 nodes in the resolved vehicle (excluding
            # runtime-generated wheel/hub/hubcap groups).
            is_unbound_flex = (
                mref.kind == "flex"
                and has_vehicle_nodes
                and not any(g in populated_groups for g in m_groups)
            )

            non_id = (
                has_non_identity_modifiers(eval_mods)
                or has_non_identity_modifiers(eff_mods)
                or (has_part_nt and not (ignore_off and not m_rots and not m_moves))
                or has_xform
            )

            if mref.is_expr:
                result.expr_count += 1
                cands, is_multi, expr_warns = eval_mesh_expr(mref.mesh, part_vars, components, known_meshes)
                if not is_unbound_flex:
                    result.warnings.extend(expr_warns)
                for idx, cand_name in enumerate(cands):
                    cat = _classify(cand_name)
                    if not is_unbound_flex:
                        if cat == "missing" and cand_name not in missing_seen:
                            missing_seen.add(cand_name)
                            result.missing_meshes.append(cand_name)
                        elif cat == "other_zip" and cand_name not in other_seen:
                            other_seen.add(cand_name)
                            result.other_zip_meshes.append(cand_name)
                    rm_item = ResolvedMesh(
                        name=cand_name,
                        kind=mref.kind,
                        part_name=part.name,
                        slot_path=slot_path,
                        slot_description=slot_desc,
                        modifiers=eff_mods,
                        evaluated_modifiers=eval_mods,
                        node_offset=mesh_off,
                        placement_pos=final_pos,
                        placement_rot_deg=final_rot,
                        placement_scale=final_scale,
                        has_placement_transform=has_xform,
                        prop_rot_mat3=prop_rot_mat3,
                        prop_placement=prop_placement,
                        material_overrides=mat_overrides,
                        groups=m_groups,
                        needs_placement=(non_id or cat == "common"),
                        source_category=cat,
                        from_expression=True,
                        is_alternative=(is_unbound_flex or (is_multi and idx > 0)),
                        raw_expression=mref.mesh,
                    )
                    if is_unbound_flex:
                        result.skipped_unbound_meshes.append(rm_item)
                    else:
                        result.meshes.append(rm_item)
            else:
                cat = _classify(mref.mesh)
                if not is_unbound_flex:
                    if cat == "missing" and mref.mesh not in missing_seen:
                        missing_seen.add(mref.mesh)
                        result.missing_meshes.append(mref.mesh)
                    elif cat == "other_zip" and mref.mesh not in other_seen:
                        other_seen.add(mref.mesh)
                        result.other_zip_meshes.append(mref.mesh)
                rm_item = ResolvedMesh(
                    name=mref.mesh,
                    kind=mref.kind,
                    part_name=part.name,
                    slot_path=slot_path,
                    slot_description=slot_desc,
                    modifiers=eff_mods,
                    evaluated_modifiers=eval_mods,
                    node_offset=mesh_off,
                    placement_pos=final_pos,
                    placement_rot_deg=final_rot,
                    placement_scale=final_scale,
                    has_placement_transform=has_xform,
                    prop_rot_mat3=prop_rot_mat3,
                    prop_placement=prop_placement,
                    material_overrides=mat_overrides,
                    groups=m_groups,
                    needs_placement=(non_id or cat == "common"),
                    source_category=cat,
                    from_expression=False,
                    is_alternative=is_unbound_flex,
                )
                if is_unbound_flex:
                    result.skipped_unbound_meshes.append(rm_item)
                else:
                    result.meshes.append(rm_item)

        # Resolve SPOTLIGHT / POINTLIGHT props into ResolvedLight entries (optional import in 1.8)
        for lref in part.light_props:
            lmods = lref.modifiers if isinstance(lref.modifiers, dict) else {}
            if "disable" in lmods and eval_bool_expr(lmods.get("disable"), part_vars, components):
                continue
            merged_l = _merge_node_transform_opts(p_nt_opts, lmods) if lmods else p_nt_opts
            l_rots, l_offs, l_moves, _ = _eval_node_transform_opts(merged_l, part_vars, components, result.warnings)
            lraw = lref.raw_row if isinstance(lref.raw_row, dict) else {}
            l_pl = compute_prop_placement_pure(
                lraw,
                lmods,
                nodes_by_id,
                part_vars,
                components,
                node_rotates=l_rots,
                node_offsets=l_offs,
                node_moves=l_moves,
                warnings=result.warnings,
            )
            if l_pl is None:
                continue

            def _ev_light_f(
                key: str,
                default: float,
                _lmods: dict[str, Any] = lmods,
                _lraw: dict[str, Any] = lraw,
                _pvars: dict[str, Any] = part_vars,
            ) -> float:
                v = _lmods.get(key) if key in _lmods else _lraw.get(key)
                return _safe_eval_float(v, _pvars, components, result.warnings, default)

            l_kind = "SPOT" if lref.mesh == "SPOTLIGHT" else "POINT"
            brightness = _ev_light_f("lightBrightness", 1.0)
            if l_kind == "SPOT" and ("lightIntensityCd" in lmods or "lightIntensityCd" in lraw):
                brightness = _ev_light_f("lightIntensityCd", 5000.0) / 5000.0
            elif l_kind == "POINT" and ("lightIntensityLm" in lmods or "lightIntensityLm" in lraw):
                brightness = (_ev_light_f("lightIntensityLm", 5000.0) / 5000.0) / (4.0 * math.pi)
            color_raw = lmods.get("lightColor") if "lightColor" in lmods else lraw.get("lightColor")
            func_raw = lraw.get("func")
            func_s = func_raw if isinstance(func_raw, str) else ""
            cast_raw = lmods.get("lightCastShadows") if "lightCastShadows" in lmods else lraw.get("lightCastShadows")
            result.lights.append(
                ResolvedLight(
                    kind=l_kind,
                    func=func_s,
                    part_name=part.name,
                    slot_path=slot_path,
                    pos=l_pl.pos,
                    rot_mat3=l_pl.rot_mat3,
                    color=_parse_light_color(color_raw),
                    inner_angle_deg=_ev_light_f("lightInnerAngle", 40.0),
                    outer_angle_deg=_ev_light_f("lightOuterAngle", 45.0),
                    range_m=_ev_light_f("lightRange", 10.0),
                    brightness=max(brightness, 0.0),
                    cast_shadows=bool(cast_raw),
                )
            )

    result.nodes = list(nodes_by_id.values())
    # Resolve deduplicated JBeam beams between existing resolved nodes (for GPU wireframe overlay)
    seen_beams: set[tuple[str, str]] = set()
    resolved_beams: list[ResolvedBeam] = []
    for part, slot_path, _sn, _sd, p_slot_vars, _nt, _fm in walked_parts:
        if not part.beams:
            continue
        part_vars = {**vars_dict, **p_slot_vars} if p_slot_vars else vars_dict
        for bdef in part.beams:
            if bdef.disable and eval_bool_expr(bdef.disable, part_vars, components):
                continue
            b1 = resolve_jbeam_string(bdef.id1, part_vars, components) if bdef.id1.startswith("$") else bdef.id1
            b2 = resolve_jbeam_string(bdef.id2, part_vars, components) if bdef.id2.startswith("$") else bdef.id2
            if not b1 or not b2 or b1 == b2:
                continue
            if b1 not in nodes_by_id or b2 not in nodes_by_id:
                continue
            edge = (b1, b2) if b1 < b2 else (b2, b1)
            if edge in seen_beams:
                continue
            seen_beams.add(edge)
            resolved_beams.append(ResolvedBeam(id1=b1, id2=b2, part_name=part.name, slot_path=slot_path))
    result.beams = resolved_beams
    result.resolved_vars = dict(vars_dict)
    result.resolved_components = dict(components)

    # Collect active skins (paint_design -> 'skin', skin_interior -> 'skin_interior', etc.)
    active_skins: dict[str, str] = {}
    skin_dcolors: tuple[str, str, str] = ("", "", "")
    for part, _sp, _sn, _sd, _sv, _nt, _fm in walked_parts:
        sk = part.skin_slot_and_value()
        if sk is not None:
            s_slot, s_val = sk
            if s_val:
                active_skins[s_slot] = s_val
            else:
                active_skins.pop(s_slot, None)
            if any(part.default_colors):
                skin_dcolors = part.default_colors
    result.active_skins = active_skins
    result.skin_default_colors = skin_dcolors
    return result


def collect_available_skins(
    vehicle_parts: dict[str, PartDef],
    common_parts: dict[str, PartDef] | None = None,
) -> dict[str, list[tuple[str, str, str]]]:
    """Return ``{skin_slot: [(skin_val, display_label, part_name), ...]}`` from vehicle parts.

    ``skin_slot == 'skin'`` holds global liveries (``paint_design``); other keys hold
    per-slot skins such as ``skin_interior``, ``skin_gauges``, ``skin_glass``, etc.
    """
    by_slot: dict[str, dict[str, tuple[str, str]]] = {}
    sources = [vehicle_parts]
    if common_parts:
        # Include vehicle-only skins first; only add common skin slots that don't clash
        sources.append(common_parts)
    for src_idx, parts_map in enumerate(sources):
        for p in parts_map.values():
            sk = p.skin_slot_and_value()
            if sk is None:
                continue
            s_slot, s_val = sk
            if not s_val:
                continue
            # Avoid flooding vehicle livery dropdown with unrelated common skins
            if src_idx > 0 and s_slot == "skin":
                continue
            label = p.title.strip() or s_val
            slot_dict = by_slot.setdefault(s_slot, {})
            if s_val not in slot_dict:
                slot_dict[s_val] = (label, p.name)
    out: dict[str, list[tuple[str, str, str]]] = {}
    for s_slot, entries in by_slot.items():
        out[s_slot] = sorted(
            [(val, lbl, pname) for val, (lbl, pname) in entries.items()],
            key=lambda t: (t[1].lower(), t[0].lower()),
        )
    return out
