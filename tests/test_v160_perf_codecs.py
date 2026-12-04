#!/usr/bin/env python3
"""Unit tests for v1.6.0 pure-Python performance codecs (no bpy required, CI-safe).

Covers:
  - xml_writer: iter_int_array_bytes / fmt_int_array across digit boundaries, negative ints, and multi-chunk (>262k)
  - xml_writer: iter_f32_array_bytes / fmt_f32_array exact OpenCOLLADA parity (normal, -0.0, NaN/Inf, scientific)
  - xml_writer: ColladaStreamWriter streaming vs in-memory byte-identical output
  - importer.xml_parse: strict fast token counting (single-space, multi-line, >1MB chunked, trailing/embedded garbage)
  - beamng.lenient_json: C json.loads fast path vs lenient fallback + depth guard (depth=257)
"""

from __future__ import annotations

import importlib.util
import io
import os
import struct
import sys
import tempfile
import types
import zipfile

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_pkg_module(mod_name: str, rel_path: str):
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    parts = mod_name.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        if parent not in sys.modules:
            pkg = types.ModuleType(parent)
            pkg.__path__ = [os.path.join(REPO_ROOT, *parts[:i])]
            sys.modules[parent] = pkg
    full = os.path.join(REPO_ROOT, rel_path)
    spec = importlib.util.spec_from_file_location(mod_name, full)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


xml_writer = _load_pkg_module("io_scene_collada.xml_writer", os.path.join("io_scene_collada", "xml_writer.py"))
xml_parse = _load_pkg_module(
    "io_scene_collada.importer.xml_parse",
    os.path.join("io_scene_collada", "importer", "xml_parse.py"),
)
lenient_json = _load_pkg_module(
    "io_scene_collada.beamng.lenient_json",
    os.path.join("io_scene_collada", "beamng", "lenient_json.py"),
)


def test_int_array_formatter() -> None:
    assert xml_writer.fmt_int_array(np.empty(0, dtype=np.int32)) == ""
    for arr in (
        np.array([0, 1, 9, 10, 99, 100], dtype=np.int32),
        np.array([-5, 0, 12, -1000] * 100, dtype=np.int32),
        np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9] * 40, dtype=np.int32),
        np.array([0, 9, 10, 99, 100, 999, 1000, 99999, 100000, 9999999, 2147483647] * 40, dtype=np.int32),
        # Multi-chunk (> 262,144 elements)
        (np.arange(300_000, dtype=np.int32) % 123456),
    ):
        expected = " ".join(map(str, arr.tolist()))
        actual = xml_writer.fmt_int_array(arr)
        assert actual == expected, f"fmt_int_array mismatch for len={len(arr)}"
    print("  PASS test_int_array_formatter")


def test_f32_array_formatter() -> None:
    assert xml_writer.fmt_f32_array(np.empty(0, dtype=np.float32)) == ""
    rng = np.random.default_rng(123)
    # Normal range + zeros + -0.0 + NaN/Inf + scientific (<1e-4 and >=1e7) across >4096 elements
    arr = rng.uniform(-50.0, 50.0, 10_000).astype(np.float32)
    arr[0] = np.float32(-0.0)
    arr[1] = np.float32(0.0)
    arr[5] = np.float32(1.23456e-6)
    arr[4095] = np.float32(-9.87654e-5)
    arr[4096] = np.float32(2.5e7)
    arr[4097] = np.float32(np.nan)
    arr[4098] = np.float32(np.inf)
    arr[-1] = np.float32(3.14159e-8)

    san = np.where(np.isfinite(arr), arr, np.float32(0.0))
    san[san == 0.0] = 0.0
    expected = " ".join(map(xml_writer._fmt_f32_sanitized, san.tolist()))
    actual = xml_writer.fmt_f32_array(arr)
    assert actual == expected, "fmt_f32_array mismatch (mixed sci)"

    # All-normal (>4096 elements)
    arr_norm = rng.uniform(0.01, 10.0, 9000).astype(np.float32)
    exp_norm = " ".join(map(xml_writer._fmt_f32_sanitized, arr_norm.tolist()))
    assert xml_writer.fmt_f32_array(arr_norm) == exp_norm, "fmt_f32_array mismatch (all normal)"

    # Matrix 16 fast formatter
    for vals in (
        [1.0, 0.0, -0.0, 3.5, 0.0, 1.0, 0.0, -2.25, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 1.0],
        [1e-6, 0.0, 0.0, 1e8, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ):
        assert xml_writer.fmt_matrix16(vals) == " ".join(xml_writer.fmt_float(v) for v in vals)
    print("  PASS test_f32_array_formatter")


def test_stream_writer_parity() -> None:
    def _write_sample(sw):
        sw.start_document()
        sw.open_element("library_geometries")
        sw.open_element("geometry", [("id", "G1"), ("name", "G1")])
        sw.open_element("float_array", [("id", "fa"), ("count", "600")])
        sw.append_f32_array(np.linspace(-2.0, 2.0, 600, dtype=np.float32))
        sw.close_element()
        sw.open_element("vcount")
        sw.append_int_array(np.full(300, 3, dtype=np.int32), trailing_space=True)
        sw.close_element()
        sw.open_element("p")
        sw.append_int_array(np.arange(900, dtype=np.int32))
        sw.close_element()
        sw.close_element()
        sw.close_element()
        sw.end_document()

    sw_mem = xml_writer.ColladaStreamWriter()
    _write_sample(sw_mem)
    buf = io.BytesIO()
    sw_stream = xml_writer.ColladaStreamWriter(stream=buf)
    _write_sample(sw_stream)
    assert sw_mem.get_bytes() == buf.getvalue(), "Streaming vs in-memory ColladaStreamWriter mismatch"
    print("  PASS test_stream_writer_parity")


def test_strict_array_parsers() -> None:
    # Single-space fast path
    a = xml_parse._fromstring_i32_strict("0 1 2 3 42")
    assert a.tolist() == [0, 1, 2, 3, 42]
    f = xml_parse._fromstring_f32_strict("1.5 -2.25 0 3e-5")
    assert np.allclose(f, [1.5, -2.25, 0.0, 3e-5])

    # Multi-line chunked token counting (>1MB)
    big_ml = ("1 2 3 4 5 6 7 8 9 10\n") * 60_000  # >1.2 MB, 600,000 ints
    a_big = xml_parse._fromstring_i32_strict(big_ml)
    assert len(a_big) == 600_000

    # Trailing and embedded garbage must still raise ValueError
    for bad in ("1.0 2.0 3.0x", "1.0 abc 2.0", "1.0 2.0 1.#QNAN"):
        try:
            xml_parse._fromstring_f32_strict(bad)
            raise AssertionError(f"Expected ValueError for float input {bad!r}")
        except ValueError:
            pass
    for bad in ("1 2 3x", "1 foo 2"):
        try:
            xml_parse._fromstring_i32_strict(bad)
            raise AssertionError(f"Expected ValueError for int input {bad!r}")
        except ValueError:
            pass
    print("  PASS test_strict_array_parsers")


def test_lenient_json_fast_path_and_depth() -> None:
    # Fast path handles comments, strings containing comment markers, trailing commas, BOM
    sample = (
        '\ufeff// top comment\n'
        '{\n'
        '  /* multi\nline */\n'
        '  # hash comment\n'
        '  "url": "https://x//y/*z*/#w,]",\n'
        '  "arr": [1, 2, 3,],\n'
        '}\n'
    )
    ok, fast_val = lenient_json._try_fast_json_loads(sample)
    assert ok and fast_val == {"url": "https://x//y/*z*/#w,]", "arr": [1, 2, 3]}

    # Depth 257 must still raise JbeamError (not slip past fast path)
    d257 = "[" * 257 + "]" * 257
    try:
        lenient_json.parse(d257)
        raise AssertionError("Expected JbeamError for depth 257")
    except lenient_json.JbeamError as exc:
        assert "depth" in str(exc).lower()

    # Fallback path handles missing commas + FLT_MAX + unquoted keys
    quirky = '{ unquoted: FLT_MAX "rows": [[1 2] [3 4]] }'
    parsed = lenient_json.parse(quirky)
    assert parsed["unquoted"] > 1e38 and parsed["rows"] == [[1, 2], [3, 4]]

    # Block comment between tokens must separate them (never glue 1/*c*/2 into 12)
    assert lenient_json.parse("[1/*c*/2]") == [1, 2]
    assert lenient_json.parse('{"a":/*c*/1}') == {"a": 1}
    print("  PASS test_lenient_json_fast_path_and_depth")


def test_audit_pure_python_fixes() -> None:
    expr = _load_pkg_module("io_scene_collada.beamng.expr", os.path.join("io_scene_collada", "beamng", "expr.py"))
    parts = _load_pkg_module("io_scene_collada.beamng.parts", os.path.join("io_scene_collada", "beamng", "parts.py"))
    resolve = _load_pkg_module(
        "io_scene_collada.beamng.resolve", os.path.join("io_scene_collada", "beamng", "resolve.py")
    )
    source = _load_pkg_module("io_scene_collada.beamng.source", os.path.join("io_scene_collada", "beamng", "source.py"))
    bmat = _load_pkg_module("io_scene_collada.beamng_materials", os.path.join("io_scene_collada", "beamng_materials.py"))
    _load_pkg_module("io_scene_collada.cdae.msgpack_lite", os.path.join("io_scene_collada", "cdae", "msgpack_lite.py"))
    reader = _load_pkg_module("io_scene_collada.cdae.reader", os.path.join("io_scene_collada", "cdae", "reader.py"))

    # 1. expr.py short-circuiting & OverflowError handling
    v1, w1 = expr.eval_modifier_expr("$= false and (1 / 0) or 42", {}, {})
    assert v1 == 42.0 and w1 is None, (v1, w1)
    v2, w2 = expr.eval_modifier_expr("$= true and 7 or (1 / 0)", {}, {})
    assert v2 == 7.0 and w2 is None, (v2, w2)
    c_sc, _, w_sc = expr.eval_mesh_expr("$= $a ~= nil and ($a + 1) or 'ok_mesh'", {}, {}, {"ok_mesh"})
    assert c_sc == ["ok_mesh"] and not w_sc, (c_sc, w_sc)
    v_ov, w_ov = expr.eval_modifier_expr("$= 1e308 * 1e308", {}, {})
    assert v_ov is None and w_ov is not None

    # 2. resolve.py ancestor-stack cycle check allows sibling reuse while stopping cycles immediately
    idx = parts.PartIndex()
    idx.add_jbeam_text(
        """{
          "car_main": {
            "slotType": "main",
            "slots": [
              ["type", "default", "description"],
              ["wheel_FL", "shared_wheel", "FL"],
              ["wheel_FR", "shared_wheel", "FR"]
            ]
          },
          "shared_wheel": {
            "slotType": "wheel_FL",
            "flexbodies": [["mesh", "[group]:"], ["wheel_mesh", ["w"]]]
          }
        }""",
        "vehicles/car/car.jbeam",
    )
    pc = resolve.parse_pc('{"format": 2, "parts": {}}', "vehicles/car/c.pc")
    res = resolve.resolve_config(pc, idx.parts, {}, own_meshes={"wheel_mesh"})
    assert res.cycles == 0 and len(res.parts) == 3, (res.cycles, len(res.parts))

    # 3. cdae/reader.py raises CdaeError on non-finite float int & bad Point3F/Box3F element types
    inf_mp = b"\xcb" + struct.pack(">d", float("inf"))
    for fn_name, payload in (
        ("read_int", inf_mp),
        ("read_point3f", b"\x93\xa3bad\x00\x00"),
        ("read_point3f", b"\x93\xc3\x00\x00"),
        ("read_box3f", b"\x96\x00\x00\x00\x00\x00\xa1x"),
    ):
        bs = reader._BodyStream(payload)
        try:
            getattr(bs, fn_name)("test")
            raise AssertionError(f"Expected CdaeError for {fn_name}")
        except reader.CdaeError:
            pass

    # 4. read_zip_entry_bounded enforces entry, total, ratio, and spoofed-header caps
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("big.bin", os.urandom(120_000))
        zf.writestr("zeros.bin", b"\x00" * 60_000)
    raw_zip = buf.getvalue()
    with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
        info = zf.getinfo("big.bin")
        assert len(source.read_zip_entry_bounded(zf, info, max_entry_bytes=200_000)) == 120_000
        for kw in (
            {"max_entry_bytes": 50_000},
            {"bytes_read": 100_000, "max_total_bytes": 150_000},
        ):
            try:
                source.read_zip_entry_bounded(zf, info, **kw)
                raise AssertionError(f"Expected ValueError for {kw}")
            except ValueError:
                pass
        try:
            source.read_zip_entry_bounded(zf, "zeros.bin", ratio_threshold_bytes=10_000, max_ratio=50.0)
            raise AssertionError("Expected ValueError for high compression ratio")
        except ValueError:
            pass
        # Spoofed header file_size is rejected (by streaming cap or ZipExtFile CRC check)
        info.file_size = 10
        try:
            source.read_zip_entry_bounded(zf, info, max_entry_bytes=50_000)
            raise AssertionError("Expected error on spoofed header")
        except (ValueError, zipfile.BadZipFile):
            pass

    # 5. Loose folder VehicleSource is not cached stale across edits on disk
    with tempfile.TemporaryDirectory() as td:
        vdir = os.path.join(td, "vehicles", "mini")
        os.makedirs(vdir)
        pc_path = os.path.join(vdir, "cfg1.pc")
        with open(pc_path, "w", encoding="utf-8") as f:
            f.write('{"format": 2, "parts": {}}')
        s1 = source.load_vehicle_source(vdir, index_dae_nodes=False)
        assert len(s1.all_configs) == 1
        with open(os.path.join(vdir, "cfg2.pc"), "w", encoding="utf-8") as f:
            f.write('{"format": 2, "parts": {}}')
        s2 = source.load_vehicle_source(vdir, index_dae_nodes=False)
        assert len(s2.all_configs) == 2

    # 6. Single-parse materials+specs matches separate parses
    mat_txt = '{"paint":{"mapTo":"paint","version":1.5,"Stages":[{"baseColorMap":"p.dds","roughnessFactor":0.3}]}}'
    m1, sp1 = bmat.parse_beamng_materials_and_specs(mat_txt)
    assert m1 == bmat.parse_beamng_materials_json(mat_txt)
    assert set(sp1.keys()) == set(bmat.parse_beamng_material_specs(mat_txt).keys())
    print("  PASS test_audit_pure_python_fixes")


def main() -> int:
    test_int_array_formatter()
    test_f32_array_formatter()
    test_stream_writer_parity()
    test_strict_array_parsers()
    test_lenient_json_fast_path_and_depth()
    test_audit_pure_python_fixes()
    print("PASS: All v1.6.0 pure-Python performance codec tests passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
