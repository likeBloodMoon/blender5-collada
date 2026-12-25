"""Regression tests for v1.8.1 export bugs:
- Bug 1: .dae geometry ID collision when a MESH and CURVE/FONT share a data name
  (including collision against a real MESH named 'Shared_curve', and preserving normal mesh IDs).
- Bug 2: .cdae export silently dropping CURVE, FONT, SURFACE, and META objects
  (covering keep_normals=True/False, apply_modifiers=True/False, and curves with no surface).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_blender5() -> str:
    env_b = os.environ.get("BLENDER_5X") or os.environ.get("BLENDER5")
    if env_b and os.path.exists(env_b):
        return env_b
    for cand in (
        r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe",
        os.path.join(REPO_ROOT, ".tools", "blender-5.3.0-windows-x64", "blender.exe"),
        os.path.join(REPO_ROOT, ".tools", "blender-5.0.1-linux-x64", "blender"),
        os.path.join(REPO_ROOT, ".tools", "blender-5.3.0-linux-x64", "blender"),
    ):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError("Could not locate Blender 5.x binary (set BLENDER_5X)")

WORKER = r'''
import os
import sys
import xml.etree.ElementTree as ET

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
repo_root, tmpdir, mode = argv[0], argv[1], argv[2]
sys.path.insert(0, repo_root)

import io_scene_collada
io_scene_collada.register()

NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_bevel_circle(ob_name, data_name, loc=(3.0, 0.0, 0.0)):
    bpy.ops.curve.primitive_bezier_circle_add(location=loc)
    ob = bpy.context.active_object
    ob.name = ob_name
    ob.data.name = data_name
    ob.data.bevel_depth = 0.2
    ob.data.bevel_resolution = 2
    return ob


def geom_ids_in_dae(path):
    root = ET.parse(path).getroot()
    return [g.attrib["id"] for g in root.findall(".//c:library_geometries/c:geometry", NS)]


def node_geom_url_map(path):
    root = ET.parse(path).getroot()
    out = {}
    for n in root.findall(".//c:library_visual_scenes//c:node", NS):
        ig = n.find("c:instance_geometry", NS)
        if ig is not None:
            out[n.attrib.get("name", n.attrib.get("id", ""))] = ig.attrib["url"].lstrip("#")
    return out


def run_bug1():
    # 1a. Cube + bevelled curve sharing data name "Shared" (both orders)
    for curve_first in (False, True):
        reset()
        if curve_first:
            make_bevel_circle("MyCurve", "Shared", loc=(3.0, 0.0, 0.0))
            bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, 0.0))
            cube = bpy.context.active_object
            cube.name = "MyCube"
            cube.data.name = "Shared"
        else:
            bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, 0.0))
            cube = bpy.context.active_object
            cube.name = "MyCube"
            cube.data.name = "Shared"
            make_bevel_circle("MyCurve", "Shared", loc=(3.0, 0.0, 0.0))

        dae_path = os.path.join(tmpdir, f"bug1a_{'cf' if curve_first else 'mf'}.dae")
        res = bpy.ops.wm.collada_export(filepath=dae_path, use_object_instantiation=True)
        assert res == {"FINISHED"}, res

        gids = geom_ids_in_dae(dae_path)
        nmap = node_geom_url_map(dae_path)
        assert len(gids) == 2, f"curve_first={curve_first}: expected 2 geometries, got {gids}"
        assert nmap["MyCube"] == "Shared-mesh", (
            f"curve_first={curve_first}: normal mesh ID must stay 'Shared-mesh', got {nmap}"
        )
        assert nmap["MyCurve"] != nmap["MyCube"], f"curve_first={curve_first}: nodes share same geometry {nmap}"

        reset()
        res_imp = bpy.ops.wm.collada_import(filepath=dae_path)
        assert res_imp == {"FINISHED"}, res_imp
        imp_cube = bpy.data.objects["MyCube"]
        imp_curve = bpy.data.objects["MyCurve"]
        assert len(imp_cube.data.vertices) == 8, f"Cube vertex count wrong: {len(imp_cube.data.vertices)}"
        assert len(imp_curve.data.vertices) > 50, f"Curve vertex count wrong: {len(imp_curve.data.vertices)}"

    # 1b. Mesh("Shared") + Mesh("Shared_curve") + 2 linked Curve("Shared") in both orders
    for curve_first in (False, True):
        reset()
        if curve_first:
            c1 = make_bevel_circle("Curve1", "Shared", loc=(3.0, 0.0, 0.0))
            c2 = bpy.data.objects.new("Curve2", c1.data)
            c2.location = (6.0, 0.0, 0.0)
            bpy.context.collection.objects.link(c2)

        bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, 0.0))
        cube = bpy.context.active_object
        cube.name = "MeshShared"
        cube.data.name = "Shared"

        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, location=(0.0, 3.0, 0.0))
        ico = bpy.context.active_object
        ico.name = "MeshSharedCurve"
        ico.data.name = "Shared_curve"

        if not curve_first:
            c1 = make_bevel_circle("Curve1", "Shared", loc=(3.0, 0.0, 0.0))
            c2 = bpy.data.objects.new("Curve2", c1.data)
            c2.location = (6.0, 0.0, 0.0)
            bpy.context.collection.objects.link(c2)

        dae_path = os.path.join(tmpdir, f"bug1b_{'cf' if curve_first else 'mf'}.dae")
        res = bpy.ops.wm.collada_export(filepath=dae_path, use_object_instantiation=True)
        assert res == {"FINISHED"}, res

        gids = geom_ids_in_dae(dae_path)
        nmap = node_geom_url_map(dae_path)
        assert len(gids) == 3, f"curve_first={curve_first}: expected 3 distinct geometries, got {gids}"
        assert nmap["MeshShared"] == "Shared-mesh", nmap
        assert nmap["MeshSharedCurve"] == "Shared_curve-mesh", nmap
        assert nmap["Curve1"] == nmap["Curve2"], f"Linked curves should still share 1 geometry: {nmap}"
        assert nmap["Curve1"] not in ("Shared-mesh", "Shared_curve-mesh"), nmap

        reset()
        assert bpy.ops.wm.collada_import(filepath=dae_path) == {"FINISHED"}
        assert len(bpy.data.objects["MeshShared"].data.vertices) == 8
        assert len(bpy.data.objects["MeshSharedCurve"].data.vertices) == 42
        assert len(bpy.data.objects["Curve1"].data.vertices) > 50
        assert len(bpy.data.objects["Curve2"].data.vertices) > 50

    # 1c. Mesh("Shared") + Font("Shared")
    reset()
    bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, 0.0))
    cube = bpy.context.active_object
    cube.name = "MyCube"
    cube.data.name = "Shared"
    bpy.ops.object.text_add(location=(4.0, 0.0, 0.0))
    txt = bpy.context.active_object
    txt.name = "MyText"
    txt.data.name = "Shared"
    txt.data.body = "A"
    dae_path = os.path.join(tmpdir, "bug1c_font.dae")
    assert bpy.ops.wm.collada_export(filepath=dae_path, use_object_instantiation=True) == {"FINISHED"}
    gids = geom_ids_in_dae(dae_path)
    nmap = node_geom_url_map(dae_path)
    assert len(gids) == 2, gids
    assert nmap["MyCube"] == "Shared-mesh", nmap
    assert nmap["MyText"] != "Shared-mesh", nmap
    reset()
    assert bpy.ops.wm.collada_import(filepath=dae_path) == {"FINISHED"}
    assert len(bpy.data.objects["MyCube"].data.vertices) == 8
    assert len(bpy.data.objects["MyText"].data.vertices) > 8
    print("  PASS bug1_dae_geometry_id_collision")


def run_bug1_followup():
    # Case 1: Default Blender names (Cube/Cube.001 linked + Array mod, Cube.002 with data Cube.001),
    # Apply Modifiers ON, use_object_instantiation ON.
    reset()
    bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, 0.0))
    c0 = bpy.context.active_object
    c0.name = "Cube"
    c0.data.name = "Cube"

    c1 = bpy.data.objects.new("Cube.001", c0.data)
    c1.location = (4.0, 0.0, 0.0)
    bpy.context.collection.objects.link(c1)
    arr = c1.modifiers.new(name="Array", type="ARRAY")
    arr.count = 3

    bpy.ops.mesh.primitive_cube_add(location=(0.0, 4.0, 0.0))
    c2 = bpy.context.active_object
    c2.name = "Cube.002"
    c2.data.name = "Cube.001"

    dae_c1 = os.path.join(tmpdir, "followup_case1.dae")
    assert bpy.ops.wm.collada_export(
        filepath=dae_c1, use_object_instantiation=True, apply_modifiers=True
    ) == {"FINISHED"}
    gids = geom_ids_in_dae(dae_c1)
    nmap = node_geom_url_map(dae_c1)
    assert len(gids) == 3, f"Case 1: expected 3 distinct geometries, got {gids} (map={nmap})"
    assert nmap["Cube"] == "Cube-mesh", f"Case 1: normal Cube ID changed: {nmap}"
    assert nmap["Cube.002"] == "Cube_001-mesh", f"Case 1: normal Cube.002 ID changed: {nmap}"
    assert nmap["Cube.001"] not in ("Cube-mesh", "Cube_001-mesh"), f"Case 1: modified Cube.001 collided: {nmap}"

    reset()
    assert bpy.ops.wm.collada_import(filepath=dae_c1) == {"FINISHED"}
    assert len(bpy.data.objects["Cube"].data.vertices) == 8
    assert len(bpy.data.objects["Cube.001"].data.vertices) == 24
    assert len(bpy.data.objects["Cube.002"].data.vertices) == 8, (
        f"Case 1: Cube.002 got wrong mesh with {len(bpy.data.objects['Cube.002'].data.vertices)} verts"
    )
    print("  PASS followup_case1_default_names_modified_copy")

    # Case 2: Linked duplicates of a curve, one with Array modifier, Apply Modifiers OFF
    reset()
    cv_a = make_bevel_circle("CurvePlain", "SharedCurve", loc=(0.0, 0.0, 0.0))
    cv_b = bpy.data.objects.new("CurveMod", cv_a.data)
    cv_b.location = (5.0, 0.0, 0.0)
    bpy.context.collection.objects.link(cv_b)
    arr_c = cv_b.modifiers.new(name="Array", type="ARRAY")
    arr_c.count = 2

    dae_c2 = os.path.join(tmpdir, "followup_case2.dae")
    assert bpy.ops.wm.collada_export(
        filepath=dae_c2, use_object_instantiation=True, apply_modifiers=False
    ) == {"FINISHED"}
    gids2 = geom_ids_in_dae(dae_c2)
    nmap2 = node_geom_url_map(dae_c2)
    assert len(gids2) == 2, f"Case 2: expected 2 distinct geometries, got {gids2} (map={nmap2})"
    assert nmap2["CurvePlain"] != nmap2["CurveMod"], nmap2

    reset()
    assert bpy.ops.wm.collada_import(filepath=dae_c2) == {"FINISHED"}
    n_plain = len(bpy.data.objects["CurvePlain"].data.vertices)
    n_mod = len(bpy.data.objects["CurveMod"].data.vertices)
    assert n_mod == n_plain * 2, f"Case 2: expected CurveMod ({n_mod}) == 2 * CurvePlain ({n_plain})"
    print("  PASS followup_case2_linked_curve_modifier_apply_off")

    # Case 3: Local mesh and library-linked mesh with the same data name ("Cube")
    lib_blend = os.path.join(tmpdir, "lib_mesh.blend")
    reset()
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, location=(4.0, 0.0, 0.0))
    lib_ob = bpy.context.active_object
    lib_ob.name = "LinkedIco"
    lib_ob.data.name = "Cube"
    bpy.ops.wm.save_as_mainfile(filepath=lib_blend)

    reset()
    bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, 0.0))
    loc_ob = bpy.context.active_object
    loc_ob.name = "LocalCube"
    loc_ob.data.name = "Cube"
    with bpy.data.libraries.load(lib_blend, link=True) as (data_from, data_to):
        data_to.objects = ["LinkedIco"]
    for o in data_to.objects:
        if o is not None:
            bpy.context.collection.objects.link(o)

    dae_c3 = os.path.join(tmpdir, "followup_case3.dae")
    assert bpy.ops.wm.collada_export(filepath=dae_c3, use_object_instantiation=True) == {"FINISHED"}
    gids3 = geom_ids_in_dae(dae_c3)
    nmap3 = node_geom_url_map(dae_c3)
    assert len(gids3) == 2, f"Case 3: expected 2 distinct geometries for local+linked 'Cube', got {gids3} (map={nmap3})"
    assert nmap3["LocalCube"] != nmap3["LinkedIco"], nmap3

    reset()
    assert bpy.ops.wm.collada_import(filepath=dae_c3) == {"FINISHED"}
    assert len(bpy.data.objects["LocalCube"].data.vertices) == 8
    assert len(bpy.data.objects["LinkedIco"].data.vertices) == 42
    print("  PASS followup_case3_linked_library_same_data_name")


def run_bug2():
    # 2a. Cube + bevelled curve exported to .cdae under keep_normals=True/False & apply_modifiers=True/False
    for keep_normals in (True, False):
        for apply_modifiers in (True, False):
            reset()
            bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, 0.0))
            cube = bpy.context.active_object
            cube.name = "TestCube"
            make_bevel_circle("TestCurve", "TestCurveData", loc=(3.0, 0.0, 0.0))

            cdae_path = os.path.join(tmpdir, f"bug2a_kn{int(keep_normals)}_am{int(apply_modifiers)}.cdae")
            res = bpy.ops.export_scene.beamng_cdae(
                filepath=cdae_path,
                keep_normals=keep_normals,
                apply_modifiers=apply_modifiers,
            )
            assert res == {"FINISHED"}, (keep_normals, apply_modifiers, res)

            reset()
            res_imp = bpy.ops.import_scene.beamng_cdae(filepath=cdae_path)
            assert res_imp == {"FINISHED"}, res_imp
            imp_cube = bpy.data.objects.get("TestCube")
            imp_curve = bpy.data.objects.get("TestCurve")
            assert imp_cube is not None and imp_cube.type == "MESH" and len(imp_cube.data.polygons) > 0, imp_cube
            assert imp_curve is not None and imp_curve.type == "MESH" and len(imp_curve.data.polygons) > 0, (
                f"kn={keep_normals} am={apply_modifiers}: curve came back as {imp_curve and imp_curve.type}"
            )

    # 2b. Curve-only scene exports to .cdae without failing
    reset()
    make_bevel_circle("SoloCurve", "SoloCurveData", loc=(0.0, 0.0, 0.0))
    cdae_solo = os.path.join(tmpdir, "bug2b_solo_curve.cdae")
    assert bpy.ops.export_scene.beamng_cdae(filepath=cdae_solo) == {"FINISHED"}
    reset()
    assert bpy.ops.import_scene.beamng_cdae(filepath=cdae_solo) == {"FINISHED"}
    imp_solo = bpy.data.objects.get("SoloCurve")
    assert imp_solo is not None and imp_solo.type == "MESH" and len(imp_solo.data.polygons) > 0, imp_solo

    # 2c. FONT, SURFACE, META all export to .cdae as meshes
    reset()
    bpy.ops.object.text_add(location=(0.0, 0.0, 0.0))
    txt = bpy.context.active_object
    txt.name = "TestText"
    txt.data.body = "B"

    bpy.ops.surface.primitive_nurbs_surface_sphere_add(location=(3.0, 0.0, 0.0))
    surf = bpy.context.active_object
    surf.name = "TestSurface"

    bpy.ops.object.metaball_add(type="BALL", location=(6.0, 0.0, 0.0))
    meta = bpy.context.active_object
    meta.name = "TestMeta"

    cdae_all = os.path.join(tmpdir, "bug2c_convertibles.cdae")
    assert bpy.ops.export_scene.beamng_cdae(filepath=cdae_all, keep_normals=False, apply_modifiers=False) == {"FINISHED"}
    reset()
    assert bpy.ops.import_scene.beamng_cdae(filepath=cdae_all) == {"FINISHED"}
    for nm in ("TestText", "TestSurface", "TestMeta"):
        ob = bpy.data.objects.get(nm)
        assert ob is not None and ob.type == "MESH" and len(ob.data.polygons) > 0, (nm, ob and ob.type)

    # 2d. Curve with NO surface (0 faces) alongside a cube must not break export
    reset()
    bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, 0.0))
    bpy.context.active_object.name = "GoodCube"
    bpy.ops.curve.primitive_bezier_curve_add(location=(2.0, 0.0, 0.0))
    flat = bpy.context.active_object
    flat.name = "EmptyCurve"
    flat.data.bevel_depth = 0.0
    flat.data.extrude = 0.0
    flat.data.dimensions = "2D"
    flat.data.fill_mode = "NONE"

    cdae_nosurf = os.path.join(tmpdir, "bug2d_no_surface.cdae")
    from io_scene_collada.cdae.exporter import CdaeExporter, CdaeExportSettings
    cdae_exp = CdaeExporter(bpy.context, CdaeExportSettings(filepath=cdae_nosurf))
    assert cdae_exp.export_document() is True, cdae_exp.errors
    assert any("EmptyCurve" in w for w in cdae_exp.warnings), (
        f"Expected warning naming 'EmptyCurve', got {cdae_exp.warnings}"
    )
    reset()
    assert bpy.ops.import_scene.beamng_cdae(filepath=cdae_nosurf) == {"FINISHED"}
    good = bpy.data.objects.get("GoodCube")
    assert good is not None and good.type == "MESH" and len(good.data.polygons) > 0
    print("  PASS bug2_cdae_convertible_types")


def run_coll_inst_dedup():
    # 1. CURVE, FONT, SURFACE and MESH in a collection instance each import as exactly 1 object
    reset()
    proto_coll = bpy.data.collections.new("ProtoMix")

    bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, 0.0))
    m_ob = bpy.context.active_object
    m_ob.name = "MixMesh"
    for c in list(m_ob.users_collection):
        c.objects.unlink(m_ob)
    proto_coll.objects.link(m_ob)

    c_ob = make_bevel_circle("MixCurve", "MixCurveData", loc=(3.0, 0.0, 0.0))
    for c in list(c_ob.users_collection):
        c.objects.unlink(c_ob)
    proto_coll.objects.link(c_ob)

    bpy.ops.object.text_add(location=(6.0, 0.0, 0.0))
    f_ob = bpy.context.active_object
    f_ob.name = "MixFont"
    f_ob.data.body = "A"
    for c in list(f_ob.users_collection):
        c.objects.unlink(f_ob)
    proto_coll.objects.link(f_ob)

    bpy.ops.surface.primitive_nurbs_surface_sphere_add(location=(9.0, 0.0, 0.0))
    s_ob = bpy.context.active_object
    s_ob.name = "MixSurf"
    for c in list(s_ob.users_collection):
        c.objects.unlink(s_ob)
    proto_coll.objects.link(s_ob)

    inst_ob = bpy.data.objects.new("InstMix", None)
    inst_ob.instance_type = "COLLECTION"
    inst_ob.instance_collection = proto_coll
    bpy.context.scene.collection.objects.link(inst_ob)

    dae_mix = os.path.join(tmpdir, "coll_inst_mix.dae")
    assert bpy.ops.wm.collada_export(filepath=dae_mix) == {"FINISHED"}
    reset()
    assert bpy.ops.wm.collada_import(filepath=dae_mix) == {"FINISHED"}
    mesh_obs = [o for o in bpy.data.objects if o.type == "MESH"]
    assert len(mesh_obs) == 4, (
        f"Expected 4 mesh objects (1 each for MESH/CURVE/FONT/SURFACE), got {len(mesh_obs)}: {[o.name for o in mesh_obs]}"
    )

    # 2. Two instances of a collection with two curves -> 4 objects (not 8)
    reset()
    curve_coll = bpy.data.collections.new("TwoCurves")
    for idx in range(2):
        cv = make_bevel_circle(f"C{idx}", f"CData{idx}", loc=(idx * 3.0, 0.0, 0.0))
        for c in list(cv.users_collection):
            c.objects.unlink(cv)
        curve_coll.objects.link(cv)

    for idx in range(2):
        ho = bpy.data.objects.new(f"Inst_{idx}", None)
        ho.location = (0.0, idx * 5.0, 0.0)
        ho.instance_type = "COLLECTION"
        ho.instance_collection = curve_coll
        bpy.context.scene.collection.objects.link(ho)

    dae_two = os.path.join(tmpdir, "coll_inst_two_curves.dae")
    assert bpy.ops.wm.collada_export(filepath=dae_two) == {"FINISHED"}
    reset()
    assert bpy.ops.wm.collada_import(filepath=dae_two) == {"FINISHED"}
    mesh_obs2 = [o for o in bpy.data.objects if o.type == "MESH"]
    assert len(mesh_obs2) == 4, (
        f"Expected 4 mesh objects for 2 instances x 2 curves, got {len(mesh_obs2)}: {[o.name for o in mesh_obs2]}"
    )
    print("  PASS coll_inst_dedup")


def run_shapekey_name_collision():
    reset()
    for idx, nm in enumerate(("CubeA", "CubeB")):
        bpy.ops.mesh.primitive_cube_add(location=(idx * 4.0, 0.0, 0.0))
        ob = bpy.context.active_object
        ob.name = nm
        ob.data.name = f"{nm}Data"
        ob.shape_key_add(name="Basis", from_mix=False)
        kb = ob.shape_key_add(name="Big", from_mix=False)
        for v in kb.data:
            v.co.z += 1.0
        kb.slider_min = -0.5
        kb.slider_max = 2.5
        kb.value = 0.75

    dae_sk = os.path.join(tmpdir, "shapekey_shared_name.dae")
    assert bpy.ops.wm.collada_export(filepath=dae_sk, include_shapekeys=True, use_blender_profile=True) == {"FINISHED"}
    reset()
    assert bpy.ops.wm.collada_import(filepath=dae_sk) == {"FINISHED"}
    for nm in ("CubeA", "CubeB"):
        ob = bpy.data.objects[nm]
        assert ob.data.shape_keys is not None, nm
        kb_names = [k.name for k in ob.data.shape_keys.key_blocks]
        assert "Big" in kb_names, f"{nm}: expected shape key 'Big', got {kb_names}"
        kb = ob.data.shape_keys.key_blocks["Big"]
        assert abs(kb.slider_min - (-0.5)) < 1e-4, f"{nm}: slider_min lost ({kb.slider_min})"
        assert abs(kb.slider_max - 2.5) < 1e-4, f"{nm}: slider_max lost ({kb.slider_max})"
        assert abs(kb.value - 0.75) < 1e-4, f"{nm}: value wrong ({kb.value})"
    print("  PASS shapekey_name_collision")


if mode in ("all", "bug1"):
    run_bug1()
if mode in ("all", "followup"):
    run_bug1_followup()
if mode in ("all", "bug2"):
    run_bug2()
if mode in ("all", "coll_inst"):
    run_coll_inst_dedup()
if mode in ("all", "shapekey"):
    run_shapekey_name_collision()
print("ALL V1.8.1 EXPORT BUG TESTS PASSED")
'''


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    blender = find_blender5()
    with tempfile.TemporaryDirectory() as tmpdir:
        worker_path = os.path.join(tmpdir, "worker.py")
        with open(worker_path, "w", encoding="utf-8") as f:
            f.write(WORKER)
        res = subprocess.run(
            [blender, "--background", "--factory-startup", "--python", worker_path, "--", REPO_ROOT, tmpdir, mode],
            capture_output=True,
            text=True,
        )
        print(res.stdout)
        if res.returncode != 0 or "ALL V1.8.1 EXPORT BUG TESTS PASSED" not in res.stdout:
            print(res.stderr, file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
