# SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Viewport captures preserve environment backgrounds and alpha compositing."""

import math
import struct
import time

import pytest

from test_api_camera_project_runtime import _editor
from test_render_capture_camera import _capture
from test_render_on_demand_idle import _tool
from runtime_test_app import isolated_app

pytestmark = [pytest.mark.gpu, pytest.mark.integration]


def _splat_fixture(path):
    # A translucent colored grid exposes accidental straight-alpha RGB capture.
    vertices = [(x * 0.25, y * 0.25, 0, 0, 0, 0, 1.5, 0.6, -0.5,
                 0, -2, -2, -2, 1, 0, 0, 0)
                for y in range(-2, 3) for x in range(-2, 3)]
    _write_splats(path, vertices)


def _write_splats(path, vertices):
    properties = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
                  "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(vertices)}\n"
    header += "".join(f"property float {name}\n" for name in properties) + "end_header\n"
    with path.open("wb") as output:
        output.write(header.encode())
        for vertex in vertices:
            output.write(struct.pack("<17f", *vertex))


@pytest.fixture(scope="module")
def capture_endpoint(tmp_path_factory):
    directory = tmp_path_factory.mktemp("environment-capture")
    model = directory / "translucent.ply"
    _splat_fixture(model)
    with isolated_app(directory) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        yield endpoint


def _settings(endpoint, **settings):
    _tool(endpoint, "render_settings_set", settings)
    # A settings write schedules a frame; captures do not themselves advance it.
    time.sleep(0.2)
    _capture(endpoint, {})
    time.sleep(0.2)


def _image(endpoint):
    result, image = _capture(endpoint, {})
    assert image is not None, result
    return image


def _difference(first, second):
    from PIL import ImageChops, ImageStat

    assert first.size == second.size
    return max(ImageStat.Stat(ImageChops.difference(first, second)).mean)


def test_standalone_ppisp_resets_manual_color_in_free_view(tmp_path):
    from PIL import Image

    model = tmp_path / "translucent.ply"
    _splat_fixture(model)
    # One physical camera, one frame, no controller. Free views use neutral
    # per-frame colour and exposure unless the viewer overrides them.
    payload = struct.pack("<8I", 0x50505349, 2, 1, 1, 0, 0, 0, 0)
    payload += struct.pack("<4I", 0x4C465049, 1, 1, 1)
    for count in (1, 15, 8, 12):
        payload += struct.pack("<IIBBH4xQQ", 0x4C465354, 1, 0, 0, 1, count, count)
        payload += bytes(4 * count)
    model.with_suffix(".ppisp").write_bytes(payload)

    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, """import lichtfeld as lf
s = lf.get_render_settings()
s.apply_appearance_correction = True
lf.set_camera((0, 0, 3), (0, 0, 0))
""")

        def export(name, mode, temperature=0.0, exposure=0.0):
            path = tmp_path / f"{name}.png"
            _editor(endpoint, f"""s.ppisp_mode = {mode}
s.ppisp_wb_temperature = {temperature}
s.ppisp_exposure = {exposure}
lf.export_viewport_image({str(path)!r}, width=320, height=240, include_provenance=False)
""")
            with Image.open(path) as image:
                return image.convert("RGB")

        manual, auto = 0, 1
        neutral = export("neutral", auto)
        assert _difference(neutral, export("darker", manual, exposure=-1.0)) > 0.1
        assert _difference(neutral, export("warmer", manual, temperature=0.5)) > 0.1
        assert _difference(neutral, export("reset", auto)) == 0


def _hdr(path, pixel):
    # A constant, uncompressed Radiance fixture, large enough for the image loader.
    path.write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 4\n" + bytes(pixel) * 16)
    return str(path)


@pytest.fixture(params=[False, True], ids=["plain", "appearance"])
def environment_capture(capture_endpoint, request):
    endpoint = capture_endpoint
    _settings(endpoint, apply_appearance_correction=request.param,
              environment_mode=0, background_color=[0, 0, 0])
    yield endpoint
    _settings(endpoint, environment_mode=0, background_color=[0, 0, 0])


@pytest.mark.parametrize("invalid_kind", ["missing", "empty", "corrupt", "renamed"])
def test_invalid_environment_matches_black_composite(environment_capture, tmp_path, invalid_kind):
    endpoint = environment_capture
    black = _hdr(tmp_path / "black.hdr", [0, 0, 0, 0])
    _settings(endpoint, environment_mode=1, environment_map_path=black)
    reference = _image(endpoint)
    assert max(high for low, high in reference.getextrema()) > 20, "fixture is not visible"
    path = tmp_path / ("invalid.exr" if invalid_kind == "renamed" else "invalid.hdr")
    if invalid_kind == "empty":
        path.touch()
    elif invalid_kind == "corrupt":
        path.write_bytes(bytes(range(256)) * 20)
    elif invalid_kind == "renamed":
        _hdr(path, [0, 0, 0, 0])
    # A nonblack solid setting must not leak into the failed HDRI fallback.
    with pytest.raises(AssertionError, match="previous environment was kept"):
        _settings(endpoint, environment_map_path=str(path), background_color=[1, 0, 0])
    actual = _image(endpoint)
    assert _difference(reference, actual) < 0.01


def test_valid_environment_and_solid_restore_exactly(environment_capture, tmp_path):
    endpoint = environment_capture
    solid = _image(endpoint)
    _settings(endpoint, background_color=[1, 0, 0])
    assert _difference(solid, _image(endpoint)) > 1
    _settings(endpoint, background_color=[0, 0, 0])
    assert _difference(solid, _image(endpoint)) == 0
    path = _hdr(tmp_path / "valid.hdr", [128, 64, 32, 129])
    _settings(endpoint, environment_mode=1, environment_map_path=path)
    valid = _image(endpoint)
    assert _difference(solid, valid) > 1
    with pytest.raises(AssertionError, match="previous environment was kept"):
        _settings(endpoint, environment_map_path=str(tmp_path / "absent.hdr"))
    assert _difference(valid, _image(endpoint)) == 0
    _settings(endpoint, environment_map_path=path)
    assert _difference(valid, _image(endpoint)) == 0
    _settings(endpoint, environment_mode=0)
    assert _difference(solid, _image(endpoint)) == 0


def test_independent_split_keeps_environment_in_capture(environment_capture, tmp_path):
    from PIL import ImageStat

    endpoint = environment_capture
    path = _hdr(tmp_path / "split-sky.hdr", [128, 64, 32, 129])
    _settings(endpoint, environment_mode=1, environment_map_path=path)
    single = _image(endpoint)

    _settings(endpoint, split_view_mode=3)
    try:
        assert _tool(endpoint, "render_settings_get")["settings"]["split_view_mode"] == 3
        image = _image(endpoint)
        image.save(tmp_path / "split-capture.png")
        # The small central splat fixture leaves sky at the top of each pane.
        for x in (image.width // 4, 3 * image.width // 4):
            sky = ImageStat.Stat(image.crop((x, 20, x + 20, 40))).mean
            assert all(value > minimum for value, minimum in zip(sky, (200, 170, 130))), sky
    finally:
        _settings(endpoint, split_view_mode=0)
    assert _difference(single, _image(endpoint)) < 0.06


def _write_lens_ppisp(path):
    # Legacy inference sidecar with one camera, one frame and neutral learned parameters.
    # An exposure override makes application of the model observable in the test.
    payload = struct.pack("<8I", 0x50505349, 2, 1, 1, 0, 0, 0, 0)
    payload += struct.pack("<4I", 0x4C465049, 1, 1, 1)
    for count in (1, 15, 8, 12):
        payload += struct.pack("<IIBBH4xQQ", 0x4C465354, 1, 0, 0, 1, count, count)
        payload += bytes(4 * count)
    path.write_bytes(payload)


def _write_lens_transparent_mesh(path):
    import base64
    import json

    vertices = [(0.095, -1.0, -1.0), (1.0, -1.0, -1.0), (1.0, 1.0, -1.0), (0.095, 1.0, -1.0)]
    buffer = struct.pack("<12f6H", *(v for position in vertices for v in position), 0, 1, 2, 0, 2, 3)
    path.write_text(json.dumps({
        "asset": {"version": "2.0"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "Lens glass"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
        "materials": [{"alphaMode": "BLEND", "doubleSided": True, "pbrMetallicRoughness": {
            "baseColorFactor": [0.05, 0.95, 0.05, 0.8], "metallicFactor": 0.0}}],
        "buffers": [{"uri": "data:application/octet-stream;base64," +
                     base64.b64encode(buffer).decode("ascii"), "byteLength": len(buffer)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 48},
                        {"buffer": 0, "byteOffset": 48, "byteLength": 12}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
                       "min": [0.095, -1.0, -1.0], "max": [1.0, 1.0, -1.0]},
                      {"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"}],
    }), encoding="utf-8")


@pytest.mark.parametrize("mesh", ["none", "opaque", "blend"])
def test_translucent_foreground_preserves_focused_background(tmp_path, mesh):
    with_mesh = mesh != "none"
    from PIL import ImageChops, ImageStat
    from test_api_camera_project_runtime import _editor
    from viewer_mesh_test_support import viewport_image

    def splat(x, y, z, gray, opacity, sx, sy):
        dc = (gray - 0.5) / 0.2820947918
        return (x, y, z, 0, 0, 0, dc, dc, dc, math.log(opacity / (1 - opacity)),
                math.log(sx), math.log(sy), math.log(0.002), 1, 0, 0, 0)

    # In-focus stripes stay visible through the smooth 85%-to-zero foreground.
    # The pupil is small relative to its footprint, so its contrast changes little.
    vertices = [splat(x * 0.045, y * 0.035, 6, 0.94 if y % 4 < 2 else 0.06, 0.99, 0.048, 0.024)
                for y in range(-42, 43) for x in range(-60, 61)]
    vertices.append(splat(0, 0, 1.75, 0.4, 0.85, 0.13, 0.13))
    model = tmp_path / "alpha-gradient.ply"
    _write_splats(model, vertices)
    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        time.sleep(2)  # Let the import-complete overlay finish before measuring pixels.
        _editor(endpoint, "import lichtfeld as lf\nlf.set_camera((0,0,0), (0,0,-1))\n"
                "s=lf.get_render_settings(); s.show_grid=False; s.autofocus=False; "
                "s.lens_scene_units_per_meter=1; s.focal_length_mm=70; s.aperture_fstop=1.4")

        def patch(image):
            return image.crop((int(image.width * .35), int(image.height * .44),
                               int(image.width * .65), int(image.height * .56))).convert("L")

        def mesh_edge_width(image):
            # The green mesh covers the right edge of a neutral striped field.
            row = image.crop((image.width // 2, image.height // 2,
                              int(image.width * .95), image.height // 2 + 1))
            signal = [g - r for r, g, _ in row.getdata()]
            amplitude = max(signal)
            assert amplitude > 50
            return sum(.1 * amplitude < value < .9 * amplitude for value in signal)

        if with_mesh:
            from test_mesh_split_depth_runtime import MESH
            _editor(endpoint, MESH)
            _editor(endpoint, "lf.get_render_settings().render_scale = 0.75")
            _editor(endpoint, """lf.set_node_visualizer_world_transform('QA_occlusion_mesh',
                lf.compose_transform([.26,0.,-1.], [0.,0.,0.], [.12,.12,.12]), record_history=False)""")

        if mesh == "blend":
            _editor(endpoint, "lf.get_scene().remove_node('QA_occlusion_mesh')")
            glass = tmp_path / "lens-glass.gltf"
            _write_lens_transparent_mesh(glass)
            _editor(endpoint, f"lf.load_file({str(glass)!r})")
            job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
            assert job["success"], job
            time.sleep(2)
            _editor(endpoint, """node=next(n for n in lf.get_scene().get_nodes() if n.name != 'alpha-gradient')
lf.set_node_visualizer_world_transform(node.name, [1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.], record_history=False)""")

        for backend in ("3dgs", "3dgut"):
            _editor(endpoint, f"s=lf.get_render_settings(); s.raster_backend={backend!r}; "
                    "s.focus_distance=6; s.depth_of_field=False")
            pinhole_image = viewport_image(endpoint, tmp_path, backend + "-pinhole", require_green=with_mesh)
            pinhole = patch(pinhole_image)
            _editor(endpoint, "lf.get_render_settings().depth_of_field=True")
            focused_image = viewport_image(endpoint, tmp_path, backend + "-focused", require_green=with_mesh)
            focused = patch(focused_image)
            contrast = ImageStat.Stat(pinhole).stddev[0]
            assert contrast > 12
            assert ImageStat.Stat(ImageChops.difference(pinhole, focused)).mean[0] < contrast * 0.1
            _editor(endpoint, "lf.get_render_settings().focus_distance=1.75")
            blurred_image = viewport_image(endpoint, tmp_path, backend + "-defocused", require_green=with_mesh)
            blurred = patch(blurred_image)
            assert ImageStat.Stat(blurred).stddev[0] < contrast * 0.8
            if with_mesh:
                _editor(endpoint, "lf.get_render_settings().focus_distance=1")
                mesh_focus = viewport_image(endpoint, tmp_path, backend + "-mesh-focus")
                sharp = mesh_edge_width(pinhole_image)
                assert mesh_edge_width(mesh_focus) <= sharp + 4
                assert mesh_edge_width(focused_image) > sharp + 5

        if not with_mesh:
            def stripe_contrast(name, focal_length, fstop):
                _editor(endpoint, f"s.focal_length_mm={focal_length}; s.aperture_fstop={fstop}; "
                        "s.focus_distance=1.75")
                return ImageStat.Stat(patch(viewport_image(
                    endpoint, tmp_path, name, require_green=False))).stddev[0]

            _editor(endpoint, "s=lf.get_render_settings()")
            stopped_down = stripe_contrast("stopped-down", 70, 32)
            open_lens = stripe_contrast("open-lens", 70, 1.4)
            assert stopped_down > open_lens
            path = _hdr(tmp_path / "lens-environment.hdr", [128, 64, 32, 129])
            _settings(endpoint, environment_mode=1, environment_map_path=path)
            _editor(endpoint, "lf.get_render_settings().depth_of_field=False")
            environment = viewport_image(endpoint, tmp_path, "environment-pinhole", require_green=False)
            _editor(endpoint, "lf.get_render_settings().depth_of_field=True")
            requested = viewport_image(endpoint, tmp_path, "environment-dof-requested", require_green=False)
            _editor(endpoint, "assert lf.viewport_depth_of_field_available()")
            assert ImageChops.difference(patch(environment), patch(requested)).getbbox() is not None
            _settings(endpoint, environment_mode=0, apply_appearance_correction=True)
            viewport_image(endpoint, tmp_path, "solid-dof-restored", require_green=False)
            _editor(endpoint, "assert lf.viewport_depth_of_field_available()")
            restored = viewport_image(endpoint, tmp_path, "solid-dof-no-model", require_green=False)
            _settings(endpoint, apply_appearance_correction=False)
            uncorrected = viewport_image(endpoint, tmp_path, "solid-dof-uncorrected", require_green=False)
            assert ImageChops.difference(patch(restored), patch(uncorrected)).getbbox() is None

            corrected_model = tmp_path / "corrected-stripes.ply"
            _write_splats(corrected_model, vertices)
            _write_lens_ppisp(corrected_model.with_suffix(".ppisp"))
            _editor(endpoint, "lf.clear_scene()")
            _tool(endpoint, "scene_load_ply", {"path": str(corrected_model)})
            job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
            assert job["success"], job
            time.sleep(2)
            _editor(endpoint, "lf.set_camera((0,0,0), (0,0,-1)); "
                    "s=lf.get_render_settings(); s.focus_distance=6; s.depth_of_field=False; "
                    "s.apply_appearance_correction=False; s.ppisp_exposure=-2")
            for backend in ("3dgs", "3dgut"):
                _editor(endpoint, f"s=lf.get_render_settings(); s.raster_backend={backend!r}; "
                        "s.depth_of_field=False; s.apply_appearance_correction=False")
                raw = viewport_image(endpoint, tmp_path, backend + "-ppisp-raw", require_green=False)
                _editor(endpoint, "lf.get_render_settings().apply_appearance_correction=True")
                corrected = viewport_image(endpoint, tmp_path, backend + "-ppisp-pinhole", require_green=False)
                assert ImageStat.Stat(ImageChops.difference(patch(raw), patch(corrected))).mean[0] > 4
                _editor(endpoint, "assert lf.viewport_depth_of_field_available(); "
                        "s=lf.get_render_settings(); s.focus_distance=6; s.depth_of_field=True")
                focused = viewport_image(endpoint, tmp_path, backend + "-ppisp-focused", require_green=False)
                assert ImageStat.Stat(ImageChops.difference(patch(corrected), patch(focused))).mean[0] < 2
                _editor(endpoint, "lf.get_render_settings().focus_distance=1.75")
                blurred = viewport_image(endpoint, tmp_path, backend + "-ppisp-blurred", require_green=False)
                assert ImageStat.Stat(patch(blurred)).stddev[0] < ImageStat.Stat(patch(focused)).stddev[0] * .8
