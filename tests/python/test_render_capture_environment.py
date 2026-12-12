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


def test_atmosphere_preserves_dark_detail_and_translucent_coverage(tmp_path):
    import numpy as np
    from PIL import Image
    from test_api_camera_project_runtime import _editor

    # Dark stripes behind a translucent foreground with no median-depth
    # crossing of its own. Only the distant layer should receive airlight.
    model = tmp_path / "mist.ply"
    vertices = [
        (x * .04, y * .04, 4, 0, 0, 0, dc, dc, dc, 6, -3, -3, -4, 1, 0, 0, 0)
        for y in range(-32, 33) for x in range(-50, 51)
        for dc in [-1.6 if y % 6 < 3 else -1.2]
    ]
    vertices.append((0, 0, 1, 0, 0, 0, -1.5, -1.5, -1.5, -.4, -2.7, -2.7, -5, 1, 0, 0, 0))
    _write_splats(model, vertices)
    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, """import lichtfeld as lf
lf.set_camera((0,0,0), (0,0,-1))
s = lf.get_render_settings()
s.show_grid = False
s.focal_length_mm = 60
s.haze_color = (0.8, 0.6, 0.4)
s.haze_visibility = 2
s.haze_start = 1.5
s.haze_variation = 0
s.haze_enabled = True
""")

        def render(name, code):
            path = tmp_path / f"{backend}-{name}.png"
            _editor(endpoint, code + f"\nlf.export_viewport_image({str(path)!r}, "
                    "width=600, height=400, include_provenance=False)")
            with Image.open(path) as image:
                return np.asarray(image.convert("RGB"), dtype=np.int16)

        for backend in ("3dgs", "3dgut"):
            base = render("clear", f"s.raster_backend={backend!r}; s.haze_strength=0; s.haze_mode='haze'")
            light = render("light", "s.haze_strength=20")
            fog = render("fog", "s.haze_strength=100; s.haze_mode='fog'")
            stripe = np.s_[100:300, 70:100, 0]
            assert base[stripe].std() > 5
            assert light[stripe].std() >= .85 * base[stripe].std()
            assert 5 < (light - base)[stripe].mean() < 18
            assert abs(fog[200, 80] - [204, 153, 102]).max() < 5
            # The near splat still contributes its original dark color.
            assert 105 < fog[200, 300, 0] < 150
            varied = render("varied", "s.haze_variation=100")
            assert (varied - fog)[stripe].std() > 1
            assert np.array_equal(varied, render("still", "s.haze_speed=0"))
            restored = render("restored", "s.haze_variation=0; s.haze_start=10")
            assert abs(restored[stripe] - base[stripe]).mean() < 2
            _editor(endpoint, "s.haze_start=1.5")


def test_atmosphere_tint_survives_display_and_camera_response(tmp_path):
    import numpy as np
    from PIL import Image
    from test_api_camera_project_runtime import _editor

    # A dark, opaque patch on the left and clear rays on the right. Once
    # extinguished, neither should reveal which surface the ray originally hit.
    model = tmp_path / "response.ply"
    scale = math.log(.14)
    _write_splats(model, [
        (.14*x, .14*y, 4, 0, 0, 0, -1.45, -1.45, -1.45, 7, scale, scale, -6, 1, 0, 0, 0)
        for x in range(-23, -2) for y in range(-14, 15)
    ])
    _write_lens_ppisp(model.with_suffix(".ppisp"))
    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, """import lichtfeld as lf
lf.set_camera((0,0,0), (0,0,-1))
s = lf.get_render_settings()
s.show_grid = False
s.focal_length_mm = 35
s.background_color = (.8,.85,.9)
s.haze_color = (.8,.85,.9)
s.haze_mode = "fog"
s.haze_visibility = 1
s.haze_start = 0
s.haze_variation = 0
s.ppisp_exposure = -2
s.ppisp_gamma_multiplier = 1.6
s.color_exposure = .25
s.splat_render_profile = "studio"
""")

        def render(code):
            path = tmp_path / "response.png"
            _editor(endpoint, code + f"\nlf.export_viewport_image({str(path)!r}, "
                    "width=600, height=400, include_provenance=False)")
            with Image.open(path) as image:
                return np.asarray(image.convert("RGB"), dtype=np.int16)

        for backend in ("3dgs", "3dgut"):
            for ppisp in (False, True):
                _settings(endpoint, environment_mode=0, apply_appearance_correction=ppisp)
                tone = "none" if ppisp else "linear"
                clear = render(f"s.raster_backend={backend!r}; s.color_tonemapping={tone!r}; "
                               "s.depth_of_field=False; s.haze_enabled=False")
                weak = render("s.haze_enabled=True; s.haze_strength=.01")
                assert abs(weak - clear).mean() < 1
                assert clear[200, 470, 0] < 100
                for dof in (False, True):
                    fog = render(f"s.haze_strength=100; s.depth_of_field={dof}")
                    assert abs(fog[200, [130, 470]] - [204, 217, 229]).max() <= 2

        project = tmp_path / "fog.licht"
        _tool(endpoint, "project_save_as", {"path": str(project)})
        preview = tmp_path / "thumb.png"
        _editor(endpoint, f"open({str(preview)!r}, 'wb').write(lf.io.read_preview({str(project)!r}))")
        with Image.open(preview) as image:
            pixels = np.asarray(image.convert("RGB"), dtype=np.int16)
            assert abs(pixels[image.height // 2, 3 * image.width // 4] - [204, 217, 229]).max() <= 2


def test_atmosphere_is_continuous_across_splat_sort_changes(tmp_path):
    import numpy as np
    from PIL import Image
    from test_api_camera_project_runtime import _editor

    # A subpixel pan across x=0 reverses the order of many overlapping,
    # coplanar splats. Their contribution must share one atmospheric ray.
    model = tmp_path / "fog_plane.ply"
    scale = math.log(.26)
    _write_splats(model, [
        (.3*x, .3*y, 4, 0, 0, 0, -1.45, -1.45, -1.45, 7, scale, scale, -6, 1, 0, 0, 0)
        for x in range(-10, 11) for y in range(-8, 9)
    ])
    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, """import lichtfeld as lf
s = lf.get_render_settings()
s.show_grid = False
s.focal_length_mm = 35
s.haze_enabled = True
s.haze_mode = "fog"
s.haze_color = (.8, .8, .8)
s.haze_visibility = 9
s.haze_variation = 100
""")

        def sample(x, size):
            path = tmp_path / f"{backend}-{x}-{size}.png"
            _editor(endpoint, f"""lf.set_camera(({x},0,0), ({x},0,-1))
s.haze_scale = {size}
lf.export_viewport_image({str(path)!r}, width=720, height=480, include_provenance=False)
""")
            with Image.open(path) as image:
                return np.asarray(image.convert("L"), dtype=np.int16)

        for backend in ("3dgs", "3dgut"):
            _editor(endpoint, f"s.raster_backend={backend!r}")
            left = sample(-.0001, 100)
            right = sample(.0001, 100)
            assert abs(left - right).max() <= 2
            assert np.mean(abs(sample(.0001, 170) - right)) > 2
            # Adjacent UI stops used to collapse onto the same packed size.
            assert np.mean(abs(sample(.0001, 30) - sample(.0001, 31))) > 1


def test_fog_banks_cover_sky_and_filter_subpixel_detail(tmp_path):
    import numpy as np
    from PIL import Image
    from test_api_camera_project_runtime import _editor

    # A distant half-plane against empty space. At full extinction its
    # silhouette must disappear into the same banks, including over HDRI.
    model = tmp_path / "fog_edge.ply"
    scale = math.log(.14)
    _write_splats(model, [
        (.14*x, .14*y, 4, 0, 0, 0, -1.45, -1.45, -1.45, 7, scale, scale, -6, 1, 0, 0, 0)
        for x in range(-23, -2) for y in range(-14, 15)
    ])
    sky = _hdr(tmp_path / "fog_sky.hdr", [128, 128, 128, 128])
    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, """import lichtfeld as lf
s = lf.get_render_settings()
s.show_grid = False
s.focal_length_mm = 35
s.haze_enabled = True
s.haze_mode = "fog"
s.haze_color = (.8, .8, .8)
s.haze_variation = 100
s.haze_speed = 0
lf.set_camera((0,0,0), (0,0,-1))
""")

        def sample(name, code):
            path = tmp_path / f"{backend}-{name}.png"
            _editor(endpoint, code + f"\nlf.export_viewport_image({str(path)!r}, "
                    "width=720, height=480, include_provenance=False)")
            with Image.open(path) as image:
                return np.asarray(image.convert("RGB"), dtype=np.int16)

        for backend in ("3dgs", "3dgut"):
            fog = sample("solid", f"s.raster_backend={backend!r}; s.haze_scale=100; "
                         "s.haze_start=0; s.haze_visibility=1")
            assert fog[:, :240, 0].std() > 2
            assert fog[:, 480:, 0].std() > 2
            _settings(endpoint, environment_mode=1, environment_map_path=sky)
            hdr = sample("hdr", "s.environment_rotation_degrees=90")
            assert abs(fog - hdr).max() <= 2
            _settings(endpoint, environment_mode=0)
            # The entire bank is now smaller than a pixel. It must converge
            # to homogeneous fog instead of producing moving speckles.
            filtered = sample("thin", "s.haze_start=3; s.haze_visibility=.03; s.haze_scale=25")
            uniform = sample("uniform", "s.haze_variation=0")
            assert abs(filtered - uniform).max() <= 2
            _editor(endpoint, "s.haze_variation=100")

        # Mesh occlusion needs exact depth even before the DOF pass owns a
        # background layer. Switching the lens on must affect the first export.
        from test_mesh_split_depth_runtime import MESH
        _editor(endpoint, MESH)
        _editor(endpoint, "lf.set_node_visualizer_world_transform('QA_occlusion_mesh', "
                "lf.compose_transform([0.,0.,-2.], [0.,0.,0.], [.28,.28,.28]), record_history=False)")
        _settings(endpoint, environment_mode=1, environment_map_path=sky)
        extinct = sample("mesh", "s.haze_start=0; s.haze_visibility=1; s.haze_scale=100")
        assert abs(extinct - fog).max() <= 2
        first = sample("lens", "s.haze_visibility=6; s.depth_of_field=True; s.focus_distance=3; "
                       "s.aperture_fstop=1.4; s.chromatic_aberration_enabled=True; s.chromatic_shift=.65")
        assert abs(first - sample("repeat", "pass")).max() <= 2
        assert np.mean(abs(first - sample("clear", "s.haze_enabled=False"))) > 10


def test_chromatic_aberration_preserves_focus_and_moves_only_red_and_blue(tmp_path):
    import numpy as np
    from PIL import Image
    from test_api_camera_project_runtime import _editor

    # Neutral stripes reveal channel displacement independently of scene color.
    model = tmp_path / "stripes.ply"
    _write_splats(model, [
        (x * 0.02, y * 0.02, 2, 0, 0, 0, shade, shade, shade, 5, -4, -4, -4, 1, 0, 0, 0)
        for y in range(-28, 29) for x in range(-42, 43)
        for shade in [1.5 if x % 4 < 2 else -1.5]
    ])
    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, """import lichtfeld as lf
lf.set_camera((0,0,0), (0,0,-1))
s = lf.get_render_settings()
s.show_grid = False
s.apply_appearance_correction = False
s.focal_length_mm = 60
s.aperture_fstop = 2.8
s.focus_distance = 1.0
s.autofocus = False
s.chromatic_shift = 0.8
""")

        def render(name, enabled=True, reverse=False, bias=0, samples=1):
            path = tmp_path / f"{name}.png"
            _editor(endpoint, f"""s.chromatic_aberration_enabled = {enabled}
s.chromatic_reverse = {reverse}
s.chromatic_edge_bias = {bias}
lf.export_viewport_image({str(path)!r}, width=641, height=421,
                         dof_supersampling={samples}, include_provenance=False)""")
            with Image.open(path) as image:
                return np.asarray(image.convert("RGB"), dtype=np.int16)

        _editor(endpoint, "s.depth_of_field=False; s.raster_backend='3dgs'")
        linear = render("linear")
        reverse = render("reverse", reverse=True)
        cubic = render("cubic", bias=100)
        assert np.max(abs(reverse - linear[:, :, ::-1])) <= 1
        # At maximum shift the outer red sample would otherwise clamp the
        # last three columns to the same texel. The stripe crosses this edge.
        assert np.ptp(linear[210, -3:, 0]) > 5
        assert np.ptp(reverse[210, -3:, 2]) > 5

        def separation(image):
            return abs(image[160:260, 440:560, 0] - image[160:260, 440:560, 2]).mean()

        assert separation(linear) > max(2, 2 * separation(cubic))
        rejected = tmp_path / "no-dof.png"
        _editor(endpoint, f"""try:
    lf.export_viewport_image({str(rejected)!r}, dof_supersampling=2)
except ValueError:
    pass
else:
    raise AssertionError("DoF supersampling accepted without depth of field")""")
        assert not rejected.exists()

        for backend, samples in (("3dgs", 1), ("3dgut", 2)):
            _editor(endpoint, f"s.raster_backend={backend!r}; s.depth_of_field=True")
            plain = render(backend + "-dof", enabled=False, samples=samples)
            combined = render(backend + "-both", samples=samples)
            assert np.max(abs(plain[:, :, 1] - combined[:, :, 1])) <= 1
            assert np.max(abs(plain[210, 320] - combined[210, 320])) <= 1
            assert separation(combined) > 1
            if samples == 1:
                # The red channel must sample the already blurred result.
                x = np.arange(641)
                expected = np.interp(x + (x - 320) * 0.008, x, plain[210, :, 0])
                assert abs(combined[210, :, 0] - expected).mean() < 1
                assert abs(plain[:, :, 1] - linear[:, :, 1]).mean() > 1


def test_capture_sorts_visible_splats_by_depth_before_model_id(tmp_path):
    from PIL import Image, ImageChops, ImageStat
    from test_api_camera_project_runtime import _editor, _ui_editor

    # Store the distant blue splat first. A stable sort by model id alone
    # would put it in front of the red splat at the center of the image.
    model = tmp_path / "reversed-depth.ply"
    _write_splats(model, [
        (0, 0, z, 0, 0, 0, red, -1.5, blue, 4, -2, -2, -2, 1, 0, 0, 0)
        for z, red, blue in [(6, -1.5, 1.5), (2, 1.5, -1.5)]
    ])
    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, "import lichtfeld as lf\nlf.set_camera((0,0,0), (0,0,-1))\n"
                "s=lf.get_render_settings(); s.raster_backend='3dgs'; s.show_grid=False; s.focus_distance=2")
        for enabled in (False, True, False):
            _editor(endpoint, f"s.depth_of_field={enabled}")
            image = _image(endpoint)
            red, _, blue = image.getpixel((image.width // 2, image.height // 2))
            assert red > blue + 120

        # The first export after a zoom must combine depth and color from
        # that projection, even before a new frame reaches the window.
        _editor(endpoint, "s.depth_of_field=True; s.focal_length_mm=35")
        frames = []
        for i, focal in enumerate((35, 70, 70, 35)):
            path = tmp_path / f"zoom-{i}.png"
            _editor(endpoint, f"s.focal_length_mm={focal}\n"
                    f"lf.export_viewport_image({str(path)!r}, width=512, height=384, include_provenance=False)")
            with Image.open(path) as output:
                frames.append(output.convert("RGB"))

        def difference(i, j):
            return ImageStat.Stat(ImageChops.difference(frames[i], frames[j])).mean[0]

        assert difference(0, 1) > 5
        assert difference(1, 2) < 0.1
        assert difference(0, 3) < 0.1

        # No intervening viewer frame between the mode change and the export.
        # Entering normals must bypass the lens, leaving it must restore DoF.
        for normals in (True, False):
            path = tmp_path / f"normals-{normals}.png"
            _ui_editor(endpoint, f"""s.normal_view = {normals}
lf.export_viewport_image({str(path)!r}, width=512, height=384, include_provenance=False)
""")
            with Image.open(path) as output:
                frames.append(output.convert("RGB"))
            _image(endpoint)
        assert difference(0, 4) > 1
        assert difference(0, 5) < 0.1


def test_autofocus_preserves_visible_mesh_depth_across_export_sizes(tmp_path):
    from PIL import Image, ImageChops, ImageStat
    from test_api_camera_project_runtime import _editor
    from test_mesh_split_depth_runtime import MESH

    model = tmp_path / "translucent.ply"
    _splat_fixture(model)
    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, MESH)
        _editor(endpoint, """import lichtfeld as lf
lf.set_node_visualizer_world_transform('QA_occlusion_mesh',
    lf.compose_transform([-.09,0.,2.], [0.,0.,0.], [.08,.08,.08]), record_history=False)
lf.set_camera((0,0,4), (0,0,0))
s=lf.get_render_settings()
s.show_grid=False
s.depth_of_field=True
s.aperture_fstop=1.4
s.focal_length_mm=70
s.autofocus=False
s.focus_distance=2
for prop in ("aperture_fstop", "aperture_radius"):
    for invalid in (0., -1., float("nan"), float("inf")):
        try:
            s.set(prop, invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid {prop} accepted")
        assert abs(s.aperture_fstop - 1.4) < 1e-5
        assert abs(lf.get_render_settings().aperture_fstop - 1.4) < 1e-5
for stop in (.0175, 128., 1.4):
    s.aperture_fstop = stop
    assert abs(s.aperture_fstop - stop) < 1e-5""")

        def capture(name, size, factor=1):
            path = tmp_path / f"{name}.png"
            _editor(endpoint, f"lf.export_viewport_image({str(path)!r}, width={size[0]}, "
                    f"height={size[1]}, include_provenance=False, dof_supersampling={factor})")
            with Image.open(path) as output:
                return output.convert("RGB")

        def difference(a, b):
            return max(ImageStat.Stat(ImageChops.difference(a, b)).mean)

        # The mesh is two units from the camera, with splats at four.
        sizes = [(600, 720), (512, 384)]
        focused = [capture(f"focused-{i}", size) for i, size in enumerate(sizes)]
        # Inspect the composited scene without import progress or UI overlays.
        for image in focused:
            r, g, b = image.getpixel((image.width // 2, image.height // 2))
            assert g > 2 * max(r, b)
        _editor(endpoint, "s.focus_distance=1")
        assert difference(capture("manual", sizes[0]), focused[0]) > 1
        # Compare odd output sizes against a separate full-quality render.
        # The supersampled export must not alter the live lens or quality.
        small = (157, 139)
        _editor(endpoint, "s.dof_quality=1")
        baseline = capture("native", small)
        for factor in (2, 3, 4):
            actual = capture(f"ss-{factor}", small, factor)
            assert actual.size == small
            _editor(endpoint, "s=lf.get_render_settings(); assert s.dof_quality==1 and s.focus_distance==1; "
                    "s.dof_quality=4")
            large = capture(f"full-{factor}", tuple(n * factor for n in small))
            expected = large.resize(small, Image.Resampling.BOX)
            assert max(high for _, high in ImageChops.difference(actual, expected).getextrema()) <= 1
            assert difference(actual, baseline) > .05
            _editor(endpoint, "s.dof_quality=1")
        assert capture("short", (31, 4), 2).size == (31, 4)
        assert difference(baseline, capture("native-restored", small)) < .1

        invalid = tmp_path / "rejected.png"
        _editor(endpoint, f"""
for factor, transparent in [(0,False), (5,False), (2,True)]:
    try:
        lf.export_viewport_image({str(invalid)!r}, width=157, height=139,
                                 dof_supersampling=factor, transparent=transparent)
    except (ValueError, RuntimeError):
        pass
    else:
        raise AssertionError("Invalid supersampling accepted")
s=lf.get_render_settings()
s.depth_of_field=False
try:
    lf.export_viewport_image({str(invalid)!r}, width=157, height=139, dof_supersampling=2)
except ValueError:
    pass
else:
    raise AssertionError("Supersampling without DoF accepted")
assert not lf.get_render_settings().depth_of_field and s.dof_quality == 1
s.depth_of_field=True
""")
        assert not invalid.exists()
        _editor(endpoint, "s.dof_quality=2; s.autofocus=True; s.autofocus_settle_time=.5")
        time.sleep(1)
        for i in (0, 1, 0):
            assert difference(capture(f"auto-{i}", sizes[i]), focused[i]) < .2


@pytest.fixture(scope="module")
def capture_endpoint(tmp_path_factory):
    from test_api_camera_project_runtime import _editor

    directory = tmp_path_factory.mktemp("environment-capture")
    model = directory / "translucent.ply"
    _splat_fixture(model)
    with isolated_app(directory) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, "import lichtfeld as lf; lf.set_camera((0, 0, 4), (0, 0, 0))")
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


def _write_lens_transparent_mesh(path, *, depth=1.0, right_depth=None,
                                 left=0.095, color=(0.05, 0.95, 0.05, 0.8)):
    import base64
    import json

    right_depth = depth if right_depth is None else right_depth
    vertices = [(left, -1.0, -depth), (1.0, -1.0, -right_depth),
                (1.0, 1.0, -right_depth), (left, 1.0, -depth)]
    buffer = struct.pack("<12f6H", *(v for position in vertices for v in position), 0, 1, 2, 0, 2, 3)
    path.write_text(json.dumps({
        "asset": {"version": "2.0"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "Lens glass"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
        "materials": [{"alphaMode": "BLEND", "doubleSided": True, "pbrMetallicRoughness": {
            "baseColorFactor": list(color), "metallicFactor": 0.0}}],
        "buffers": [{"uri": "data:application/octet-stream;base64," +
                     base64.b64encode(buffer).decode("ascii"), "byteLength": len(buffer)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 48},
                        {"buffer": 0, "byteOffset": 48, "byteLength": 12}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
                       "min": [left, -1.0, -max(depth, right_depth)],
                       "max": [1.0, 1.0, -min(depth, right_depth)]},
                      {"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"}],
    }), encoding="utf-8")


def test_supersampling_keeps_screen_space_splat_coverage(tmp_path):
    from PIL import Image, ImageStat
    from test_api_camera_project_runtime import _editor

    # Small splats expose projected dilation shrinking in higher-resolution
    # renders. An opaque plane would hide the resulting loss of coverage.
    model = tmp_path / "fine-grid.ply"
    scale = math.log(.0018)
    _write_splats(model, [(x * .009, y * .009, 2, 0, 0, 0, 1, 1, 1, 3,
                            scale, scale, scale, 1, 0, 0, 0)
                           for x in range(-48, 49) for y in range(-40, 41)])
    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, "import lichtfeld as lf; lf.set_camera((0,0,0),(0,0,-1)); "
                "s=lf.get_render_settings(); s.raster_backend='3dgs'; s.show_grid=False; "
                "s.focal_length_mm=70; s.aperture_fstop=1; s.focus_distance=1; "
                "s.autofocus=False; s.depth_of_field=True; s.dof_quality=4")
        values = []
        for factor in (1, 3, 1):
            path = tmp_path / f"grid-{len(values)}.png"
            _editor(endpoint, f"lf.export_viewport_image({str(path)!r}, width=480, height=320, "
                    f"dof_supersampling={factor}, include_provenance=False)")
            with Image.open(path) as image:
                values.append(ImageStat.Stat(image.crop((140, 80, 340, 240))).mean[0])
        assert 5 < values[0] < 180
        assert abs(values[0] - values[1]) < 2, values
        assert abs(values[0] - values[2]) < .1, values

        # Issue both native captures on the viewer thread before another
        # on-screen frame can replace the full-size offscreen image.
        pair = [str(tmp_path / f"native-{i}.png") for i in range(2)]
        _editor(endpoint, "s.render_scale=.5")
        _editor(endpoint, f"""import threading
finished = threading.Event()
def export_pair():
    try:
        for path in {pair!r}:
            lf.export_viewport_image(path, include_provenance=False)
    finally:
        finished.set()
lf.ui.schedule_on_ui_thread(export_pair)
assert finished.wait(30)""")
        with Image.open(pair[0]) as first, Image.open(pair[1]) as second:
            assert first.size == second.size
            assert first.tobytes() == second.tobytes()


def test_focus_pull_preserves_uniform_layered_surface(tmp_path):
    from PIL import Image, ImageStat
    from test_api_camera_project_runtime import _editor

    # A sloping surface backed by a sparse layer of the same grey. A dark
    # stripe that follows the focal plane can vanish in a whole-frame average.
    model = tmp_path / "layered-slope.ply"
    vertices = []
    dc = (.64 - .5) / .2820947918
    for j in range(-65, 66):
        for i in range(-100, 101):
            depth = 1 / (.37 + .003 * j + .006 * math.cos(1.7 * i + 2.3 * j))
            scale = math.log(.0028 * depth)
            for z, odds in ((depth, 20), (depth * 1.22, .12)):
                vertices.append((i * .003 * z, j * .003 * z, z, 0, 0, 0, dc, dc, dc,
                                 math.log(odds), scale, scale, scale - 3, 1, 0, 0, 0))
    _write_splats(model, vertices)

    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, "import lichtfeld as lf; lf.set_camera((0,0,0),(0,0,-1)); "
                "s=lf.get_render_settings(); s.show_grid=False; s.autofocus=False; "
                "s.focal_length_mm=70; s.aperture_fstop=1; s.lens_scene_units_per_meter=1")

        def bands(backend, quality, focus):
            path = tmp_path / f"{backend}-{quality}-{focus}.png"
            _editor(endpoint, f"s.raster_backend={backend!r}; s.dof_quality={quality}; "
                    f"s.depth_of_field={bool(focus)}; s.focus_distance={focus or 2}; "
                    f"lf.export_viewport_image({str(path)!r}, width=800, height=600, include_provenance=False)")
            with Image.open(path) as image:
                return [ImageStat.Stat(image.crop((80, y, 720, y + 20))).mean[:3]
                        for y in range(20, 580, 20)]

        for backend in ("3dgs", "3dgut"):
            reference = bands(backend, 2, 0)
            assert all(150 < channel < 175 for row in reference for channel in row)
            for quality, focus in ((1, 2.4), (2, 2.7), (3, 3.2), (4, 2.4)):
                actual = bands(backend, quality, focus)
                assert max(abs(a - b) for r, s in zip(reference, actual) for a, b in zip(r, s)) < 1.0


@pytest.mark.parametrize("mesh", ["none", "opaque", "blend"])
def test_translucent_foreground_preserves_focused_background(tmp_path, mesh):
    with_mesh = mesh != "none"
    from PIL import Image, ImageChops, ImageStat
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
                "assert abs(s.aperture_fstop - 4.0) < 1e-5 and s.dof_quality == 2\n"
                "s.lens_scene_units_per_meter=1; s.focal_length_mm=70; s.aperture_fstop=1.4")

        def patch(image):
            return image.crop((int(image.width * .35), int(image.height * .22),
                               int(image.width * .65), int(image.height * .34))).convert("L")

        def mesh_edge_width(image):
            # The green mesh covers the right edge of a neutral striped field.
            y = int(image.height * .32)
            row = image.crop((image.width // 2, y, int(image.width * .95), y + 1))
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
            job = _tool(endpoint, "runtime_job_wait", {
                "job_id": "import.dataset", "until": "inactive", "timeout_ms": 60000,
            })
            assert not job.get("timed_out") and job.get("status") != "failed", job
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
            if mesh == "opaque":
                # Use a fixed render extent with no UI overlays. A sharp rim can
                # survive even when the average edge width indicates good blur.
                for quality in (1, 2, 3, 4):
                    path = tmp_path / f"{backend}-mesh-defocused-{quality}.png"
                    # The retained settings handle predates the DoF toggle.
                    # Changing quality must preserve the current lens.
                    _editor(endpoint, f"s.dof_quality={quality}; current=lf.get_render_settings()\n"
                            f"assert current.dof_quality == {quality} and current.depth_of_field\n"
                            "assert current.focus_distance == 6 and abs(current.aperture_fstop - 1.4) < 1e-5\n"
                            f"lf.export_viewport_image({str(path)!r}, "
                            "width=600, height=800, include_provenance=False)")
                    with Image.open(path) as output:
                        frame = output.convert("RGB")
                    strip = frame.crop((300, 248, 590, 265))
                    rows = list(strip.getdata())
                    edge = [sum(rows[i][1] - rows[i][0] for i in range(x, len(rows), strip.width))
                            / strip.height for x in range(strip.width)]
                    assert max(edge) > 50
                    assert max(abs(a - b) for a, b in zip(edge, edge[1:])) < max(edge) * 0.07
                    # Behind a fully covered part of the opaque pane the stripes
                    # must have no contrast, even though they stay sharp outside.
                    covered = frame.crop((575, 248, 590, 281))
                    assert ImageStat.Stat(covered).stddev[0] < 2
                    # Luminance can jump at the pinhole boundary while G-R is
                    # continuous. Check the stripes across the full transition.
                    columns = [ImageStat.Stat(frame.crop((x, 180, x + 1, 620))).stddev[0]
                               for x in range(420, 570)]
                    assert max(columns) > 20
                    assert max(abs(a - b) for a, b in zip(columns, columns[1:])) < 3
                # At this odd height the wide bands include 18- and 38-pixel
                # cells. A partial sampling step must not leak the stripes
                # through the solid green panel or change its brightness.
                panel_green = [ImageStat.Stat(covered).mean[1]]
                for quality in (1, 4):
                    path = tmp_path / f"{backend}-mesh-wide-{quality}.png"
                    _editor(endpoint, f"s.dof_quality={quality}; lf.export_viewport_image({str(path)!r}, "
                            "width=955, height=1273, include_provenance=False)")
                    with Image.open(path) as output:
                        panel = ImageStat.Stat(output.convert("RGB").crop((915, 395, 939, 447)))
                    assert panel.stddev[0] < 2
                    panel_green.append(panel.mean[1])
                assert max(panel_green) - min(panel_green) < 2, panel_green
                _editor(endpoint, "s.dof_quality=2")
            _editor(endpoint, "lf.get_render_settings().focus_distance=1.75")
            blurred_image = viewport_image(endpoint, tmp_path, backend + "-defocused", require_green=with_mesh)
            blurred = patch(blurred_image)
            assert ImageStat.Stat(blurred).stddev[0] < contrast * 0.8
            if mesh == "blend":
                # A blurred transparent pane must attenuate the stripes
                # continuously, even where the pinhole silhouette crosses them.
                for image in (focused_image, blurred_image):
                    y0, y1 = int(.66 * image.height), int(.94 * image.height)
                    mid = image.width // 2
                    samples = [image.getpixel((x, y0)) for x in range(mid, image.width)]
                    peak = max(g - r for r, g, _ in samples)
                    assert peak > 50
                    edge = mid + next(i for i, (r, g, _) in enumerate(samples) if g - r > .5 * peak)
                    signal = [ImageStat.Stat(image.crop((x, y0, x + 1, y1))).stddev[0]
                              for x in range(edge - 10, edge + 11)]
                    assert signal[0] > signal[-1] + 5
                    assert max(b - a for a, b in zip(signal, signal[1:])) < .75
                    assert max(abs(a - 2 * b + c) for a, b, c in zip(signal, signal[1:], signal[2:])) < 1
            if with_mesh:
                _editor(endpoint, "lf.get_render_settings().focus_distance=1")
                mesh_focus = viewport_image(endpoint, tmp_path, backend + "-mesh-focus")
                sharp = mesh_edge_width(pinhole_image)
                assert mesh_edge_width(mesh_focus) <= sharp + 4
                assert mesh_edge_width(focused_image) > sharp + 5

        if mesh == "blend":
            # Move the rear edge through the interior of the near pane. Its red
            # signal must sharpen at its own depth, independently of the green pane.
            rear = tmp_path / "lens-rear.gltf"
            _write_lens_transparent_mesh(rear, depth=2.5, left=0.28, color=(0.95, 0.05, 0.05, 0.8))
            _editor(endpoint, f"lf.load_file({str(rear)!r})")
            job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
            assert job["success"], job
            _editor(endpoint, """lf.set_node_visualizer_world_transform('lens-rear',
                [1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.], record_history=False)
lf.get_render_settings().focus_distance=2.5""")
            rear_focus = viewport_image(endpoint, tmp_path, "rear-pane-in-focus")
            _editor(endpoint, "lf.get_render_settings().focus_distance=1")
            near_focus = viewport_image(endpoint, tmp_path, "near-pane-in-focus")

            def rear_edge(image):
                y = int(image.height * .32)
                row = image.crop((int(image.width * .86), y, int(image.width * .98), y + 1))
                signal = [r - b for r, _, b in row.getdata()]
                return max((abs(a - b) for a, b in zip(signal, signal[2:])), default=0)

            assert rear_edge(rear_focus) > rear_edge(near_focus)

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
            path = tmp_path / "lens-environment.hdr"
            # A horizontal transition makes an HDRI focus error visible through
            # the translucent splat. A flat HDRI cannot exercise that behavior.
            path.write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 4\n"
                             + bytes([160, 32, 16, 129]) * 8 + bytes([32, 16, 160, 129]) * 8)
            _settings(endpoint, environment_mode=1, environment_map_path=str(path))
            _editor(endpoint, "lf.get_render_settings().depth_of_field=False")
            environment = viewport_image(endpoint, tmp_path, "environment-pinhole", require_green=False)
            _editor(endpoint, "lf.get_render_settings().depth_of_field=True")
            requested = viewport_image(endpoint, tmp_path, "environment-dof-requested", require_green=False)
            _editor(endpoint, "assert lf.viewport_depth_of_field_available()")
            assert ImageChops.difference(patch(environment), patch(requested)).getbbox() is not None
            # Switch from DoF to color-only processing while the HDRI is active.
            # The latter has no depth or separate sky target.
            _editor(endpoint, "s.depth_of_field=False; s.chromatic_aberration_enabled=True; s.chromatic_shift=0.8")
            fringes = viewport_image(endpoint, tmp_path, "environment-chromatic", require_green=False)
            assert ImageChops.difference(environment.getchannel("G"), fringes.getchannel("G")).getbbox() is None
            assert ImageChops.difference(environment.getchannel("R"), fringes.getchannel("R")).getbbox() is not None
            _editor(endpoint, "s.chromatic_aberration_enabled=False; s.depth_of_field=True")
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
                    "s.apply_appearance_correction=False; s.ppisp_exposure=-2; s.ppisp_gamma_multiplier=1.6")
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


@pytest.mark.parametrize("appearance", [False, True], ids=["plain", "ppisp"])
def test_textured_hdri_stays_out_of_focus_through_focused_splats(tmp_path, appearance):
    from statistics import pstdev

    from PIL import Image
    from test_api_camera_project_runtime import _editor
    from viewer_mesh_test_support import viewport_image

    def grey_splat(z, opacity, width):
        scale = math.log(width)
        alpha = math.log(opacity / (1.0 - opacity))
        return (0, 0, z, 0, 0, 0, 0, 0, 0, alpha, scale, scale, scale - 3, 1, 0, 0, 0)

    model = tmp_path / "translucent-dof.ply"
    _write_splats(model, [grey_splat(3, 0.35, 0.7), grey_splat(6, 0.6, 1.4)])
    if appearance:
        _write_lens_ppisp(model.with_suffix(".ppisp"))
    hdri = tmp_path / "stripes.hdr"
    red, blue = bytes([160, 32, 16, 129]), bytes([16, 32, 160, 129])
    hdri.write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 256 +X 4\n"
                     + (red * 4 + blue * 4) * 128)

    def chroma_contrast(image):
        region = image.crop((int(image.width * .42), int(image.height * .22),
                             int(image.width * .58), int(image.height * .35)))
        return pstdev(r - b for r, _, b in region.getdata())

    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, """import lichtfeld as lf
lf.set_camera((0,0,0), (0,0,-1))
s=lf.get_render_settings()
s.show_grid=False
s.autofocus=False
s.focal_length_mm=70
s.lens_scene_units_per_meter=1
s.focus_distance=6
s.aperture_fstop=0.1
""")
        def python_capture(name):
            path = tmp_path / f"{name}.png"
            pixels = tmp_path / f"{name}.rgb"
            dimensions = tmp_path / f"{name}.size"
            _editor(endpoint, f"""
render = lf.capture_viewport()
assert render is not None
h, w, c = render.image.shape
assert c == 3
with open({str(pixels)!r}, 'wb') as output:
    output.write(bytes(round(min(1., max(0., v)) * 255) for v in render.image.cpu().flatten().tolist()))
result = lf.export_viewport_image({str(path)!r}, include_provenance=False)
with open({str(dimensions)!r}, 'w') as stream:
    stream.write(f'{{w}} {{h}}')
""")
            with Image.open(path) as image:
                exported = image.convert("RGB")
            size = tuple(map(int, dimensions.read_text(encoding="utf-8").split()))
            return exported, Image.frombytes("RGB", size, pixels.read_bytes())

        _settings(endpoint, environment_mode=1, environment_map_path=str(hdri),
                  depth_of_field=False, apply_appearance_correction=appearance)
        pinhole = viewport_image(endpoint, tmp_path, "hdri-through-splats-pinhole", require_green=False)
        captured_pinhole = _image(endpoint)
        python_pinhole = python_capture("python-pinhole")

        def explicit_exports(suffix):
            outputs = []
            for width, height in ((421, 333), (333, 421)):
                path = tmp_path / f"{width}x{height}-{suffix}.png"
                _editor(endpoint, f"lf.export_viewport_image({str(path)!r}, width={width}, height={height}, include_provenance=False)")
                with Image.open(path) as image:
                    assert image.size == (width, height)
                    outputs.append(image.convert("RGB"))
            return outputs

        explicit_pinhole = explicit_exports("pinhole")
        _editor(endpoint, "lf.get_render_settings().depth_of_field=True")
        filtered = viewport_image(endpoint, tmp_path, "hdri-through-splats-dof", require_green=False)
        captured_filtered = _image(endpoint)
        original_contrast = chroma_contrast(pinhole)
        assert original_contrast > 10
        assert chroma_contrast(filtered) < 0.5 * original_contrast
        assert chroma_contrast(captured_filtered) < 0.5 * chroma_contrast(captured_pinhole)
        for before, after in zip(python_pinhole, python_capture("python-dof"), strict=True):
            assert chroma_contrast(after) < 0.5 * chroma_contrast(before)
            reference = captured_filtered.resize(after.size) if after.size != captured_filtered.size else captured_filtered
            assert _difference(after, reference) < 1.0
        for before, after in zip(explicit_pinhole, explicit_exports("dof"), strict=True):
            assert chroma_contrast(after) < 0.5 * chroma_contrast(before)

        if appearance:
            # This callback runs on the viewer thread, as a plugin UI action does.
            export_path = tmp_path / "ui-thread.png"
            outcome = tmp_path / "ui-thread.txt"
            _editor(endpoint, f"""
def capture_on_ui_thread():
    try:
        view = lf.capture_viewport()
        assert view is not None
        result = lf.export_viewport_image({str(export_path)!r}, width=421, height=333, include_provenance=False)
        assert result['width'] == 421 and result['height'] == 333
    except Exception as error:
        message = str(error)
    else:
        message = 'ok'
    with open({str(outcome)!r}, 'w') as stream:
        stream.write(message)
lf.ui.schedule_on_ui_thread(capture_on_ui_thread)
""")
            deadline = time.monotonic() + 15
            while not outcome.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            assert outcome.read_text(encoding="utf-8") == "ok"
            with Image.open(export_path) as image:
                assert _difference(image.convert("RGB"), explicit_exports("ui-reference")[0]) < 1.0


def test_ppisp_exposure_does_not_change_background_when_enabling_dof(tmp_path):
    from PIL import ImageStat
    from test_api_camera_project_runtime import _editor
    from viewer_mesh_test_support import viewport_image

    model = tmp_path / "ppisp-splat.ply"
    scale = math.log(.18)
    _write_splats(model, [(0, 0, 3, 0, 0, 0, .8, -.4, -.4, 2., scale, scale, scale - 3, 1, 0, 0, 0)])
    _write_lens_ppisp(model.with_suffix(".ppisp"))
    sky = _hdr(tmp_path / "flat.hdr", [90, 130, 170, 129])

    def region(image, low, high):
        w, h = image.size
        return image.crop((int(w * .4), int(h * low), int(w * .6), int(h * high)))

    with isolated_app(tmp_path) as endpoint:
        _tool(endpoint, "scene_load_ply", {"path": str(model)})
        job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
        assert job["success"], job
        _editor(endpoint, """import lichtfeld as lf
lf.set_camera((0,0,0), (0,0,-1))
s=lf.get_render_settings()
s.show_grid=False
s.autofocus=False
s.focal_length_mm=70
s.lens_scene_units_per_meter=1
s.focus_distance=6
s.aperture_fstop=.18
s.ppisp_exposure=-2
s.ppisp_gamma_multiplier=1.6
""")
        _settings(endpoint, environment_mode=1, environment_map_path=sky,
                  depth_of_field=False, apply_appearance_correction=False)
        uncorrected = viewport_image(endpoint, tmp_path, "ppisp-sky-raw", require_green=False)
        _settings(endpoint, apply_appearance_correction=True)
        corrected = viewport_image(endpoint, tmp_path, "ppisp-sky-pinhole", require_green=False)
        _editor(endpoint, "lf.get_render_settings().depth_of_field=True")
        filtered = viewport_image(endpoint, tmp_path, "ppisp-sky-dof", require_green=False)
        corrected_sky = region(corrected, .055, .1)
        assert min(ImageStat.Stat(corrected_sky).mean) > 100
        assert _difference(corrected_sky, region(filtered, .055, .1)) < 2
        assert _difference(region(corrected, .44, .55), region(uncorrected, .44, .55)) > 4
        assert _difference(region(corrected, .44, .55), region(filtered, .44, .55)) > 2


def test_subpixel_dof_preserves_crossing_transparent_mesh_colors(tmp_path):
    from test_api_camera_project_runtime import _editor
    from viewer_mesh_test_support import viewport_image

    with isolated_app(tmp_path) as endpoint:
        for name, left_z, right_z, color in (
            ("red", 1.05, 2.35, (.95, .05, .05, .8)),
            ("green", 2.35, 1.05, (.05, .95, .05, .8)),
        ):
            model = tmp_path / f"{name}.gltf"
            _write_lens_transparent_mesh(model, depth=left_z, right_depth=right_z, left=-1.0, color=color)
            _editor(endpoint, f"import lichtfeld as lf; lf.load_file({str(model)!r})")
            job = _tool(endpoint, "runtime_job_wait", {"job_id": "import.dataset", "timeout_ms": 60000})
            assert job["success"], job
            _editor(endpoint, f"lf.set_node_visualizer_world_transform({name!r}, "
                    "[1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.], record_history=False)")
        _editor(endpoint, """lf.set_camera((0,0,0), (0,0,-1))
s=lf.get_render_settings()
s.show_grid=False
s.autofocus=False
s.focal_length_mm=70
s.lens_scene_units_per_meter=1
s.focus_distance=1.7
s.aperture_fstop=128
s.mesh_backface_culling=False
s.mesh_shadow_enabled=False
s.depth_of_field=False
""")
        pinhole = viewport_image(endpoint, tmp_path, "crossing-pinhole", require_green=False)
        _editor(endpoint, "assert lf.viewport_depth_of_field_available(); lf.get_render_settings().depth_of_field=True")
        filtered = viewport_image(endpoint, tmp_path, "crossing-dof", require_green=False)
        w, h = pinhole.size
        for x in (.2, .7):
            rect = (int(w * x), int(h * .24), int(w * (x + .1)), int(h * .32))
            assert _difference(pinhole.crop(rect), filtered.crop(rect)) < 2
