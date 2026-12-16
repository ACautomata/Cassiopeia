"""Seam B math tests for the synthetic deformation generator (T2).

These tests verify mathematical invariants of the six deformation families
directly on the pure geometry API in ``cassiopeia.synth.deform`` -- not by
comparing against the implementation's own intermediate values.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from cassiopeia.synth import (
    FAMILIES,
    Deformation,
    DeformationSampler,
    SynthGenerator,
    SynthPageGenerator,
    TruthSidecar,
)

W, H = 480, 640


def _deform(family, seed=0, width=W, height=H):
    rng = np.random.default_rng(seed)
    params = DeformationSampler().sample(family, rng, width, height)
    return Deformation(family, params, width, height), params


def _line_residual(points):
    """Max perpendicular distance (px) of points from their best-fit line."""
    pts = np.asarray(points, dtype=float)
    centre = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - centre, full_matrices=False)
    direction = vt[0]
    normal = np.array([-direction[1], direction[0]])
    return float(np.max(np.abs((pts - centre) @ normal)))


def _fit_line(points):
    pts = np.asarray(points, dtype=float)
    centre = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - centre, full_matrices=False)
    direction = vt[0]
    if direction[0] < 0:
        direction = -direction
    slope = direction[1] / direction[0]
    intercept = centre[1] - slope * centre[0]
    return slope, intercept


def _quad_y_coeff(x, y):
    """Coefficient a of y = a*x^2 + b*x + c (so y'' = 2a)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xm = x.mean()
    xs = x.std()
    coef = np.polyfit((x - xm) / xs, y, 2)
    return float(coef[0] / (xs * xs))


def _curvature_form(embedding_fn, u, v, h=0.25):
    """First/second fundamental forms and Gaussian curvature from 3D embedding."""

    def P(a, b):
        return np.asarray(embedding_fn(a, b), dtype=float)

    Pu = (P(u + h, v) - P(u - h, v)) / (2 * h)
    Pv = (P(u, v + h) - P(u, v - h)) / (2 * h)
    Puu = (P(u + h, v) - 2 * P(u, v) + P(u - h, v)) / (h * h)
    Pvv = (P(u, v + h) - 2 * P(u, v) + P(u, v - h)) / (h * h)
    Puv = (
        P(u + h, v + h)
        - P(u + h, v - h)
        - P(u - h, v + h)
        + P(u - h, v - h)
    ) / (4 * h * h)
    normal = np.cross(Pu, Pv)
    normal = normal / np.linalg.norm(normal)
    E = float(Pu @ Pu)
    F = float(Pu @ Pv)
    G = float(Pv @ Pv)
    L = float(normal @ Puu)
    M = float(normal @ Puv)
    N = float(normal @ Pvv)
    K = (L * N - M * M) / (E * G - F * F)
    return E, F, G, K


# ---------------------------------------------------------------------------
# similarity
# ---------------------------------------------------------------------------


def test_similarity_keeps_straight_lines_straight_and_curvature_zero():
    for seed in range(6):
        d, params = _deform("similarity", seed)
        s = params["scale"]
        theta = math.radians(params["theta_deg"])
        for v0 in (120.0, 320.0, 520.0):
            u = np.linspace(20.0, W - 20.0, 60)
            x, y = d.forward(u, np.full_like(u, v0))
            residual = _line_residual(np.column_stack([x, y]))
            assert residual < 1e-9, f"seed={seed} v={v0} residual={residual}"
            coeff = _quad_y_coeff(x, y)
            assert abs(coeff) < 1e-12, f"seed={seed} curvature coeff={coeff}"
        # Uniform scaling + rotation: lengths scale by s and angles are preserved.
        p0 = np.array([100.0, 150.0])
        p1 = np.array([380.0, 150.0])
        p2 = np.array([100.0, 480.0])
        q0 = np.array(d.forward(p0[0], p0[1]))
        q1 = np.array(d.forward(p1[0], p1[1]))
        q2 = np.array(d.forward(p2[0], p2[1]))
        assert np.linalg.norm(q1 - q0) == pytest.approx(s * np.linalg.norm(p1 - p0), rel=1e-12)
        assert np.linalg.norm(q2 - q0) == pytest.approx(s * np.linalg.norm(p2 - p0), rel=1e-12)
        # Angle between the two source directions is a right angle, kept right.
        assert abs(np.dot(q1 - q0, q2 - q0)) < 1e-9
        # Inverse round-trips.
        back = d.inverse(q1[0], q1[1])
        assert np.allclose(back, p1, atol=1e-7)
        # The page stays inside the canvas.
        for corner in ((0, 0), (W, 0), (W, H), (0, H)):
            cx, cy = d.forward(*corner)
            assert 6.0 - 1e-6 <= cx <= W - 6.0 + 1e-6
            assert 6.0 - 1e-6 <= cy <= H - 6.0 + 1e-6
        assert abs(theta) <= math.radians(5.0) + 1e-9


# ---------------------------------------------------------------------------
# homography
# ---------------------------------------------------------------------------


def test_homography_keeps_straight_lines_straight_preserves_cross_ratio_and_is_invertible():
    for seed in range(6):
        d, _ = _deform("homography", seed)
        lines = [
            (np.linspace(10, W - 10, 50), np.full(50, 300.0)),
            (np.full(50, 240.0), np.linspace(10, H - 10, 50)),
            (np.linspace(20, W - 20, 50), np.linspace(30, H - 30, 50)),
            (np.linspace(20, W - 20, 50), H - 60.0 - 0.35 * np.linspace(20, W - 20, 50)),
        ]
        for u, v in lines:
            x, y = d.forward(u, v)
            residual = _line_residual(np.column_stack([x, y]))
            assert residual < 1e-6, f"seed={seed} residual={residual}"

        # Projective invariant: cross ratio of four collinear points.
        u4 = np.array([40.0, 160.0, 320.0, 440.0])
        v4 = np.full_like(u4, 275.0)
        x4, y4 = d.forward(u4, v4)
        cr_src = (u4[0] - u4[2]) * (u4[1] - u4[3]) / ((u4[0] - u4[3]) * (u4[1] - u4[2]))
        # Signed distance along the image line direction.
        direction = np.array([x4[-1] - x4[0], y4[-1] - y4[0]])
        direction = direction / np.linalg.norm(direction)
        s4 = (x4 - x4[0]) * direction[0] + (y4 - y4[0]) * direction[1]
        cr_img = (s4[0] - s4[2]) * (s4[1] - s4[3]) / ((s4[0] - s4[3]) * (s4[1] - s4[2]))
        assert cr_img == pytest.approx(cr_src, rel=1e-6)

        # Forward then inverse is the identity.
        rng = np.random.default_rng(100 + seed)
        u = rng.uniform(5, W - 5, size=40)
        v = rng.uniform(5, H - 5, size=40)
        x, y = d.forward(u, v)
        ub, vb = d.inverse(x, y)
        assert np.max(np.abs(ub - u)) < 1e-6
        assert np.max(np.abs(vb - v)) < 1e-6

        # Quad stays inside the canvas with a margin.
        quad = np.array(d.forward(np.array([0.0, W, W, 0.0]), np.array([0.0, 0.0, H, H]))).T
        assert quad[:, 0].min() >= 15.0 and quad[:, 0].max() <= W - 15.0
        assert quad[:, 1].min() >= 15.0 and quad[:, 1].max() <= H - 15.0
        # Convex quad (consistent orientation of all corners).
        crosses = []
        for i in range(4):
            a = quad[i]
            b = quad[(i + 1) % 4]
            c = quad[(i + 2) % 4]
            crosses.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
        assert all(c > 0 for c in crosses) or all(c < 0 for c in crosses)


# ---------------------------------------------------------------------------
# cylinder
# ---------------------------------------------------------------------------


def test_cylinder_vertical_rulings_straight_and_arc_length_preserved():
    for seed in range(6):
        d, params = _deform("cylinder", seed)
        for u0 in (60.0, 180.0, 300.0, 420.0):
            v = np.linspace(20.0, H - 20.0, 31)
            x, y = d.forward(np.full_like(v, u0), v)
            # Ruling maps to a straight line (and here: vertical).
            assert _line_residual(np.column_stack([x, y])) < 1e-9
            assert np.max(np.abs(x - x[0])) < 1e-9

            v1, v2 = 80.0, 560.0
            x1, y1 = d.forward(np.array([u0]), np.array([v1]))
            x2, y2 = d.forward(np.array([u0]), np.array([v2]))
            y_top = d.forward(np.array([u0]), np.array([0.0]))[1][0]
            y_bot = d.forward(np.array([u0]), np.array([float(H)]))[1][0]
            image_height_at_u = y_bot - y_top
            # Perspective scales image length by the local vertical magnification
            # H / image_height_at_u; dividing it out gives source arc length.
            normalized_length = abs(y2[0] - y1[0]) * H / image_height_at_u
            assert normalized_length == pytest.approx(v2 - v1, abs=1e-6)

            # The 3D embedding is an exact arc-length parametrization: 3D arc
            # length along the ruling equals the source v-length.
            P1 = np.asarray(d.embedding(np.array([u0]), np.array([v1]))).reshape(3)
            P2 = np.asarray(d.embedding(np.array([u0]), np.array([v2]))).reshape(3)
            assert np.linalg.norm(P2 - P1) == pytest.approx(v2 - v1, abs=1e-7)

        # Intrinsic metric is flat (isometric to the source plane) and K = 0.
        for u in (80.0, 240.0, 400.0):
            for v in (120.0, 320.0, 520.0):
                E, F, G, K = _curvature_form(d.embedding, u, v)
                assert E == pytest.approx(1.0, abs=1e-5)
                assert F == pytest.approx(0.0, abs=1e-5)
                assert G == pytest.approx(1.0, abs=1e-5)
                assert abs(K) < 1e-6


# ---------------------------------------------------------------------------
# cone and general developable (Gaussian curvature ~ 0)
# ---------------------------------------------------------------------------


def test_cone_is_developable_and_isometric_to_flat_page():
    for seed in range(6):
        d, params = _deform("cone", seed)
        for u in (80.0, 200.0, 300.0, 400.0):
            for v in (100.0, 320.0, 550.0):
                E, F, G, K = _curvature_form(d.embedding, u, v)
                assert E == pytest.approx(1.0, abs=2e-4)
                assert F == pytest.approx(0.0, abs=2e-4)
                assert G == pytest.approx(1.0, abs=2e-4)
                assert abs(K) < 1e-6, f"seed={seed} K={K} at ({u},{v})"

        # Straight rulings (source rays through the flat apex) map to straight
        # image lines through the image apex.
        afx, afy = params["apex_flat_x"], params["apex_flat_y"]
        aix, aiy = params["apex_img_x"], params["apex_img_y"]
        for psi_deg in (-12.0, -4.0, 5.0, 14.0):
            psi = math.radians(psi_deg)
            direction = np.array([math.sin(psi), -math.cos(psi)])
            # Use a fine ray and keep points inside the source rectangle.
            ts = np.linspace(5.0, 1200.0, 4000)
            pts = np.stack([afx + ts * direction[0], afy + ts * direction[1]], axis=1)
            inside = (
                (pts[:, 0] >= 0) & (pts[:, 0] <= W) & (pts[:, 1] >= 0) & (pts[:, 1] <= H)
            )
            sel = pts[inside]
            if len(sel) < 10:
                continue
            x, y = d.forward(sel[:, 0], sel[:, 1])
            assert _line_residual(np.column_stack([x, y])) < 1e-6
            # Line passes through the image apex.
            dist = abs(
                (x[-1] - aix) * (y[0] - aiy) - (y[-1] - aiy) * (x[0] - aix)
            ) / math.hypot(x[-1] - aix, y[-1] - aiy)
            assert dist < 1e-6


def test_general_developable_is_flat_and_not_a_cylinder():
    for seed in range(6):
        d, params = _deform("general_developable", seed)
        for u in (60.0, 160.0, 240.0, 320.0, 420.0):
            for v in (120.0, 320.0, 520.0):
                E, F, G, K = _curvature_form(d.embedding, u, v)
                assert E == pytest.approx(1.0, abs=1e-4)
                assert F == pytest.approx(0.0, abs=1e-4)
                assert G == pytest.approx(1.0, abs=1e-4)
                assert abs(K) < 1e-6, f"seed={seed} K={K} at ({u},{v})"

        # Cross-section curvature taken from the 3D embedding changes sign and
        # varies along the page: not a circular cylinder.
        u = np.linspace(5.0, W - 5.0, 400)
        P = np.stack(d.embedding(u, np.full_like(u, 320.0)), axis=1)
        h = u[1] - u[0]
        d1 = (P[2:] - P[:-2]) / (2 * h)
        d2 = (P[2:] - 2 * P[1:-1] + P[:-2]) / (h * h)
        # Signed curvature of the planar (X, Z) cross-section.
        cross = d1[:, 0] * d2[:, 2] - d1[:, 2] * d2[:, 0]
        speed = np.linalg.norm(d1, axis=1)
        kappa = cross / speed**3
        amp = math.radians(params["amplitude_deg"])
        lam = params["wavelength_ratio"] * W
        expected_scale = amp * 2 * math.pi / lam
        assert np.max(kappa) > 0.4 * expected_scale, (np.max(kappa), expected_scale)
        assert np.min(kappa) < -0.4 * expected_scale, (np.min(kappa), expected_scale)
        # Sign changes along the page (S-shaped).
        assert np.any(kappa > 0) and np.any(kappa < 0)
        signs = np.sign(kappa)
        sign_changes = np.count_nonzero(signs[1:] != signs[:-1])
        assert sign_changes >= 1


# ---------------------------------------------------------------------------
# crease
# ---------------------------------------------------------------------------


def test_crease_has_opposite_text_line_curvature_on_two_sides():
    for seed in range(6):
        d, params = _deform("crease", seed)
        u_c = params["crease_u_ratio"] * W
        assert 0.4 * W < u_c < 0.6 * W
        for v0 in (0.25 * H, 0.75 * H):
            u_left = np.linspace(20.0, u_c - 30.0, 70)
            u_right = np.linspace(u_c + 30.0, W - 20.0, 70)
            xl, yl = d.forward(u_left, np.full_like(u_left, v0))
            xr, yr = d.forward(u_right, np.full_like(u_right, v0))
            a_left = _quad_y_coeff(xl, yl)
            a_right = _quad_y_coeff(xr, yr)
            assert a_left * a_right < 0, (
                f"seed={seed} v={v0} a_left={a_left} a_right={a_right}"
            )
            assert abs(a_left) > 2e-6 and abs(a_right) > 2e-6, (
                f"seed={seed} v={v0} curvature too small: {a_left}, {a_right}"
            )
            # A line crossing the crease also has a visible kink there.
            du = 0.5
            p0 = np.array(d.forward(u_c, v0), dtype=float)
            pL = np.array(d.forward(u_c - du, v0), dtype=float)
            pR = np.array(d.forward(u_c + du, v0), dtype=float)
            slope_l = (p0[1] - pL[1]) / (p0[0] - pL[0])
            slope_r = (pR[1] - p0[1]) / (pR[0] - p0[0])
            assert abs(slope_l - slope_r) > 0.01, (
                f"seed={seed} v={v0} slopes {slope_l}, {slope_r}"
            )
            # Continuous position at the crease.
            assert np.hypot(*(p0 - pL)) < 2 * du
        # The image crease line is vertical.
        xc = d.forward(np.full(5, u_c), np.linspace(50, H - 50, 5))[0]
        assert np.max(np.abs(xc - xc[0])) < 1e-9
        # Each side is a developable piece: K = 0 on both sides.
        for u in (60.0, u_c - 40.0, u_c + 40.0, W - 60.0):
            for v in (200.0, 480.0):
                E, F, G, K = _curvature_form(d.embedding, u, v)
                assert E == pytest.approx(1.0, abs=1e-4)
                assert F == pytest.approx(0.0, abs=1e-4)
                assert G == pytest.approx(1.0, abs=1e-4)
                assert abs(K) < 1e-6, f"seed={seed} K={K} at ({u},{v})"


def test_crease_render_has_dark_ridge_at_crease_line():
    d, params = _deform("crease", 3)
    u_c = params["crease_u_ratio"] * W
    source = np.full((H, W, 3), 250, dtype=np.uint8)
    img = d.render(source).astype(float).mean(axis=2)
    x_c = float(d.forward(np.array([u_c]), np.array([H / 2.0]))[0][0])
    band = slice(int(round(x_c)) - 1, int(round(x_c)) + 2)
    rows = slice(int(H * 0.3), int(H * 0.7))
    ridge = img[rows, band].mean()
    off_band = slice(int(round(x_c)) + 18, int(round(x_c)) + 22)
    offset = img[rows, off_band].mean()
    assert ridge < 0.85 * offset, (ridge, offset)
    assert offset > 230


# ---------------------------------------------------------------------------
# determinism + truth field consistency
# ---------------------------------------------------------------------------


def test_same_seed_gives_identical_params_and_different_seed_differs():
    for family in FAMILIES:
        rng_a = np.random.default_rng(1234)
        rng_b = np.random.default_rng(1234)
        pa = DeformationSampler().sample(family, rng_a, W, H)
        pb = DeformationSampler().sample(family, rng_b, W, H)
        assert pa == pb
        rng_c = np.random.default_rng(1235)
        pc = DeformationSampler().sample(family, rng_c, W, H)
        assert pa != pc


@pytest.mark.parametrize("family", FAMILIES)
def test_truth_field_and_rendering_agree_in_sample(family):
    specs = SynthPageGenerator().generate(
        family=family, pages=2, seed=21, width=W, height=H, content="text"
    )
    assert len(specs) == 2
    for spec in specs:
        assert spec.family == family
        d = Deformation(family, spec.params, W, H)
        field = spec.deformation_field
        step = field["step"]
        assert step > 0
        grid_u = np.asarray(field["grid_u"], dtype=float)
        grid_v = np.asarray(field["grid_v"], dtype=float)
        grid_x = np.asarray(field["grid_x"], dtype=float)
        grid_y = np.asarray(field["grid_y"], dtype=float)
        assert grid_x.shape == (len(grid_v), len(grid_u))
        assert grid_y.shape == grid_x.shape
        assert grid_u[0] == 0.0 and grid_u[-1] == W
        assert grid_v[0] == 0.0 and grid_v[-1] == H
        # Grid node coordinates follow `step` except for the closing edge.
        assert all(abs(u - i * step) < 1e-9 for i, u in enumerate(grid_u[:-1]))
        assert all(abs(v - j * step) < 1e-9 for j, v in enumerate(grid_v[:-1]))

        U, V = np.meshgrid(grid_u, grid_v)
        fx, fy = d.forward(U, V)
        assert np.max(np.abs(fx - grid_x)) < 1e-3
        assert np.max(np.abs(fy - grid_y)) < 1e-3

        # Rendering function agrees with the field: a smooth gradient source
        # rendered through the deformation can be sampled back at each grid
        # node's image position and recovers the source gradient value.
        yy, xx = np.mgrid[0:H, 0:W].astype(float)
        src_f = 20.0 + 0.28 * (xx + 0.5) + 0.14 * (yy + 0.5)
        source = np.clip(np.round(src_f), 0, 255).astype(np.uint8)
        rendered = d.render(np.stack([source, source, source], axis=2)).astype(float)
        gray = rendered.mean(axis=2)

        def bilinear(img, px, py):
            # px, py are pixel-centre coordinates (integer = centre of pixel).
            x0 = int(math.floor(px))
            y0 = int(math.floor(py))
            wx = px - x0
            wy = py - y0
            return (
                img[y0, x0] * (1 - wx) * (1 - wy)
                + img[y0, x0 + 1] * wx * (1 - wy)
                + img[y0 + 1, x0] * (1 - wx) * wy
                + img[y0 + 1, x0 + 1] * wx * wy
            )

        x_crease = None
        if family == "crease":
            u_c = spec.params["crease_u_ratio"] * W
            x_crease = float(d.forward(np.array([u_c]), np.array([H / 2.0]))[0][0])
        checked = 0
        for i, u in enumerate(grid_u):
            for j, v in enumerate(grid_v):
                if u < 4 or u > W - 4 or v < 4 or v > H - 4:
                    continue
                x = grid_x[j, i]
                y = grid_y[j, i]
                if x < 4 or x > W - 4 or y < 4 or y > H - 4:
                    continue
                if x_crease is not None and abs(x - x_crease) < 12.0:
                    # The crease shading band is an intentional photometric
                    # effect, not part of the geometric map.
                    continue
                expected = 20.0 + 0.28 * u + 0.14 * v
                got = bilinear(gray, x - 0.5, y - 0.5)
                assert abs(got - expected) < 1.5, (
                    f"{family} seed={spec.page_index} node ({u},{v})->({x:.2f},{y:.2f}): "
                    f"got {got:.2f}, expected {expected:.2f}"
                )
                # inverse(forward) round-trip through the truth field.
                ub, vb = d.inverse(np.array([x]), np.array([y]))
                assert abs(ub[0] - u) < 0.1 and abs(vb[0] - v) < 0.1
                checked += 1
        assert checked >= 20


def test_read_truth_reads_generated_json(tmp_path):
    out_pdf = tmp_path / "s.pdf"
    truth_path = tmp_path / "t.json"
    SynthGenerator().generate(
        "similarity",
        pages=2,
        seed=7,
        out_pdf=out_pdf,
        truth_path=truth_path,
        width=W,
        height=H,
        content="text",
    )
    truth = TruthSidecar.read(truth_path)
    assert truth["version"] == 1
    assert truth["seed"] == 7
    assert len(truth["pages"]) == 2
    assert truth["families"] == ["similarity"]
    for i, page in enumerate(truth["pages"]):
        assert page["page_index"] == i
        assert page["family"] == "similarity"
        assert page["content"] == "text"
