"""Annulus / polygon regions and name-based auto-grouping."""
import numpy as np

from kcwilensfit import grouping as GR
from kcwilensfit import regions_edit as RE
from kcwilensfit.apertures import Aperture, aperture_in_arm, aperture_mask, parse_ds9_regions, polygon_area
from kcwilensfit.schema import normalise_aperture
from tests.test_apertures import make_wcs


def _reg(tmp_path, text):
    f = tmp_path / "r.reg"
    f.write_text(text)
    return parse_ds9_regions(str(f), None, 0.3)


# ------------------------------------------------------------------ shapes
def test_annulus_mask_area_and_hole():
    ap = Aperture(id="r", shape="annulus", x=20, y=20, a=8, b=4)
    m = aperture_mask((41, 41), ap)
    assert abs(m.sum() - np.pi * (64 - 16)) < 0.02 * np.pi * 48
    assert m[20, 20] == 0 and m[20, 26] > 0.9 and m[20, 31] == 0


def test_polygon_mask_area_and_roundtrip():
    tri = [(10.0, 10.0), (30.0, 10.0), (10.0, 30.0)]
    ap = Aperture.from_dict(dict(id="t", shape="polygon", verts=tri, x=20, y=20, a=10, b=10))
    m = aperture_mask((41, 41), ap)
    assert abs(m.sum() - polygon_area(tri)) < 0.02 * polygon_area(tri)
    d = normalise_aperture(ap.to_dict())
    import json
    back = Aperture.from_dict(json.loads(json.dumps(d)))
    assert back.verts == [tuple(v) for v in tri]


def test_polygon_moves_and_scales_with_registration():
    ap = Aperture(id="t", shape="polygon", x=20, y=20, a=10, b=10, verts=[(10, 10), (30, 10), (30, 30), (10, 30)])
    r = ap.moved(2.0, -1.0, 2.0)                     # shift, then size x2 about the (shifted) centre
    assert np.allclose(r.verts[0], (22 - 20, 19 - 20)) and np.allclose(r.verts[2], (22 + 20, 19 + 20))


def test_parse_annulus_and_polygon_image_coords(tmp_path):
    aps, w = _reg(tmp_path, "physical\nannulus(21,21,4,8) # text={ring}\n"
                            "polygon(11,11,31,11,31,31,11,31) # text={box_poly}\n"
                            "annulus(5,5,1,2,3) # text={nest}\n"
                            "ellipse(5,5,1,2,3,4,0)\npoint(3,3)\n")
    assert [a.shape for a in aps] == ["annulus", "polygon", "annulus", "annulus"]
    assert (aps[0].a, aps[0].b, aps[0].x, aps[0].y) == (8, 4, 20, 20)
    assert aps[1].verts[0] == (10.0, 10.0) and (aps[1].x, aps[1].y, aps[1].a) == (20.0, 20.0, 10.0)
    assert [a.id for a in aps[2:]] == ["nest_1", "nest_2"] and aps[3].b == 2 and aps[3].a == 3
    assert any("elliptical annulus" in x for x in w) and any("point" in x for x in w)


def test_sky_polygon_maps_through_each_wcs(tmp_path):
    ref = make_wcs(crval=(150.0, 2.0))
    red = make_wcs(crval=(150.0 + 0.9 / 3600 / np.cos(np.deg2rad(2.0)), 2.0), rot_deg=2.0)
    sc = ref.pixel_to_world(np.array([30.0, 40.0, 40.0, 30.0]), np.array([30.0, 30.0, 40.0, 40.0]))
    f = tmp_path / "s.reg"
    f.write_text("fk5\npolygon(" + ",".join(f"{r:.7f},{d:.7f}" for r, d in zip(sc.ra.deg, sc.dec.deg)) + ")\n")
    aps, _ = parse_ds9_regions(str(f), ref, 0.3)
    a_ref, a_red = aperture_in_arm(aps[0], ref, 0.3, ref), aperture_in_arm(aps[0], red, 0.3, ref)
    assert np.allclose(a_ref.verts, [(30, 30), (40, 30), (40, 40), (30, 40)], atol=1e-3)
    assert abs(a_red.verts[0][0] - a_ref.verts[0][0]) > 2.0                 # 0.9" offset ~ 3 pix
    back = red.pixel_to_world(*a_red.verts[0])
    assert back.separation(sc[0]).arcsec < 1e-3


# ------------------------------------------------------------------ mouse editing
def test_annulus_editing():
    r = dict(shape="annulus", x=20, y=20, a=8, b=4, angle=0)
    assert RE.hit_test(r, 20, 20) is None                                    # the hole is free for new regions
    assert RE.hit_test(r, 26, 20) == "inside"
    assert RE.hit_test(r, 28, 20) == "edge" and RE.hit_test(r, 24, 20) == "edge"
    o = RE.resized(r, 31, 20, grab=(28, 20))                                  # grabbed outer circle
    assert o["a"] == 11 and o["b"] == 4
    i = RE.resized(r, 26, 20, grab=(24, 20))                                  # grabbed inner circle
    assert i["b"] == 6 and i["a"] == 8
    n = RE.from_drag("annulus", 10, 10, 16, 10)
    assert n["a"] == 6 and n["b"] == 3


def test_polygon_editing_moves_vertex_or_whole():
    r = dict(shape="polygon", x=20, y=20, a=10, b=10, angle=0, verts=[[10, 10], [30, 10], [30, 30], [10, 30]])
    assert RE.hit_test(r, 20, 20) == "inside" and RE.hit_test(r, 30.2, 10.3) == "edge" and RE.hit_test(r, 50, 50) is None
    v = RE.resized(r, 36, 10, grab=(30, 10))
    assert [30, 10] not in [list(p) for p in v["verts"]] and [36, 10] in [list(p) for p in v["verts"]]
    assert (v["x"], v["a"]) == (23.0, 13.0)                                   # bounding box follows
    m = RE.moved(r, 3, 4)
    assert m["verts"][0] == [13, 14] and m["x"] == 23


# ------------------------------------------------------------------ grouping
def _aps(*names, tags=None, roles=None):
    out = []
    for i, n in enumerate(names):
        a = Aperture(id=f"{n}" if n not in [o.id for o in out] else f"{n}_{i}", src_name=n,
                     role=(roles or {}).get(i, "source"))
        a.tags = tuple((tags or {}).get(i, ()))
        out.append(a)
    return out


def test_four_regions_named_arc1_are_proposed_as_one_group():
    aps = _aps("arc1", "arc1", "arc1", "arc1", "arc2", "defl")
    aps[5].role = "deflector"
    props = GR.detect_groups(aps)
    assert len(props) == 1 and props[0].name == "arc1" and props[0].indices == [0, 1, 2, 3] and props[0].kind == "label"
    rows = [a.to_dict() for a in aps]
    assert GR.apply_groups(rows, props) == 4
    assert [r["group"] for r in rows] == ["arc1"] * 4 + ["", ""]


def test_suffix_names_group_but_bare_numbers_do_not():
    assert [p.name for p in GR.detect_groups(_aps("arc1_a", "arc1_b", "arc2_a", "arc2_b"))] == ["arc1", "arc2"]
    p = GR.detect_groups(_aps("arc1a", "arc1b", "arc1"))
    assert len(p) == 1 and p[0].name == "arc1" and len(p[0].indices) == 3 and p[0].kind == "stem"
    assert GR.detect_groups(_aps("src1", "src2", "src3")) == []             # numbered, probably different objects
    assert GR.detect_groups(_aps("A", "B")) == []
    assert GR.detect_groups(_aps("img-1", "img-2"))[0].name == "img"


def test_tags_beat_labels_and_exclusions():
    aps = _aps("x", "y", "z", tags={0: ["S1"], 1: ["S1"], 2: ["source"]})
    p = GR.detect_groups(aps)
    assert len(p) == 1 and p[0].kind == "tag" and p[0].name == "S1" and p[0].indices == [0, 1]
    # already-grouped, deflector and auto-named regions are never proposed
    a = _aps("arc1", "arc1", "region_3", "region_4")
    a[0].group = "S1"
    assert GR.detect_groups(a) == []
    d = _aps("lens", "lens"); d[0].role = d[1].role = "deflector"
    assert GR.detect_groups(d) == []


def test_parser_keeps_labels_and_tags_for_grouping(tmp_path):
    aps, _ = _reg(tmp_path, "physical\ncircle(10,10,2) # text={arc1}\ncircle(20,20,2) # text={arc1} tag={S1}\n"
                            "circle(30,30,2) # text={arc1}\ncircle(40,40,2) # text={lens}\n")
    assert [a.id for a in aps] == ["arc1", "arc1_2", "arc1_3", "lens"] and aps[1].tags == ("S1",)
    p = GR.detect_groups(aps)
    assert [x.kind for x in p] == ["label"] and p[0].indices == [0, 1, 2]    # tag has only one member; label groups all 3
    assert aps[3].role == "deflector"


def test_ids_only_rows_still_group_via_stems():
    rows = [dict(id=i, role="source", group="") for i in ("arc1", "arc1_2", "arc1_3", "C")]
    p = GR.detect_groups([Aperture.from_dict(r) for r in rows])
    assert len(p) == 1 and p[0].indices == [0, 1, 2]


def test_pipeline_headless_autogroup(tmp_path):
    import json
    from kcwilensfit.pipeline import Pipeline
    import kcwilensfit.pipeline as PL
    # exercise only the grouping branch of run_all via the same helper calls
    f = tmp_path / "g.reg"
    f.write_text("physical\ncircle(10,10,2) # text={arc1}\ncircle(20,20,2) # text={arc1}\n")
    aps, _ = parse_ds9_regions(str(f), None, 0.3)
    rows = [a.to_dict() for a in aps]
    GR.apply_groups(rows, GR.detect_groups(aps))
    assert {r["group"] for r in rows} == {"arc1"}


# ---------------------------------------------------------------- physical-validity audit
def test_correlated_sum_has_no_sqrt_n_gain():
    from kcwilensfit.extraction import ArmSpectrum, correlated_sum, inverse_variance_combine
    w = np.arange(50.0)
    c = np.random.default_rng(0).normal(10, 1, 50)                    # the ONE fitted coefficient
    mk = lambda nk: ArmSpectrum(w, c * nk, np.full(50, (0.5 * nk) ** 2))   # sigma_k = sigma_c * n_k
    a, b = mk(1.0), mk(3.0)
    s = correlated_sum([a, b])
    assert np.allclose(s.flux, a.flux + b.flux)
    assert np.allclose(np.sqrt(s.var), 0.5 * 4.0)                      # sigma adds linearly
    snr = lambda x: np.median(x.flux / np.sqrt(x.var))
    assert abs(snr(s) - snr(a)) / snr(a) < 1e-9                        # no gain over one member
    assert snr(inverse_variance_combine([a, b])) > 1.2 * snr(a)        # the naive combination would claim one
    a2 = mk(1.0); a2.flux[3] = np.nan
    assert np.isnan(correlated_sum([a2, b]).flux[3])                   # masked in any member -> masked


def test_deblended_group_is_not_given_a_snr_gain(demo):
    from kcwilensfit.pipeline import Pipeline
    cfg = dict(blue_cube=demo["paths"]["blue"], red_cube=demo["paths"]["red"], apertures=demo["apertures"],
               n_bootstrap=0, sweep_degrees="", crosscheck_arms=False, extraction_method="deblend")
    p = Pipeline(cfg, log=lambda m: None)
    p.load(); p.estimate_sky(); p.set_apertures(cfg["apertures"]); p.extract()
    g = p.spectra["group:S1"]
    assert g.meta["method"] == "correlated-sum"
    for arm in g.arms:
        best = max(p.spectra[m].meta["snr"][arm] for m in g.meta["members"])
        assert g.meta["snr"][arm] <= 1.05 * best                       # was sqrt(2) x best before the fix


def test_template_age_is_capped_at_the_age_of_the_universe():
    from kcwilensfit.ppxf_fit import capped_age_range
    lo, hi = capped_age_range((0.5, 14.0), 0.71)
    assert lo == 0.5 and hi == 7.0                                    # Planck18: 7.24 Gyr at z = 0.71, rounded down
    assert capped_age_range((0.5, 14.0), 0.0) == (0.5, 13.5)           # even today the Universe is only 13.8 Gyr old
    assert capped_age_range(None, 0.7) is None                         # empirical libraries
    assert capped_age_range((0.5, 3.0), 0.7) == (0.5, 3.0)             # already younger than the Universe


def _sky_cube(shift_kms, lines=(5577.339, 6300.304, 6363.776), seed=3):
    rng = np.random.default_rng(seed)
    w = np.arange(5400.0, 6600.0, 1.0)
    amp = np.ones_like(w)
    for lam in lines:
        c = lam * (1 + shift_kms / 299792.458)
        amp += 25.0 * np.exp(-0.5 * ((w - c) / 1.6) ** 2)
    f = rng.normal(size=(w.size, 12, 12)) * amp[:, None, None]
    return w, f


def test_skyline_zero_point_recovers_injected_shift():
    from kcwilensfit.skylines import measure_sky_zero_point
    for v in (0.0, 34.0, -27.0):
        w, f = _sky_cube(v)
        r = measure_sky_zero_point(w, f)
        assert r["n"] == 3
        assert abs(r["offset_kms"] - v) < 3 * r["err_kms"] + 2, (v, r["offset_kms"], r["err_kms"])


def test_skyline_no_lines_gives_no_offset():
    from kcwilensfit.skylines import measure_sky_zero_point
    w, f = _sky_cube(0.0, lines=())
    r = measure_sky_zero_point(w, f)
    assert r["n"] == 0 and r["offset_kms"] is None


def test_compare_arms_accounts_for_applied_correction():
    from kcwilensfit.skylines import compare_arms
    b = {"offset_kms": 34.0, "err_kms": 6.0}; r = {"offset_kms": 1.0, "err_kms": 9.0}
    assert abs(compare_arms(b, r)["delta_kms"] - 33.0) < 1e-9
    assert abs(compare_arms(b, r, applied_blue=-33.0)["delta_kms"]) < 1e-9
