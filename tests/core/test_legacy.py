"""
Tests of the core helpers that the reference wrappers and the first ports
use: ObsPy pick tables and result objects, differential times, velocity
models, travel times, program lookup, Fortran fields, working directories.
"""

from __future__ import annotations

import itertools
import math
import os
import stat

import numpy as np
import pandas as pd
import pytest
from obspy import UTCDateTime
from obspy.core import event as ev

import aseis
from aseis.core import events, fortran, programs, relative, traveltime, workdir
from aseis.core.velocity import VelocityModel


class TestEvents:
    def test_pick_table(self, synthetic):
        table = events.pick_table(synthetic.catalog)
        assert list(table.columns) == events.PICK_COLUMNS
        assert len(table) == sum(len(e.picks) for e in synthetic.catalog.events)
        assert set(table["phase"]) == {"P", "S"}
        assert len(events.pick_table(synthetic.catalog.events[0], phases=("S",))) == 6

    def test_pick_table_arrivals_and_errors(self):
        pick = ev.Pick(
            waveform_id=ev.WaveformStreamID("XX", "A", None, None),
            time=UTCDateTime(0),
            time_errors=ev.QuantityError(lower_uncertainty=0.1, upper_uncertainty=0.3),
        )
        skipped = [
            ev.Pick(),
            ev.Pick(waveform_id=ev.WaveformStreamID("XX", "B"), phase_hint="Lg"),
        ]
        arrival = ev.Arrival(pick_id=pick.resource_id, phase="Pn", time_weight=0.5)
        event = ev.Event(
            picks=[pick, *skipped], origins=[ev.Origin(arrivals=[arrival])]
        )
        table = events.pick_table(event)
        row = table.iloc[0]
        assert len(table) == 1 and row["phase"] == "P" and row["phase_hint"] == "Pn"
        assert row["uncertainty"] == pytest.approx(0.2) and row["time_weight"] == 0.5
        assert row["location"] == "" and row["channel"] == ""

    def test_reference_origin(self):
        assert events.reference_origin(ev.Event()) is None
        a, b = ev.Origin(), ev.Origin()
        assert events.reference_origin(ev.Event(origins=[a, b])) is b
        event = ev.Event(origins=[a, b], preferred_origin_id=a.resource_id)
        assert events.reference_origin(event) is a

    def test_results(self):
        origin = events.make_origin(
            "prog",
            time=UTCDateTime(0),
            latitude=1.0,
            longitude=2.0,
            depth_km=3.0,
            comments=["hello"],
            depth_type="from location",
        )
        assert origin.depth == 3000.0 and origin.comments[0].text == "hello"
        two = events.make_origin(
            "prog",
            time=UTCDateTime(0),
            latitude=0,
            longitude=0,
            depth_km=0,
            comments=["a", "b"],
        )
        assert [c.text for c in two.comments] == ["a", "b"]
        assert two.creation_info.version == aseis.__version__
        assert str(origin.method_id) == "smi:local/aseis/method/prog"
        assert origin.creation_info.author == "aseis/prog"
        assert events.creation_info("prog").author == "aseis/prog"
        assert str(events.new_id("prog", "pick")).startswith(
            "smi:local/aseis/prog/pick/"
        )
        assert str(origin.resource_id).startswith("smi:local/aseis/prog/origin")
        arrival = events.make_arrival(
            "prog",
            "smi:local/p",
            "P",
            time_residual=math.nan,
            distance=None,
            azimuth=1.0,
        )
        assert arrival.time_residual is None and arrival.azimuth == 1.0
        assert str(arrival.pick_id) == "smi:local/p"
        origin.arrivals.append(arrival)
        unused = events.make_arrival("prog", "smi:local/q", "S", time_weight=0.0)
        origin.arrivals.append(unused)
        quality = events.origin_quality(
            origin,
            {"smi:local/p": ("XX", "A"), "smi:local/q": ("XX", "B")},
            standard_error=0.1,
        )
        assert (quality.used_phase_count, quality.associated_phase_count) == (1, 2)
        assert (quality.used_station_count, quality.associated_station_count) == (1, 2)
        event = ev.Event()
        events.attach_origin(event, origin)
        assert event.preferred_origin() is origin
        other = events.make_origin(
            "prog", time=UTCDateTime(0), latitude=0, longitude=0, depth_km=0
        )
        events.attach_origin(event, other, preferred=False)
        assert event.preferred_origin() is origin and len(event.origins) == 2


class TestRelative:
    def test_station_codes(self):
        keys = [("XX", "ABC"), ("YY", "ABC"), ("XX", "LONGNAME"), ("ZZ", "Q")]
        codes = relative.station_codes(keys, 5)
        assert codes[("ZZ", "Q")] == "Q"
        assert codes[("XX", "ABC")] == "XXABC" and codes[("YY", "ABC")] == "YYABC"
        assert codes[("XX", "LONGNAME")] == "Z0001"
        assert len(set(codes.values())) == len(codes)
        crowded = relative.station_codes([("A", "S"), ("B", "S"), ("CC", "S")], 2)
        assert sorted(crowded.values()) == ["AS", "BS", "Z1"]

    def test_check_differential_times(self):
        dt = pd.DataFrame(
            {
                "event_id_1": [1],
                "event_id_2": [2],
                "network": ["XX"],
                "station": ["A"],
                "phase": ["pg"],
                "dt": [0.1],
                "weight": [1.0],
            }
        )
        out = relative.check_differential_times(dt)
        assert out["phase"].tolist() == ["P"] and out["event_id_1"].tolist() == ["1"]
        assert list(out.columns) == relative.DT_COLUMNS and out["cc"].isna().all()
        kept = relative.check_differential_times(dt.assign(cc=0.8))
        assert kept["cc"].tolist() == [0.8] and kept["weight"].tolist() == [1.0]
        with pytest.raises(ValueError, match="missing columns"):
            relative.check_differential_times(dt.drop(columns="dt"))
        with pytest.raises(ValueError, match="P or S"):
            relative.check_differential_times(dt.assign(phase="L"))

    def test_catalog_differential_times(self, synthetic):
        cat = synthetic.catalog
        dt = relative.catalog_differential_times(cat, max_separation_km=1000.0)
        assert list(dt.columns) == relative.DT_COLUMNS
        n_pairs = len(cat.events) * (len(cat.events) - 1) // 2
        assert len(dt) == n_pairs * 12
        row = dt.iloc[0]
        e1, e2 = cat.events[0], cat.events[1]
        t1 = next(p for p in e1.picks if p.waveform_id.station_code == row["station"])
        t2 = next(p for p in e2.picks if p.waveform_id.station_code == row["station"])
        expected = (t1.time - e1.preferred_origin().time) - (
            t2.time - e2.preferred_origin().time
        )
        assert row["dt"] == pytest.approx(expected, abs=1e-6)
        assert len(relative.catalog_differential_times(cat, 0.001)) == 0
        assert len(relative.catalog_differential_times(cat, 1000.0, min_links=100)) == 0
        no_origin = cat.copy()
        no_origin.events[0].origins = []
        no_origin.events[0].preferred_origin_id = None
        fewer = relative.catalog_differential_times(no_origin, 1000.0)
        assert len(fewer) == (n_pairs - (len(cat.events) - 1)) * 12
        one = relative.catalog_differential_times(cat.events[0], 1000.0)
        assert list(one.columns) == list(relative.DT_COLUMNS) and len(one) == 0

    def test_catalog_differential_times_brute_force(self):
        from aseis.testing import make_synthetic_dataset

        cat = make_synthetic_dataset(n_events=8, n_stations=5, seed=7).catalog
        e = cat.events
        # Arrival weights, a repeated pick (the first one counts) and an
        # event without a reference origin.
        e[1].origins[0].arrivals = [
            ev.Arrival(pick_id=p.resource_id, phase=p.phase_hint, time_weight=0.5)
            for p in e[1].picks
        ]
        e[1].preferred_origin_id = e[1].origins[0].resource_id
        dup = e[2].picks[0].copy()
        dup.resource_id = ev.ResourceIdentifier("smi:local/dup")
        dup.time += 5.0
        e[2].picks.append(dup)
        e[3].origins, e[3].preferred_origin_id = [], None
        got = relative.catalog_differential_times(cat, max_separation_km=15.0)
        assert len(got) and got["cc"].isna().all()
        assert set(got["weight"]) == {1.0, 0.75}
        expected = _brute_force_dt(cat, 15.0)
        assert len(got) == len(expected)
        cols = ["event_id_1", "event_id_2", "network", "station", "phase"]
        assert got[cols].values.tolist() == [list(r[:5]) for r in expected]
        np.testing.assert_allclose(got["dt"], [r[5] for r in expected], atol=1e-6)
        np.testing.assert_allclose(got["weight"], [r[6] for r in expected])

    def test_numbers_and_distance(self, synthetic):
        cat = synthetic.catalog
        numbers = relative.event_numbers(cat)
        assert list(numbers.values()) == list(range(1, len(cat.events) + 1))
        coords = {s.code: (s.latitude, s.longitude) for s in synthetic.inventory[0]}
        far = relative.max_station_distance(cat, coords)
        assert 0 < far < 200
        empty = cat.copy()
        for e in empty:
            e.origins = []
            e.preferred_origin_id = None
        assert relative.max_station_distance(empty, coords) == 0.0


class TestVelocity:
    def test_model(self):
        m = VelocityModel.from_vp_vs_ratio([0, 5], [5.0, 6.0], 1.75, name="m")
        assert len(m) == 2 and m.vp_vs == pytest.approx([1.75, 1.75])
        assert VelocityModel.from_dataframe(m.to_dataframe()).vs == pytest.approx(m.vs)
        depth, vel = m.nodes(10.0, "S")
        assert depth.tolist() == [0, 5, 5, 10] and vel[0] == pytest.approx(5 / 1.75)
        assert m.velocity_at([-1.0, 0.0, 4.9, 5.0, 100.0]).tolist() == [5, 5, 5, 6, 6]
        with pytest.raises(ValueError, match="bottom"):
            m.nodes(5.0)
        with pytest.raises(ValueError, match="missing columns"):
            VelocityModel.from_dataframe(pd.DataFrame({"depth": [0]}))

    @pytest.mark.parametrize(
        "depth, vp, vs, match",
        [
            ([], [], [], "non-empty"),
            ([0, 1], [5], [3], "equally long"),
            ([1, 0], [5, 6], [3, 3], "increasing"),
            ([0], [-5], [3], "positive"),
            ([0], [5], [6], "smaller"),
            ([0, np.inf], [5, 6], [3, 3], "finite"),
        ],
    )
    def test_validation(self, depth, vp, vs, match):
        with pytest.raises(ValueError, match=match):
            VelocityModel(depth, vp, vs)


class TestTravelTime:
    model = VelocityModel([0.0, 10.0], [5.0, 8.0], [3.0, 4.6])

    def test_direct_and_vertical(self):
        t, takeoff = traveltime.first_arrival(self.model, 5.0, 0.0)
        assert t == pytest.approx(1.0) and takeoff == 180.0
        t, takeoff = traveltime.first_arrival(self.model, 5.0, 5.0)
        assert t == pytest.approx(math.hypot(5, 5) / 5.0, rel=1e-6)
        assert takeoff == pytest.approx(135.0, abs=1e-4)
        t, takeoff = traveltime.first_arrival(self.model, 0.0, 10.0, "S")
        assert t == pytest.approx(10 / 3.0) and takeoff == 90.0

    def test_head_wave(self):
        t, takeoff = traveltime.first_arrival(self.model, 5.0, 200.0)
        # Head wave along the 8 km/s half-space: faster than the direct wave.
        assert t < 200.0 / 5.0
        assert takeoff == pytest.approx(math.degrees(math.asin(5.0 / 8.0)))

    def test_errors(self):
        with pytest.raises(ValueError, match="inside the model"):
            traveltime.first_arrival(self.model, -1.0, 1.0)
        with pytest.raises(ValueError, match="above the receiver"):
            traveltime.first_arrival(self.model, 1.0, 1.0, receiver_depth=2.0)

    def test_slow_layer_below_has_no_head_wave(self):
        slow = VelocityModel([0.0, 10.0], [6.0, 5.0], [3.5, 3.0])
        t, _ = traveltime.first_arrival(slow, 2.0, 100.0)
        assert t == pytest.approx(math.hypot(100.0, 2.0) / 6.0, rel=1e-6)


class TestPrograms:
    def test_lookup(self, tmp_path, monkeypatch):
        exe = tmp_path / "growclust"
        exe.write_text("#!/bin/sh\necho out; echo err >&2; exit ${1:-0}\n")
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
        monkeypatch.setenv(programs.BIN_DIR_ENV, str(tmp_path))
        assert programs.bin_dirs()[0] == tmp_path
        assert programs.program_path("growclust") == exe
        assert programs.available_programs()["growclust"] == exe
        proc = programs.run_program("growclust", cwd=tmp_path)
        assert proc.stdout.strip() == "out"
        with pytest.raises(programs.ProgramError, match="exit code 3") as info:
            programs.run_program("growclust", ["3"], cwd=tmp_path)
        assert info.value.returncode == 3 and "err" in str(info.value)
        assert (
            programs.run_program(
                "growclust", ["3"], cwd=tmp_path, check=False
            ).returncode
            == 3
        )

    def test_missing(self, tmp_path, monkeypatch):
        monkeypatch.setenv(programs.BIN_DIR_ENV, str(tmp_path))
        with pytest.raises(programs.ProgramNotFoundError, match="not bundled"):
            programs.program_path("hypoDD")
        with pytest.raises(programs.ProgramNotFoundError, match="was not found"):
            programs.program_path("hash_aseis")
        assert programs.package_bin_dir().name == "bin"

    def test_executable_name(self, monkeypatch):
        assert programs._executable_name("x") == ("x.exe" if os.name == "nt" else "x")


class TestFortran:
    def test_fields(self):
        assert fortran.implied(1.25, 5, 2) == "  125"
        assert fortran.implied(None, 3, 1) == "   "
        assert fortran.implied(math.nan, 3, 1) == "   "
        with pytest.raises(ValueError, match="does not fit"):
            fortran.implied(1000.0, 3, 1)
        line = "  125 1.5   abc  xy"
        assert fortran.read_field(line, 1, 5, 2) == 1.25
        assert fortran.read_field(line, 6, 9) == 1.5
        assert math.isnan(fortran.read_field(line, 10, 11))
        assert math.isnan(fortran.read_field(line, 12, 14))
        assert fortran.read_text(line, 17, 19) == "xy"


class TestWorkdir:
    def test_temporary_and_kept(self, tmp_path):
        with workdir.working_directory() as tmp:
            assert tmp.is_dir()
        assert not tmp.exists()
        kept = tmp_path / "a" / "b"
        with workdir.working_directory(kept) as path:
            assert path == kept and kept.is_dir()
        assert kept.is_dir()


def _brute_force_dt(cat, max_km):
    """The old pair loop, with the documented hypocentre distance."""
    from aseis.core import geo

    located = []
    for e in cat.events:
        o = events.reference_origin(e)
        if o is not None and o.latitude is not None and o.time is not None:
            located.append((e, o))
    rows = []
    for (e1, o1), (e2, o2) in itertools.combinations(located, 2):
        a, b = geo.ecef_km(
            [o1.latitude, o2.latitude],
            [o1.longitude, o2.longitude],
            [(o1.depth or 0) / 1000, (o2.depth or 0) / 1000],
        )
        if np.linalg.norm(a - b) > max_km:
            continue
        t1, t2 = _travel(e1, o1), _travel(e2, o2)
        for key in sorted(t1.keys() & t2.keys()):
            (s1, w1), (s2, w2) = t1[key], t2[key]
            rows.append(
                (str(e1.resource_id), str(e2.resource_id), *key, s1 - s2, (w1 + w2) / 2)
            )
    return rows


def _travel(event, origin):
    weights = {str(a.pick_id): a.time_weight for a in origin.arrivals}
    out = {}
    for p in event.picks:
        key = (
            p.waveform_id.network_code,
            p.waveform_id.station_code,
            p.phase_hint[0].upper(),
        )
        w = weights.get(str(p.resource_id))
        out.setdefault(key, (p.time - origin.time, 1.0 if w is None else w))
    return out
