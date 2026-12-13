"""Tests of the event tables and their conversions."""

from __future__ import annotations

import copy
import hashlib
import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from _rich import lost_fields, rich_catalog
from obsplus.events import schema as sc
from obspy import UTCDateTime
from obspy.core import event as ev

import aseis
from aseis.core import _objects, schema
from aseis.core import tables as T
from aseis.core import warnings as aw

T0 = UTCDateTime("2024-05-01T12:00:00.123456789")


class _Distinct:
    """Distinct floats and ids, so that no two columns share a value."""

    def __init__(self, k):
        self.n = itertools.count(1000 * k + 3)

    def f(self) -> float:
        return next(self.n) + 0.125

    def i(self) -> int:
        return next(self.n)

    def rid(self, kind) -> ev.ResourceIdentifier:
        return ev.ResourceIdentifier(f"smi:local/{kind}/{next(self.n)}")

    def err(self) -> ev.QuantityError:
        return ev.QuantityError(
            uncertainty=self.f(),
            lower_uncertainty=self.f(),
            upper_uncertainty=self.f(),
            confidence_level=self.f(),
        )


def _ci(d, k):
    return ev.CreationInfo(
        author=f"author{k}",
        author_uri=d.rid("author"),
        agency_id=f"XX{k}",
        agency_uri=d.rid("agency"),
        creation_time=T0 + k,
        version=f"v{k}",
    )


def _comments(k):
    return [ev.Comment(text=f"note {k}"), ev.Comment(text="second")]


def full_event(k: int) -> ev.Event:
    """
    An ObsPy event with a value in every column of every table, the values
    of a row all distinct, so that a swapped or misread column fails.
    """
    d = _Distinct(k)
    rid = f"smi:local/test/event/{k}"
    picks, arrivals, amplitudes = [], [], []
    for j, (phase, pol) in enumerate((("P", "positive"), ("S", "negative"))):
        pick = ev.Pick(
            resource_id=ev.ResourceIdentifier(f"{rid}/pick/{j}"),
            time=T0 + 10 * k + j + 0.5,
            time_errors=d.err(),
            waveform_id=ev.WaveformStreamID(
                "XX", f"S{j}", "00", "HHZ", resource_uri=d.rid("waveform")
            ),
            filter_id=d.rid("filter"),
            method_id=d.rid("picker"),
            horizontal_slowness=d.f(),
            horizontal_slowness_errors=d.err(),
            backazimuth=d.f(),
            backazimuth_errors=d.err(),
            slowness_method_id=d.rid("slowness"),
            onset="impulsive",
            phase_hint=phase,
            polarity=pol,
            evaluation_mode="manual",
            evaluation_status="confirmed",
            creation_info=_ci(d, j),
            comments=_comments(j),
        )
        picks.append(pick)
        arrivals.append(
            ev.Arrival(
                resource_id=ev.ResourceIdentifier(f"{rid}/arrival/{j}"),
                pick_id=pick.resource_id,
                phase=phase,
                time_correction=d.f(),
                azimuth=d.f(),
                distance=d.f(),
                takeoff_angle=d.f(),
                takeoff_angle_errors=d.err(),
                time_residual=d.f(),
                horizontal_slowness_residual=d.f(),
                backazimuth_residual=d.f(),
                time_weight=0.0 if j else 1.0,
                horizontal_slowness_weight=d.f(),
                backazimuth_weight=d.f(),
                earth_model_id=d.rid("model"),
                creation_info=_ci(d, j),
                comments=_comments(j),
            )
        )
        amplitudes.append(
            ev.Amplitude(
                resource_id=ev.ResourceIdentifier(f"{rid}/amplitude/{j}"),
                generic_amplitude=d.f(),
                generic_amplitude_errors=d.err(),
                type="A",
                category="point",
                unit="m",
                method_id=d.rid("amp"),
                period=d.f(),
                period_errors=d.err(),
                snr=d.f(),
                time_window=ev.TimeWindow(begin=d.f(), end=d.f(), reference=T0 + j),
                pick_id=pick.resource_id,
                waveform_id=ev.WaveformStreamID(
                    "XX", f"S{j}", "10", "HHE", resource_uri=d.rid("waveform")
                ),
                filter_id=d.rid("wa"),
                scaling_time=T0 + 2,
                scaling_time_errors=d.err(),
                magnitude_hint="ML",
                evaluation_mode="automatic",
                evaluation_status="preliminary",
                creation_info=_ci(d, j),
                comments=_comments(j),
            )
        )
    origins = [
        ev.Origin(
            resource_id=ev.ResourceIdentifier(f"{rid}/origin/{j}"),
            time=T0 + 10 * k,
            time_errors=d.err(),
            latitude=40.0 + k + 0.01 * j,
            latitude_errors=d.err(),
            longitude=-120.0 - j,
            longitude_errors=d.err(),
            depth=d.f(),
            depth_errors=d.err(),
            depth_type="from location",
            time_fixed=bool(j),
            epicenter_fixed=False,
            reference_system_id=d.rid("reference"),
            method_id=d.rid("locator"),
            earth_model_id=d.rid("model"),
            quality=ev.OriginQuality(
                associated_phase_count=d.i(),
                used_phase_count=d.i(),
                associated_station_count=d.i(),
                used_station_count=d.i(),
                depth_phase_count=d.i(),
                standard_error=d.f(),
                azimuthal_gap=d.f(),
                secondary_azimuthal_gap=d.f(),
                ground_truth_level="GT5",
                minimum_distance=d.f(),
                maximum_distance=d.f(),
                median_distance=d.f(),
            ),
            origin_type="hypocenter",
            origin_uncertainty=ev.OriginUncertainty(
                horizontal_uncertainty=d.f(),
                min_horizontal_uncertainty=d.f(),
                max_horizontal_uncertainty=d.f(),
                azimuth_max_horizontal_uncertainty=d.f(),
                preferred_description="uncertainty ellipse",
                confidence_level=d.f(),
                confidence_ellipsoid=ev.ConfidenceEllipsoid(
                    semi_major_axis_length=d.f(),
                    semi_minor_axis_length=d.f(),
                    semi_intermediate_axis_length=d.f(),
                    major_axis_plunge=d.f(),
                    major_axis_azimuth=d.f(),
                    major_axis_rotation=d.f(),
                ),
            ),
            region="Somewhere",
            evaluation_mode="manual",
            evaluation_status="reviewed",
            creation_info=_ci(d, j),
            comments=_comments(j),
            composite_times=[ev.CompositeTime(year=2000 + j, second=d.f())],
            arrivals=arrivals if j == 0 else [],
        )
        for j in range(2)
    ]
    mechanism = ev.FocalMechanism(
        resource_id=ev.ResourceIdentifier(f"{rid}/fm"),
        triggering_origin_id=origins[0].resource_id,
        nodal_planes=ev.NodalPlanes(
            nodal_plane_1=ev.NodalPlane(strike=d.f(), dip=d.f(), rake=d.f()),
            nodal_plane_2=ev.NodalPlane(strike=d.f(), dip=d.f(), rake=d.f()),
            preferred_plane=1,
        ),
        principal_axes=ev.PrincipalAxes(
            t_axis=ev.Axis(azimuth=d.f(), plunge=d.f(), length=d.f()),
            p_axis=ev.Axis(azimuth=d.f(), plunge=d.f(), length=d.f()),
            n_axis=ev.Axis(azimuth=d.f(), plunge=d.f(), length=d.f()),
        ),
        azimuthal_gap=d.f(),
        station_polarity_count=d.i(),
        misfit=d.f(),
        station_distribution_ratio=d.f(),
        method_id=d.rid("hash"),
        evaluation_mode="automatic",
        evaluation_status="final",
        moment_tensor=ev.MomentTensor(
            resource_id=d.rid("mt"), scalar_moment=d.f(), double_couple=d.f()
        ),
        waveform_id=[ev.WaveformStreamID("XX", "S0", "", "HHZ")],
        creation_info=_ci(d, 0),
        comments=_comments(0),
    )
    magnitude = ev.Magnitude(
        resource_id=ev.ResourceIdentifier(f"{rid}/magnitude"),
        mag=d.f(),
        mag_errors=d.err(),
        magnitude_type="ML",
        origin_id=origins[0].resource_id,
        method_id=d.rid("ml"),
        station_count=d.i(),
        azimuthal_gap=d.f(),
        evaluation_mode="manual",
        evaluation_status="final",
        station_magnitude_contributions=[
            ev.StationMagnitudeContribution(
                station_magnitude_id=d.rid("sm"), residual=d.f(), weight=d.f()
            )
        ],
        creation_info=_ci(d, 0),
        comments=_comments(0),
    )
    return ev.Event(
        resource_id=ev.ResourceIdentifier(rid),
        event_type="earthquake",
        event_type_certainty="known",
        event_descriptions=[
            ev.EventDescription(text=f"event {k}", type="region name"),
            ev.EventDescription(text="near town", type="nearest cities"),
        ],
        station_magnitudes=[
            ev.StationMagnitude(
                resource_id=d.rid("sm"), mag=d.f(), station_magnitude_type="ML"
            )
        ],
        creation_info=_ci(d, k),
        comments=_comments(k),
        picks=picks,
        amplitudes=amplitudes,
        origins=origins,
        magnitudes=[magnitude],
        focal_mechanisms=[mechanism],
        preferred_origin_id=origins[0].resource_id,
        preferred_magnitude_id=magnitude.resource_id,
        preferred_focal_mechanism_id=mechanism.resource_id,
    )


@pytest.fixture(scope="module")
def full():
    return ev.Catalog(events=[full_event(k) for k in range(3)])


@pytest.fixture(scope="module")
def full_tables(full):
    return T.to_tables(full)


def assert_tables_equal(a, b, ignore=(), by_event=False):
    for name in schema.TABLES:
        x, y = getattr(a, name), getattr(b, name)
        if by_event:  # objects hold the rows of each event together
            x, y = (
                df.sort_values("event_id", kind="stable").reset_index(drop=True)
                for df in (x, y)
            )
        cols = [c for c in x.columns if (name, c) not in ignore and c not in ignore]
        pd.testing.assert_frame_equal(x[cols], y[cols], check_exact=True)


class TestSchema:
    def test_tables_follow_schemas(self, full_tables):
        for name, df in full_tables.as_dict().items():
            assert list(df.columns) == list(schema.SCHEMAS[name])
            for col, kind in schema.SCHEMAS[name].items():
                dtype = df[col].dtype
                expected = {
                    "str": "str",
                    "float": "float64",
                    "time": "datetime64[ns]",
                    "bool": "bool",
                    "optional_bool": "boolean",
                    "comments": "object",
                    "objects": "object",
                }[kind]
                assert str(dtype) == expected, (name, col, dtype)

    def test_every_column_has_values(self, full_tables):
        """The fixture fills every column, so the fidelity tests cover all."""
        for name, df in full_tables.as_dict().items():
            for col, kind in schema.SCHEMAS[name].items():
                values = df[col]
                if kind == "str":
                    assert (values != "").any(), (name, col)
                elif kind in ("comments", "objects"):
                    assert values.map(len).gt(0).any(), (name, col)
                elif kind != "bool":
                    assert values.notna().any(), (name, col)

    def test_empty_table(self):
        df = schema.empty_table("picks")
        assert len(df) == 0 and list(df.columns) == list(schema.PICK_SCHEMA)

    def test_enums_from_obsplus(self):
        assert "positive" in schema.ENUMS["polarity"]
        assert "manual" in schema.ENUMS["evaluation_mode"]


class TestRoundTrip:
    def test_obspy_values(self, full_tables):
        t = full_tables
        assert len(t.events) == 3 and len(t.picks) == 6 and len(t.arrivals) == 6
        pick = t.picks.iloc[0]
        assert pick["time"].value == (T0 + 0.5).ns
        assert pick["network"] == "XX" and pick["location"] == "00"
        assert pick["comments"] == ("note 0", "second")
        origin = t.origins.iloc[0]
        assert origin["preferred"] and not t.origins.iloc[1]["preferred"]
        source = full_event(0).origins[0]
        assert origin["standard_error"] == source.quality.standard_error
        assert origin["used_phase_count"] == source.quality.used_phase_count
        assert origin["depth_confidence_level"] == source.depth_errors.confidence_level
        assert t.origins["time_fixed"].tolist() == [False, True] * 3
        assert t.arrivals["origin_id"].iloc[0] == origin["resource_id"]

    @pytest.mark.parametrize("output", ["pydantic", "obspy"])
    def test_round_trip_every_column(self, full_tables, output):
        obj = T.from_tables(full_tables, output)
        back = T.to_tables(obj)
        # Python datetimes hold microseconds; ObsPy outputs are ns-exact.
        tolerance = 500 if output == "pydantic" else 0
        times = [c for c, k in schema.PICK_SCHEMA.items() if k == "time"]
        assert_tables_equal(full_tables, back, ignore=times)
        for name in schema.TABLES:
            for col, kind in schema.SCHEMAS[name].items():
                if kind == "time":
                    a = getattr(full_tables, name)[col].to_numpy()
                    b = getattr(back, name)[col].to_numpy()
                    assert np.all(np.abs((a - b).astype(np.int64)) <= tolerance)

    def test_obspy_build_equals_pydantic_to_obspy(self, full_tables):
        direct = T.from_tables(full_tables, "obspy")
        via = T.from_tables(full_tables, "pydantic").to_obspy()
        for a, b in zip(direct.events, via.events, strict=True):
            assert a.picks == b.picks
            assert a.origins == b.origins
            assert a.focal_mechanisms == b.focal_mechanisms
            assert a.magnitudes == b.magnitudes
            assert a.amplitudes == b.amplitudes

    def test_pydantic_output_validates(self, full_tables):
        cat = T.from_tables(full_tables)
        dumped = cat.model_dump()
        assert sc.Catalog.model_validate(dumped).model_dump() == dumped

    def test_obspy_arrival_finds_pick(self, full_tables):
        cat = T.from_tables(full_tables, "obspy")
        event = cat.events[0]
        arrival = event.preferred_origin().arrivals[0]
        assert arrival.pick_id.get_referred_object() is event.picks[0]

    def test_from_obspy_catalog_matches_quakeml(self, full, tmp_path):
        path = tmp_path / "cat.xml"
        full.write(str(path), "QUAKEML")
        from obspy import read_events

        # ObsPy's writer gives station magnitudes without an origin the
        # originID "None", and its reader leaves the empty errors of
        # composite times None.
        assert_tables_equal(
            T.to_tables(full),
            T.to_tables(read_events(str(path))),
            ignore={"station_magnitudes", "composite_times"},
        )

    def test_single_event(self, full):
        t = T.to_tables(full.events[1])
        assert t.events["event_id"].tolist() == [str(full.events[1].resource_id)]

    def test_tables_output(self, full_tables):
        assert T.from_tables(full_tables, "tables") is full_tables

    def test_example_catalog(self, example_catalog):
        t = T.to_tables(example_catalog)
        assert len(t.events) == 3 and len(t.magnitudes) == 3
        back = T.to_tables(T.from_tables(t))
        assert_tables_equal(t, back)

    def test_empty_catalog(self):
        t = T.to_tables(ev.Catalog())
        assert all(len(df) == 0 for df in t.as_dict().values())
        assert len(T.from_tables(t).events) == 0
        assert len(T.from_tables(t, "obspy").events) == 0

    def test_missing_values(self):
        event = ev.Event(picks=[ev.Pick()], origins=[ev.Origin()])
        t = T.to_tables(event)
        assert t.picks["network"].iloc[0] == "" and pd.isna(t.picks["time"].iloc[0])
        assert np.isnan(t.origins["latitude"].iloc[0])
        assert pd.isna(t.origins["time_fixed"].iloc[0])
        back = T.from_tables(t, "obspy").events[0]
        assert back.picks[0].waveform_id is None
        assert back.origins[0].quality is None and back.origins[0].time is None

    def test_nanoseconds_kept_from_obspy(self):
        pick = ev.Pick(time=UTCDateTime(ns=1_700_000_000_123_456_789))
        t = T.to_tables(ev.Event(picks=[pick]))
        assert t.picks["time"].iloc[0].value == 1_700_000_000_123_456_789


class TestMappingInput:
    def test_derives_events_and_ids(self):
        picks = pd.DataFrame(
            {
                "event_id": ["e1", "e1", "e2"],
                "time": ["2024-01-01T00:00:01", "2024-01-01T00:00:02", None],
                "station": ["A", "B", "A"],
                "phase_hint": ["P", "S", None],
                "polarity": ["positive", None, np.nan],
                "extra": [1, 2, 3],
            }
        )
        t = T.to_tables({"picks": picks})
        assert t.events["event_id"].tolist() == ["e1", "e2"]
        assert "extra" not in t.picks
        assert t.picks["resource_id"].str.startswith("smi:local/aseis/pick/").all()
        assert t.picks["polarity"].tolist() == ["positive", "", ""]
        assert pd.isna(t.picks["time"].iloc[2])

    def test_events_to_df_summary(self):
        events = pd.DataFrame(
            {
                "event_id": ["e1", "e2"],
                "time": pd.to_datetime(["2024-01-01", "2024-01-02"]),
                "latitude": [1.0, 2.0],
                "longitude": [3.0, 4.0],
                "depth": [1000.0, 2000.0],
                "vertical_uncertainty": [10.0, 20.0],
                "magnitude": [1.5, np.nan],
                "magnitude_type": ["ML", ""],
            }
        )
        t = T.to_tables({"events": events})
        assert t.origins["preferred"].all()
        assert t.origins["depth_uncertainty"].tolist() == [10.0, 20.0]
        assert (
            t.events["preferred_origin_id"].tolist()
            == t.origins["resource_id"].tolist()
        )
        assert t.magnitudes["mag"].tolist() == [1.5]
        assert t.events["preferred_magnitude_id"].tolist()[1] == ""
        assert t.origins["time"].dtype == "datetime64[ns]"

    def test_obsplus_frames(self, full):
        import obsplus

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            frames = {
                "events": obsplus.events_to_df(full),
                "picks": obsplus.picks_to_df(full),
            }
        t = T.to_tables(frames)
        assert len(t.picks) == 6 and len(t.origins) == 3
        mine = T.to_tables(full).picks
        np.testing.assert_array_equal(
            t.picks.sort_values("resource_id")["time"].to_numpy(),
            mine.sort_values("resource_id")["time"].to_numpy(),
        )

    def test_arrivals_take_event_of_origin(self, full_tables):
        arrivals = full_tables.arrivals.drop(columns="event_id")
        t = T.to_tables({"origins": full_tables.origins, "arrivals": arrivals})
        assert (
            t.arrivals["event_id"].tolist() == full_tables.arrivals["event_id"].tolist()
        )

    def test_bad_enum(self):
        with pytest.raises(ValueError, match="polarity"):
            T.to_tables(
                {"picks": pd.DataFrame({"event_id": ["e"], "polarity": ["up"]})}
            )

    def test_bad_float(self):
        with pytest.raises(ValueError, match=r"picks\.backazimuth"):
            T.to_tables(
                {"picks": pd.DataFrame({"event_id": ["e"], "backazimuth": ["x"]})}
            )

    def test_constructor_normalizes(self):
        t = T.EventTables(picks=pd.DataFrame({"event_id": ["e"], "time": [0.0]}))
        assert t.events["event_id"].tolist() == ["e"]
        assert list(t.picks.columns) == list(schema.PICK_SCHEMA)

    def test_missing_objects(self):
        events = pd.DataFrame(
            {"event_id": ["a", "b"], "station_magnitudes": [None, np.nan]}
        )
        out = T.to_tables({"events": events}).events["station_magnitudes"]
        assert out.tolist() == [(), ()]

    def test_unknown_table(self):
        with pytest.raises(TypeError, match="unknown tables"):
            T.to_tables({"stations": pd.DataFrame()})

    def test_not_a_frame(self):
        with pytest.raises(TypeError, match="DataFrame"):
            T.to_tables({"picks": [1, 2]})

    def test_rows_without_event(self):
        with pytest.raises(ValueError, match="without an event_id"):
            T.to_tables({"picks": pd.DataFrame({"time": [0.0]})})

    def test_duplicate_ids(self):
        picks = pd.DataFrame({"event_id": ["e", "e"], "resource_id": ["p", "p"]})
        with pytest.raises(ValueError, match=r"ambiguous: events \['e'\], ids \['p'\]"):
            T.to_tables({"picks": picks})
        with pytest.raises(ValueError, match="repeated event ids"):
            T.to_tables({"events": pd.DataFrame({"event_id": ["e", "e"]})})
        # Across events an id may repeat (picks shared by events).
        shared = pd.DataFrame({"event_id": ["e", "f"], "resource_id": ["p", "p"]})
        assert len(T.to_tables({"picks": shared}).picks) == 2

    def test_arrival_links(self, full_tables):
        arrivals = full_tables.arrivals.assign(origin_id="nope")
        with pytest.raises(
            ValueError, match=r"not origins of their event: origins \['nope'\]"
        ):
            T.to_tables({"origins": full_tables.origins, "arrivals": arrivals})
        arrivals = full_tables.arrivals.assign(event_id="other")
        with pytest.raises(ValueError, match=r"in events \['other'\]"):
            T.to_tables({"origins": full_tables.origins, "arrivals": arrivals})

    def test_comments_and_bools(self):
        events = pd.DataFrame(
            {"event_id": ["a", "b", "c"], "comments": ["x", None, ["y", "z"]]}
        )
        origins = pd.DataFrame(
            {
                "event_id": ["a", "b"],
                "time_fixed": [True, None],
                "preferred": [None, True],
            }
        )
        t = T.to_tables({"events": events, "origins": origins})
        assert t.events["comments"].tolist() == [("x",), (), ("y", "z")]
        assert t.origins["time_fixed"].tolist()[0] is True
        assert pd.isna(t.origins["time_fixed"].iloc[1])
        # The events table decides what is preferred.
        assert not t.origins["preferred"].any()

    def test_repr_and_copy(self, full_tables):
        assert "picks=6" in repr(full_tables)
        c = full_tables.copy()
        assert c is not full_tables and c.picks is full_tables.picks

    def test_bad_input(self):
        with pytest.raises(TypeError, match="expected an ObsPy"):
            T.to_tables(42)


class TestOutput:
    def test_check_output(self, full):
        assert T.check_output(None) == T.DEFAULT_OUTPUT == "pydantic"
        with pytest.raises(ValueError, match="output must be one of"):
            T.check_output("json")
        with pytest.raises(ValueError, match="inplace=True"):
            T.check_output("pydantic", source=full, inplace=True)
        with pytest.raises(ValueError, match="inplace=True"):
            T.check_output("tables", source={}, inplace=True)
        assert T.check_output("obspy", source=full, inplace=True) == "obspy"

    def test_object_kind(self, full, full_tables):
        assert T.object_kind(full) == "obspy"
        assert T.object_kind(T.from_tables(full_tables)) == "pydantic"
        assert T.object_kind(full_tables) == "tables"


def _results(t: T.EventTables):
    """A new origin per event (with an arrival) and a new magnitude for one."""
    ids = t.events["event_id"].tolist()
    origins = T.new_rows(
        "origins",
        "test",
        event_id=ids,
        time=np.full(len(ids), np.datetime64("2024-05-01T12:00:05", "ns")),
        latitude=np.arange(len(ids), dtype=float),
        longitude=0.0,
        depth=1000.0,
    )
    first_picks = t.picks.drop_duplicates("event_id").set_index("event_id")
    arrivals = T.new_rows(
        "arrivals",
        "test",
        event_id=ids,
        origin_id=origins["resource_id"].to_numpy(),
        pick_id=first_picks.loc[ids, "resource_id"].to_numpy(),
        phase="P",
        time_residual=0.25,
    )
    magnitudes = T.new_rows(
        "magnitudes", "test", event_id=ids[:1], mag=[3.0], preferred=[False]
    )
    return {"origins": origins, "arrivals": arrivals, "magnitudes": magnitudes}


class TestResults:
    def test_new_rows(self):
        rows = T.new_rows("origins", "prog", event_id=["a", "b"], latitude=[1.0, 2.0])
        assert rows["method_id"].tolist() == ["smi:local/aseis/method/prog"] * 2
        assert rows["author"].tolist() == ["aseis/prog"] * 2
        assert rows["resource_id"].str.startswith("smi:local/aseis/prog/origin/").all()
        assert rows["creation_time"].notna().all()
        with pytest.raises(ValueError, match="different lengths"):
            T.new_rows("origins", "p", event_id=["a"], latitude=[1.0, 2.0])
        assert rows["version"].tolist() == [aseis.__version__] * 2
        with pytest.raises(ValueError, match="no columns"):
            T.new_rows("origins", "p", event_id=["a"], bogus=[1])
        with pytest.raises(ValueError, match="no columns"):
            T.new_rows("events", "p", event_id=["a"], event_type=["earthquake"])
        notes = T.new_rows("events", "p", event_id=["a"], comments=[("x",)])
        assert list(notes.columns) == ["event_id", "comments"]

    def test_new_rows_take_arrow_strings_without_copy(self):
        import pyarrow as pa

        ids = pa.array(["a", "b"], pa.large_string())
        rows = T.new_rows("picks", "p", event_id=ids, phase_hint=pa.array(["P", "S"]))
        storage = rows["event_id"].array._pa_array.chunk(0)
        assert storage.buffers()[2].address == ids.buffers()[2].address
        assert rows["phase_hint"].tolist() == ["P", "S"]
        assert len(T.new_rows("picks", "p", event_id="a")) == 1

    def test_attach(self, full_tables):
        results = _results(full_tables)
        out = T.attach(full_tables, results)
        assert out is not full_tables and out.picks is full_tables.picks
        assert len(out.origins) == len(full_tables.origins) + 3
        new = results["origins"]["resource_id"].tolist()
        assert out.events["preferred_origin_id"].tolist() == new
        assert out.origins.loc[out.origins["preferred"], "resource_id"].tolist() == new
        # preferred=False keeps the old preferred magnitude.
        assert (
            out.events["preferred_magnitude_id"].tolist()
            == full_tables.events["preferred_magnitude_id"].tolist()
        )
        # The input is unchanged.
        assert len(full_tables.origins) == 6

    def test_attach_inplace(self, full_tables):
        t = full_tables.copy()
        out = T.attach(t, _results(t), inplace=True)
        assert out is t and len(t.origins) == 9

    def test_attach_errors(self, full_tables):
        with pytest.raises(ValueError, match="unknown tables"):
            T.attach(full_tables, {"stations": pd.DataFrame()})
        with pytest.raises(ValueError, match="only event_id and comments"):
            T.attach(full_tables, {"events": pd.DataFrame({"event_type": ["x"]})})
        bad = T.new_rows("origins", "p", event_id=["nope"])
        with pytest.raises(ValueError, match="unknown events"):
            T.attach(full_tables, {"origins": bad})

    def test_attach_empty(self, full_tables):
        out = T.attach(
            full_tables, {"origins": T.new_rows("origins", "p", event_id=[])}
        )
        assert_tables_equal(out, full_tables)

    @pytest.mark.parametrize("output", ["pydantic", "obspy", "tables"])
    def test_output_results_from_obspy(self, full, full_tables, output):
        results = _results(full_tables)
        out = T.output_results(full, full_tables, results, output=output)
        t = T.to_tables(out)
        expected = T.attach(full_tables, results)
        ignore = {"creation_time", "time", "scaling_time", "reference"}
        assert_tables_equal(t, expected, ignore=ignore, by_event=output != "tables")
        if output == "obspy":
            # Attached to copies of the input events: unchanged objects are shared.
            assert out.events[0] is not full.events[0]
            assert out.events[0].picks[0] is full.events[0].picks[0]
            assert len(full.events[0].origins) == 2
            new_origin = out.events[0].preferred_origin()
            assert new_origin.arrivals[0].pick_id.get_referred_object() is not None

    def test_output_results_pydantic_attach(self, full_tables):
        source = T.from_tables(full_tables)
        results = _results(full_tables)
        out = T.output_results(source, full_tables, results)
        assert out.events[0].picks[0] is source.events[0].picks[0]
        assert len(source.events[0].origins) == 2 and len(out.events[0].origins) == 3
        assert (
            out.events[0].preferred_origin_id.id == results["origins"]["resource_id"][0]
        )
        # Only events with results are copied.
        partial = {k: v.iloc[:1] for k, v in results.items() if k != "magnitudes"}
        out = T.output_results(source, full_tables, partial)
        assert out.events[1] is source.events[1]

    def test_output_results_inplace(self, full_tables):
        source = T.from_tables(full_tables)
        out = T.output_results(
            source, full_tables, _results(full_tables), output="pydantic", inplace=True
        )
        assert out is source and len(source.events[0].origins) == 3
        cat = T.from_tables(full_tables, "obspy")
        out = T.output_results(
            cat, T.to_tables(cat), _results(full_tables), output="obspy", inplace=True
        )
        assert out is cat and len(cat.events[0].origins) == 3
        assert str(cat.events[0].preferred_origin_id).startswith(
            "smi:local/aseis/test/"
        )
        t = full_tables.copy()
        assert T.output_results(t, t, _results(t), output="tables", inplace=True) is t

    def test_output_results_single_event(self, full, full_tables):
        event = copy.deepcopy(full.events[0])
        t = T.to_tables(event)
        results = {k: v.iloc[:1] for k, v in _results(full_tables).items()}
        out = T.output_results(event, t, results, output="obspy")
        assert isinstance(out, ev.Event) and len(out.origins) == 3

    def test_output_results_other_kind(self, full, full_tables):
        out = T.output_results(
            full, full_tables, _results(full_tables), output="pydantic"
        )
        assert isinstance(out, sc.Catalog) and len(out.events[0].origins) == 3

    def test_arrivals_need_origins(self, full, full_tables):
        arrivals = T.new_rows(
            "arrivals",
            "p",
            event_id=full_tables.arrivals["event_id"].iloc[:1].to_numpy(),
            origin_id=full_tables.arrivals["origin_id"].iloc[:1].to_numpy(),
        )
        with pytest.raises(ValueError, match="must belong to new origins"):
            T.output_results(full, full_tables, {"arrivals": arrivals}, output="obspy")
        # Also when other new origins are given.
        results = _results(full_tables)
        results["arrivals"] = pd.concat([results["arrivals"], arrivals])
        with pytest.raises(ValueError, match="must belong to new origins"):
            T.output_results(full, full_tables, results, output="obspy")
        # Built from tables, they join their origins.
        out = T.output_results(full_tables, full_tables, results, output="pydantic")
        assert len(out.events[0].origins[0].arrivals) == 3


class TestStreamIds:
    def test_stream_id_stable(self):
        a = T.stream_id("smi:local/event/1")
        assert a == T.stream_id(ev.ResourceIdentifier("smi:local/event/1"))
        assert a == T.stream_id(sc.ResourceIdentifier(id="smi:local/event/1"))
        assert a != T.stream_id("smi:local/event/2")
        assert -(2**63) <= a < 2**63

    def test_stream_id_golden_values(self):
        # The canonical definition, fixed: BLAKE2b with digest_size=8 of
        # the UTF-8 id, little-endian signed (not a prefix of the 64-byte
        # digest).
        golden = {
            "smi:local/event/1": -6219268093283710151,
            "quakeml:eu.emsc/event/20120404_0000041": -1424972278207402321,
            "": -5426141060434712860,
            "\u00e9": 3394012004367669963,
        }
        for rid, value in golden.items():
            assert T.stream_id(rid) == value
        prefix = hashlib.blake2b(b"smi:local/event/1").digest()[:8]
        assert (
            int.from_bytes(prefix, "little", signed=True) != golden["smi:local/event/1"]
        )
        events = [
            ev.Event(resource_id=ev.ResourceIdentifier("smi:local/event/1")),
            sc.Event(resource_id=sc.ResourceIdentifier(id="smi:local/event/1")),
        ]
        ids = [T.stream_ids(T.to_tables(e).events["event_id"])[0] for e in events]
        assert ids == [golden["smi:local/event/1"]] * 2

    def test_stream_ids(self):
        ids = T.stream_ids(["a", "b", "a"])
        assert ids.dtype == np.int64 and ids[0] == ids[2] == T.stream_id("a")
        assert len(T.stream_ids([])) == 0


class TestKits:
    def test_paused_gc_restores(self):
        import gc

        assert gc.isenabled()
        with _objects.paused_gc():
            assert not gc.isenabled()
        assert gc.isenabled()
        gc.disable()
        try:
            with _objects.paused_gc():
                pass
            assert not gc.isenabled()
        finally:
            gc.enable()

    def test_pydantic_kit_defaults_fresh(self):
        k = _objects.kit("pydantic")
        a, b = k.new("Pick"), k.new("Pick")
        assert a.comments == [] and a.comments is not b.comments
        assert a == sc.Pick.model_construct(resource_id=a.resource_id)

    def test_obspy_kit(self):
        k = _objects.kit("obspy")
        pick = k.new("Pick", resource_id=k.rid("smi:local/p"))
        assert pick == ev.Pick(resource_id="smi:local/p")
        assert pick.resource_id.get_referred_object() is pick
        assert isinstance(pick.time_errors, ev.QuantityError)
        assert k.new("QuantityError", uncertainty=1.0) == ev.QuantityError(
            uncertainty=1.0
        )


class TestReviewRegressions:
    """Cases from the counterpart review of the result attachment."""

    @pytest.mark.parametrize("output", ["pydantic", "obspy", "tables"])
    def test_results_without_ids(self, full_tables, output):
        source = (
            full_tables if output == "tables" else T.from_tables(full_tables, output)
        )
        results = {
            "origins": pd.DataFrame(
                {
                    "event_id": [full_tables.events["event_id"][0]],
                    "latitude": [9.0],
                    "time": ["2024-01-01"],
                }
            )
        }
        out = T.to_tables(T.output_results(source, full_tables, results, output=output))
        assert (out.origins["latitude"] == 9.0).sum() == 1
        assert out.origins.loc[out.origins["latitude"] == 9.0, "preferred"].all()

    def test_duplicate_pick_result(self, full, full_tables):
        dup = full_tables.picks.iloc[:1]
        with pytest.raises(ValueError, match="ambiguous: events"):
            T.output_results(full, full_tables, {"picks": dup}, output="obspy")

    def test_preferred_is_per_event(self):
        origins = pd.DataFrame({"event_id": ["a", "b"], "resource_id": ["oa", "ob"]})
        events = pd.DataFrame(
            {"event_id": ["a", "b"], "preferred_origin_id": ["", "oa"]}
        )
        t = T.to_tables({"events": events, "origins": origins})
        assert not t.origins["preferred"].any()

    def test_copied_obspy_event_owns_its_id(self, full_tables):
        source = T.from_tables(full_tables, "obspy")
        results = {k: v.iloc[:1] for k, v in _results(full_tables).items()}
        out = T.output_results(source, full_tables, results, output="obspy")
        assert out.events[0].resource_id.get_referred_object() is out.events[0]
        assert source.events[0].resource_id.get_referred_object() is source.events[0]
        assert out.events[0].resource_id == source.events[0].resource_id


def _events_lost(a, b) -> set:
    """Fields lost between the events of two pydantic catalogs."""
    assert len(a.events) == len(b.events)
    lost = set()
    for x, y in zip(a.events, b.events, strict=True):
        lost |= lost_fields(x, y)
    return lost


#: The event-level part of UNREPRESENTED (the catalog's own attributes
#: aside).
EVENT_LOSSES = {f for f in schema.UNREPRESENTED if not f.startswith("Catalog.")}


class TestFidelity:
    """Nothing the obsplus pydantic schema holds is lost, except UNREPRESENTED."""

    @pytest.mark.parametrize("output", ["pydantic", "obspy"])
    def test_tables_keep_every_pydantic_field(self, output):
        cat = rich_catalog(3)
        back = T.from_tables(T.to_tables(cat), output)
        if output == "obspy":
            back = sc.Catalog.model_validate(back)
        assert _events_lost(cat, back) == EVENT_LOSSES
        if output == "pydantic":
            assert lost_fields(cat, back) == set(schema.UNREPRESENTED)

    @pytest.mark.parametrize("output", ["pydantic", "obspy"])
    def test_obspy_objects_survive_tables(self, full, output):
        # Independent of the reader: compare the objects themselves, through
        # obsplus, field by field (the values of a row are all distinct).
        before = sc.Catalog.model_validate(full)
        built = T.from_tables(T.to_tables(full), output)
        after = sc.Catalog.model_validate(built) if output == "obspy" else built
        assert _events_lost(before, after) <= EVENT_LOSSES


def _one_origin(t: T.EventTables, event_ids=None, **columns) -> dict:
    """A new preferred origin (with an arrival on the first pick) per event."""
    ids = list(t.events["event_id"] if event_ids is None else event_ids)
    origins = T.new_rows(
        "origins",
        "test",
        event_id=ids,
        time=np.full(len(ids), np.datetime64("2024-05-01T12:00:05", "ns")),
        latitude=1.5,
        **columns,
    )
    first = t.picks.drop_duplicates("event_id").set_index("event_id")
    has_pick = [i for i in ids if i in first.index]
    sel = origins[origins["event_id"].isin(has_pick)]
    arrivals = T.new_rows(
        "arrivals",
        "test",
        origin_id=sel["resource_id"].to_numpy(),
        pick_id=first.loc[has_pick, "resource_id"].to_numpy(),
        phase="P",
    )
    return {"origins": origins, "arrivals": arrivals}


class TestCrossKind:
    """Cross-kind output converts the input faithfully, then attaches."""

    def test_pydantic_to_obspy(self):
        cat = rich_catalog(3)
        t = T.to_tables(cat)
        results = _one_origin(t, t.events["event_id"][:1])
        out = T.output_results(cat, t, results, output="obspy")
        assert isinstance(out, ev.Catalog) and len(cat.events[0].origins) == 1
        back = sc.Catalog.model_validate(out)
        # Untouched events (with moment tensors, station magnitudes, ...)
        # are exactly obsplus's own conversion.
        own = sc.Catalog.model_validate(cat.to_obspy())
        assert back.events[1:] == own.events[1:]
        assert back.events[1].focal_mechanisms[0].moment_tensor is not None
        assert back.events[1].station_magnitudes
        # The changed event keeps everything and gains the origin.
        assert lost_fields(own.events[0], back.events[0]) >= {"Event.origins"}
        assert back.events[0].origins[:1] == own.events[0].origins
        assert (
            back.events[0].preferred_origin_id.id
            == results["origins"]["resource_id"].iloc[0]
        )
        assert out.events[0].preferred_origin() is out.events[0].origins[-1]

    def test_obspy_to_pydantic(self, full, full_tables):
        results = _one_origin(full_tables, full_tables.events["event_id"][:1])
        out = T.output_results(full, full_tables, results, output="pydantic")
        own = sc.Catalog.model_validate(full)
        assert out.events[1:] == own.events[1:]
        assert out.events[0].origins[:2] == own.events[0].origins
        assert len(out.events[0].origins) == 3
        assert len(full.events[0].origins) == 2

    @pytest.mark.parametrize("output", ["pydantic", "obspy", "tables"])
    @pytest.mark.parametrize("kind", ["pydantic", "obspy"])
    def test_single_event_gives_event(self, full, kind, output):
        event = copy.deepcopy(full.events[0])
        if kind == "pydantic":
            event = sc.Event.model_validate(event)
        t = T.to_tables(event)
        out = T.output_results(event, t, _one_origin(t), output=output)
        if output == "tables":
            assert isinstance(out, T.EventTables) and len(out.origins) == 3
        else:
            cls = sc.Event if output == "pydantic" else ev.Event
            assert isinstance(out, cls) and len(out.origins) == 3


class TestRepeatedIds:
    """Ids repeat across events; within an event they are ambiguous."""

    @pytest.mark.parametrize("output", ["pydantic", "obspy"])
    def test_catalog_plus_copy(self, full, output):
        cat = full if output == "obspy" else sc.Catalog.model_validate(full)
        doubled = (
            cat + cat.copy()
            if output == "obspy"
            else cat.model_copy(
                update={"events": cat.events + copy.deepcopy(cat.events)}
            )
        )
        t = T.to_tables(doubled)
        keys = t.events["event_id"].tolist()
        first = str(cat.events[0].resource_id.id)
        assert keys[0] == first and keys[3] == f"{first}#2"
        out = T.output_results(doubled, t, _one_origin(t), output=output)
        assert [len(e.origins) for e in out.events] == [3] * 6
        # Each copy's new origin references its own copy's pick.
        if output == "obspy":
            for e in out.events:
                arrival = e.origins[-1].arrivals[0]
                assert arrival.pick_id.get_referred_object() is e.picks[0]

    @pytest.mark.parametrize("output", ["pydantic", "obspy"])
    def test_pick_shared_by_two_events(self, output):
        # SeisComP exports may list one pick in two events.
        pick = ev.Pick(
            resource_id=ev.ResourceIdentifier("smi:sc/pick/1"),
            time=T0,
            waveform_id=ev.WaveformStreamID("XX", "A", "", "HHZ"),
        )
        cat = ev.Catalog(
            events=[
                ev.Event(
                    resource_id=ev.ResourceIdentifier(f"smi:sc/e/{i}"), picks=[pick]
                )
                for i in range(2)
            ]
        )
        t = T.to_tables(cat)
        assert t.picks["resource_id"].tolist() == ["smi:sc/pick/1"] * 2
        out = T.output_results(cat, t, _one_origin(t), output=output)
        assert [e.origins[0].arrivals[0].pick_id.id for e in out.events] == [
            "smi:sc/pick/1"
        ] * 2

    def test_arrivals_without_public_id(self, full):
        event = copy.deepcopy(full.events[0])
        for arrival in event.origins[0].arrivals:
            arrival.resource_id = None
        t = T.to_tables(event)
        ids = t.arrivals.loc[
            t.arrivals["origin_id"] == str(event.origins[0].resource_id), "resource_id"
        ]
        assert ids.str.startswith("smi:local/aseis/arrival/").all() and ids.is_unique
        out = T.output_results(event, t, _one_origin(t), output="obspy")
        assert len(out.origins) == 3

    def test_ambiguous_ids_name_the_events(self, full):
        event = copy.deepcopy(full.events[0])
        event.picks.append(copy.deepcopy(event.picks[0]))
        with pytest.raises(ValueError, match=str(event.resource_id)):
            T.to_tables(event)

    def test_ambiguous_shared_origin(self):
        origins = pd.DataFrame(
            {"event_id": ["a", "b"], "resource_id": ["o", "o"], "time": [0.0, 0.0]}
        )
        arrivals = pd.DataFrame({"origin_id": ["o"], "pick_id": ["p"]})
        with pytest.raises(ValueError, match=r"\['a', 'b'\]"):
            T.to_tables({"origins": origins, "arrivals": arrivals})

    def test_references_bind_to_own_objects(self, full):
        # Another live catalog with the same ids (codex F2): the new arrival
        # resolves to the output's own pick, not the other catalog's.
        source = copy.deepcopy(full)
        other = copy.deepcopy(full)
        t = T.to_tables(source)
        out = T.output_results(source, t, _one_origin(t), output="obspy")
        for event, twin in zip(out.events, other.events, strict=True):
            pick = event.origins[-1].arrivals[0].pick_id.get_referred_object()
            assert pick is event.picks[0] and pick is not twin.picks[0]
            assert event.preferred_origin() is event.origins[-1]


class TestResultFields:
    def test_inplace_pydantic_keeps_fields_set(self, full):
        cat = sc.Catalog.model_validate(full)
        t = T.to_tables(cat)
        results = _one_origin(t)
        T.output_results(cat, t, results, output="pydantic", inplace=True)
        dumped = cat.events[0].model_dump(exclude_unset=True)
        assert len(dumped["origins"]) == 3
        assert (
            dumped["preferred_origin_id"]["id"]
            == results["origins"]["resource_id"].iloc[0]
        )

    @pytest.mark.parametrize("output", ["pydantic", "obspy", "tables"])
    def test_event_comments(self, full, output):
        source = full if output == "obspy" else T.from_tables(T.to_tables(full))
        t = T.to_tables(source)
        eid = t.events["event_id"].iloc[1]
        notes = pd.DataFrame({"event_id": [eid], "comments": [["converged", "ok"]]})
        out = T.output_results(source, t, {"events": notes}, output=output)
        texts = T.to_tables(out).events["comments"].iloc[1]
        assert texts == (*t.events["comments"].iloc[1], "converged", "ok")
        if output != "tables":
            ids = [c.resource_id.id for c in out.events[1].comments]
            assert len(set(ids)) == len(ids)
            assert out.events[0] is source.events[0]

    def test_confidence_levels(self, full_tables):
        results = _one_origin(
            full_tables,
            depth_uncertainty=1.0,
            depth_confidence_level=68.0,
            time_uncertainty=0.1,
            time_confidence_level=95.0,
        )
        out = T.output_results(full_tables, full_tables, results, output="pydantic")
        origin = out.events[0].origins[-1]
        assert origin.depth_errors.confidence_level == 68.0
        assert origin.time_errors.confidence_level == 95.0

    def test_arrival_event_from_new_origin(self, full_tables):
        results = _one_origin(full_tables)
        assert (results["arrivals"]["event_id"] == "").all()
        out = T.attach(full_tables, results)
        new = out.arrivals.iloc[len(full_tables.arrivals) :]
        expected = results["origins"].set_index("resource_id")["event_id"]
        assert new["event_id"].tolist() == expected[new["origin_id"]].tolist()

    def test_arrival_event_from_existing_origin(self, full_tables):
        origin = full_tables.origins.iloc[1]
        arrivals = T.new_rows(
            "arrivals", "p", origin_id=[origin["resource_id"]], phase="S"
        )
        out = T.attach(full_tables, {"arrivals": arrivals})
        assert out.arrivals["event_id"].iloc[-1] == origin["event_id"]

    def test_obspy_references_of_amplitudes_and_mechanisms(self, full):
        source = copy.deepcopy(full)
        t = T.to_tables(source)
        eid, pick = t.picks["event_id"].iloc[0], t.picks["resource_id"].iloc[0]
        origin = t.origins.loc[t.origins["event_id"] == eid, "resource_id"].iloc[0]
        results = {
            "amplitudes": T.new_rows("amplitudes", "p", event_id=[eid], pick_id=[pick]),
            "focal_mechanisms": T.new_rows(
                "focal_mechanisms", "p", event_id=[eid], triggering_origin_id=[origin]
            ),
        }
        out = T.output_results(source, t, results, output="obspy").events[0]
        assert out.amplitudes[-1].pick_id.get_referred_object() is out.picks[0]
        fm = out.focal_mechanisms[-1]
        assert fm.triggering_origin_id.get_referred_object() is out.origins[0]
        assert out.preferred_focal_mechanism() is fm

    def test_pydantic_origin_needs_time(self, full_tables):
        rows = T.new_rows("origins", "p", event_id=full_tables.events["event_id"][:1])
        rid = rows["resource_id"].iloc[0]
        with pytest.raises(ValueError, match=f"Origin '{rid}' has no time"):
            T.output_results(full_tables, full_tables, {"origins": rows})
        # ObsPy and the tables take it.
        out = T.output_results(
            full_tables, full_tables, {"origins": rows}, output="obspy"
        )
        assert out.events[0].origins[-1].time is None


class TestTimeRange:
    """Times outside datetime64[ns]: NaT, or the event left out."""

    def test_far_creation_time_is_nat(self):
        event = ev.Event(
            resource_id=ev.ResourceIdentifier("smi:e"),
            creation_info=ev.CreationInfo(creation_time=UTCDateTime(2500, 1, 1)),
            origins=[ev.Origin(time=T0)],
        )
        with pytest.warns(aw.TimeOutOfRangeWarning, match="events.creation_time") as w:
            t = T.to_tables(event)
        assert len(w) == 1
        assert pd.isna(t.events["creation_time"].iloc[0])
        assert len(t.origins) == 1

    @pytest.mark.parametrize("table", ["origins", "picks"])
    def test_far_essential_time_skips_event(self, table):
        far = UTCDateTime(2500, 1, 1)
        events = [
            ev.Event(
                resource_id=ev.ResourceIdentifier(f"smi:e/{i}"),
                origins=[ev.Origin(time=far if table == "origins" and i else T0)],
                picks=[ev.Pick(time=far if table == "picks" and i else T0)],
            )
            for i in range(3)
        ]
        with pytest.warns(aw.EventSkippedWarning, match=r"smi:e/1.*smi:e/2") as w:
            t = T.to_tables(ev.Catalog(events=events))
        assert w[0].filename == __file__
        assert t.events["event_id"].tolist() == ["smi:e/0"]
        assert len(t.origins) == len(t.picks) == 1

    def test_far_time_in_frames(self):
        picks = pd.DataFrame(
            {
                "event_id": ["a", "b"],
                "time": np.array(["2024-01-01", "2500-01-01"], dtype="datetime64[us]"),
            }
        )
        with pytest.warns(aw.EventSkippedWarning, match="b") as w:
            t = T.to_tables({"picks": picks})
        assert w[0].filename == __file__
        assert t.events["event_id"].tolist() == ["a"]
        for value in ["2500-01-01T00:00:00", pd.Timestamp("2500-01-01").as_unit("us")]:
            frame = pd.DataFrame({"event_id": ["a"], "creation_time": [value]})
            with pytest.warns(aw.TimeOutOfRangeWarning):
                t = T.to_tables({"origins": frame.assign(time=0.0)})
            assert pd.isna(t.origins["creation_time"].iloc[0])

    def test_missing_values(self):
        import pyarrow as pa

        frame = pd.DataFrame(
            {
                "event_id": ["a", "b", "c"],
                "time": pd.array([1.0, pd.NA, 2.0], dtype="Float64"),
                "creation_time": pd.array(
                    pa.array([0, None, 1], pa.timestamp("ms", tz="UTC")),
                    dtype=pd.ArrowDtype(pa.timestamp("ms", tz="UTC")),
                ),
                "network": pd.array(["XX", pd.NA, "YY"], dtype="string"),
            }
        )
        t = T.to_tables({"picks": frame})
        assert t.picks["time"].isna().tolist() == [False, True, False]
        assert t.picks["creation_time"].isna().tolist() == [False, True, False]
        assert t.picks["creation_time"].iloc[2].value == 1_000_000
        assert t.picks["network"].tolist() == ["XX", "", "YY"]


def test_waveform_resource_uri_only():
    pick = ev.Pick(
        time=T0, waveform_id=ev.WaveformStreamID(resource_uri="smi:local/stream/1")
    )
    t = T.to_tables(ev.Event(picks=[pick]))
    assert t.picks["waveform_resource_uri"].iloc[0] == "smi:local/stream/1"
    for output in ("pydantic", "obspy"):
        back = T.from_tables(t, output).events[0].picks[0]
        uri = back.waveform_id.resource_uri
        assert getattr(uri, "id", uri) == "smi:local/stream/1"


class TestCounterpartReview:
    """Cases from the counterpart review of the adversarial-review response."""

    @pytest.mark.parametrize("output", ["pydantic", "obspy"])
    def test_arrivals_stay_with_their_event(self, output):
        # Two events share an origin id with different arrivals.
        origins = pd.DataFrame(
            {"event_id": ["a", "b"], "resource_id": "o", "time": [0.0, 1.0]}
        )
        picks = pd.DataFrame(
            {"event_id": ["a", "b"], "resource_id": ["pa", "pb"], "time": 0.0}
        )
        arrivals = pd.DataFrame(
            {"event_id": ["a", "b"], "origin_id": "o", "pick_id": ["pa", "pb"]}
        )
        t = T.to_tables({"origins": origins, "picks": picks, "arrivals": arrivals})
        out = T.from_tables(t, output)
        got = [[str(a.pick_id.id) for a in e.origins[0].arrivals] for e in out.events]
        assert got == [["pa"], ["pb"]]

    def test_nested_references_bind_to_own_objects(self, full):
        source = copy.deepcopy(full)
        other = copy.deepcopy(full)  # a live catalog with the same ids
        t = T.to_tables(source)
        eid = t.events["event_id"].iloc[0]
        origin = t.origins.loc[t.origins["event_id"] == eid, "resource_id"].iloc[0]
        magnitude = t.magnitudes.loc[t.magnitudes["event_id"] == eid, "resource_id"]
        # (data_used=[]: obsplus defaults it to None, which to_obspy rejects.)
        mt = sc.MomentTensor(
            derived_origin_id=sc.ResourceIdentifier(id=origin),
            moment_magnitude_id=sc.ResourceIdentifier(id=magnitude.iloc[0]),
            data_used=[],
        )
        rows = T.new_rows(
            "focal_mechanisms", "p", event_id=[eid], moment_tensor=[(mt,)]
        )
        out = T.output_results(source, t, {"focal_mechanisms": rows}, output="obspy")
        event = out.events[0]
        got = event.focal_mechanisms[-1].moment_tensor
        assert got.derived_origin_id.get_referred_object() is event.origins[0]
        assert (
            got.derived_origin_id.get_referred_object()
            is not other.events[0].origins[0]
        )
        assert got.moment_magnitude_id.get_referred_object() is event.magnitudes[0]

    @pytest.mark.parametrize("output", ["pydantic", "obspy"])
    def test_event_without_id(self, output):
        # ObsPy allows an event without an id (obsplus does not).
        source = ev.Event(picks=[ev.Pick(time=T0)])
        source.resource_id = None
        t = T.to_tables(source)
        eid = t.events["event_id"].iloc[0]
        results = _one_origin(t)
        results["events"] = T.new_rows("events", "p", event_id=[eid], comments="hi")
        if output == "pydantic":  # obsplus cannot hold it
            with pytest.raises(ValueError, match="resource_id"):
                T.output_results(source, t, results, output=output)
            return
        out = T.output_results(source, t, results, output=output)
        assert len(out.origins) == 1 and out.comments[-1].text == "hi"
        assert str(out.comments[-1].resource_id.id) == f"{eid}/comment/0"

    def test_new_rows_cells(self):
        rows = T.new_rows("events", "p", event_id=["e"], comments=[("a", "b")])
        assert rows["comments"].tolist() == [("a", "b")]
        rows = T.new_rows("events", "p", event_id=["e", "f"], comments=("a", "b"))
        assert rows["comments"].tolist() == [("a", "b")] * 2
        mt = sc.MomentTensor(data_used=[])
        rows = T.new_rows(
            "focal_mechanisms", "p", event_id=["e"], moment_tensor=[(mt,)]
        )
        assert rows["moment_tensor"].tolist() == [(mt,)]
        rows = T.new_rows(
            "focal_mechanisms", "p", event_id=["e", "f"], moment_tensor=mt
        )
        assert rows["moment_tensor"].tolist() == [(mt,)] * 2
        with pytest.raises(ValueError, match="different lengths"):
            T.new_rows("events", "p", event_id=["e"], comments=["x", "y"])
