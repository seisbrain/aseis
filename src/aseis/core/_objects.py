"""
Event objects to columns, and columns to obsplus pydantic objects.

The reader walks ObsPy and obsplus pydantic objects the same way (both
keep their attributes in ``__dict__``, resource ids have ``.id``) and
gathers one list per column, so no ObsPy property or setter runs per
value. The builder makes pydantic objects with ``model_construct`` (no
validation); the table normalization in :mod:`aseis.core.tables` keeps the
values valid (enumerations, types).
"""

from __future__ import annotations

import gc
from contextlib import contextmanager
from uuid import uuid4

import numpy as np
import pandas as pd
from obsplus.events import schema as sc

from aseis.core.schema import OBJECT_CLASSES, SCHEMAS
from aseis.core.times import checked_ns, to_pydatetimes, to_utcdatetimes

# ---------------------------------------------------------------- reading


def _rid(x) -> str:
    return "" if x is None else x.id


def _text(x) -> str:
    return "" if x is None else str(x)


def _get(objs, attr) -> list:
    return [None if o is None else getattr(o, attr) for o in objs]


def _times(values, out: dict, name: str) -> None:
    """A time column, with the rows out of the datetime64[ns] range noted."""
    ns, bad = checked_ns(values)
    out[name] = ns.view("datetime64[ns]")
    if bad.any():
        out.setdefault(OUT_OF_RANGE, {})[name] = bad


#: Key of the reader's columns that maps time columns to the masks of their
#: rows outside the ``datetime64[ns]`` range (stored as NaT).
OUT_OF_RANGE = "__out_of_range__"


def _models(values, column: str) -> np.ndarray:
    """
    An ``objects`` column: per row a tuple of obsplus pydantic objects of
    the column's class, from lists, single objects or None (ObsPy objects
    are converted with ``model_validate``, pydantic ones copied, so the
    tables never share them with the input).
    """
    cls = getattr(sc, OBJECT_CLASSES[column])

    def row(v):
        if not v:
            return ()
        items = v if isinstance(v, list | tuple) else (v,)
        return tuple(
            x.model_copy(deep=True) if isinstance(x, cls) else cls.model_validate(x)
            for x in items
        )

    return np.fromiter((row(v) for v in values), dtype=object, count=len(values))


def _floats(values) -> np.ndarray:
    return np.array(values, dtype=np.float64) if values else np.zeros(0)


def _comments(objs) -> np.ndarray:
    return np.fromiter(
        (
            (tuple(_text(c.text) for c in o.comments) if o.comments else ())
            for o in objs
        ),
        dtype=object,
        count=len(objs),
    )


def _creation(objs, out: dict) -> None:
    infos = [o.creation_info for o in objs]
    _times(_get(infos, "creation_time"), out, "creation_time")
    for name in ("author", "agency_id", "version"):
        out[name] = [_text(v) for v in _get(infos, name)]
    for name in ("author_uri", "agency_uri"):
        out[name] = [_rid(v) for v in _get(infos, name)]
    out["comments"] = _comments(objs)


def _errors(objs, attr: str, prefix: str = "") -> dict:
    errs = [o.__dict__.get(attr) for o in objs]
    return {
        f"{prefix}uncertainty": _floats(_get(errs, "uncertainty")),
        f"{prefix}lower_uncertainty": _floats(_get(errs, "lower_uncertainty")),
        f"{prefix}upper_uncertainty": _floats(_get(errs, "upper_uncertainty")),
        f"{prefix}confidence_level": _floats(_get(errs, "confidence_level")),
    }


def _nslc(objs, out: dict) -> None:
    wids = [o.waveform_id for o in objs]
    for name in ("network", "station", "location", "channel"):
        out[name] = [_text(v) for v in _get(wids, f"{name}_code")]
    out["waveform_resource_uri"] = [_rid(v) for v in _get(wids, "resource_uri")]


def event_keys(events) -> list[str]:
    """
    The event id of each event in the tables: its resource id, made unique
    where events repeat one (``cat + cat.copy()``): the second event with
    id ``x`` becomes ``x#2``, the third ``x#3`` (skipping ids in use). An
    event without an id gets ``smi:local/aseis/event/<position>``.
    """
    ids = [
        _rid(e.resource_id) or f"smi:local/aseis/event/{i}"
        for i, e in enumerate(events)
    ]
    if len(set(ids)) == len(ids):
        return ids
    used, seen, out = set(ids), {}, []
    for rid in ids:
        n = seen.get(rid, 0) + 1
        seen[rid] = n
        key = rid
        if n > 1:
            while key in used:
                key = f"{rid}#{n}"
                n += 1
            seen[rid] = n - 1
            used.add(key)
        out.append(key)
    return out


def _flatten(events, keys, attr):
    """Children of the events and the event key of each."""
    objs, ids = [], []
    for e, key in zip(events, keys, strict=True):
        children = getattr(e, attr)
        if children:
            objs.extend(children)
            ids.extend([key] * len(children))
    return objs, ids


def read_events(events: list) -> dict[str, dict]:
    """
    Columns of every table of a list of ObsPy or pydantic events. A table's
    ``OUT_OF_RANGE`` entry, when present, maps time columns to the rows
    whose times lie outside the ``datetime64[ns]`` range (stored as NaT).
    """
    keys = event_keys(events)
    return {
        "events": _event_columns(events, keys),
        "origins": _origin_columns(events, keys),
        "picks": _pick_columns(events, keys),
        "arrivals": _arrival_columns(events, keys),
        "amplitudes": _amplitude_columns(events, keys),
        "focal_mechanisms": _focal_mechanism_columns(events, keys),
        "magnitudes": _magnitude_columns(events, keys),
    }


def _event_columns(events, keys) -> dict:
    out = {
        "event_id": keys,
        "event_type": [_text(e.event_type) for e in events],
        "event_type_certainty": [_text(e.event_type_certainty) for e in events],
        "event_description": [
            _text(e.event_descriptions[0].text) if e.event_descriptions else ""
            for e in events
        ],
        "event_description_type": [
            _text(e.event_descriptions[0].type) if e.event_descriptions else ""
            for e in events
        ],
        "other_event_descriptions": _models(
            [e.event_descriptions[1:] for e in events], "other_event_descriptions"
        ),
        "station_magnitudes": _models(
            [e.station_magnitudes for e in events], "station_magnitudes"
        ),
        "preferred_origin_id": [_rid(e.preferred_origin_id) for e in events],
        "preferred_magnitude_id": [_rid(e.preferred_magnitude_id) for e in events],
        "preferred_focal_mechanism_id": [
            _rid(e.preferred_focal_mechanism_id) for e in events
        ],
    }
    _creation(events, out)
    return out


def _preferred(objs, ids, events, keys, attr) -> np.ndarray:
    preferred = {
        key: _rid(getattr(e, attr)) for e, key in zip(events, keys, strict=True)
    }
    return np.array(
        [
            preferred[i] != "" and _rid(o.resource_id) == preferred[i]
            for o, i in zip(objs, ids, strict=True)
        ],
        dtype=bool,
    )


def _origin_columns(events, keys) -> dict:
    objs, ids = _flatten(events, keys, "origins")
    out = {
        "event_id": ids,
        "resource_id": [_rid(o.resource_id) for o in objs],
        "preferred": _preferred(objs, ids, events, keys, "preferred_origin_id"),
        "latitude": _floats(_get(objs, "latitude")),
        "longitude": _floats(_get(objs, "longitude")),
        "depth": _floats(_get(objs, "depth")),
    }
    _times(_get(objs, "time"), out, "time")
    for name in ("time", "latitude", "longitude", "depth"):
        out.update(_errors(objs, f"{name}_errors", f"{name}_"))
    out["depth_type"] = [_text(v) for v in _get(objs, "depth_type")]
    out["time_fixed"] = _get(objs, "time_fixed")
    out["epicenter_fixed"] = _get(objs, "epicenter_fixed")
    out["reference_system_id"] = [_rid(v) for v in _get(objs, "reference_system_id")]
    out["method_id"] = [_rid(v) for v in _get(objs, "method_id")]
    out["earth_model_id"] = [_rid(v) for v in _get(objs, "earth_model_id")]
    for name in ("origin_type", "region", "evaluation_mode", "evaluation_status"):
        out[name] = [_text(v) for v in _get(objs, name)]
    quality = _get(objs, "quality")
    for name in (
        "associated_phase_count",
        "used_phase_count",
        "associated_station_count",
        "used_station_count",
        "depth_phase_count",
        "standard_error",
        "azimuthal_gap",
        "secondary_azimuthal_gap",
    ):
        out[name] = _floats(_get(quality, name))
    out["ground_truth_level"] = [_text(v) for v in _get(quality, "ground_truth_level")]
    for name in ("minimum_distance", "maximum_distance", "median_distance"):
        out[name] = _floats(_get(quality, name))
    unc = _get(objs, "origin_uncertainty")
    for name in (
        "horizontal_uncertainty",
        "min_horizontal_uncertainty",
        "max_horizontal_uncertainty",
        "azimuth_max_horizontal_uncertainty",
    ):
        out[name] = _floats(_get(unc, name))
    out["preferred_description"] = [
        _text(v) for v in _get(unc, "preferred_description")
    ]
    out["confidence_level"] = _floats(_get(unc, "confidence_level"))
    ellipsoid = _get(unc, "confidence_ellipsoid")
    for name in (
        "semi_major_axis_length",
        "semi_minor_axis_length",
        "semi_intermediate_axis_length",
        "major_axis_plunge",
        "major_axis_azimuth",
        "major_axis_rotation",
    ):
        out[name] = _floats(_get(ellipsoid, name))
    out["composite_times"] = _models(_get(objs, "composite_times"), "composite_times")
    _creation(objs, out)
    return out


def _pick_columns(events, keys) -> dict:
    objs, ids = _flatten(events, keys, "picks")
    out = {
        "event_id": ids,
        "resource_id": [_rid(o.resource_id) for o in objs],
    }
    _times(_get(objs, "time"), out, "time")
    _nslc(objs, out)
    for name in (
        "phase_hint",
        "polarity",
        "onset",
        "evaluation_mode",
        "evaluation_status",
    ):
        out[name] = [_text(v) for v in _get(objs, name)]
    out.update(_errors(objs, "time_errors"))
    for name in ("backazimuth", "horizontal_slowness"):
        out[name] = _floats(_get(objs, name))
        out.update(_errors(objs, f"{name}_errors", f"{name}_"))
    out["slowness_method_id"] = [_rid(v) for v in _get(objs, "slowness_method_id")]
    out["method_id"] = [_rid(v) for v in _get(objs, "method_id")]
    out["filter_id"] = [_rid(v) for v in _get(objs, "filter_id")]
    _creation(objs, out)
    return out


def _arrival_columns(events, keys) -> dict:
    objs, ids, origin_ids = [], [], []
    for e, eid in zip(events, keys, strict=True):
        for o in e.origins:
            if o.arrivals:
                objs.extend(o.arrivals)
                ids.extend([eid] * len(o.arrivals))
                origin_ids.extend([_rid(o.resource_id)] * len(o.arrivals))
    out = {
        "event_id": ids,
        "origin_id": origin_ids,
        "resource_id": [_rid(o.resource_id) for o in objs],
        "pick_id": [_rid(v) for v in _get(objs, "pick_id")],
        "phase": [_text(v) for v in _get(objs, "phase")],
    }
    for name in ("time_correction", "azimuth", "distance", "takeoff_angle"):
        out[name] = _floats(_get(objs, name))
    out.update(_errors(objs, "takeoff_angle_errors", "takeoff_angle_"))
    for name in (
        "time_residual",
        "horizontal_slowness_residual",
        "backazimuth_residual",
        "time_weight",
        "horizontal_slowness_weight",
        "backazimuth_weight",
    ):
        out[name] = _floats(_get(objs, name))
    out["earth_model_id"] = [_rid(v) for v in _get(objs, "earth_model_id")]
    _creation(objs, out)
    return out


def _amplitude_columns(events, keys) -> dict:
    objs, ids = _flatten(events, keys, "amplitudes")
    out = {
        "event_id": ids,
        "resource_id": [_rid(o.resource_id) for o in objs],
        "generic_amplitude": _floats(_get(objs, "generic_amplitude")),
    }
    out.update(_errors(objs, "generic_amplitude_errors"))
    for name in ("type", "category", "unit"):
        out[name] = [_text(v) for v in _get(objs, name)]
    out["period"] = _floats(_get(objs, "period"))
    out.update(_errors(objs, "period_errors", "period_"))
    out["snr"] = _floats(_get(objs, "snr"))
    windows = _get(objs, "time_window")
    _times(_get(windows, "reference"), out, "reference")
    out["time_begin"] = _floats(_get(windows, "begin"))
    out["time_end"] = _floats(_get(windows, "end"))
    _times(_get(objs, "scaling_time"), out, "scaling_time")
    out.update(_errors(objs, "scaling_time_errors", "scaling_time_"))
    out["pick_id"] = [_rid(v) for v in _get(objs, "pick_id")]
    _nslc(objs, out)
    out["magnitude_hint"] = [_text(v) for v in _get(objs, "magnitude_hint")]
    out["method_id"] = [_rid(v) for v in _get(objs, "method_id")]
    out["filter_id"] = [_rid(v) for v in _get(objs, "filter_id")]
    for name in ("evaluation_mode", "evaluation_status"):
        out[name] = [_text(v) for v in _get(objs, name)]
    _creation(objs, out)
    return out


def _focal_mechanism_columns(events, keys) -> dict:
    objs, ids = _flatten(events, keys, "focal_mechanisms")
    out = {
        "event_id": ids,
        "resource_id": [_rid(o.resource_id) for o in objs],
        "preferred": _preferred(
            objs, ids, events, keys, "preferred_focal_mechanism_id"
        ),
        "triggering_origin_id": [_rid(v) for v in _get(objs, "triggering_origin_id")],
    }
    planes = _get(objs, "nodal_planes")
    for k in (1, 2):
        plane = _get(planes, f"nodal_plane_{k}")
        for name in ("strike", "dip", "rake"):
            out[f"{name}_{k}"] = _floats(_get(plane, name))
    out["preferred_plane"] = _floats(_get(planes, "preferred_plane"))
    axes = _get(objs, "principal_axes")
    for k in ("t", "p", "n"):
        axis = _get(axes, f"{k}_axis")
        for name in ("azimuth", "plunge", "length"):
            out[f"{k}_{name}"] = _floats(_get(axis, name))
    for name in (
        "azimuthal_gap",
        "station_polarity_count",
        "misfit",
        "station_distribution_ratio",
    ):
        out[name] = _floats(_get(objs, name))
    out["method_id"] = [_rid(v) for v in _get(objs, "method_id")]
    for name in ("evaluation_mode", "evaluation_status"):
        out[name] = [_text(v) for v in _get(objs, name)]
    out["moment_tensor"] = _models(_get(objs, "moment_tensor"), "moment_tensor")
    out["waveform_ids"] = _models(_get(objs, "waveform_id"), "waveform_ids")
    _creation(objs, out)
    return out


def _magnitude_columns(events, keys) -> dict:
    objs, ids = _flatten(events, keys, "magnitudes")
    out = {
        "event_id": ids,
        "resource_id": [_rid(o.resource_id) for o in objs],
        "preferred": _preferred(objs, ids, events, keys, "preferred_magnitude_id"),
        "mag": _floats(_get(objs, "mag")),
        **_errors(objs, "mag_errors", "mag_"),
        "magnitude_type": [_text(v) for v in _get(objs, "magnitude_type")],
        "origin_id": [_rid(v) for v in _get(objs, "origin_id")],
        "method_id": [_rid(v) for v in _get(objs, "method_id")],
        "station_count": _floats(_get(objs, "station_count")),
        "azimuthal_gap": _floats(_get(objs, "azimuthal_gap")),
        "station_magnitude_contributions": _models(
            _get(objs, "station_magnitude_contributions"),
            "station_magnitude_contributions",
        ),
    }
    for name in ("evaluation_mode", "evaluation_status"):
        out[name] = [_text(v) for v in _get(objs, name)]
    _creation(objs, out)
    return out


# ---------------------------------------------------------------- building


_setattr = object.__setattr__


def _model(cls, data: dict, fields_set: set):
    """A pydantic model of ``data`` without validation (``model_construct``)."""
    obj = cls.__new__(cls)
    _setattr(obj, "__dict__", data)
    _setattr(obj, "__pydantic_fields_set__", fields_set)
    _setattr(obj, "__pydantic_extra__", None)
    _setattr(obj, "__pydantic_private__", None)
    return obj


def _check_required(name: str, required: tuple, values: dict) -> None:
    for field in required:
        if values.get(field) is None:
            rid = values.get("resource_id")
            raise ValueError(
                f"{name} {getattr(rid, 'id', '')!r} has no {field}, which an "
                f"obsplus pydantic {name} requires; use output='obspy' or "
                "'tables', or fill it"
            )


class PydanticKit:
    """
    Makes obsplus pydantic objects as ``model_construct`` does (no
    validation), with each class's defaults looked up once.
    """

    kind = "pydantic"

    def __init__(self):
        self._specs = {}
        # rid() builds ResourceIdentifiers directly from their one field.
        assert set(sc.ResourceIdentifier.model_fields) == {"id"}

    def _spec(self, name):
        spec = self._specs.get(name)
        if spec is None:
            cls = getattr(sc, name)
            assert not (
                cls.__pydantic_post_init__
                or cls.__private_attributes__
                or cls.__pydantic_root_model__
                or cls.model_config.get("extra") == "allow"
            ), f"{name} needs model_construct"
            static, factories = {}, []
            for field, info in cls.model_fields.items():
                if info.default_factory is not None:
                    factories.append((field, info.default_factory))
                elif isinstance(info.default, list | dict):
                    factories.append((field, type(info.default)))
                else:
                    static[field] = info.default
            required = tuple(f for f, i in cls.model_fields.items() if i.is_required())
            spec = self._specs[name] = (
                cls,
                static,
                tuple(factories),
                frozenset(cls.model_fields),
                required,
            )
        return spec

    def new(self, name: str, **values):
        # The hot path of every pydantic build: keep it lean.
        spec = self._specs.get(name) or self._spec(name)
        cls, static, factories, known, required = spec
        assert known.issuperset(values), set(values) - known
        if required:
            _check_required(name, required, values)
        data = static.copy()
        for field, factory in factories:
            if field not in values:
                data[field] = factory()
        data.update(values)
        return _model(cls, data, set(values))

    def rid(self, rid: str):
        return _model(sc.ResourceIdentifier, {"id": rid}, {"id"})

    def times(self, values: np.ndarray) -> list:
        return to_pydatetimes(values)

    def waveform_id(self, net, sta, loc, cha, uri):
        return self.new(
            "WaveformStreamID",
            network_code=net,
            station_code=sta,
            location_code=loc,
            channel_code=cha,
            resource_uri=uri,
            seed_string=f"{net}.{sta}.{loc}.{cha}",
        )

    def finish_event(self, event):
        return event

    def models(self, values: tuple) -> list:
        """Copies of the objects of an ``objects`` cell."""
        return [v.model_copy(deep=True) for v in values]

    def catalog(self, events: list):
        return self.new(
            "Catalog", resource_id=self.rid(new_ids("catalog", 1)[0]), events=events
        )


class ObsPyKit:
    """
    Makes ObsPy event objects with the attributes their ``__init__`` would
    set (every property, empty containers, ``QuantityError`` for errors, the
    resource id bound to its object), from values of the right types.
    """

    kind = "obspy"

    def __init__(self):
        from obspy.core import event as ev

        self._ev = ev
        self._specs = {}

    def _spec(self, name):
        spec = self._specs.get(name)
        if spec is None:
            cls = getattr(self._ev, name)
            if not hasattr(cls, "_properties"):  # e.g. QuantityError, an AttribDict
                spec = self._specs[name] = (cls, None, (), (), None)
                return spec
            props = [k for k, _ in cls._properties]
            errors = [k for k in props if k.endswith("_errors")]
            spec = self._specs[name] = (
                cls,
                dict.fromkeys(props),
                tuple(cls._containers),
                tuple(errors),
                frozenset(props) | frozenset(cls._containers),
            )
        return spec

    def new(self, name: str, **values):
        cls, static, containers, errors, known = self._spec(name)
        if static is None:
            return cls(**values)
        assert known.issuperset(values), set(values) - known
        data = dict(static)
        for field in containers:
            data[field] = []
        data.update(values)
        for field in errors:
            if data[field] is None:
                data[field] = self._ev.QuantityError()
        obj = cls.__new__(cls)
        obj.__dict__.update(data)
        rid = data.get("resource_id")
        if rid is not None:
            rid.set_referred_object(obj, warn=False)
        return obj

    def rid(self, rid: str):
        return self._ev.ResourceIdentifier(rid)

    def times(self, values: np.ndarray) -> list:
        return to_utcdatetimes(values)

    def waveform_id(self, net, sta, loc, cha, uri):
        return self.new(
            "WaveformStreamID",
            network_code=net,
            station_code=sta,
            location_code=loc,
            channel_code=cha,
            resource_uri=uri,
        )

    def finish_event(self, event):
        event.scope_resource_ids()
        return event

    def models(self, values: tuple) -> list:
        """ObsPy objects of an ``objects`` cell."""
        return [v.to_obspy() for v in values]

    def catalog(self, events: list):
        return self._ev.Catalog(
            events=events, resource_id=self.rid(new_ids("catalog", 1)[0])
        )


@contextmanager
def paused_gc():
    """
    Pause the cyclic garbage collector while many objects are made (the
    objects hold no cycles to collect, and the collections it would start
    take most of the time otherwise); its previous state is restored.
    """
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def kit(output: str):
    """The object maker of an output type (``"pydantic"`` or ``"obspy"``)."""
    return PydanticKit() if output == "pydantic" else ObsPyKit()


SCHEMAS_BY_COLUMN: dict[str, str] = {}
for _schema in SCHEMAS.values():
    SCHEMAS_BY_COLUMN.update(_schema)


def new_ids(prefix: str, n: int) -> list[str]:
    """
    ``n`` new resource ids ``smi:local/aseis/<prefix>/<uuid>``: the one id
    minter of aseis (:func:`aseis.core.tables.new_ids` adds the program).
    """
    return [f"smi:local/aseis/{prefix}/{uuid4()}" for _ in range(n)]


class _Columns:
    """Python values of a table's columns: None for "", NaN and NaT."""

    def __init__(self, df: pd.DataFrame, k):
        self.df, self.k, self._cache = df, k, {}

    def __getitem__(self, name: str) -> list:
        out = self._cache.get(name)
        if out is None:
            out = self._cache[name] = self._values(name)
        return out

    def _values(self, name: str) -> list:
        kind = SCHEMAS_BY_COLUMN[name]
        col = self.df[name]
        # Most columns of real tables are empty: those cost one check.
        if kind == "str":
            if not (col != "").any():
                return [None] * len(col)
            return [v if v else None for v in col.tolist()]
        if kind == "float":
            values = col.to_numpy(dtype=np.float64)
            missing = np.isnan(values)
            if missing.all():
                return [None] * len(values)
            return np.where(missing, None, values).tolist()
        if kind == "time":
            values = col.to_numpy()
            if np.isnat(values).all():
                return [None] * len(values)
            return self.k.times(values)
        if kind == "optional_bool":
            return [None if v is pd.NA else bool(v) for v in col.tolist()]
        if kind == "objects":
            models = self.k.models
            return [models(v) if v else [] for v in col.tolist()]
        # The builders read no "bool" column (``preferred`` is a table flag).
        assert kind == "comments", kind
        # Comment ids follow from their parent's, so builds are repeatable.
        new, rid = self.k.new, self.k.rid
        key = "resource_id" if "resource_id" in self.df else "event_id"
        return [
            [
                new("Comment", resource_id=rid(f"{parent}/comment/{i}"), text=t)
                for i, t in enumerate(v)
            ]
            if v
            else []
            for parent, v in zip(self.df[key].tolist(), col.tolist(), strict=True)
        ]

    def ints(self, name: str) -> list:
        return [None if v is None else int(v) for v in self[name]]

    def rids(self, name: str) -> list:
        rid = self.k.rid
        return [None if v is None else rid(v) for v in self[name]]

    def creation_infos(self) -> list:
        new = self.k.new
        cols = (
            self["creation_time"],
            self["author"],
            self.rids("author_uri"),
            self["agency_id"],
            self.rids("agency_uri"),
            self["version"],
        )
        if _all_none(*cols):
            return cols[0]
        return [
            new(
                "CreationInfo",
                creation_time=t,
                author=a,
                author_uri=au,
                agency_id=g,
                agency_uri=gu,
                version=v,
            )
            if _any(t, a, au, g, gu, v)
            else None
            for t, a, au, g, gu, v in zip(*cols, strict=True)
        ]

    def errors(self, prefix: str = "") -> list:
        new = self.k.new
        cols = (
            self[f"{prefix}uncertainty"],
            self[f"{prefix}lower_uncertainty"],
            self[f"{prefix}upper_uncertainty"],
            self[f"{prefix}confidence_level"],
        )
        if _all_none(*cols):
            return cols[0]
        return [
            None
            if x is None and lo is None and hi is None and c is None
            else new(
                "QuantityError",
                uncertainty=x,
                lower_uncertainty=lo,
                upper_uncertainty=hi,
                confidence_level=c,
            )
            for x, lo, hi, c in zip(*cols, strict=True)
        ]

    def waveform_ids(self) -> list:
        make = self.k.waveform_id
        cols = (
            self.df[k].tolist() for k in ("network", "station", "location", "channel")
        )
        uris = self.rids("waveform_resource_uri")
        return [
            make(n, s, loc, c, u) if (n or s or loc or c or u is not None) else None
            for n, s, loc, c, u in zip(*cols, uris, strict=True)
        ]


def _any(*values) -> bool:
    return any(v is not None for v in values)


def _has_values(columns: list[list]) -> list[bool]:
    """Whether each row has a value (not None) in any of the columns."""
    n = len(columns[0]) if columns else 0
    out = np.zeros(n, dtype=bool)
    for col in columns:
        if col.count(None) != n:
            out |= np.fromiter((v is not None for v in col), bool, n)
    return out.tolist()


def _all_none(*columns: list) -> bool:
    """Whether every value of the columns is None (at C speed)."""
    return all(c.count(None) == len(c) for c in columns)


def build_picks(df: pd.DataFrame, k) -> list:
    """Picks of the rows of a picks table, in row order."""
    c = _Columns(df, k)
    rows = zip(
        c.rids("resource_id"),
        c["time"],
        c.errors(),
        c.waveform_ids(),
        c.rids("filter_id"),
        c.rids("method_id"),
        c["horizontal_slowness"],
        c["backazimuth"],
        c.errors("horizontal_slowness_"),
        c.errors("backazimuth_"),
        c.rids("slowness_method_id"),
        c["onset"],
        c["phase_hint"],
        c["polarity"],
        c["evaluation_mode"],
        c["evaluation_status"],
        c.creation_infos(),
        c["comments"],
        strict=True,
    )
    new = k.new
    return [
        new(
            "Pick",
            resource_id=r[0],
            time=r[1],
            time_errors=r[2],
            waveform_id=r[3],
            filter_id=r[4],
            method_id=r[5],
            horizontal_slowness=r[6],
            backazimuth=r[7],
            horizontal_slowness_errors=r[8],
            backazimuth_errors=r[9],
            slowness_method_id=r[10],
            onset=r[11],
            phase_hint=r[12],
            polarity=r[13],
            evaluation_mode=r[14],
            evaluation_status=r[15],
            creation_info=r[16],
            comments=r[17],
        )
        for r in rows
    ]


_ARRIVAL_FLOATS = (
    "time_correction",
    "azimuth",
    "distance",
    "takeoff_angle",
    "time_residual",
    "horizontal_slowness_residual",
    "backazimuth_residual",
    "time_weight",
    "horizontal_slowness_weight",
    "backazimuth_weight",
)


def build_arrivals(df: pd.DataFrame, k) -> list:
    """Arrivals of the rows of an arrivals table."""
    c = _Columns(df, k)
    rows = zip(
        c.rids("resource_id"),
        c.rids("pick_id"),
        c["phase"],
        c.errors("takeoff_angle_"),
        c.rids("earth_model_id"),
        c.creation_infos(),
        c["comments"],
        *(c[n] for n in _ARRIVAL_FLOATS),
        strict=True,
    )
    new = k.new
    return [
        new(
            "Arrival",
            resource_id=r[0],
            pick_id=r[1],
            phase=r[2],
            takeoff_angle_errors=r[3],
            earth_model_id=r[4],
            creation_info=r[5],
            comments=r[6],
            **dict(zip(_ARRIVAL_FLOATS, r[7:], strict=True)),
        )
        for r in rows
    ]


_QUALITY_INTS = (
    "associated_phase_count",
    "used_phase_count",
    "associated_station_count",
    "used_station_count",
    "depth_phase_count",
)
_QUALITY_OTHER = (
    "standard_error",
    "azimuthal_gap",
    "secondary_azimuthal_gap",
    "ground_truth_level",
    "minimum_distance",
    "maximum_distance",
    "median_distance",
)
_ELLIPSOID = (
    "semi_major_axis_length",
    "semi_minor_axis_length",
    "semi_intermediate_axis_length",
    "major_axis_plunge",
    "major_axis_azimuth",
    "major_axis_rotation",
)
_UNCERTAINTY = (
    "horizontal_uncertainty",
    "min_horizontal_uncertainty",
    "max_horizontal_uncertainty",
    "azimuth_max_horizontal_uncertainty",
    "preferred_description",
    "confidence_level",
)


def _optional(new, name: str, values: dict, **extra):
    return (
        new(name, **values, **extra)
        if _any(*values.values(), *extra.values())
        else None
    )


def build_origins(df: pd.DataFrame, arrivals: dict[tuple, list], k) -> list:
    """
    Origins of the rows of an origins table; ``arrivals`` by (event id,
    origin id).
    """
    c = _Columns(df, k)
    new = k.new
    quality = [c.ints(n) for n in _QUALITY_INTS] + [c[n] for n in _QUALITY_OTHER]
    q_names = _QUALITY_INTS + _QUALITY_OTHER
    ellipsoid = [c[n] for n in _ELLIPSOID]
    uncertainty = [c[n] for n in _UNCERTAINTY]
    errs = {n: c.errors(f"{n}_") for n in ("time", "latitude", "longitude", "depth")}
    columns = {
        "resource_id": c.rids("resource_id"),
        "time": c["time"],
        "latitude": c["latitude"],
        "longitude": c["longitude"],
        "depth": c["depth"],
        "depth_type": c["depth_type"],
        "time_fixed": c["time_fixed"],
        "epicenter_fixed": c["epicenter_fixed"],
        "reference_system_id": c.rids("reference_system_id"),
        "method_id": c.rids("method_id"),
        "earth_model_id": c.rids("earth_model_id"),
        "origin_type": c["origin_type"],
        "region": c["region"],
        "evaluation_mode": c["evaluation_mode"],
        "evaluation_status": c["evaluation_status"],
        "creation_info": c.creation_infos(),
        "comments": c["comments"],
        "composite_times": c["composite_times"],
        **{f"{n}_errors": v for n, v in errs.items()},
    }
    has_ell = _has_values(ellipsoid)
    has_quality = _has_values(quality)
    has_uncertainty = _has_values(uncertainty)
    ids = list(zip(df["event_id"].tolist(), df["resource_id"].tolist(), strict=True))
    out = []
    for i, rid in enumerate(ids):
        ell = (
            new(
                "ConfidenceEllipsoid",
                **{n: v[i] for n, v in zip(_ELLIPSOID, ellipsoid, strict=True)},
            )
            if has_ell[i]
            else None
        )
        values = {name: col[i] for name, col in columns.items()}
        values["quality"] = (
            new(
                "OriginQuality",
                **{n: v[i] for n, v in zip(q_names, quality, strict=True)},
            )
            if has_quality[i]
            else None
        )
        values["origin_uncertainty"] = (
            new(
                "OriginUncertainty",
                **{n: v[i] for n, v in zip(_UNCERTAINTY, uncertainty, strict=True)},
                confidence_ellipsoid=ell,
            )
            if has_uncertainty[i] or ell is not None
            else None
        )
        values["arrivals"] = arrivals.get(rid, [])
        out.append(new("Origin", **values))
    return out


def build_amplitudes(df: pd.DataFrame, k) -> list:
    """Amplitudes of the rows of an amplitudes table."""
    c = _Columns(df, k)
    new = k.new
    windows = [
        new("TimeWindow", begin=b, end=e, reference=r) if _any(b, e, r) else None
        for b, e, r in zip(c["time_begin"], c["time_end"], c["reference"], strict=True)
    ]
    columns = {
        "resource_id": c.rids("resource_id"),
        "generic_amplitude": c["generic_amplitude"],
        "generic_amplitude_errors": c.errors(),
        "type": c["type"],
        "category": c["category"],
        "unit": c["unit"],
        "method_id": c.rids("method_id"),
        "period": c["period"],
        "period_errors": c.errors("period_"),
        "snr": c["snr"],
        "time_window": windows,
        "pick_id": c.rids("pick_id"),
        "waveform_id": c.waveform_ids(),
        "filter_id": c.rids("filter_id"),
        "scaling_time": c["scaling_time"],
        "scaling_time_errors": c.errors("scaling_time_"),
        "magnitude_hint": c["magnitude_hint"],
        "evaluation_mode": c["evaluation_mode"],
        "evaluation_status": c["evaluation_status"],
        "creation_info": c.creation_infos(),
        "comments": c["comments"],
    }
    return [
        new("Amplitude", **{name: col[i] for name, col in columns.items()})
        for i in range(len(df))
    ]


def build_focal_mechanisms(df: pd.DataFrame, k) -> list:
    """Focal mechanisms of the rows of a focal mechanisms table."""
    c = _Columns(df, k)
    new = k.new
    planes = [[c[f"{n}_{j}"] for n in ("strike", "dip", "rake")] for j in (1, 2)]
    axes = {a: [c[f"{a}_{n}"] for n in ("azimuth", "plunge", "length")] for a in "tpn"}
    preferred = c.ints("preferred_plane")
    counts = c.ints("station_polarity_count")
    columns = {
        "resource_id": c.rids("resource_id"),
        "triggering_origin_id": c.rids("triggering_origin_id"),
        "azimuthal_gap": c["azimuthal_gap"],
        "misfit": c["misfit"],
        "station_distribution_ratio": c["station_distribution_ratio"],
        "method_id": c.rids("method_id"),
        "evaluation_mode": c["evaluation_mode"],
        "evaluation_status": c["evaluation_status"],
        "creation_info": c.creation_infos(),
        "comments": c["comments"],
        "moment_tensor": [v[0] if v else None for v in c["moment_tensor"]],
        "waveform_id": c["waveform_ids"],
    }
    out = []
    for i in range(len(df)):
        p1, p2 = (
            _optional(
                new,
                "NodalPlane",
                {n: v[i] for n, v in zip(("strike", "dip", "rake"), p, strict=True)},
            )
            for p in planes
        )
        nodal = (
            new(
                "NodalPlanes",
                nodal_plane_1=p1,
                nodal_plane_2=p2,
                preferred_plane=preferred[i],
            )
            if _any(p1, p2, preferred[i])
            else None
        )
        ax = {
            f"{a}_axis": _optional(
                new,
                "Axis",
                {
                    n: v[i]
                    for n, v in zip(("azimuth", "plunge", "length"), cols, strict=True)
                },
            )
            for a, cols in axes.items()
        }
        principal = new("PrincipalAxes", **ax) if _any(*ax.values()) else None
        values = {name: col[i] for name, col in columns.items()}
        out.append(
            new(
                "FocalMechanism",
                nodal_planes=nodal,
                principal_axes=principal,
                station_polarity_count=counts[i],
                **values,
            )
        )
    return out


def build_magnitudes(df: pd.DataFrame, k) -> list:
    """Magnitudes of the rows of a magnitudes table."""
    c = _Columns(df, k)
    columns = {
        "resource_id": c.rids("resource_id"),
        "mag": c["mag"],
        "mag_errors": c.errors("mag_"),
        "magnitude_type": c["magnitude_type"],
        "origin_id": c.rids("origin_id"),
        "method_id": c.rids("method_id"),
        "station_count": c.ints("station_count"),
        "azimuthal_gap": c["azimuthal_gap"],
        "evaluation_mode": c["evaluation_mode"],
        "evaluation_status": c["evaluation_status"],
        "creation_info": c.creation_infos(),
        "comments": c["comments"],
        "station_magnitude_contributions": c["station_magnitude_contributions"],
    }
    new = k.new
    return [
        new("Magnitude", **{name: col[i] for name, col in columns.items()})
        for i in range(len(df))
    ]


def group(objs: list, keys: list) -> dict:
    """The objects of each key, in order."""
    out: dict[str, list] = {}
    for o, key in zip(objs, keys, strict=True):
        out.setdefault(key, []).append(o)
    return out


def build_children(tables, k) -> dict[str, dict[str, list]]:
    """
    Children of each event, by table name and event id (origins carry
    their arrivals).
    """

    def by_event(name, objs):
        return group(objs, getattr(tables, name)["event_id"].tolist())

    # By (event, origin): origin ids may repeat across events.
    arrivals = group(
        build_arrivals(tables.arrivals, k),
        list(
            zip(
                tables.arrivals["event_id"].tolist(),
                tables.arrivals["origin_id"].tolist(),
                strict=True,
            )
        ),
    )
    return {
        "picks": by_event("picks", build_picks(tables.picks, k)),
        "origins": by_event("origins", build_origins(tables.origins, arrivals, k)),
        "amplitudes": by_event("amplitudes", build_amplitudes(tables.amplitudes, k)),
        "focal_mechanisms": by_event(
            "focal_mechanisms", build_focal_mechanisms(tables.focal_mechanisms, k)
        ),
        "magnitudes": by_event("magnitudes", build_magnitudes(tables.magnitudes, k)),
    }


CHILDREN = ("picks", "amplitudes", "focal_mechanisms", "origins", "magnitudes")


def build_events(tables, k) -> list:
    """Events of event tables, in the order of the events table."""
    children = build_children(tables, k)
    c = _Columns(tables.events, k)
    new = k.new
    descriptions = [
        ([new("EventDescription", text=t, type=ty)] if _any(t, ty) else []) + more
        for t, ty, more in zip(
            c["event_description"],
            c["event_description_type"],
            c["other_event_descriptions"],
            strict=True,
        )
    ]
    columns = {
        "resource_id": c.rids("event_id"),
        "event_type": c["event_type"],
        "event_type_certainty": c["event_type_certainty"],
        "creation_info": c.creation_infos(),
        "preferred_origin_id": c.rids("preferred_origin_id"),
        "preferred_magnitude_id": c.rids("preferred_magnitude_id"),
        "preferred_focal_mechanism_id": c.rids("preferred_focal_mechanism_id"),
        "event_descriptions": descriptions,
        "station_magnitudes": c["station_magnitudes"],
        "comments": c["comments"],
    }
    out = []
    for i, eid in enumerate(tables.events["event_id"].tolist()):
        values = {name: col[i] for name, col in columns.items()}
        for name in CHILDREN:
            values[name] = children[name].get(eid, [])
        out.append(k.finish_event(new("Event", **values)))
    return out


def build_catalog(tables, output: str = "pydantic"):
    """A pydantic or ObsPy catalog of event tables."""
    k = kit(output)
    with paused_gc():
        return k.catalog(build_events(tables, k))


__all__ = [
    "ObsPyKit",
    "PydanticKit",
    "build_catalog",
    "build_children",
    "build_events",
    "kit",
    "paused_gc",
    "read_events",
]
