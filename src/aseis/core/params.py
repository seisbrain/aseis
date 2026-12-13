"""
One source of parameter defaults.

Public functions take flat keyword arguments that default to ``None``; the
binding fills the Rust default for ``None``, so each default lives in the
Rust crate only. The binding exports them as ``DEFAULTS`` and the Python
module re-exports them read-only::

    from aseis._aseis import hash as _hash
    from aseis.core.params import Defaults

    DEFAULTS = Defaults(_hash.DEFAULTS)

    def focal_mechanisms(catalog, *, n_trials=None, seed=None, max_depth=None):
        _hash.focal_mechanisms(..., **DEFAULTS.given(n_trials=n_trials, seed=seed))
        depth = DEFAULTS.value("max_depth", max_depth)  # where Python needs it
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any


class Defaults(Mapping):
    """A read-only mapping of parameter names to their (Rust) defaults."""

    def __init__(self, values: Mapping[str, Any]):
        self._values = dict(values)

    def __getitem__(self, name: str) -> Any:
        return self._values[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return f"Defaults({self._values!r})"

    def _check(self, names) -> None:
        unknown = sorted(set(names) - set(self._values))
        if unknown:
            raise TypeError(
                f"unknown parameter(s) {unknown}; known: {sorted(self._values)}"
            )

    def value(self, name: str, value: Any) -> Any:
        """``value``, or the default of ``name`` when ``value`` is None."""
        self._check([name])
        return self._values[name] if value is None else value

    def resolve(self, **kwargs: Any) -> dict[str, Any]:
        """The keyword arguments with every None replaced by its default."""
        self._check(kwargs)
        return {k: self._values[k] if v is None else v for k, v in kwargs.items()}

    def given(self, **kwargs: Any) -> dict[str, Any]:
        """
        The keyword arguments that are not None, to pass on to a binding
        that fills the defaults itself. Unknown names raise ``TypeError``.
        """
        self._check(kwargs)
        return {k: v for k, v in kwargs.items() if v is not None}


__all__ = ["Defaults"]
