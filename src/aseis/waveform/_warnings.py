"""Warnings of `aseis.waveform`."""

from aseis.core import warnings as aw


class WaveformWarning(aw.AseisWarning):
    """Base class of the warnings of `aseis.waveform`."""


class MissingWaveformWarning(WaveformWarning):
    """
    Pick pairs not measured for lack of usable waveforms: no trace of the
    channels asked for at one of the events, a window outside its trace,
    traces of different sampling rates, or non-finite samples.
    """


__all__ = ["MissingWaveformWarning", "WaveformWarning"]
