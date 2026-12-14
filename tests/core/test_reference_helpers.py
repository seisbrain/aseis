"""
Tests of the core helpers that run the original programs: program lookup,
Fortran fields, working directories.
"""

from __future__ import annotations

import math
import os
import stat

import pytest

from aseis.core import fortran, programs, workdir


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


class TestHypoDDInputs:
    """The HypoDD wrapper numbers events by position, keyed as the tables
    name events (``x#2`` for a repeated id, a content id without one)."""

    @staticmethod
    def _written(path):
        event = [int(line.split()[-1]) for line in (path / "event.dat").open()]
        phase = [
            int(line.split()[-1])
            for line in (path / "phase.dat").open()
            if line[0] == "#"
        ]
        pairs = {
            tuple(int(x) for x in line.split()[1:3])
            for line in (path / "dt.cc").open()
            if line[0] == "#"
        }
        return event, phase, pairs

    def _check(self, cat, inventory, path):
        from aseis.core.relative import catalog_differential_times
        from aseis.reference.hypodd.core import write_inputs

        dt = catalog_differential_times(cat, max_separation_km=100.0)
        numbers, have_ct, have_cc = write_inputs(path, cat, inventory, dt, True, 0.1)
        n = len(cat)
        assert list(numbers.values()) == list(range(1, n + 1))
        assert have_ct and have_cc
        event, phase, pairs = self._written(path)
        assert event == phase == list(range(1, n + 1))
        assert {x for pair in pairs for x in pair} == set(event)
        assert len(pairs) == len(dt[["event_id_1", "event_id_2"]].drop_duplicates())
        return numbers

    def test_repeated_ids(self, synthetic, tmp_path):
        cat = synthetic.catalog[:2] + synthetic.catalog[:1].copy()
        numbers = self._check(cat, synthetic.inventory, tmp_path)
        assert list(numbers)[2] == f"{cat[0].resource_id.id}#2"

    def test_event_without_id(self, synthetic, tmp_path):
        cat = synthetic.catalog.copy()
        cat.events[1].resource_id = None
        numbers = self._check(cat, synthetic.inventory, tmp_path)
        assert list(numbers)[1].startswith("smi:local/aseis/event/")
