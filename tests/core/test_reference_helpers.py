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
