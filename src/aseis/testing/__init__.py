"""
Test helpers: zero-copy and thread-pool checks for the bindings.

The original programs, run as oracles for the differential tests, are in
`aseis.testing.reference`. Example datasets are in `aseis.examples`.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from obspy.geodetics import gps2dist_azimuth


def epicentral_distance(lat1, lon1, lat2, lon2) -> float:
    """WGS84 distance in m between two points."""
    return gps2dist_azimuth(lat1, lon1, lat2, lon2)[0]


def assert_strings_moved(func, *args, **kwargs):
    """
    Call ``func(*args, **kwargs)`` (a binding returning a dict of columns,
    or one column) and assert that every text column of its result was
    moved, not copied: it is a pyarrow ``large_string`` array whose buffers
    were allocated by Rust (pyarrow's memory pool did not grow during the
    call, so pyarrow copied nothing), and ``pd.array(col, dtype="str")``
    wraps the same buffers. Numeric columns are checked as numpy moves
    (``owndata`` False, with a base). Returns the result.
    """
    import pyarrow as pa

    before = pa.total_allocated_bytes()
    result = func(*args, **kwargs)
    grown = pa.total_allocated_bytes() - before
    columns = result if isinstance(result, dict) else {"result": result}
    texts = 0
    for name, col in columns.items():
        if isinstance(col, pa.Array):
            assert col.type == pa.large_string(), f"{name}: {col.type}"
            # ArrowStringArray's private _pa_array; the stubs know only ExtensionArray
            wrapped = pd.array(col, dtype="str")._pa_array.chunk(0)  # ty: ignore[missing-attribute]
            same = [b.address for b in wrapped.buffers()[1:]]
            assert same == [b.address for b in col.buffers()[1:]], name
            texts += 1
        elif isinstance(col, np.ndarray):
            assert col.flags.owndata is False and col.base is not None, name
    assert texts, "the result has no text column"
    assert grown == 0, f"pyarrow allocated {grown} bytes: a text column was copied"
    return result


#: The names of the threads of aseis's rayon pool (``aseis-<i>``).
POOL_THREAD = re.compile(r"aseis-[0-9]+")


def thread_census() -> dict[str, int]:
    """
    Linux only: the threads of this process by kind, from
    ``/proc/self/task/*/comm``, the main thread not counted. ``"aseis"``:
    workers of aseis's rayon pool (``aseis-<i>``); ``"unnamed"``: threads
    with the process's own name, as rayon's global pool workers (which
    have no name) and threads of C libraries have; ``"named"``: the rest.
    """
    tasks = Path("/proc/self/task")
    if not tasks.is_dir():
        raise RuntimeError("thread_census needs Linux (/proc/self/task)")
    main = (tasks / str(os.getpid()) / "comm").read_text().strip()
    census = Counter({"aseis": 0, "unnamed": 0, "named": 0})
    for task in tasks.iterdir():
        if task.name == str(os.getpid()):
            continue
        try:
            name = (task / "comm").read_text().strip()
        except FileNotFoundError:  # (the thread ended meanwhile)
            continue
        if POOL_THREAD.fullmatch(name):
            census["aseis"] += 1
        else:
            census["unnamed" if name == main else "named"] += 1
    return dict(census)


_POOL_CHECK = """
import json, sys
from aseis.testing import thread_census
before = thread_census()
exec(compile(sys.argv[1], "<pool check>", "exec"), {"__name__": "__pool_check__"})
print(json.dumps([before, thread_census()]))
"""


def assert_runs_on_aseis_pool(
    code: str, *, threads: int = 2, env: dict | None = None, timeout: float = 300
) -> dict[str, int]:
    r"""
    Linux only: run ``code`` (Python source calling aseis) in a new Python
    process with ``RAYON_NUM_THREADS=threads`` and assert that its parallel
    work ran on aseis's pool, not rayon's global one: afterwards the
    process has ``threads`` ``aseis-<i>`` threads and no unnamed thread
    that was not there before ``code`` ran (rayon's global pool, built on
    first use in a new process, leaves its unnamed workers running).
    Returns the census after the call (`thread_census()`).

    A program test passes the calls of its entry points::

        from aseis import testing

        testing.assert_runs_on_aseis_pool(
            "import aseis.source.hash as ahash\n"
            "from aseis import testing\n"
            "d = testing.make_synthetic_dataset()\n"
            "ahash.focal_mechanisms(d.catalog, d.inventory, d.model)\n",
            threads=3,
        )

    ``_pool_threads()`` alone cannot show this: it builds aseis's pool
    itself, whatever the program's binding used.
    """
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",  # (no library threads to confuse)
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        **(env or {}),
        "RAYON_NUM_THREADS": str(threads),
    }
    proc = subprocess.run(
        [sys.executable, "-c", _POOL_CHECK, code],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    before, after = json.loads(proc.stdout.strip().splitlines()[-1])
    new = after["unnamed"] - before["unnamed"]
    assert new == 0, (
        f"{new} unnamed thread(s) appeared: parallel work ran outside aseis's pool "
        "(use common::detach, not py.detach)"
    )
    assert after["aseis"] == threads, (
        f"{after['aseis']} aseis pool threads, not {threads}: the code ran no "
        "parallel work on aseis's pool"
    )
    return after


__all__ = [
    "POOL_THREAD",
    "assert_runs_on_aseis_pool",
    "assert_strings_moved",
    "epicentral_distance",
    "thread_census",
]
