#!/bin/bash
# Interleaved timings of the original programs and of builds of the port's
# `files` example (PORTING.md, Performance).
#
#   compare.sh OUT REPS CASES_DIR "CASE..." "LABEL:BIN:THREADS..."
#
# CASE is NAME:MODE:INP, with NAME a directory under CASES_DIR holding the
# inputs, MODE ph2dt or reloc and INP the control file. BIN is the path of
# a `files` binary, or `orig` for $ASEIS_BIN_DIR/{ph2dt,hypoDD}. Each run
# gets a fresh directory of links to the case's inputs. One line per run is
# appended to OUT: label, case, mode, threads, repeat, 1-minute load, wall
# and user time (s), peak RSS (KB), and the port's compute time (s).
set -euo pipefail
OUT=$1; REPS=$2; CASES_DIR=$3; CASES=$4; BINS=$5
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
for rep in $(seq 1 "$REPS"); do
  for c in $CASES; do
    IFS=: read -r name mode inp <<< "$c"
    for b in $BINS; do
      IFS=: read -r label bin threads <<< "$b"
      d=$WORK/$label-$name-$mode
      rm -rf "$d"; mkdir -p "$d"
      for f in "$CASES_DIR/$name"/*; do ln -s "$f" "$d/"; done
      if [ "$mode" = ph2dt ]; then rm -f "$d/dt.ct" "$d/event.sel" "$d/station.sel"; fi
      load=$(cut -d' ' -f1 /proc/loadavg)
      if [ "$bin" = orig ]; then
        prog=$ASEIS_BIN_DIR/hypoDD
        [ "$mode" = ph2dt ] && prog=$ASEIS_BIN_DIR/ph2dt
        (cd "$d" && /usr/bin/time -f '%e %U %M' -o time.txt "$prog" "$inp" > /dev/null 2>&1 < /dev/null)
        comp=-
      else
        (cd "$d" && RAYON_NUM_THREADS=$threads /usr/bin/time -f '%e %U %M' -o time.txt \
          "$bin" "$mode" . "$inp" 2> err.txt)
        comp=$(grep -o 'compute=[0-9.]*' "$d/err.txt" | cut -d= -f2)
      fi
      read -r wall user rss < <(tail -1 "$d/time.txt")
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$label" "$name" "$mode" \
        "$threads" "$rep" "$load" "$wall" "$user" "$rss" "$comp" >> "$OUT"
    done
  done
done
