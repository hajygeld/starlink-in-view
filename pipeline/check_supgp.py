"""Exit with an error unless a downloaded SupGP file is a usable list of orbits.

refresh.sh runs this before a new download replaces the cached copy, so an error page, a
truncated reply or a list that looks right but cannot be used can never overwrite the last good
file. The file is read with the same OMM parser as live_propagate.py; repeated catalog numbers
count once. When the cached file is given with --previous, the new one must keep at least 90% of
its usable satellites.

    python pipeline/check_supgp.py work/raw/supgp.new.json [--previous cache/supgp.json]
"""
import argparse
import json
import sys

from sgp4 import omm
from sgp4.api import Satrec

MIN_SATELLITES = 1000
MIN_SHARE_OF_PREVIOUS = 0.9


def usable(path):
    """Number of distinct satellites whose OMM record SGP4 can initialize."""
    try:
        recs = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError) as e:
        sys.exit(f"{path} could not be read as JSON: {e}")
    if not isinstance(recs, list):
        sys.exit(f"{path} is not a list of orbit records ({type(recs).__name__})")
    ids = set()
    for r in recs:
        try:
            s = Satrec()
            omm.initialize(s, {k: str(v) for k, v in r.items()})
            ids.add(int(r["NORAD_CAT_ID"]))
        except Exception:  # noqa: BLE001 - any unreadable record simply does not count
            pass
    return len(recs), len(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--previous", help="the cached file the new one would replace")
    a = ap.parse_args()
    n, ok = usable(a.file)
    if ok < MIN_SATELLITES:
        sys.exit(f"CelesTrak reply has {ok} usable satellites in {n} records; at least {MIN_SATELLITES} are needed")
    if a.previous:
        _, before = usable(a.previous)
        if ok < MIN_SHARE_OF_PREVIOUS * before:
            sys.exit(f"CelesTrak reply has {ok} usable satellites, against {before} in the cached file")
    print(f"CelesTrak reply: {ok} usable satellites in {n} records")


if __name__ == "__main__":
    main()
