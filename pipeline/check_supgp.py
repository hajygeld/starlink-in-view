"""Exit with an error unless a downloaded SupGP file is a usable list of orbit records.

refresh.sh runs this before a new download replaces the cached copy, so an error page or a
truncated reply from CelesTrak can never overwrite the last good file.

    python pipeline/check_supgp.py work/raw/supgp.new.json
"""
import json
import sys

MIN_RECORDS = 1000

try:
    recs = json.load(open(sys.argv[1], encoding="utf-8"))
except (OSError, ValueError) as e:
    sys.exit(f"CelesTrak reply could not be read as JSON: {e}")
if not isinstance(recs, list) or len(recs) < MIN_RECORDS:
    sys.exit(f"CelesTrak reply is not a usable orbit list ({type(recs).__name__}, "
             f"{len(recs) if hasattr(recs, '__len__') else 0} items)")
missing = sum(1 for r in recs if not (isinstance(r, dict) and "NORAD_CAT_ID" in r and "EPOCH" in r))
if missing > len(recs) // 100:
    sys.exit(f"{missing} of {len(recs)} records lack a catalogue number or epoch")
print(f"CelesTrak reply: {len(recs)} orbit records")
