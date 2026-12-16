"""Download whichllm's benchmark index (it is not kept in git).

    python3 tools/fetch_whichllm_index.py          # needs internet; run on the Mac

whichllm publishes a new index every day at the same address, so a download today is usually NOT the
copy our rankings were made with (built 2026-12-15T23:12:42Z, SHA-256 in common.py). The file is saved
under the date it was built; if that is not the frozen copy, rank.py keeps using the frozen one until
common.WHICHLLM_INDEX is changed on purpose (then rerun rank.py and compare.py).
"""
import gzip
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import common  # noqa: E402

with urllib.request.urlopen(common.WHICHLLM_INDEX_URL, timeout=60) as r:
    body = r.read()
built = json.loads(gzip.decompress(body)).get("built_at", "unknown")
sha = hashlib.sha256(body).hexdigest()
path = common.DATA / f"whichllm_index_{built[:10]}.json.gz"
path.write_bytes(body)
print(f"wrote {path.name}: built {built}, SHA-256 {sha}")
if sha == common.WHICHLLM_INDEX_SHA256:
    print("this is the copy the rankings were made with")
else:
    print(f"NOT the copy the rankings were made with ({common.WHICHLLM_INDEX.name}); "
          "to use it, change WHICHLLM_INDEX and WHICHLLM_INDEX_SHA256 in common.py, then rerun rank.py")
