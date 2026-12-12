import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RID = re.compile(rb'"record_id"\s*:\s*"([^"]+)"')
COL = re.compile(rb'"collected_at"\s*:\s*"([^"]+)"')
res = Path(__file__).with_suffix(".txt")
res.write_text("started\n", encoding="utf-8")

master, channels, master_max = set(), set(), ""
for line in open(REPO / "output_classified/masters/posts_classified.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if r.get("platform") == "youtube":
        master.add(r["record_id"])
        channels.add(r.get("author_id"))
        master_max = max(master_max, r.get("collected_at") or "")

raw = upto = 0
ids, ids_upto = set(), set()
files = [p for p in (REPO / "output" / "youtube").rglob("*.jsonl") if "posts" in p.parts]
for p in files:
    with p.open("rb") as fh:
        for line in fh:
            m = RID.search(line)
            if not m:
                continue
            rid = m.group(1).decode("utf-8", "replace")
            c = COL.search(line)
            ts = c.group(1).decode() if c else ""
            raw += 1
            ids.add(rid)
            if ts and ts <= master_max:
                upto += 1
                ids_upto.add(rid)

res.write_text("\n".join([
    f"posts master: {len(master):,} YouTube videos from {len(channels):,} channels; latest collected_at {master_max}",
    f"raw video files: {len(files):,}",
    f"raw video records, all: {raw:,}  unique ids {len(ids):,}",
    f"raw video records up to snapshot: {upto:,}  unique ids {len(ids_upto):,}",
    f"master videos found in raw: {len(master & ids):,} of {len(master):,}",
    f"raw ids not in master: {len(ids - master):,}",
]) + "\n", encoding="utf-8")
