#!/usr/bin/env python3
"""
Convert a "top-preds" TXT file (format: `YYYY-MM-DD[_HH]:<msg_id> <parent_id> -`)
into a predictions.jsonl file matching the zero-shot system's format under the
sliding-window setup (one chunk per day/session).

Each JSON line:
  {
    "chunk_id": "YYYY-MM-DD",
    "clusters": [ ... ints ... ],
    "num_conversations": <int>,
    "parents": [ ... ints ... ]
  }

Rules:
- Messages are grouped per day (YYYY-MM-DD), ignoring any hour segment if present.
- Message IDs in the TXT start at 1000; remap to contiguous 0..N-1 in ascending order.
- Parents are remapped to within-day indices; if a parent is missing or outside the day, fallback to self-parent.
- Clusters are induced by parent links (union-find), labeled by first occurrence order.
- Output uses spaces after commas (pretty JSON arrays like the reference).
"""

import sys
import re
import json
from collections import defaultdict

LINE_RE = re.compile(
    r"""
    ^\s*
    (?P<date>\d{4}-\d{1,2}-\d{1,2})        # date like 2005-6-27 or 2004-11-15
    (?:_[0-2]?\d)?                         # optional _HH (e.g., _03 or _3)
    :                                      # colon before msg id
    (?P<msg>\d+)\s+(?P<parent>\d+)\s+-\s*$
    """,
    re.VERBOSE,
)

def normalize_date(date_str: str) -> str:
    y, m, d = date_str.split("-")
    return f"{int(y):04d}-{int(m):02d}-{int(d):02d}"

def parse_top_preds(path: str):
    """
    Returns dict: { 'YYYY-MM-DD': {msg_id:int -> parent_id:int} }
    msg_id and parent_id are as in the file (>=1000), not yet zero-based.
    """
    by_day = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw or raw.startswith("#"):
                continue
            m = LINE_RE.match(raw)
            if not m:
                # tolerate odd lines quietly
                continue
            day = normalize_date(m.group("date"))
            msg = int(m.group("msg"))
            parent = int(m.group("parent"))
            by_day[day][msg] = parent
    return by_day

class DSU:
    def __init__(self, n: int):
        self.p = list(range(n))
        self.r = [0]*n
    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x
    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.r[ra] < self.r[rb]:
            self.p[ra] = rb
        elif self.r[ra] > self.r[rb]:
            self.p[rb] = ra
        else:
            self.p[rb] = ra
            self.r[ra] += 1

def chunkify_and_write(by_day, out_path: str):
    with open(out_path, "w", encoding="utf-8") as out:
        for day in sorted(by_day.keys()):
            all_msgs = sorted(by_day[day].keys())
            if not all_msgs:
                continue

            # Remap message ids to contiguous 0..N-1 for this day
            remap = {m: i for i, m in enumerate(all_msgs)}
            parents = []
            for m in all_msgs:
                p_raw = by_day[day][m]
                parents.append(remap.get(p_raw, remap[m]))

            n = len(all_msgs)

            # Build clusters via DSU from parents links
            dsu = DSU(n)
            for i, p in enumerate(parents):
                dsu.union(i, p)

            # Assign cluster labels by first appearance of each root
            label_of_root = {}
            clusters = []
            next_label = 0
            for i in range(n):
                r = dsu.find(i)
                if r not in label_of_root:
                    label_of_root[r] = next_label
                    next_label += 1
                clusters.append(label_of_root[r])

            num_conversations = next_label

            obj = {
                "chunk_id": day,
                "clusters": clusters,
                "num_conversations": num_conversations,
                "parents": parents,
            }
            # Ensure spaces after commas and after colons
            line = json.dumps(obj, separators=(', ', ': '))
            out.write(line + "\n")

def main():
    if len(sys.argv) != 3:
        print("Usage: python top_preds_to_predictions.py <input_top_preds.txt> <output_predictions.jsonl>")
        sys.exit(1)
    in_path, out_path = sys.argv[1], sys.argv[2]
    by_day = parse_top_preds(in_path)
    chunkify_and_write(by_day, out_path)
    print(f"Wrote: {out_path}")

if __name__ == "__main__":
    main()
