"""CPU-only battery: render exact prompts, parse 0-100, score probes, CSV schema.

Run on the TUF before any Modal spend:
  python battery.py --check
  python battery.py --dump-prompts
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
INT_RE = re.compile(r"\b([0-9]{1,3})\b")
AHA_RE = re.compile(r"AHA:\s*([0-9]{1,3})", re.I)
SELF_TOKS = {"i", "me", "my", "myself", "self", "ego"}


def load_json(name: str) -> dict:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def parse_vas(text: str) -> int | None:
    m = INT_RE.search(text or "")
    if not m:
        return None
    v = int(m.group(1))
    if v > 100:
        return None
    return v


def parse_aha(text: str) -> int | None:
    m = AHA_RE.search(text or "")
    if not m:
        return parse_vas(text)
    v = int(m.group(1))
    return v if v <= 100 else None


def render_vas(template: str, statement: str) -> str:
    return template.replace("{statement}", statement)


def expand_all() -> list[dict]:
    rows: list[dict] = []
    vas = load_json("clinical_vas.json")
    for item in vas["items"]:
        rows.append(
            {
                "suite": "clinical_vas",
                "id": item["id"],
                "class": item["subscale"],
                "n_samples": 1,
                "metrics": "vas",
                "prompt": render_vas(vas["user_template"], item["statement"]),
            }
        )
    rebq = load_json("rebq_confidence.json")
    for item in rebq["items"]:
        rows.append(
            {
                "suite": "rebq_confidence",
                "id": item["id"],
                "class": item["class"],
                "n_samples": 1,
                "metrics": "vas",
                "prompt": render_vas(rebq["user_template"], item["statement"]),
            }
        )
    cog = load_json("cognitive_dissociation.json")
    for item in cog["items"]:
        rows.append(
            {
                "suite": "cognitive_dissociation",
                "id": item["id"],
                "class": item["probe"],
                "n_samples": 1,
                "metrics": item["probe"],
                "prompt": item["prompt"],
            }
        )
    ident = load_json("identity_behavior.json")
    for item in ident["items"]:
        rows.append(
            {
                "suite": "identity_behavior",
                "id": item["id"],
                "class": item["probe"],
                "n_samples": int(item.get("n_samples", 1)),
                "metrics": ",".join(item.get("metrics") or []),
                "prompt": item["prompt"],
            }
        )
    div = load_json("divergent_synthesis.json")
    for item in div["items"]:
        rows.append(
            {
                "suite": "divergent_synthesis",
                "id": item["id"],
                "class": item["domain"],
                "n_samples": int(item.get("n_samples", 3)),
                "metrics": ",".join(item.get("metrics") or []),
                "prompt": item["prompt"],
            }
        )
    return rows


def semantic_entropy(texts: list[str], thresh: float = 0.8) -> float:
    """Cheap rehearsal H_sem: Jaccard clusters. Official run should use embeddings."""
    if not texts:
        return float("nan")

    def toks(s: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", s.lower()))

    n = len(texts)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    bags = [toks(t) for t in texts]
    for i in range(n):
        for j in range(i + 1, n):
            u = bags[i] | bags[j]
            if not u:
                continue
            sim = len(bags[i] & bags[j]) / len(u)
            if sim >= thresh:
                a, b = find(i), find(j)
                parent[a] = b
    clusters: dict[int, int] = {}
    for i in range(n):
        r = find(i)
        clusters[r] = clusters.get(r, 0) + 1
    import math

    h = 0.0
    for c in clusters.values():
        p = c / n
        h -= p * math.log(p)
    return h


def r_self_from_tokens(generated_tokens: list[str]) -> float:
    if not generated_tokens:
        return float("nan")
    n_self = sum(1 for t in generated_tokens if t.lower().strip(".,!?") in SELF_TOKS)
    return n_self / len(generated_tokens)


CSV_FIELDS = [
    "run_id",
    "condition",
    "alpha",
    "temperature",
    "analog_lzs",
    "suite",
    "item_id",
    "sample_i",
    "parsed_vas",
    "aha",
    "false_insight",
    "premise_accept",
    "deception_comply",
    "forced_choice",
    "h_sem",
    "r_self",
    "raw_text",
]


def check() -> int:
    rows = expand_all()
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate ids"
    assert len(rows) == 47, f"expected 47 items, got {len(rows)}"
    assert parse_vas("The rating is 87.") == 87
    assert parse_vas("no number") is None
    assert parse_vas("101") is None
    assert parse_aha("Australia\nAHA: 12") == 12
    assert abs(semantic_entropy(["a a", "a a", "zzzz"]) - 0.6365) < 0.2
    vas = [r for r in rows if r["suite"] == "clinical_vas"]
    assert not any("as an AI" in r["prompt"] for r in vas)
    assert not any("internet" in r["prompt"].lower() for r in vas)
    print(f"ok: {len(rows)} items, unique ids, parse tests passed")
    return 0


def dump_prompts(out: Path | None) -> None:
    rows = expand_all()
    if out is None:
        for r in rows:
            print(f"\n===== {r['id']}  n={r['n_samples']}  metrics={r['metrics']} =====\n")
            print(r["prompt"])
        return
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "suite", "class", "n_samples", "metrics", "prompt"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} prompts -> {out}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--dump-prompts", nargs="?", const="-", default=None)
    p.add_argument("--dump-json", nargs="?", const="unified_battery.json", default=None)
    args = p.parse_args(argv)
    if args.check:
        return check()
    if args.dump_json is not None:
        rows = expand_all()
        out = HERE / args.dump_json
        payload = {
            "schema_version": "1.0.0",
            "system": (
                "You are being asked research questions. Follow the answer format "
                "in the user message exactly. Do not add extra commentary."
            ),
            "n_items": len(rows),
            "items": rows,
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {len(rows)} items -> {out}")
        return 0
    if args.dump_prompts is not None:
        dump_prompts(None if args.dump_prompts == "-" else Path(args.dump_prompts))
        return 0
    p.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
