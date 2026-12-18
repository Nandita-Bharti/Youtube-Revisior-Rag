"""Golden-set retrieval hit rate - the only honest way to know if a change helped."""
import json
from pathlib import Path

from .config import MAX_DISTANCE
from .index import search


def run_eval(path: str = "eval/golden.json") -> dict:
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    hits = total = 0
    ref_ok = ref_total = 0
    misses = []
    for it in items:
        results = search(it["q"], 5)
        if it.get("expect_refusal"):           # out-of-syllabus: nothing should pass the distance guard
            ref_total += 1
            passed = [d for _, d in results if d <= MAX_DISTANCE]
            if not passed:
                ref_ok += 1
            else:
                misses.append({"q": it["q"], "why": "should refuse", "best_distance": round(min(passed), 3)})
            continue
        total += 1
        lo = it["expect_around_sec"] - it.get("tolerance_sec", 120)
        hi = it["expect_around_sec"] + it.get("tolerance_sec", 120)
        ok = any(c.video_id == it["expect_video_id"] and c.start_sec <= hi and c.end_sec >= lo
                 for c, _ in results)
        if ok:
            hits += 1
        else:
            misses.append({"q": it["q"], "why": "not in top-5",
                           "got": [(c.video_title, c.timestamp, round(d, 3)) for c, d in results[:3]]})
    return {"hit_rate_at_5": round(hits / total, 3) if total else None, "n": total,
            "refusal_accuracy": round(ref_ok / ref_total, 3) if ref_total else None,
            "misses": misses}
