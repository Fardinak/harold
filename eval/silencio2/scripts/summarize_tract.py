"""Print a Markdown table from out/tract-bench-<voice>.jsonl (the Rust runner's bench output)."""
import glob
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
print("| voice | load s | RAM after load MB | peak RAM MB | × real time (short / long) | first audio ms (median / max) | avg cores | runaways |")
print("|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(str(HERE / "out/tract-bench-*.jsonl"))):
    rows = [json.loads(line) for line in open(f) if line.startswith("{")]
    s = next(r for r in rows if r.get("summary"))
    runs = [r for r in rows if not r.get("summary")]

    def by(k, t=None):
        return [r[k] for r in runs if t is None or r["text"] == t]

    print(f"| {s['voice']} | {s['load_s']:.1f} | {s['rss_after_load_mb']:.0f} | {s['peak_rss_mb']:.0f} | "
          f"{st.median(by('x_realtime')):.1f} ({st.median(by('x_realtime', 'short')):.1f} / {st.median(by('x_realtime', 'long')):.1f}) | "
          f"{st.median(by('first_audio_ms')):.0f} / {max(by('first_audio_ms')):.0f} | {st.median(by('avg_cores')):.2f} | "
          f"{sum(by('eos_missed'))} |")
