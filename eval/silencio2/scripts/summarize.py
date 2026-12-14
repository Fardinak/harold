"""Print a Markdown table from out/bench-*.json."""
import glob
import json
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
print("| config | load s | RAM after load MB | peak RAM MB | × real time (short / long) | first audio ms (median / max) | avg cores | peak CPU % |")
print("|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(str(HERE / "out/bench-*.json"))):
    r = json.load(open(f))
    runs = r["runs"]

    def by(k, t=None):
        return [x[k] for x in runs if t is None or x["text"] == t]

    name = Path(f).stem.removeprefix("bench-")
    print(f"| {name} | {r['load_s']:.1f} | {r['rss_after_load_mb']:.0f} | {r['peak_rss_mb']:.0f} | "
          f"{st.median(by('x_realtime')):.1f} ({st.median(by('x_realtime', 'short')):.1f} / {st.median(by('x_realtime', 'long')):.1f}) | "
          f"{st.median(by('first_audio_s')) * 1000:.0f} / {max(by('first_audio_s')) * 1000:.0f} | "
          f"{st.median(by('avg_cores')):.2f} | {max(by('peak_cpu_pct')):.0f} |")
