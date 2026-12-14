"""Run a command and sample RAM and CPU of its whole process tree.

    python3 sample_proc.py OUT.json -- harold bench ...

Every 0.5 s it reads /proc for the command and all its descendants, grouped by process name
(harold, llama-server, claude, ...). The summary has, per group and in total: peak RSS, mean RSS,
CPU seconds and average cores over the run. The timeline goes into the same JSON.
"""
import json
import os
import subprocess
import sys
import time

TICK = os.sysconf("SC_CLK_TCK")
PAGE = os.sysconf("SC_PAGE_SIZE")


def procs():
    out = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            stat = open(f"/proc/{pid}/stat").read()
            rss_pages = int(open(f"/proc/{pid}/statm").read().split()[1])
        except OSError:
            continue
        comm = stat[stat.index("(") + 1:stat.rindex(")")]
        f = stat[stat.rindex(")") + 2:].split()
        ppid = int(f[1])
        cpu = (int(f[11]) + int(f[12])) / TICK  # utime + stime
        out[int(pid)] = (ppid, comm, cpu, rss_pages * PAGE / 2**20)
    return out


def tree(root, ps):
    kids = {}
    for pid, (ppid, *_rest) in ps.items():
        kids.setdefault(ppid, []).append(pid)
    todo, seen = [root], []
    while todo:
        p = todo.pop()
        if p in ps:
            seen.append(p)
            todo.extend(kids.get(p, []))
    return seen


def group(comm):
    for g in ("harold", "llama-server", "llama-tts", "claude"):
        if comm.startswith(g[:15]):
            return g
    return comm


def main():
    out_path = sys.argv[1]
    cmd = sys.argv[sys.argv.index("--") + 1:]
    t0 = time.time()
    child = subprocess.Popen(cmd)
    cpu_seen = {}  # pid -> (group, last cpu seconds)
    timeline = []
    while child.poll() is None:
        ps = procs()
        rss = {}
        for pid in tree(child.pid, ps):
            _, comm, cpu, r = ps[pid]
            g = group(comm)
            rss[g] = rss.get(g, 0) + r
            cpu_seen[pid] = (g, cpu)
        timeline.append({"t": round(time.time() - t0, 2), "rss_mb": {k: round(v, 1) for k, v in rss.items()},
                         "cpu_s": {g: round(sum(c for gg, c in cpu_seen.values() if gg == g), 2)
                                   for g in {g for g, _ in cpu_seen.values()}}})
        time.sleep(0.5)
    wall = time.time() - t0
    groups = sorted({g for s in timeline for g in s["rss_mb"]} | {g for g, _ in cpu_seen.values()})
    summary = {"wall_s": round(wall, 1), "exit": child.returncode, "groups": {}}
    for g in groups:
        series = [s["rss_mb"].get(g, 0) for s in timeline if g in s["rss_mb"]]
        cpu = sum(c for gg, c in cpu_seen.values() if gg == g)
        summary["groups"][g] = {
            "peak_rss_mb": round(max(series, default=0), 1),
            "mean_rss_mb": round(sum(series) / len(series), 1) if series else 0,
            "cpu_s": round(cpu, 1),
            "avg_cores": round(cpu / wall, 2),
        }
    totals = [sum(s["rss_mb"].values()) for s in timeline]
    total_cpu = sum(c for _, c in cpu_seen.values())
    summary["total"] = {"peak_rss_mb": round(max(totals, default=0), 1), "cpu_s": round(total_cpu, 1),
                        "avg_cores": round(total_cpu / wall, 2)}
    json.dump({"cmd": cmd, "summary": summary, "timeline": timeline}, open(out_path, "w"), indent=1)
    print(json.dumps(summary, indent=1))
    sys.exit(child.returncode)


main()
