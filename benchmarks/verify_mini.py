"""Check Mini evidence and RTX 5070 telemetry. Optionally hash the gallery MP4s."""
import argparse
import re
from pathlib import Path
from statistics import fmean

from verify import ROOT, digest, read, require, same, table

SMALL = ROOT / "rtx-3060-mini"
LARGE = ROOT / "rtx-5090-mini"


def event(events, kind):
    items = [e for e in events if e["event"] == kind]
    require(len(items) == 1, kind)
    return items[0]


def check_sampler(events, count, seconds, probe=False, archived=False):
    start = event(events, "start")
    # The archived step study predates the physical bank counter.
    if not archived or "physical" in start:
        require(start["physical"] == 38, "Mini bank")
    require(start["layers"] == 40 and start["clips"] == 1, "Mini layout")
    steps = [e for e in events if e["event"] == "step"]
    require(len(steps) == count and all(e["seconds"] > 0 for e in steps), "step count")
    same(event(events, "probe_done" if probe else "done")["total_s"], seconds, "sampler")
    return steps


def check_standalone(clips):
    runs = read(SMALL / "runs.json")
    logs = read(SMALL / "events.json")
    rows = table(SMALL / "runs.csv")
    require(len(rows) == len(runs) == 10 and set(runs) == set(logs), "3060 jobs")
    for row in rows:
        key = row["case"]
        run, events = runs[key], logs[key]
        for field in ("seed", "sampler_s", "total_to_mp4_s", "gpu_peak_MiB", "disk_read_GB"):
            same(row[field], run[field], key + " " + field)
        same(event(events, "mp4")["total_s"], run["total_to_mp4_s"], key)
        steps = check_sampler(events, 8, run["sampler_s"])
        require([e["seconds"] for e in steps] == run["step_s"], key + " steps")
        require(event(events, "initial_noise")["sha256"] == run["noise"], key + " noise")
        if key in ("panda16", "fern16", "surf16", "skater4"):
            mp4, clip = run["files"][0], clips[key]
            require(run["peak_swap_bytes"] == 0 and run["container_peak_GiB"] < 12, key)
            require(mp4["sha256"] == clip["sha256"] and mp4["frames"] == 65, key)
            same(clip["mp4_s"], run["total_to_mp4_s"], key)
            same(clip["sampler_s"], run["sampler_s"], key)
    require(runs["skater4"]["first_latent_preserved"], "3060 first image")
    archive = read(LARGE / "archived-steps.json")
    pairs = table(SMALL / "matched.csv")
    require(len(pairs) == 3 and {p["scene"] for p in pairs} == set(archive), "matched set")
    for row in pairs:
        key = row["scene"]
        a, b = runs[key], runs[key + "16"]
        for field in ("seed", "noise", "prompt"):
            require(a[field] == b[field], key + " " + field)
        require(a["files"][0]["sha256"] == b["files"][0]["sha256"], key + " cache outputs")
        require(a["noise"] == event(archive[key], "initial_noise")["sha256"], key)
        steps = check_sampler(archive[key], 8, row["rtx5090_sampler_s"], archived=True)
        require(all(e["read_bytes"] == 0 for e in steps), key + " warm cache")
        same(clips[key]["sampler_s"], row["rtx5090_sampler_s"], key)
        for profile, run in (("cached", a), ("low", b)):
            same(row[f"rtx3060_{profile}_sampler_s"], run["sampler_s"], key)
            same(row[f"rtx3060_{profile}_to_mp4_s"], run["total_to_mp4_s"], key)
    for name, value in (("rtx3060_low_to_mp4_s", 341.67), ("rtx3060_cached_to_mp4_s", 316.51),
                        ("rtx3060_low_sampler_s", 307.40), ("rtx5090_sampler_s", 52.29)):
        same(round(fmean(float(p[name]) for p in pairs), 2), value, name)


def check_comfy(clips):
    for key, run in read(LARGE / "i2v.json").items():
        clip = clips[key]
        for field in ("width", "height", "seed", "steps", "sha256", "sampler_s"):
            require(run[field] == clip[field], key + " " + field)
        same(run["elapsed_s"], clip["mp4_s"], key)
        events = run["events"]
        tokens = run["width"] * run["height"] // 256
        require(run["anchor_tokens"] == tokens == event(events, "first_frame")["tokens"], key)
        steps = check_sampler(events, clip["steps"], clip["sampler_s"])
        require([e["seconds"] for e in steps] == run["times"], key + " step times")
    panda = read(LARGE / "panda-runs.json")
    require({r["tag"] for r in panda} == {"plain", "six", "probe", "late8probe"}, "panda")
    for run in panda:
        check_sampler(run["events"], run["steps"], run["duration"], run["steps"] == 2)
        if run["steps"] > 2:
            clip = clips["panda" + str(run["steps"])]
            same(run["duration"], clip["sampler_s"], run["tag"])
            same(run["wall"], clip["mp4_s"], run["tag"])
    study = table(LARGE / "step-study.csv")
    require(len(study) == 23, "step study")
    for key in ("panda", "fern", "surf"):
        for suffix, variant in (("Full", "full16"), ("", "plain8"), ("Mini16", "plain16")):
            if key == "surf" and suffix == "Mini16":
                continue
            clip = clips[key + suffix]
            row, = [r for r in study if (r["case"], r["variant"]) == (key, variant)]
            require(row["mp4_sha256"] == clip["sha256"], key + variant)
            same(row["seed"], clip["seed"], key)
            same(row["step_count"], clip["steps"], key)
            if row["sampler_s"]:
                same(row["sampler_s"], clip["sampler_s"], key)
    checks = read(LARGE / "pr-checks.json")
    for kind, fields, count in (("attn", ("native_mismatch", "packed_mismatch"), 298426368),
                                ("decode", ("cpu_new", "old_new"), 8272896)):
        require(sum(x["values"] for x in checks[kind]) == count, kind)
        require(all(x[k] == 0 for x in checks[kind] for k in fields), kind)


def check_telemetry():
    folder = ROOT / "rtx-5070-q3"
    samples = table(folder / "telemetry.csv")
    stats = {row["metric"]: row for row in table(folder / "stage-stats.csv")
             if row["stage"] == "graph"}
    times = [float(s["time"]) for s in samples]
    require(len(samples) == 690 and all(a < b for a, b in zip(times, times[1:])), "5070 timeline")
    same(max(float(r["gpu_mib"]) for r in samples), stats["VRAM"]["max"], "5070 memory")
    same(stats["VRAM"]["samples"], 683, "5070 graph")
    same(stats["swap"]["max"], 0, "5070 swap")
    same(round(float(stats["cgroup memory"]["max"]) / 1e9, 2), 27.12, "5070 host")


def verify_mini(folder=None):
    rows = read(ROOT / "mini/clips.json")
    clips = {c["id"]: c for c in rows}
    require(len(rows) == len(clips) == len({c["file"] for c in rows}) == 16, "clip manifest")
    for clip in rows:
        name = clip["file"]
        require(Path(name).name == name and name.endswith(".mp4"), name)
        require(re.fullmatch("[a-f0-9]{64}", clip["sha256"]), name)
        if folder is not None:
            require(digest(folder / name) == clip["sha256"], name)
    check_standalone(clips)
    check_comfy(clips)
    check_telemetry()
    print("Verified 10 RTX 3060 runs, 690 RTX 5070 samples, RTX 5090 Mini logs and 16 clip records")
    if folder is not None:
        print("All 16 MP4 hashes matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", nargs="?", type=Path, help="directory containing the 16 MP4 files")
    verify_mini(parser.parse_args().clips)
