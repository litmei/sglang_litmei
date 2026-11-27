#!/usr/bin/env python3
"""Roofline view of the Kunpeng graph profile jsonl.

The server writes one jsonl per rank/stage (``sglang_graph_pp*_dp*_tp*.jsonl``)
with ``{"_type": "meta"}`` and ``{"_type": "op"}`` records. Ops that carry a
shape suffix in their ``profile_name`` (and decode steps, via the meta
``seq_len_sum``) now also carry ``bytes`` and ``flops`` fields.

This script aggregates those into per-op bandwidth / throughput:

    gbps   = bytes_per_run / (total_ms / 1000) / 1e9
    gflops = flops_per_run / (total_ms / 1000) / 1e9
    ai     = flops / bytes                      (arithmetic intensity)

With ``--peak-gbps`` / ``--peak-gflops`` it also prints the efficiency (%). Ops
without traffic data (unknown formulas) are shown with empty metric columns.

Usage:
  profile_roofline.py sglang_graph_pp0_dp0_tp0.jsonl
  profile_roofline.py <dir>/sglang_graph_pp*.jsonl -o roofline.csv \
      --peak-gbps 400 --peak-gflops 1500
"""

import argparse
import glob
import json
import os


def _expand(paths):
    files = []
    for path in paths:
        if os.path.isdir(path):
            files.extend(sorted(glob.glob(os.path.join(path, "sglang_graph_pp*.jsonl"))))
        elif any(ch in path for ch in "*?["):
            files.extend(sorted(glob.glob(path)))
        else:
            files.append(path)
    if not files:
        raise SystemExit("no profile jsonl found")
    return files


def _base_name(name, split_shapes):
    if split_shapes:
        return name
    return name.partition("@")[0]


def load(files, split_shapes, keep_warmup):
    """Return {(mode, bs): {"runs": [op_list, ...], "meta": [dict, ...]}}.

    op_list entries are ``(name, dur_us, bytes, flops)``.
    """
    groups = {}
    order = []
    for path in files:
        cur_key = None
        cur_run = None

        def close():
            if cur_key is not None and cur_run is not None:
                groups[cur_key]["runs"].append(cur_run)

        for line in open(path):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = obj.get("_type")
            if kind == "meta":
                close()
                cur_key = (obj.get("forward_mode", "unknown"), obj.get("batch_size"))
                if cur_key not in groups:
                    groups[cur_key] = {"runs": [], "meta": []}
                    order.append(cur_key)
                groups[cur_key]["meta"].append(obj)
                cur_run = []
            elif kind == "op" and cur_run is not None:
                cur_run.append(
                    (
                        _base_name(obj["name"], split_shapes),
                        obj["dur_ns"] / 1000.0,
                        int(obj.get("bytes", 0) or 0),
                        int(obj.get("flops", 0) or 0),
                    )
                )
        close()

    if not keep_warmup:
        for key in groups:
            runs = groups[key]["runs"]
            if len(runs) > 1:
                groups[key]["runs"] = runs[1:]
    return order, groups


def summarize(groups, key):
    runs = groups[key]["runs"]
    num_runs = len(runs)
    if num_runs == 0:
        return [], 0.0
    durs = {}
    traffic = {}
    flops = {}
    order = []
    for run in runs:
        for name, dur, b, f in run:
            durs.setdefault(name, []).append(dur)
            traffic[name] = traffic.get(name, 0) + b
            flops[name] = flops.get(name, 0) + f
            if name not in order:
                order.append(name)
    stats = {}
    total_ms = 0.0
    for name in order:
        ds = durs[name]
        t_ms = sum(ds) / num_runs / 1000.0
        stats[name] = {
            "count": len(ds) / num_runs,
            "min_us": min(ds),
            "max_us": max(ds),
            "avg_us": sum(ds) / len(ds),
            "total_ms": t_ms,
            "bytes": traffic[name] / num_runs,
            "flops": flops[name] / num_runs,
        }
        total_ms += t_ms
    for s in stats.values():
        s["percent"] = (s["total_ms"] / total_ms * 100.0) if total_ms else 0.0
    return [(name, stats[name]) for name in order], total_ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="jsonl file(s), glob(s) or dir")
    parser.add_argument("-o", "--output", help="write CSV here (default stdout)")
    parser.add_argument(
        "--split-shapes",
        action="store_true",
        help="keep the @shape suffix as a separate row",
    )
    parser.add_argument(
        "--keep-warmup",
        action="store_true",
        help="include the first (warmup) run of each group",
    )
    parser.add_argument("--peak-gbps", type=float, default=None)
    parser.add_argument("--peak-gflops", type=float, default=None)
    args = parser.parse_args()

    order, groups = load(_expand(args.inputs), args.split_shapes, args.keep_warmup)
    lines = []
    header = (
        "op,count,min_us,max_us,avg_us,total_ms,percent,"
        "bytes,gbps,gflops,ai"
    )
    if args.peak_gbps:
        header += ",bw_eff_pct"
    if args.peak_gflops:
        header += ",flop_eff_pct"
    lines.append(header)

    for key in order:
        rows, total_ms = summarize(groups, key)
        title = (
            f"{key[0]} (batch_size={key[1]})"
            if key[1] is not None
            else key[0]
        )
        lines.append(f"## {title}")
        for name, s in rows:
            t_ms = s["total_ms"]
            gbps = (
                s["bytes"] / (t_ms / 1000.0) / 1e9 if (t_ms > 0 and s["bytes"]) else 0.0
            )
            gflops = (
                s["flops"] / (t_ms / 1000.0) / 1e9 if (t_ms > 0 and s["flops"]) else 0.0
            )
            ai = (s["flops"] / s["bytes"]) if s["bytes"] else 0.0
            line = (
                f"{name},{s['count']:.1f},{s['min_us']:.1f},{s['max_us']:.1f},"
                f"{s['avg_us']:.1f},{t_ms:.3f},{s['percent']:.1f}%,"
                f"{s['bytes']:.0f},{gbps:.1f},{gflops:.1f},{ai:.2f}"
            )
            if args.peak_gbps:
                eff = (gbps / args.peak_gbps * 100.0) if gbps else 0.0
                line += f",{eff:.1f}"
            if args.peak_gflops:
                eff = (gflops / args.peak_gflops * 100.0) if gflops else 0.0
                line += f",{eff:.1f}"
            lines.append(line)
        lines.append(f"total,,,,,{total_ms:.3f},100.0%")
        lines.append("")

    text = "\n".join(lines)
    if args.output:
        with open(args.output, "w") as f:
            f.write(text + "\n")
        print(f"wrote roofline table to {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
