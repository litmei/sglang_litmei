import json
import os


def write_profiles(path, rows):
    # One append write per flush: per-record json.dump flushes (each a NFS
    # round trip) are slow and jittery, skewing cross-rank arrival times and
    # inflating in-graph comm ops (e.g. moe_comm_barrier_kunpeng).
    # rows: iterable of (row, op_names, meta) or
    #       (row, op_names, meta, op_metrics), where op_metrics is a list of
    #       (bytes, flops) aligned with op_names.
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lines = []
    for record in rows:
        if len(record) == 4:
            row, op_names, meta, op_metrics = record
        else:
            row, op_names, meta = record
            op_metrics = None
        lines.append(json.dumps({"_type": "meta",
                                 "ts_ns": row[0],
                                 "dur_ns": row[-1] - row[0],
                                 **meta}))
        for i, name in enumerate(op_names):
            event = {"_type": "op",
                     "name": name,
                     "ts_ns": row[i],
                     "dur_ns": row[i + 1] - row[i]}
            if op_metrics is not None and i < len(op_metrics):
                traffic, flops = op_metrics[i]
                event["bytes"] = int(traffic)
                event["flops"] = int(flops)
            lines.append(json.dumps(event))
    with open(path, "a") as f:
        f.write("\n".join(lines) + "\n")


def write_profile(path, row, op_names, meta):
    write_profiles(path, [(row, op_names, meta)])
