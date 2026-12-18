#!/usr/bin/env python3
"""Converts a cpp_kernel dump directory into what bench_spectron reads: manifest.json and one raw file per array.

Usage:
    python3 convert_spectron_dump.py DUMP_DIR OUT_DIR [--planes N]

The lot is laid out as spectron_bench.py --dump lays it out: the planes in interval then Stokes order, one time index per
interval, one group per Stokes in the order the planes bring them, the cube (polarization, nfreq, time, ny, nx).
manifest.json holds the config with its band slices, the channel widths, each group's slice thresholds, each plane's
indices and per-channel values, and for every large array its file, dtype and shape. The groups' pb_ivar and the
variance accumulators are not written: bench_spectron starts them at zero, as spectron_bench.py does.
"""
import argparse
import glob
import json
import os

import numpy as np


def save(out_dir, name, value):
    """Writes `value` in C order to OUT_DIR/<name>.bin, bool as uint8; returns its manifest entry."""
    value = np.ascontiguousarray(value)
    if value.dtype == np.bool_:
        value = value.view(np.uint8)
    value.tofile(os.path.join(out_dir, name + ".bin"))
    return dict(file=name + ".bin", dtype=value.dtype.name, shape=list(value.shape))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dump")
    parser.add_argument("out")
    parser.add_argument("--planes", type=int, default=0, help="its first N planes (0: all)")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    with np.load(os.path.join(args.dump, "shared.npz")) as f:
        shared = {key: f[key] for key in f.files}
    config = {key.removeprefix("config."): value.tolist() for key, value in shared.items() if key.startswith("config.")}
    config["band_slices"] = [[int(start), int(stop), str(label)] for start, stop, label in
                             zip(shared["band_slices.start"], shared["band_slices.stop"], shared["band_slices.label"])]
    baseline_flux = shared.get("run.baseline_flux")
    manifest = dict(config=config, chanwidth=shared["run.chanwidth"].tolist(),
                    baseline_flux=None if baseline_flux is None else save(args.out, "baseline_flux", baseline_flux))

    entries = []
    for path in glob.glob(os.path.join(args.dump, "plane.*.npz")):
        _, interval, label, _ = os.path.basename(path).split(".")
        entries.append((int(interval), label, path))
    entries.sort()
    if args.planes:
        entries = entries[:args.planes]
    if not entries:
        raise ValueError(f"no plane.<interval>.<Stokes>.npz under {args.dump}")
    intervals = sorted({interval for interval, _, _ in entries})

    cube = None
    groups = []
    group_index = {}
    planes = []
    for interval, label, path in entries:
        with np.load(path) as f:
            plane = {key.removeprefix("plane."): f[key] for key in f.files if key.startswith("plane.")}
        time_index = intervals.index(interval)
        if cube is None:
            n_slots, nfreq, ny, nx = plane["cube"].shape
            cube = np.memmap(os.path.join(args.out, "cube.bin"), np.float32, "w+",
                             shape=(n_slots, nfreq, len(intervals), ny, nx))
        # every Stokes of an interval saves the same cube
        cube[:, :, time_index] = plane["cube"]
        slice_threshold = plane["slice_threshold"].tolist()
        if label not in group_index:
            group_index[label] = len(groups)
            prefix = f"group.{label}."
            group = dict(label=label, slice_threshold=slice_threshold, pb_ivar=prefix + "pb_ivar" in shared)
            for key, value in shared.items():
                if key.startswith(prefix) and key != prefix + "pb_ivar":
                    group[key.removeprefix(prefix)] = save(args.out, key, value)
            groups.append(group)
        elif slice_threshold != groups[group_index[label]]["slice_threshold"]:
            raise ValueError(f"{path}: slice_threshold differs from the group's first plane; a lot has one per group")
        entry = dict(time_index=time_index, group=group_index[label], stokes_index=int(plane["stokes_index"]),
                     u_index=int(plane["u_index"]) if "u_index" in plane else None,
                     nonzero_gate=plane["nonzero_gate"].astype(int).tolist(), weights=plane["weights"].tolist())
        for name in ("bmaj", "bmin", "bpa"):
            entry[name] = plane[name].tolist() if name in plane else None
        planes.append(entry)
    cube.flush()

    manifest.update(cube=dict(file="cube.bin", dtype="float32", shape=list(cube.shape)), groups=groups, planes=planes)
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"{len(planes)} planes, {len(groups)} groups, cube {cube.shape} in {args.out}")


if __name__ == "__main__":
    main()
