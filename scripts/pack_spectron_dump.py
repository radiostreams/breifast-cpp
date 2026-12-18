#!/usr/bin/env python3
"""Packs a cpp_kernel dump directory for upload, or unpacks it back.

Usage:
    python3 pack_spectron_dump.py pack DUMP_DIR PACKED_DIR [--workers N] [--level L]
    python3 pack_spectron_dump.py unpack PACKED_DIR DUMP_DIR [--workers N]

pack turns each <name>.npz of DUMP_DIR (shared.npz and the plane.<interval>.<Stokes>.npz) into
PACKED_DIR/<name>.shuffled.npz.zst: an uncompressed npz holding each array byte-shuffled (its bytes grouped by their
position in an element: (itemsize, size) uint8), its dtype and shape in __layout__, compressed with zstd. Grouping the
bytes puts the float exponents together, which zstd compresses much better than the npz's deflate does the plain
arrays. unpack restores every <name>.npz, its arrays bit for bit, compressed as cpp_kernel's dump writes them.

Needs the zstd command.
"""
import argparse
import glob
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SUFFIX = ".shuffled.npz.zst"


def pack_file(path, packed_dir, level, threads):
    name = os.path.basename(path).removesuffix(".npz")
    shuffled_path = os.path.join(packed_dir, name + ".shuffled.npz")
    with np.load(path) as f:
        arrays = {key: f[key] for key in f.files}
    layout = {key: [value.dtype.str, list(value.shape)] for key, value in arrays.items()}
    # C order: np.save keeps a transposed view in Fortran order, which is the unshuffled bytes
    shuffled = {key: np.ascontiguousarray(value.reshape(-1).view(np.uint8).reshape(-1, value.itemsize).T)
                for key, value in arrays.items()}
    np.savez(shuffled_path, __layout__=np.array(json.dumps(layout)), **shuffled)
    subprocess.run(["zstd", f"-{level}", f"-T{threads}", "-q", "--rm", "-f", shuffled_path], check=True)
    return os.path.getsize(path), os.path.getsize(shuffled_path + ".zst")


def unpack_file(path, dump_dir):
    name = os.path.basename(path).removesuffix(SUFFIX)
    shuffled_path = os.path.join(dump_dir, name + ".shuffled.npz")
    subprocess.run(["zstd", "-d", "-q", "-f", "-o", shuffled_path, path], check=True)
    with np.load(shuffled_path) as f:
        layout = json.loads(str(f["__layout__"]))
        arrays = {key: np.ascontiguousarray(f[key].T).view(np.dtype(dtype)).reshape(shape)
                  for key, (dtype, shape) in layout.items()}
    os.remove(shuffled_path)
    np.savez_compressed(os.path.join(dump_dir, name + ".npz"), **arrays)
    return os.path.getsize(path), os.path.getsize(os.path.join(dump_dir, name + ".npz"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["pack", "unpack"])
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--level", type=int, default=19, help="zstd level, for pack")
    args = parser.parse_args()

    os.makedirs(args.destination, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        if args.mode == "pack":
            paths = sorted(glob.glob(os.path.join(args.source, "*.npz")))
            cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
            threads = max(1, cpus // args.workers)
            sizes = list(pool.map(pack_file, paths, [args.destination] * len(paths), [args.level] * len(paths),
                                  [threads] * len(paths)))
        else:
            paths = sorted(glob.glob(os.path.join(args.source, "*" + SUFFIX)))
            sizes = list(pool.map(unpack_file, paths, [args.destination] * len(paths)))
    before = sum(size[0] for size in sizes)
    after = sum(size[1] for size in sizes)
    print(f"{args.mode}: {len(paths)} files, {before / 1e9:.2f} GB to {after / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
