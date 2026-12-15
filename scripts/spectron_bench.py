#!/usr/bin/env python3
"""Benchmark of process_lot_spectron on a synthetic lot, until a lot dumped from procres is available.

Usage:
    python3 spectron_bench.py [--ny 3072] [--nx 3072] [--nfreq 8] [--times 8] [--stokes 1] [--polarized]
                              [--slices singles+full] [--estimator rms|mad] [--sources 300]
                              [--threads T] [--gpu] [--repeat R] [--warmup W] [--json PATH]

The lot is a (polarization, nfreq, time, ny, nx) float32 cube, as procres loads one: Gaussian noise with point sources
whose flux changes across the band, one plane per (time, Stokes slot). With --polarized, the slots are Q and U and
each plane forms P from them. The settings default to those of lot_diff36_cpp (the process_lot lot) where it has
them. The cube and the accumulators are restored before each run, outside the timing.
"""
import argparse
import json
import os
import platform
import socket
import time

import numpy as np

import breifast_helpers

NOISE = 1e-3


def band_slices(nfreq, kind):
    singles = [(b, b + 1, f"B{b}") for b in range(nfreq)]
    full = [(0, nfreq, f"B0~{nfreq - 1}")]
    return {"singles": singles, "full": full, "singles+full": singles + full}[kind]


def make_config(args, slices):
    cfg = breifast_helpers.SpectronConfig()
    cfg.ny, cfg.nx, cfg.nfreq = args.ny, args.nx, args.nfreq
    cfg.set_band_slices(slices)
    cfg.subtract_mean = True
    cfg.noise_estimator = args.estimator
    cfg.boxsize = args.boxsize
    cfg.inner_boxsize = 10
    cfg.full_bandwidth = float(args.nfreq)
    cfg.reject_noise_threshold = 10.0
    cfg.histogram_detail = 1
    cfg.max_sigma_bin = 200
    cfg.nominal_peaks = True
    cfg.threshold = 6.0
    cfg.flood_cell_max = 8
    cfg.flood_cell_size = 256
    cfg.edge_margin = 10
    cfg.min_sigma_rms = 3.0
    cfg.beam_size = True
    rng = np.random.default_rng(7)
    cfg.dipole_source_x = list(rng.uniform(0, args.nx, 20))
    cfg.dipole_source_y = list(rng.uniform(0, args.ny, 20))
    cfg.dipole_source_flux = list(rng.uniform(0.01, 0.1, 20))
    cfg.dipole_radius = 2.5
    return cfg


def add_sources(plane_cube, rng, n_sources):
    """Adds `n_sources` Gaussian point sources (sigma 1.5 pixels) to a (nfreq, ny, nx) cube, 5 to 50 sigma, of
    either sign, with a flux that follows a power law across the band."""
    nfreq, ny, nx = plane_cube.shape
    half = 5
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    ys = rng.integers(half, ny - half, n_sources)
    xs = rng.integers(half, nx - half, n_sources)
    amps = rng.uniform(5, 50, n_sources) * NOISE * rng.choice([-1, 1], n_sources)
    alphas = rng.uniform(-2, 2, n_sources)
    freqs = np.linspace(0.8, 1.2, nfreq)
    for y, x, amp, alpha in zip(ys, xs, amps, alphas):
        dy, dx = rng.uniform(-0.5, 0.5, 2)
        stamp = np.exp(-((yy - dy) ** 2 + (xx - dx) ** 2) / (2 * 1.5 ** 2)).astype(np.float32)
        for b in range(nfreq):
            plane_cube[b, y - half:y + half + 1, x - half:x + half + 1] += np.float32(amp * freqs[b] ** alpha) * stamp


def make_lot(args):
    n_slots = 2 if args.polarized else args.stokes
    rng = np.random.default_rng(1)
    cube = np.empty((n_slots, args.nfreq, args.times, args.ny, args.nx), np.float32)
    for s in range(n_slots):
        for t in range(args.times):
            cube[s, :, t] = rng.standard_normal((args.nfreq, args.ny, args.nx), dtype=np.float32) * np.float32(NOISE)
            add_sources(cube[s, :, t], rng, args.sources)

    n_groups = 1 if args.polarized else args.stokes
    groups = []
    for _ in range(n_groups):
        accept_mask = np.ones((args.nfreq, args.ny, args.nx), bool)
        accept_mask[:, :, :3] = False
        groups.append(dict(
            accept_mask=accept_mask,
            mean_image=(rng.standard_normal((args.nfreq, args.ny, args.nx), dtype=np.float32) * np.float32(1e-5)),
            snr_cutoff=np.zeros((args.nfreq, args.ny, args.nx), np.float32),
            flux_cutoff=np.full((args.nfreq, args.ny, args.nx), 1e-6, np.float32),
            selfnoise_offset=np.abs(rng.normal(0, 1e-8, (args.ny, args.nx))).astype(np.float32),
            dde_noise=np.abs(rng.normal(0, 1e-8, (args.ny, args.nx))).astype(np.float32),
            nm_noise=np.zeros((args.ny, args.nx), np.float32),
            nm_noise_band=None,
            noise_scale_sqrt=(1 + 0.05 * rng.random((args.ny, args.nx))).astype(np.float32),
            selfnoise=np.abs(rng.normal(0, NOISE, (args.ny, args.nx))).astype(np.float32),
        ))

    planes = []
    for t in range(args.times):
        for g in range(n_groups):
            planes.append(dict(
                time_index=t,
                stokes_index=0 if args.polarized else g,
                u_index=1 if args.polarized else None,
                nonzero_gate=np.ones(args.nfreq, bool),
                weights=rng.uniform(0.5, 1.5, args.nfreq).astype(np.float32),
                bmaj=np.full(args.nfreq, 1.5, np.float32),
                bmin=np.full(args.nfreq, 1.2, np.float32),
                bpa=np.full(args.nfreq, 0.3, np.float32),
                group=g,
            ))
    baseline_flux = np.full((args.ny, args.nx), NOISE, np.float32)
    return cube, groups, planes, baseline_flux


def make_accumulators(args, n_groups, n_slices):
    maxima = dict(spvar_max=np.zeros((n_groups, args.ny, args.nx)), spkurt_max=np.zeros((n_groups, args.ny, args.nx)))
    accumulators = []
    for _ in range(n_groups):
        d = {name: np.zeros((args.ny, args.nx)) for name in ("spvar_sum", "spskew_sum", "spkurt_sum",
                                                             "spinvvar_sum", "spmodel_sum")}
        d["spvar_counts"] = np.zeros((args.ny, args.nx), np.int64)
        d["pb_var_sum"] = np.zeros((args.nfreq, args.ny, args.nx))
        d["pb_var_counts"] = np.zeros(args.nfreq, np.int64)
        accumulators.append(d)
    pb_ivar = [np.zeros((args.nfreq, args.ny, args.nx)) for _ in range(n_groups)]
    return accumulators, pb_ivar, maxima


def reset(arrays):
    for d in arrays:
        for value in (d.values() if isinstance(d, dict) else [d]):
            value.fill(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ny", type=int, default=3072)
    parser.add_argument("--nx", type=int, default=3072)
    parser.add_argument("--nfreq", type=int, default=8)
    parser.add_argument("--times", type=int, default=8, help="planes per Stokes slot")
    parser.add_argument("--stokes", type=int, default=1, help="Stokes slots, each with its own group")
    parser.add_argument("--polarized", action="store_true", help="Q and U slots forming P (one group)")
    parser.add_argument("--slices", choices=["singles", "full", "singles+full"], default="singles+full")
    parser.add_argument("--estimator", choices=["rms", "mad"], default="rms")
    parser.add_argument("--boxsize", type=int, default=400)
    parser.add_argument("--sources", type=int, default=300, help="sources per plane")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--gpu", action="store_true", help="a GPU run")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--json", help="write the timings here")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cube, groups, planes, baseline_flux = make_lot(args)
    slices = band_slices(args.nfreq, args.slices)
    n_groups = len(groups)
    accumulators, pb_ivar, maxima = make_accumulators(args, n_groups, len(slices))
    group_dicts = []
    for g, images in enumerate(groups):
        d = dict(images)
        d.update(pb_ivar=pb_ivar[g], accumulators=accumulators[g])
        group_dicts.append(d)
    work = np.empty_like(cube)
    chanwidth = np.ones(args.nfreq, np.float32)
    print(f">> {socket.gethostname()} {platform.machine()}, {len(planes)} planes of {args.nfreq} x {args.ny} x "
          f"{args.nx}, {len(slices)} slices, lot built in {time.perf_counter() - t0:.1f}s", flush=True)
    slice_threshold = [[6.0] * len(slices)] * n_groups

    # each repeat is a run of one lot: the run built, the lot, finish; the lot alone is what `times` holds
    times = []
    build_times = []
    finish_times = []
    detections = None
    for i in range(args.warmup + args.repeat):
        np.copyto(work, cube)
        reset(accumulators)
        reset(pb_ivar)
        reset([maxima])
        start = time.perf_counter()
        spectron_run = breifast_helpers.SpectronRun(make_config(args, slices), group_dicts, chanwidth, baseline_flux,
                                                    use_gpu=args.gpu, **maxima)
        built = time.perf_counter()
        results = breifast_helpers.process_lot_spectron(spectron_run, work, planes, slice_threshold,
                                                        num_threads=args.threads)
        ran = time.perf_counter()
        spectron_run.finish()
        finished = time.perf_counter()
        errors = [r["error"] for r in results if "error" in r]
        if errors:
            raise RuntimeError(errors[0])
        count = sum(len(r["detections"]["x"]) for r in results)
        if detections is not None and count != detections:
            raise RuntimeError(f"detections changed from {detections} to {count}")
        detections = count
        if i >= args.warmup:
            build_times.append(built - start)
            times.append(ran - built)
            finish_times.append(finished - ran)

    median = float(np.median(times))
    print(f"median {median:.4f}s over {len(times)} runs (min {min(times):.4f}s), {median / len(planes) * 1e3:.1f} "
          f"ms per plane, detections={detections}; run built in {np.median(build_times):.4f}s, finish "
          f"{np.median(finish_times):.4f}s", flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(dict(vars(args), host=socket.gethostname(), planes=len(planes), slices=len(slices),
                           times=times, median=median, build_times=build_times, finish_times=finish_times,
                           detections=detections, threads_env=os.cpu_count()), f, indent=1)


if __name__ == "__main__":
    main()
