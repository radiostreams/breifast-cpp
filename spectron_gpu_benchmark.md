# Spectron on the GPU: first benchmark

`scripts/spectron_bench.py` on mtc002 (GH200, Grace 72 cores), synthetic lots of 3072 × 3072 pixels, 8 channels,
9 band slices (8 single + the full band), rms noise estimator. CPU at `--threads 72`, GPU with `--gpu`. Median of 3
runs after 1 warm-up. The detection counts are the same on both.

| Lot | CPU, 72 threads | GPU | GPU vs CPU | Detections |
|---|---|---|---|---|
| 72 planes (`--times 72`) | 6.41 s | 1.94 s | 3.3× | 187031 |
| 32 planes (`--times 32`) | 4.68 s | 0.93 s | 5.0× | 83300 |
| 16 polarized planes (`--times 16 --polarized`) | 5.73 s | 0.71 s | 8.1× | 73744 |
| 8 × 4 Stokes (`--times 8 --stokes 4`) | 4.84 s | 1.13 s | 4.3× | 83299 |

The 72-plane lot is the one that keeps the 72 CPU threads busy; with fewer planes than threads the CPU leaves
threads idle.

## What it took

- **The cube.** The GPU copied each plane straight from the numpy cube (pageable memory): job 3571 made no progress
  in 15 minutes, with the GPU at 11% and every slot thread in `cudaMemcpy2DAsync`. With `use_gpu` the binding now
  copies the cube into pooled page-locked memory first, as process_lot does (committed).
- **The group arrays and accumulators.** With the cube fixed, the 4-Stokes lot took 807 s on the GPU (job 3572):
  `GpuSpectronShared::assign` and `copy_back` copied the groups' maps and the accumulators to and from numpy, on
  one thread. The figures above (job 3574) are with a draft that copies them into page-locked memory first. That
  draft is not committed: step 3 of `pipeline_merge_plan.md` makes every input owned by the library instead.

## Not done yet

- The syncs: 7 per slice.
- An H100 run.
