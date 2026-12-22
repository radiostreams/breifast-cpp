# Changelog

## 0.2.0

breifast's per-plane search now runs as the spectron path, on the CPU or the GPU. It replaces `process_lot`.

### Breaking changes

- `process_lot` is removed, with its CPU and GPU paths. Use the spectron API below.

### New

- **Spectron API**
  - `SpectronConfig`: the run's settings.
  - `SpectronRun(config, groups, chanwidth, baseline_flux, spvar_max=None, spkurt_max=None, use_gpu=False)`: built
    once per run. It copies the arrays every plane reads. The planes add into its own copies of `pb_ivar`, the
    accumulators and the maxima, and `finish()` copies them back into the caller's arrays. Those arrays must stay in
    place until `finish()`.
  - `process_plane_spectron(run, cube, ...)`: one (interval, Stokes) plane. It modifies `cube` in place, as procres
    does.
  - `process_lot_spectron(run, cube, planes, slice_threshold, num_threads=0)`: every plane of a lot, in parallel. A
    plane that fails gives `{"error": message}` in its place, and the other planes' results are still returned.
  - `max_to_std_ratio(n)` and `SPECTRON_KERNEL_VERSION` (8).
- **GPU**: in a CUDA build, `SpectronRun(..., use_gpu=True)` runs the planes on the GPU. Its results match the CPU's
  within a tolerance, not bit for bit.
- **Any cube layout**: a cube whose (ny, nx) planes are not C-contiguous, such as a native (l, m) store loaded as
  (m, l), runs on a C-contiguous copy that is written back after the lot.
- **Input checks**: an invalid config or input raises `ValueError` naming it, for example
  `spectron: config: max_sigma_bin must be positive`. Among what is checked:
  - `accept_mask` is bool, and the arrays are aligned.
  - The arrays the planes add into are writeable, C-contiguous float64.
  - `nfreq` is positive, band slice labels are unique, and the noise estimator is `rms` or `mad`.
  - `boxsize`, `max_sigma_bin` and the fixed beam kernel's size are in range.
  - Slice thresholds are positive.
  - Channel weights are neither negative nor NaN, and every slice's usable channels carry some weight.
  - Beam axes are finite and positive.
  - Lot planes have no unknown keys and share no cube slot.

### Changes

- A GPU build now imports without a CUDA device. `has_gpu` is then false, and `use_gpu=True` raises `RuntimeError`.
  0.1.1 raised `ImportError` on import.
- NumPy is a declared runtime dependency.
- The extension links libstdc++ statically, so the wheels don't need the host's GLIBCXX version.
- CI builds CPU and GPU (sm_90) wheels for x86-64-v3 and x86-64-v4, Python 3.12, and attaches them to a GitHub
  Release when a `v<version>` tag is pushed.
