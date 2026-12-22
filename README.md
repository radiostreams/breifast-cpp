# breifast-helpers-cpp

C++ (pybind11/xtensor) implementation of breifast's plane processing, exposed
to Python as `breifast_helpers`: a `SpectronRun`, built once per run, copies
the settings and the arrays every plane reads; `process_plane_spectron` runs one
(interval, Stokes) plane of it, `process_lot_spectron` every plane of a lot in
parallel, on the CPU or, in a CUDA build, on the GPU.

## Prerequisites

Everything needed to build, test, and package is provided by the nix flake:

```
nix develop
```

This gives you meson, ninja, pkg-config, uv, a unified Python environment
(pip, meson-python, pybind11, numpy, xtensor-python, pytest sharing one
site-packages), and xtensor/xtl headers.

The C++ compiler is pinned to the *system* gcc/g++ (`CC`/`CXX` in the
shellHook, plus `-B/usr/bin` so g++'s own sub-tools like `ld` follow suit),
not nix's -- nix's toolchain is newer than the glibc/libstdc++ on the
actual deployment systems (the venvs this gets installed into), which would
otherwise produce a `.so` that fails to import there with
`GLIBC_x.y`/`GLIBCXX_x.y.z` errors. nix is only used as a build-time
convenience for xtensor/pybind11/etc. headers -- the resulting wheel needs
no nix involvement at runtime, and installs into any normal venv.

TBB is built from source with the system compiler too, for the same
reason: neither nix's prebuilt tbb (too new a glibc) nor the system's
`tbb-2020.3` RPM (runtime lib only, no `-devel` headers/pkgconfig
installed, and it predates oneTBB's unified API/SONAME) are usable
directly. This happens automatically as part of `meson compile` -- see the
`tbb-build` custom_target in `meson.build` -- fetching, configuring,
building, and installing oneTBB inline, no separate script involved.

## Build

CPU-only (the default; no CUDA toolkit needed):

```
meson setup builddir
meson compile -C builddir
```

With CUDA:

```
meson setup builddir-gpu -Dgpu=enabled
meson compile -C builddir-gpu
```

The GPU build needs nvcc and a CUDA 12.x toolkit. `-Dgpu_arch` selects the
device architecture and defaults to `sm_90` (H100). It links the CUDA runtime
statically and uses the system driver at runtime.

A pip build or install needs `--no-build-isolation`, with the dependencies
above already in place (the nix shell, or `scripts/deps-without-nix.sh`
without nix); an isolated build cannot find the C++ headers.

## Python API

`SpectronRun` accepts `use_gpu=False` (default) to run its planes on the CPU
or the GPU, and the module exposes `has_gpu` to report whether the build
contains GPU support. The planes add into the run's own copies of `pb_ivar`, the
accumulators and the maxima; `finish()` copies them back into the caller's
arrays.

- `has_gpu` is true only in a GPU build with a visible CUDA device. Elsewhere
  (a CPU-only build, or a GPU build without a device) `import breifast_helpers`
  still works, and passing `use_gpu=True` raises `RuntimeError`.
- An invalid config or input raises `ValueError` naming it, e.g.
  `spectron: config: max_sigma_bin must be positive`. In
  `process_lot_spectron`, a plane that fails while running gives
  `{"error": message}` in its place; the other planes' results are returned.
- The CUDA driver library is looked up through the normal loader first, then
  `/usr/lib64`, `/usr/lib/x86_64-linux-gnu`, and `/run/opengl-driver/lib`. If
  the driver lives elsewhere, add its directory to `LD_LIBRARY_PATH`.

## Test

```
meson test -C builddir -v
```

Runs the C++ unit tests and the pytest suite in `tests/` against the
just-built extension. For a GPU build, run the same command on a machine with
a CUDA device:

```
meson test -C builddir-gpu -v
```

That registers the CPU tests plus `test_gpu` (device kernels), `test_gpu_parity`
(the spectron GPU kernels against the CPU ones), and the pytest suite including
the GPU tests.

`tests/test_spectron_reference.py` compares `process_plane_spectron` with planes breifast's Python `process_plane`
saved in its `cpp_kernel` dump mode; without them it is skipped. `scripts/make_spectron_references.py` makes them in
`tests/fixtures/spectron` (see its docstring).

Fixture `.npz` files themselves are too large to commit (hundreds of MB each) -- they live in a
public Nextcloud folder share (https://cld.chouh.fr/s/dkns3drnsmCQEPM) instead, with only their
filenames tracked in `tests/fixtures/manifest.txt`. Fetch them before running tests:

```
./scripts/fetch_fixtures.sh
```

If you've captured new fixtures locally (via `BREIFAST_DUMP_FIXTURES`) and want to add them,
upload and commit the updated manifest. This needs an `rclone` remote configured for Nextcloud's
WebDAV endpoint, set up once:

```
rclone config create nextcloud webdav url=https://cld.chouh.fr/remote.php/dav/files/<your-username>/ vendor=nextcloud user=<your-username> pass=<app-password>
```

(`<app-password>` is a Nextcloud app password, not your login password -- generate one under
Settings > Security > Devices & sessions.) Then, with `NEXTCLOUD_PATH` set to the folder backing
the public share above (`breifast-fixtures` here):

```
RCLONE_REMOTE=nextcloud NEXTCLOUD_PATH=breifast-fixtures ./scripts/upload_fixtures.sh
```

## Package (build a wheel)

CPU-only wheel:

```
meson compile wheel -C builddir
```

GPU wheel:

```
meson compile wheel-gpu -C builddir
```

These produce `dist/breifast_helpers_cpp-...whl` and
`dist-gpu/breifast_helpers_cpp-...whl` respectively, so the two variants can
coexist. The GPU wheel is built with `-Dgpu=enabled` and also imports without a CUDA device (`has_gpu` is false
there); the default wheel stays CPU-only.

## CI and releases

`.github/workflows/ci.yml` runs on pushes to `main` and on pull requests, in
the nix dev shell. It builds the project and runs `meson test`, which covers
the Catch2 and pytest suites. It also compiles the `-Dgpu=enabled` targets.
The runners have no GPU, so `test_gpu` and `test_gpu_parity` still have to be
run by hand on a GPU machine.

`.github/workflows/wheels.yml` builds wheels without nix, using
`scripts/deps-without-nix.sh` on Ubuntu 22.04 with gcc 13. It builds
{CPU, GPU sm_90} × {`x86-64-v3`, `x86-64-v4`} for Python 3.12, then
checks and smoke-tests each wheel. To publish a release, set the same version
in `meson.build` and `pyproject.toml`, then push a tag `v<version>`, or
`v<version>-<suffix>` for a pre-release. The workflow then attaches one zip
of wheels per variant to a GitHub Release. Running it from the Actions tab
builds the wheels as artifacts and doesn't publish a release.
