project('breifast-helpers-cpp', 'cpp',
  version : '0.1.1',
  default_options : ['cpp_std=c++23', 'buildtype=release', 'debug=true', 'b_ndebug=true',
                      'cpp_args=-B/usr/bin', 'cpp_link_args=-B/usr/bin',
                      'cuda_std=c++20', 'cuda_ccbindir=/usr/bin'])

# Step 14: -O2 without -march ran scalar SSE2 on an AVX-512 part; -O3 -march is 19% faster on one thread.
add_project_arguments('-march=' + get_option('march'), '-fno-math-errno', language : 'cpp')
# implicit narrowing conversions are made explicit where the code means them
add_project_arguments('-Wconversion', language : 'cpp')

# GPU targets (src/gpu), off by default so CPU-only builds need no nvcc. nvcc 12.4 takes host gcc 13 at most and
# C++20 at most, so cuda_ccbindir points it at the system gcc. The nix shell exports NVCC_APPEND_FLAGS with
# -Xcompiler -B/usr/bin (as cpp_args above) so nvcc links with the system ld and glibc.
have_gpu = add_languages('cuda', required : get_option('gpu'), native : false)
if have_gpu
  add_project_arguments('-arch=' + get_option('gpu_arch'), '-lineinfo', '-Xcompiler=-Wconversion', language : 'cuda')
  cudart_dep = dependency('cudart', method : 'pkg-config')
  cudart_libdir = cudart_dep.get_variable(pkgconfig : 'libdir')

  cuda_host_include_args = []
  foreach token : run_command('sh', '-c', 'printf %s "$NIX_CFLAGS_COMPILE"', check : false).stdout().split()
    if token.startswith('/nix/store') and token.contains('cuda')
      cuda_host_include_args += ['-isystem', token]
    endif
  endforeach
  cuda_headers_dep = declare_dependency(compile_args : cuda_host_include_args)
endif

py = import('python').find_installation()

pybind11_dep = dependency('pybind11').as_system('system')
xtl_dep = dependency('xtl').as_system('system')
xtensor_dep = dependency('xtensor').as_system('system')
xsimd_dep = dependency('xsimd').as_system('system')
xtensor_python_dep = dependency('xtensor-python').as_system('system')
numpy_dep = dependency('numpy').as_system('system')
json_dep = dependency('nlohmann_json').as_system('system')

tbb_version = '2022.3.0'
tbb_tarball_sha256 = '01598a46c1162c27253a0de0236f520fd8ee8166e9ebb84a4243574f88e6e50a'
tbb_tarball_url = 'https://github.com/uxlfoundation/oneTBB/archive/refs/tags/v' + tbb_version + '.tar.gz'

tbb_build = custom_target('tbb-build',
  output : ['tbb-install', 'libtbb.so.12', 'libtbbbind_2_5.so.3'],
  command : ['sh', '-c',
    'set -eu; ' +
    'PATH=/usr/bin:/bin:$PATH; ' +
    'src=@PRIVATE_DIR@/src; build=@PRIVATE_DIR@/build; ' +
    'mkdir -p "$src"; ' +
    'if [ ! -f "$src/tbb.tar.gz" ]; then curl -sL "' + tbb_tarball_url + '" -o "$src/tbb.tar.gz"; fi; ' +
    'echo "' + tbb_tarball_sha256 + '  $src/tbb.tar.gz" | sha256sum -c -; ' +
    'tar -xzf "$src/tbb.tar.gz" -C "$src" --strip-components=1; ' +
    # oneTBB's tbbbind CMakeLists links PkgConfig::HWLOC but its include dir never reaches the tbb_bind.cpp
    # compile command. Pass it only when pkg-config finds hwloc: a bare "-I" swallows the next flag as its argument.
    # Without hwloc, tbbbind_2_5 isn't built and TBB falls back to a single sentinel NUMA node.
    'hwloc_inc="$(pkg-config --variable=includedir hwloc 2>/dev/null || true)"; ' +
    'CC=/usr/bin/gcc CXX=/usr/bin/g++ cmake -S "$src" -B "$build" ' +
    '-DCMAKE_INSTALL_PREFIX=@OUTPUT0@ -DCMAKE_BUILD_TYPE=Release ' +
    '-DTBB_TEST=OFF -DTBB_EXAMPLES=OFF -DBUILD_SHARED_LIBS=ON ' +
    # libstdc++ static, as in the extension: libtbb.so.12 then doesn't need the build host's GLIBCXX version
    '-DCMAKE_SHARED_LINKER_FLAGS=-static-libstdc++ ' +
    '-DCMAKE_CXX_COMPILER=/usr/bin/g++ -DCMAKE_C_COMPILER=/usr/bin/gcc ' +
    '${hwloc_inc:+-DCMAKE_CXX_FLAGS=-I$hwloc_inc}; ' +
    'cmake --build "$build" -j$(nproc); ' +
    'cmake --install "$build"; ' +
    'real="$(find @OUTPUT0@/lib* -maxdepth 1 -name "libtbb.so.12.*" ! -type l | head -1)"; ' +
    'cp "$real" @OUTPUT1@; ' +
    # TBB resolves tbbbind next to wherever libtbb.so actually loaded from (via dladdr, ignoring
    # LD_LIBRARY_PATH), so it has to sit in the same flat directory as the libtbb.so.12 copy above.
    # Needs hwloc >= 2.5 plus its Requires.private (libxml-2.0, pciaccess) findable via pkg-config
    # when tbb-install is configured, otherwise tbbbind_2_5 is never built. TBB loads tbbbind via
    # dlopen and treats a load failure as "unavailable" (single sentinel NUMA node), the same as a
    # missing file, so an empty placeholder here is a safe stand-in when the real one wasn\'t built.
    'tbbbind="$(find @OUTPUT0@/lib* -maxdepth 1 -name "libtbbbind_2_5.so.3.*" ! -type l | head -1)"; ' +
    'if [ -n "$tbbbind" ]; then cp "$tbbbind" @OUTPUT2@; else : > @OUTPUT2@; fi'],
  install : true,
  install_dir : [false, py.get_install_dir(), py.get_install_dir()],
)

tbb_install_dir = tbb_build[0].full_path()

tbb_dep = declare_dependency(
  compile_args : ['-isystem', tbb_install_dir / 'include'],
  link_args : ['-L' + tbb_install_dir / 'lib64', '-L' + tbb_install_dir / 'lib',
               '-Wl,-rpath,$ORIGIN', '-ltbb'],
)

catch2_version = '3.7.1'
catch2_tarball_sha256 = 'c991b247a1a0d7bb9c39aa35faf0fe9e19764213f28ffba3109388e62ee0269c'
catch2_tarball_url = 'https://github.com/catchorg/Catch2/archive/refs/tags/v' + catch2_version + '.tar.gz'

catch2_build = custom_target('catch2-build',
  output : ['catch2-install'],
  command : ['sh', '-c',
    'set -eu; ' +
    'PATH=/usr/bin:/bin:$PATH; ' +
    'src=@PRIVATE_DIR@/src; build=@PRIVATE_DIR@/build; ' +
    'mkdir -p "$src"; ' +
    'if [ ! -f "$src/catch2.tar.gz" ]; then curl -sL "' + catch2_tarball_url + '" -o "$src/catch2.tar.gz"; fi; ' +
    'echo "' + catch2_tarball_sha256 + '  $src/catch2.tar.gz" | sha256sum -c -; ' +
    'tar -xzf "$src/catch2.tar.gz" -C "$src" --strip-components=1; ' +
    'CC=/usr/bin/gcc CXX=/usr/bin/g++ cmake -S "$src" -B "$build" ' +
    '-DCMAKE_INSTALL_PREFIX=@OUTPUT0@ -DCMAKE_BUILD_TYPE=Release ' +
    '-DBUILD_TESTING=OFF -DCATCH_INSTALL_DOCS=OFF ' +
    '-DCMAKE_CXX_COMPILER=/usr/bin/g++ -DCMAKE_C_COMPILER=/usr/bin/gcc; ' +
    'cmake --build "$build" -j$(nproc); ' +
    'cmake --install "$build"'],
)

catch2_install_dir = catch2_build[0].full_path()

catch2_dep = declare_dependency(
  compile_args : ['-isystem', catch2_install_dir / 'include'],
  link_args : ['-L' + catch2_install_dir / 'lib64', '-L' + catch2_install_dir / 'lib',
               '-lCatch2Main', '-lCatch2'],
)

# ITT profiling (ittnotify.h / libittnotify.a), found as upstream finds it: ITT_ROOT env var wins, then the newest
# local oneAPI VTune (/opt/intel/oneapi/vtune/*). Optional here: without either of them the build goes on
# with __itt_pause/__itt_resume as no-ops (src/itt_compat.hpp), so that machines without VTune (the SARAO/Rhodes nodes breifast runs on) can build the module at all.
fs = import('fs')
itt_script = [
  'sh', '-c',
  'if [ -n "$ITT_ROOT" ] && [ -f "$ITT_ROOT/include/ittnotify.h" ]; then echo "$ITT_ROOT"; exit 0; fi; ' +
  'best="$(ls -d /opt/intel/oneapi/vtune/*/ 2>/dev/null | sort -V | tail -1)"; ' +
  'if [ -n "$best" ] && [ -f "${best}include/ittnotify.h" ]; then echo "${best%/}"; exit 0; fi; exit 1'
]
itt_found = run_command(itt_script, check : false)
if itt_found.returncode() == 0
  itt_root = itt_found.stdout().strip()
  itt_dep = declare_dependency(
    compile_args : ['-isystem', itt_root / 'include', '-DBREIFAST_HAVE_ITT'],
    link_args : [itt_root / 'lib64' / 'libittnotify.a', '-ldl'],
  )
else
  message('ITT (VTune) not found: building without the profiling hooks')
  itt_dep = declare_dependency()
endif

# The CPU kernels (src/cpu) and the dispatch. Compiled by every target that uses them, so that each target's
# own compiler arguments apply. test_gpu takes the kernels alone, for the host helpers of the GPU spectron code.
cpu_kernel_sources = [
  'src/cpu/channel_reductions.cpp',
  'src/cpu/island_stamps.cpp',
  'src/cpu/islands.cpp',
  'src/cpu/order_statistics.cpp',
  'src/cpu/pointwise.cpp',
  'src/cpu/scalar_reductions.cpp',
  'src/cpu/snr_filters.cpp',
  'src/cpu/windows.cpp',
]
cpu_sources = ['src/plane_lot_dispatch.cpp', 'src/numa_parallel.cpp', 'src/plane_lot_validation.cpp']
cpu_sources += cpu_kernel_sources
cpu_source_files = files(cpu_sources)
cpu_kernel_files = files(cpu_kernel_sources)

if have_gpu
  subdir('src/gpu')
endif

ext_sources = ['src/plane_lot_bindings.cpp'] + cpu_sources
ext_cpp_args = []
ext_link_args = ['-static-libstdc++', '-static-libgcc', '-Wl,-z,noexecstack']
ext_link_with = []
ext_deps = [py.dependency(), pybind11_dep, xtl_dep, xtensor_dep, xsimd_dep, xtensor_python_dep, numpy_dep,
            tbb_dep, itt_dep]
if have_gpu
  ext_cpp_args += ['-DBREIFAST_HAVE_GPU']
  ext_deps += [cuda_headers_dep]
  ext_link_with += [gpu_lib, gpu_host_lib]
  ext_link_args += ['-L' + cudart_libdir, '-lcudart_static', '-lrt', '-lpthread', '-ldl']
endif
# link_language 'cpp' (which keeps nvcc from linking the GPU build) makes meson add a -lstdc++ of its own, ahead of the
# static one -static-libstdc++ appends: name the archive here, after every other library that needs it, or the module
# loads the system libstdc++ and needs its GLIBCXX version on the deployment hosts.
ext_link_args += ['-l:libstdc++.a']
# Keeps the static libstdc++ symbols out of the module's dynamic table: exported, its GNU_UNIQUE locale facet ids bind
# to the libstdc++.so.6 numpy loads, while the rest of the locale stays in the module's copy
ext_link_args += ['-Wl,--exclude-libs,ALL']

ext_module = py.extension_module(
  'breifast_helpers',
  ext_sources + [tbb_build],
  include_directories : include_directories('src', 'src/gpu'),
  dependencies : ext_deps,
  cpp_args : ext_cpp_args,
  link_args : ext_link_args,
  link_with : ext_link_with,
  link_language : 'cpp',
  install : true,
)

pytest = find_program('pytest', required : false)
if pytest.found()
  test('breifast_helpers',
    pytest,
    args : [meson.project_source_root() / 'tests'],
    env : {'PYTHONPATH' : meson.current_build_dir()},
    depends : [ext_module],
  )
endif

bench = executable(
  'bench',
  ['src/bench.cpp'] + cpu_sources + [tbb_build],
  include_directories : include_directories('src'),
  dependencies : [xtl_dep, xtensor_dep, xsimd_dep, tbb_dep, itt_dep, json_dep],
  cpp_args : get_option('box_version') ? ['-DBOX_VERSION'] : [],
  link_args : ['-static-libstdc++', '-static-libgcc'],
  build_by_default : false,
)

test_breifast_core_sources = cpu_sources + [
  'tests/cpp/group1_pure_functions/test_add_into.cpp',
  'tests/cpp/group1_pure_functions/test_any_finite.cpp',
  'tests/cpp/group1_pure_functions/test_band_mean.cpp',
  'tests/cpp/group1_pure_functions/test_band_model_coefficients.cpp',
  'tests/cpp/group1_pure_functions/test_build_gaussian_beam_kernel.cpp',
  'tests/cpp/group1_pure_functions/test_check.cpp',
  'tests/cpp/group1_pure_functions/test_compute_rms_noise_map.cpp',
  'tests/cpp/group1_pure_functions/test_rms_noise_map.cpp',
  'tests/cpp/group1_pure_functions/test_compact_mask.cpp',
  'tests/cpp/group1_pure_functions/test_combine_noise_map.cpp',
  'tests/cpp/group1_pure_functions/test_compute_rms_noise_map_precision.cpp',
  'tests/cpp/group1_pure_functions/test_max_to_std_ratio.cpp',
  'tests/cpp/group1_pure_functions/test_compute_spectral_variance_stats.cpp',
  'tests/cpp/group1_pure_functions/test_spectral_variance_moments.cpp',
  'tests/cpp/group1_pure_functions/test_stamp_extract.cpp',
  'tests/cpp/group1_pure_functions/test_stamp_adjacent_noise.cpp',
  'tests/cpp/group1_pure_functions/test_stamp_donut_stats.cpp',
  'tests/cpp/group1_pure_functions/test_stamp_beam_chi2.cpp',
  'tests/cpp/group1_pure_functions/test_stamp_psf_shape.cpp',
  'tests/cpp/group1_pure_functions/test_label_islands.cpp',
  'tests/cpp/group1_pure_functions/test_linear_polarized_intensity.cpp',
  'tests/cpp/group1_pure_functions/test_island_boost.cpp',
  'tests/cpp/group1_pure_functions/test_median.cpp',
  'tests/cpp/group1_pure_functions/test_host_copies.cpp',
  'tests/cpp/group1_pure_functions/test_host_memory.cpp',
  'tests/cpp/group1_pure_functions/test_or_accept_masks.cpp',
  'tests/cpp/group1_pure_functions/test_subtract_into.cpp',
  'tests/cpp/group1_pure_functions/test_threshold_mask.cpp',
  'tests/cpp/group1_pure_functions/test_usable_band_sum.cpp',
  'tests/cpp/group1_pure_functions/test_weighted_band_image.cpp',
  'tests/cpp/group2_snr_filters/test_compute_snr_and_apply_filters.cpp',
  'tests/cpp/group2_snr_filters/test_snr_and_filters.cpp',
  'tests/cpp/group3_integration/test_process_band.cpp',
  'tests/cpp/group3_integration/test_process_plane.cpp',
  'tests/cpp/group3_integration/test_process_band_random.cpp',
  'tests/cpp/group4_dispatch/test_run_batch_core.cpp',
  'tests/cpp/group4_dispatch/test_run_batch_core_random.cpp',
  'tests/cpp/group4_dispatch/test_run_batch_core_scratch_persistence.cpp',
  'tests/cpp/group4_dispatch/test_validate_plane_inputs.cpp',
]

test_breifast_core = executable(
  'test_breifast_core',
  test_breifast_core_sources + [tbb_build, catch2_build],
  include_directories : include_directories('src'),
  dependencies : [xtl_dep, xtensor_dep, xsimd_dep, tbb_dep, catch2_dep, itt_dep, json_dep],
  cpp_args : ['-DFIXTURES_DIR="' + meson.project_source_root() / 'tests' / 'fixtures' + '"'],
  link_args : ['-static-libstdc++', '-static-libgcc'],
  build_by_default : false,
)
test('breifast_core', test_breifast_core)

uv = find_program('uv', required : false)
devshell_python = find_program('python3', required : true)

if uv.found()
  run_target('wheel',
    command : [uv, 'build', '--wheel', '--no-build-isolation',
               '--python', devshell_python,
               '-o', meson.project_source_root() / 'dist',
               meson.project_source_root()],
  )

  run_target('wheel-gpu',
    command : [uv, 'build', '--wheel', '--no-build-isolation',
               '--config-setting', 'setup-args=-Dgpu=enabled',
               '--python', devshell_python,
               '-o', meson.project_source_root() / 'dist-gpu',
               meson.project_source_root()],
  )
endif
