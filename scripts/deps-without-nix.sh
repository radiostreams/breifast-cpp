# Sourced, not run: sets up the build dependencies of breifast_helpers on a machine without nix.
#
#   . scripts/deps-without-nix.sh <venv> [deps-prefix]
#
# The header-only dependencies the nix flake would supply (xtl, xsimd, xtensor, xtensor-python, nlohmann_json)
# are built from their release tarballs into deps-prefix (default ~/.local/opt/breifast-cpp-deps); meson, ninja,
# pybind11, numpy and a recent cmake come from pip into the venv. Exports PKG_CONFIG_PATH and PATH so that a
# --no-build-isolation pip install/wheel of the project then finds all of them, and sets VENV, PREFIX and PY.
# Used by scripts/install-without-nix.sh and .github/workflows/wheels.yml.
VENV=$(realpath "$1")
PREFIX=${2:-$HOME/.local/opt/breifast-cpp-deps}
PY=$VENV/bin/python
mkdir -p "$PREFIX/src"

# numpy >= 2: the first to ship numpy.pc, and its headers build modules that also import under numpy 1.x
$PY -m pip install -q meson meson-python ninja pybind11 cmake 'numpy>=2'
_deps_numpy_pc=$($PY -c 'import numpy, os; print(os.path.join(os.path.dirname(numpy.__file__), "_core/lib/pkgconfig"))')
_deps_pybind_pc=$($PY -c 'import pybind11, os; print(os.path.join(os.path.dirname(pybind11.__file__), "share/pkgconfig"))')
_deps_pybind_cmake=$($PY -m pybind11 --cmakedir)

_deps_build() { # repo tag dir
  local repo=$1 tag=$2 dir=$3
  if [ ! -f "$PREFIX/src/$dir/.installed" ]; then
    (cd "$PREFIX/src" && rm -rf "$dir" && curl -fsSL "https://github.com/$repo/archive/refs/tags/$tag.tar.gz" | tar xz)
    "$VENV/bin/cmake" -S "$PREFIX/src/$dir" -B "$PREFIX/src/build-$dir" -DCMAKE_INSTALL_PREFIX="$PREFIX" \
      -DCMAKE_PREFIX_PATH="$PREFIX;$_deps_pybind_cmake" -DPython_EXECUTABLE="$PY" -DPYTHON_EXECUTABLE="$PY" \
      -DJSON_BuildTests=OFF -DBUILD_TESTS=OFF > "$PREFIX/src/build-$dir.log" 2>&1
    "$VENV/bin/cmake" --build "$PREFIX/src/build-$dir" >> "$PREFIX/src/build-$dir.log" 2>&1
    "$VENV/bin/cmake" --install "$PREFIX/src/build-$dir" >> "$PREFIX/src/build-$dir.log" 2>&1
    touch "$PREFIX/src/$dir/.installed"
  fi
}
_deps_build xtensor-stack/xtl 0.8.2 xtl-0.8.2
_deps_build xtensor-stack/xsimd 14.3.0 xsimd-14.3.0
_deps_build xtensor-stack/xtensor 0.27.2 xtensor-0.27.2
_deps_build nlohmann/json v3.12.0 json-3.12.0
_deps_build xtensor-stack/xtensor-python 0.29.0 xtensor-python-0.29.0
unset -f _deps_build

export PKG_CONFIG_PATH="$PREFIX/share/pkgconfig:$_deps_numpy_pc:$_deps_pybind_pc${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export PATH="$VENV/bin:$PATH"
unset _deps_numpy_pc _deps_pybind_pc _deps_pybind_cmake
