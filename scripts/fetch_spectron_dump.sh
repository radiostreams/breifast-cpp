#!/usr/bin/env bash
# Downloads the GX339 spectron test data from the Cloudflare R2 bucket testdata-radio into DEST_DIR, then checks each
# file against the bucket's MD5SUMS. The files are spectron-test-1680927674-GX339.tar.zst, the dataset (README,
# spectron-gx339.yml, reference/, deep MFS image, MS), and spectron-dump-gx339-raw-packed/, the 75 packed files of a
# cpp_kernel dump of its raw lot. Files already in DEST_DIR are not downloaded again.
#
# The bucket is private: export an R2 key with read access to it as R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY.
#
# Usage:
#   ./scripts/fetch_spectron_dump.sh DEST_DIR [FILE...]
#
# FILE, a path as MD5SUMS lists it, limits the download to those files. Unpack with
#   tar -C DEST_DIR -I zstd -xf DEST_DIR/spectron-test-1680927674-GX339.tar.zst
#   python3 scripts/pack_spectron_dump.py unpack DEST_DIR/spectron-dump-gx339-raw-packed DUMP_DIR
#
# R2_URL can be overridden if the data moves.
set -euo pipefail

R2_URL="${R2_URL:-https://711ba62cd0e23d50ede0bc15f1000186.r2.cloudflarestorage.com/testdata-radio/breifast-cpp-spectron-test-1680927674-GX339}"

if [ $# -lt 1 ]; then
  echo "usage: $0 DEST_DIR [FILE...]" >&2
  exit 1
fi
: "${R2_ACCESS_KEY_ID:?export an R2 key with read access to the bucket}"
: "${R2_SECRET_ACCESS_KEY:?export an R2 key with read access to the bucket}"
mkdir -p "$1"
cd "$1"
shift

# the key reaches curl through a config on a pipe, never on a command line
fetch() {
  curl -fsSL --retry 3 --aws-sigv4 "aws:amz:auto:s3" \
    -K <(printf 'user = "%s:%s"\n' "$R2_ACCESS_KEY_ID" "$R2_SECRET_ACCESS_KEY") -o "$2" "$R2_URL/$1"
}

fetch MD5SUMS MD5SUMS
selected=MD5SUMS
if [ $# -gt 0 ]; then
  printf '%s\n' "$@" | awk 'NR == FNR {wanted[$0] = 1; next} $2 in wanted' - MD5SUMS > MD5SUMS.selected
  if [ "$(wc -l < MD5SUMS.selected)" -ne $# ]; then
    echo "error: not every FILE is in MD5SUMS" >&2
    exit 1
  fi
  selected=MD5SUMS.selected
fi

while read -r sum file; do
  if [ -f "$file" ]; then
    echo "skip (already present): $file"
    continue
  fi
  echo "fetching: $file"
  mkdir -p "$(dirname "$file")"
  fetch "$file" "$file.part"
  mv "$file.part" "$file"
done < "$selected"

md5sum -c "$selected"
