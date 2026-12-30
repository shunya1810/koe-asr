#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
download=no
accept=no
models=(asr)
for arg in "$@"; do
  case "$arg" in
    --no-models) download=no ;;
    --download-models) download=yes ;;
    --accept-license) accept=yes ;;
    --diarize) models+=(diarize) ;;
    *) echo "Usage: $0 [--no-models | --download-models [--diarize] [--accept-license]]" >&2; exit 2 ;;
  esac
done
get() { python3 -c 'import json,sys; print(json.load(open("sources.json"))[sys.argv[1]][sys.argv[2]])' "$@"; }
if ! pkg-config --exists libevent 2>/dev/null && [[ ! -f /opt/homebrew/opt/libevent/include/event2/http.h && ! -f /usr/local/opt/libevent/include/event2/http.h ]]; then
  echo "Missing libevent: brew install libevent" >&2
  exit 1
fi
dir=vendor/transcribe.cpp
rev=$(get upstream commit)
mkdir -p vendor models
if [[ ! -d "$dir/.git" ]]; then
  git clone --no-checkout "$(get upstream url)" "$dir"
  git -C "$dir" checkout --detach "$rev"
fi
[[ $(git -C "$dir" rev-parse HEAD) == "$rev" ]] || { echo "Unexpected vendor revision" >&2; exit 1; }
git -C "$dir" submodule update --init --recursive
if ! git -C "$dir" apply --reverse --check ../../patches/transcribe.patch 2>/dev/null; then
  git -C "$dir" apply ../../patches/transcribe.patch
fi
cp -R patches/ane/ "$dir/"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
if [[ "$download" == yes ]]; then
  echo "Cohere Transcribe 2.0 — Apache-2.0 https://www.apache.org/licenses/LICENSE-2.0"
  if [[ ${#models[@]} -gt 1 ]]; then
    echo "NVIDIA Sortformer — NVIDIA Open Model License https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/"
  fi
  if [[ "$accept" != yes ]]; then
    read -r -p 'Accept applicable licenses? Type yes: ' accept
    [[ "$accept" == yes ]] || exit 1
  fi
  for key in "${models[@]}"; do
    url=$(get "$key" url)
    file=models/${url##*/}
    if [[ ! -e "$file" ]]; then
      part=$(mktemp models/download.XXXXXX)
      trap 'rm -f "$part"' EXIT
      curl -fL --retry 2 -o "$part" "$url"
      echo "$(get "$key" sha256)  $part" | shasum -a 256 -c -
      mv -n "$part" "$file"
    fi
    echo "$(get "$key" sha256)  $file" | shasum -a 256 -c -
  done
fi
