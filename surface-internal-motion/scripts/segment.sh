#!/usr/bin/env bash
# Run TotalSegmentator on every CT under data/ and write masks to seg/<name>/.
# Needs: pip install TotalSegmentator   (GPU strongly preferred; add --fast on CPU)
set -euo pipefail
find data -name "*.nii*" | while read -r f; do
  name=$(basename "$f" | sed 's/\.nii.*//')
  [ -d "seg/$name" ] || TotalSegmentator -i "$f" -o "seg/$name" "$@"
done
