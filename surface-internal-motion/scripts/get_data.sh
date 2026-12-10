#!/usr/bin/env bash
# Download the open Learn2Reg lung CT set (inhale/exhale pairs, original
# resolution, CC BY 4.0, about 8 GB) into data/learn2reg.
# Source: https://zenodo.org/records/4279348
set -euo pipefail
mkdir -p data/learn2reg && cd data/learn2reg
curl -L -C - -o learn2reg_lungData_OriginalSize.zip \
  "https://zenodo.org/records/4279348/files/learn2reg_lungData_OriginalSize.zip?download=1"
echo "80376d41666daeb5f83ab48f9592e52d  learn2reg_lungData_OriginalSize.zip" | md5sum -c -
unzip -q -n learn2reg_lungData_OriginalSize.zip
find . -name "*.nii*" | head
