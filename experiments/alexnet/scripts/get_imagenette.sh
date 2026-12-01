#!/usr/bin/env bash
# Download Imagenette (fast.ai, 320px version, ~330 MB) into data/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
curl -L --fail -o data/imagenette2-320.tgz https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz
tar -xzf data/imagenette2-320.tgz -C data
rm data/imagenette2-320.tgz
echo "Ready: data/imagenette2-320/{train,val}"
