#!/usr/bin/env bash
# Download the trained models of all tasks into models/.
#
#     bash scripts/download_models.sh
set -euo pipefail
cd "$(dirname "$0")/.."
URL=${URL:-https://github.com/shaekhShithil/SEVI/releases/download/v1.0/sevi_models.zip}
file=$(mktemp)
trap 'rm -f "$file"' EXIT
curl -fL --progress-bar -o "$file" "$URL"
python -m zipfile -e "$file" .        # the archive contains the folder models/
echo "Ready: $(ls -d models/*/ | xargs)"
