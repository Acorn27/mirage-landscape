#!/bin/zsh
# M1 data chain, after training.data.lhq_ingest has finished: OCR, features, selection,
# caption embeddings, latents. Every step is incremental, so the script can be rerun.
set -e
cd "$(dirname "$0")/../.."
TARGET=${TARGET:-30000}
run() { uv run --group training python -m "$@"; }
run training.data.ocr
run training.data.curate features
run training.data.curate select --target "$TARGET"
run training.data.attribution -o ATTRIBUTION.md
run training.data.precompute captions
run training.data.precompute latents
echo M1_CHAIN_DONE
