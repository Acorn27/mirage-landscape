#!/bin/sh
# Xcode build phase: compile the Core ML models from build/coreml into the app's
# Resources/Models. Skips work when the compiled models are already up to date.
set -eu

SRC="${SRCROOT}/../build/coreml"
DEST="${TARGET_BUILD_DIR}/${UNLOCALIZED_RESOURCES_FOLDER_PATH}/Models"

if [ ! -f "$SRC/MirageUNet.mlpackage/Manifest.json" ]; then
  echo "warning: $SRC has no models; run: uv run --group convert python -m tools.convert_coreml"
  exit 0
fi

mkdir -p "$DEST"
for name in MirageUNet MirageESRGAN; do
  if [ -d "$DEST/$name.mlmodelc" ] && [ "$DEST/$name.mlmodelc" -nt "$SRC/$name.mlpackage/Manifest.json" ]; then
    continue
  fi
  rm -rf "$DEST/$name.mlmodelc"
  xcrun coremlcompiler compile "$SRC/$name.mlpackage" "$DEST" >/dev/null
  touch "$DEST/$name.mlmodelc"
done
cp "$SRC/scheduler_config.json" "$SRC/manifest.json" "$DEST/"
