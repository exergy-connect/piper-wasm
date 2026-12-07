#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

package=node_modules/@spelling-creator/spellophone
target=docs/spellophone
mkdir -p "$target/dist" "$target/wasm" "$target/espeak-ng-data"
cp "$package/LICENSE" "$target/"
cp "$package/dist/browser.js" "$package"/dist/core-*.js "$target/dist/"
cp "$package/wasm/espeak-ng.js" "$package/wasm/espeak-ng.wasm" "$target/wasm/"
cp "$package/espeak-ng-data/manifest.json" "$package"/espeak-ng-data/*.gz "$target/espeak-ng-data/"
