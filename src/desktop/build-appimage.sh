#!/usr/bin/env bash
# Builds the AppImage with the GStreamer plugins WebKitGTK needs: build-appimage.sh <tauri CLI command>
#   mise exec -- ./build-appimage.sh cargo tauri
#   TAURI_BUILD_CONFIG (optional): JSON merged into tauri.conf.json, e.g. {"version":"0.1.31"}
#   APPIMAGE_CACHE (optional): folder that keeps the bundle's folder and tool for the next build, which then only swaps the
#     program in: 15 s instead of 90. The caller drops it when the system's packages, Cargo.lock or this script changed
#
# - Without plugins the page process aborts at the first media element ("autoaudiosink not found"), host plugins or not
# - The named set replaces linuxdeploy's default of copying every installed plugin: libgstpython.so among them
#   ends the page process, as no Python is bundled
# - gst-plugin-scanner is taken along: without it WebKit's page process loads every plugin itself
set -euo pipefail
cd "$(dirname "$0")"

config=(${TAURI_BUILD_CONFIG:+--config "$TAURI_BUILD_CONFIG"})
bundle=$PWD/target/release/bundle/appimage

if [ -n "${APPIMAGE_CACHE:-}" ] && [ -d "$APPIMAGE_CACHE/AppDir" ]; then
  "$@" build --no-bundle "${config[@]}"
  program=$APPIMAGE_CACHE/AppDir/usr/bin/gigachad-bot
  cp target/release/gigachad-bot "$program"
  # What Tauri's bundler does to the program: it marks the bundle type, without which the app never updates itself
  sed -i 's/__TAURI_BUNDLE_TYPE_VAR_UNK/__TAURI_BUNDLE_TYPE_VAR_APP/' "$program"
  grep -q __TAURI_BUNDLE_TYPE_VAR_APP "$program"
  patchelf --set-rpath '$ORIGIN/../lib' "$program"
  rm -rf "$bundle"
  mkdir -p "$bundle"
  ARCH=x86_64 LDAI_OUTPUT="$bundle/GigaChad Bot.AppImage" APPIMAGE_EXTRACT_AND_RUN=1 "$APPIMAGE_CACHE/plugin" --appdir "$APPIMAGE_CACHE/AppDir"
  if [ -n "${TAURI_SIGNING_PRIVATE_KEY:-}" ]; then "$@" signer sign ${VERSION:+--app-version "$VERSION"} "$bundle/GigaChad Bot.AppImage"; fi
  exit
fi

plugins=(coreelements app audioconvert audioresample audioparsers audiofx autodetect volume playback typefindfunctions
  pulseaudio alsa videofilter videorate opengl matroska vpx opus ogg vorbis isomp4 id3demux mpg123 wavparse flac
  interleave gio)
# One plugin since GStreamer 1.22, two before it.
if [ -d /usr/lib/x86_64-linux-gnu/gstreamer-1.0 ]; then
  plugin_source=/usr/lib/x86_64-linux-gnu/gstreamer-1.0
  scanner=/usr/lib/x86_64-linux-gnu/gstreamer1.0/gstreamer-1.0/gst-plugin-scanner
else
  plugin_source=/usr/lib/gstreamer-1.0
  scanner=$plugin_source/gst-plugin-scanner
fi
if [ -e "$plugin_source/libgstvideoconvertscale.so" ]; then
  plugins+=(videoconvertscale)
else
  plugins+=(videoconvert videoscale)
fi

export GSTREAMER_PLUGINS_DIR="$PWD/target/gstreamer/plugins"
export GSTREAMER_HELPERS_DIR="$PWD/target/gstreamer/helpers"
rm -rf target/gstreamer
mkdir -p "$GSTREAMER_PLUGINS_DIR" "$GSTREAMER_HELPERS_DIR"
for plugin in "${plugins[@]}"; do
  cp "$plugin_source/libgst$plugin.so" "$GSTREAMER_PLUGINS_DIR/" # a missing plugin stops the build here
done
cp "$scanner" "$GSTREAMER_HELPERS_DIR/"

# linuxdeploy adds to an existing AppDir: plugins of an earlier build would stay in it.
rm -rf "$bundle"
"$@" build --bundles appimage --config '{"bundle":{"linux":{"appimage":{"bundleMediaFramework":true}}}}' "${config[@]}"

if [ -n "${APPIMAGE_CACHE:-}" ]; then
  mkdir -p "$APPIMAGE_CACHE"
  cp -a "$bundle/GigaChad Bot.AppDir" "$APPIMAGE_CACHE/AppDir"
  cp "${XDG_CACHE_HOME:-$HOME/.cache}"/tauri/linuxdeploy-plugin-appimage-x86_64/linuxdeploy-plugin-appimage.AppImage "$APPIMAGE_CACHE/plugin"
fi
