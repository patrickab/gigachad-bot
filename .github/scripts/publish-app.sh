#!/usr/bin/env bash
# Publishes one built app to the rolling release: publish-app.sh <built file> <asset name> <manifest>
#   <built file>.sig beside it, when there is one, goes along. Needs VERSION, RELEASE_TAG, GH_TOKEN.
#
# - Each system has a manifest of its own, which its installed apps read: a system's build publishes without waiting for the others
# - The manifest goes last, so it never names an asset that is not there yet; then the system's older builds are removed
set -euo pipefail
built=$1 asset=$2 manifest=$3
test -s "$built"
url="https://github.com/$GITHUB_REPOSITORY/releases/download/$RELEASE_TAG/$asset"

release=$(mktemp -d)
cp "$built" "$release/$asset"
common=(-n --arg version "$VERSION" --arg notes "Build of $GITHUB_SHA" --arg pub_date "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --arg url "$url")
updater='{version: $version, notes: $notes, pub_date: $pub_date, platforms: {($platform): {signature: $signature, url: $url}}}'
case "$manifest" in
  latest.json) platform=linux-x86_64 ;;
  latest-windows.json) platform=windows-x86_64 ;;
  latest-android.json) platform="" ;;
  *) echo "unknown manifest $manifest" >&2; exit 2 ;;
esac
if [ -n "$platform" ]; then
  cp "$built.sig" "$release/$asset.sig"
  jq "${common[@]}" --arg platform "$platform" --arg signature "$(cat "$built.sig")" "$updater" > "$release/$manifest"
else
  # The version code Tauri gives the APK: major * 1000000 + minor * 1000 + patch
  jq "${common[@]}" '{version: $version, notes: $notes, pub_date: $pub_date, url: $url,
    versionCode: ($version | split(".") | map(tonumber) | .[0] * 1000000 + .[1] * 1000 + .[2])}' > "$release/$manifest"
fi

if ! gh release view "$RELEASE_TAG" > /dev/null 2>&1; then
  gh release create "$RELEASE_TAG" --target "$GITHUB_SHA" --title "GigaChad Bot app (latest build)" \
    --notes "Rolling build of the app for Linux, Windows and Android; installed apps update from here."
fi
gh release upload "$RELEASE_TAG" --clobber "$release/$asset"*
gh release upload "$RELEASE_TAG" --clobber "$release/$manifest"

gh release view "$RELEASE_TAG" --json assets --jq '.assets[].name' \
  | { grep -F ".${asset##*.}" || true; } \
  | { grep -vxF -e "$asset" -e "$asset.sig" || true; } \
  | while read -r stale; do gh release delete-asset "$RELEASE_TAG" "$stale" --yes; done
