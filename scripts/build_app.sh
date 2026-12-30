#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -x build/koe-asr ]]; then
  ./scripts/setup.sh --no-models
else
  cmake --build build -j 4
fi
mkdir -p dist
stage=$(mktemp -d dist/app.XXXXXX)
trap 'rm -rf "$stage"' EXIT
app="$stage/Koe ASR.app"
contents="$app/Contents"
bin="$contents/MacOS"
resources="$contents/Resources"
libs="$contents/Frameworks"
mkdir -p "$bin" "$resources" "$libs" "$stage/AppIcon.iconset"
swiftc -O -target arm64-apple-macosx14.0 "$PWD"/macos/KoeASRApp/*.swift -o "$bin/KoeASRApp"
cp build/koe-asr "$bin/koe-asr"
mkdir -p "$resources/web"
cp web/*.js web/*.html web/*.svg web/*.css "$resources/web/"
if [[ -f web/example.wav ]]; then cp web/example.wav "$resources/web/"; fi
cp LICENSE THIRD_PARTY_NOTICES.md "$resources/"
swift scripts/icon.swift "$stage/AppIcon.iconset"
iconutil -c icns "$stage/AppIcon.iconset" -o "$resources/AppIcon.icns"
cat > "$contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>KoeASRApp</string>
<key>CFBundleName</key><string>Koe ASR</string>
<key>CFBundleIdentifier</key><string>dev.koe.asr</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleIconFile</key><string>AppIcon.icns</string>
<key>CFBundleShortVersionString</key><string>0.1.0</string>
<key>CFBundleVersion</key><string>1</string>
<key>LSMinimumSystemVersion</key><string>14.0</string>
<key>LSUIElement</key><true/>
<key>NSMicrophoneUsageDescription</key><string>音声入力をこの Mac で文字に変換するためにマイクを使用します。</string>
</dict></plist>
PLIST
plutil -lint "$contents/Info.plist"
event=$(otool -L "$bin/koe-asr" | awk '/\/libevent.*\.dylib / {print $1; exit}')
[[ -n "$event" ]] || { echo "Missing libevent dependency" >&2; exit 1; }
name=${event##*/}
cp "$(dirname "$event")/../LICENSE" "$resources/libevent-LICENSE.txt"
cp -L "$event" "$libs/$name"
chmod u+w "$libs/$name"
install_name_tool -id "@rpath/$name" "$libs/$name"
install_name_tool -change "$event" "@executable_path/../Frameworks/$name" "$bin/koe-asr"
dependencies=$(otool -L "$bin"/* "$libs"/*)
if grep -E '/opt/homebrew/|/usr/local/' <<< "$dependencies"; then
  exit 1
fi
codesign --force --deep --sign - "$app"
codesign --verify --deep --strict "$app"
rm -rf "dist/Koe ASR.app"
mv "$app" dist/
