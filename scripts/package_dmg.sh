#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
./scripts/build_app.sh
stage=$(mktemp -d dist/image.XXXXXX)
trap 'rm -rf "$stage"' EXIT
ditto "dist/Koe ASR.app" "$stage/Koe ASR.app"
ln -s /Applications "$stage/Applications"
cat > "$stage/README-INSTALL.txt" <<'TXT'
Koe ASR · Apple Silicon / macOS 14+
Koe ASR.app を Applications へドラッグしてください。
開発者署名・公証のないビルドです。入手元を確認した上で、初回起動が
ブロックされた場合はターミナルで次を実行します。
xattr -cr "/Applications/Koe ASR.app"

モデルは別途必要です。ソースのルートで ./scripts/setup.sh --download-models
を実行し、models/cohere-transcribe-2.0-Q8_0.gguf を次のフォルダへコピーします。
~/Library/Application Support/koe-asr/models/
メニューの「モデルフォルダを開く」から配置できます。
Option + Space で録音開始・停止。マイクと自動入力用のアクセシビリティを許可します。
TXT
hdiutil create -ov -volname "Koe ASR" -srcfolder "$stage" -format UDZO dist/Koe-ASR-arm64.dmg
