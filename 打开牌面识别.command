#!/bin/zsh
set -eu
cd "${0:A:h}"
url=http://127.0.0.1:8779
check_mingju_tiles() {
  curl -fsS --noproxy '*' --max-time 1 "$url/health" 2>/dev/null | grep -q '"mingju-tiles-v1"'
}
if ! check_mingju_tiles; then
  mkdir -p build/vision
  launchctl submit -l "local.mingju.tiles.$UID" -o "$PWD/build/vision/tiles.log" -e "$PWD/build/vision/tiles-error.log" -- "$PWD/.venv/bin/python" -B "$PWD/brain/vision/tiles/web.py"
  for n in {1..40}; do
    if check_mingju_tiles; then break; fi
    sleep .25
  done
fi
if ! check_mingju_tiles; then
  tail -10 build/vision/tiles-error.log
  echo "请检查本机 8779 端口、OpenCV 和识别模型。"
  exit 1
fi
if [[ "${1:-}" != "--server-only" ]]; then open "$url/"; fi
