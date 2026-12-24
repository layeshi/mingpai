#!/bin/zsh
set -eu
cd "${0:A:h}"
export PATH="/opt/homebrew/bin:/Applications/Blender.app/Contents/MacOS:/usr/local/bin:$PATH"
mkdir -p build/virtual
url=http://127.0.0.1:8778
check_mingju_studio() {
  curl -fsS --noproxy '*' --max-time 2 "$url/jobs" 2>/dev/null | grep -q '"jobs"'
}
if ! check_mingju_studio; then
  launchctl submit -l "local.mingju.virtual.$UID" -o "$PWD/build/virtual/studio.log" -e "$PWD/build/virtual/studio-error.log" -- /usr/bin/env "PATH=$PATH" "$PWD/.venv/bin/python" -B "$PWD/brain/virtual/studio.py"
  for n in {1..60}; do
    if check_mingju_studio; then break; fi
    sleep .25
  done
fi
if ! check_mingju_studio; then
  tail -12 build/virtual/studio.log
  echo "摄影台未能启动，请检查本机 8778 端口和 Python 环境。"
  exit 1
fi
if [[ "${1:-}" != "--server-only" ]]; then open "$url/"; fi
