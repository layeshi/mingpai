#!/bin/zsh
set -eu
cd "${0:A:h}"
out="$PWD/build/companion/viewer"
mkdir -p "$out"
check_companion_viewer() {
  curl -fsS --noproxy '*' --max-time 1 "http://127.0.0.1:$port/health" 2>/dev/null | grep -q '"mingju-companion-v1"'
}
available=""
for port in {8826..8835}; do
  if check_companion_viewer; then break; fi
  if [[ -z "$available" ]] && ! /usr/sbin/lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null; then
    available="$port"
  fi
done
if ! check_companion_viewer; then
  [[ -n "$available" ]] || { echo '本机 8826 至 8835 端口已占用。'; exit 1; }
  port="$available"
  [[ -x "$PWD/.venv/bin/python" ]] || { echo '请先安装项目 Python 环境。'; exit 1; }
  launchctl submit -l "local.mingju.companion.$UID.$port" \
    -o "$out/server.log" -e "$out/server-error.log" -- \
    /usr/bin/env "PYTHONPATH=$PWD" "$PWD/.venv/bin/python" -B -u -m brain.vision.companion_viewer.server --port "$port"
  for n in {1..60}; do
    if check_companion_viewer; then break; fi
    sleep .25
  done
fi
if ! check_companion_viewer; then
  echo "启动失败，请检查 $out/server-error.log"
  tail -12 "$out/server-error.log"
  exit 1
fi
url="http://127.0.0.1:$port/"
print -r -- "$url"
if [[ "${1:-}" != "--server-only" ]]; then open "$url"; fi
