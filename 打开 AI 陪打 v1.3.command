#!/bin/zsh
set -eu
cd "${0:A:h}"
out="$PWD/build/companion/v13/service"
mkdir -p "$out"
check_companion_viewer() {
  curl -fsS --noproxy '*' --max-time 1 "http://127.0.0.1:$port/health" 2>/dev/null | grep -q '"mingju-companion-v1.3"'
}
available=""
for port in {8836..8845}; do
  if check_companion_viewer; then break; fi
  if [[ -z "$available" ]] && ! /usr/sbin/lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null; then
    available="$port"
  fi
done
if ! check_companion_viewer; then
  [[ -n "$available" ]] || { echo '本机 8836 至 8845 端口已占用。'; exit 1; }
  port="$available"
  [[ -x "$PWD/.venv/bin/python" ]] || { echo '请先安装项目 Python 环境。'; exit 1; }
  if [[ ! -f "$out/../runs/candidate/report.json" ]]; then
    echo "尚未完成 v1.3 候选验证，请先检查评测进度。"
    exit 1
  fi
  "$PWD/.venv/bin/python" -B -m brain.vision.companion_v13.showcase --prepare
  # Keep the loopback viewer in the current login session. The default
  # background job class throttles sustained interactive video inference.
  plist="$out/companion-$port.plist"
  "$PWD/.venv/bin/python" -B - "$plist" "$port" <<'PY'
import os, plistlib, sys
from pathlib import Path

path, port = Path(sys.argv[1]), sys.argv[2]
job = dict(
    Label=f"local.mingju.companion.v13.demo.{os.getuid()}.{port}",
    ProcessType="Interactive",
    RunAtLoad=True,
    ProgramArguments=[sys.executable, "-B", "-u", "-m", "brain.vision.companion_v13.showcase", "--port", port],
    EnvironmentVariables={"PYTHONPATH": os.pathsep.join([os.getcwd(), str(path.parent.parent / "bench-env")]), "VECLIB_MAXIMUM_THREADS": "1"},
    StandardOutPath=str(path.parent / "server.log"),
    StandardErrorPath=str(path.parent / "server-error.log"),
)
path.write_bytes(plistlib.dumps(job))
PY
  launchctl bootstrap "gui/$UID" "$plist"
  for n in {1..120}; do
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
