#!/bin/zsh
set -eu
cd "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
url=http://127.0.0.1:8814
out="$PWD/build/cs2-live"
check_mingju_arena() {
  curl --noproxy '*' -fsS --max-time 2 -H "Origin: $url" \
    -H 'Content-Type: application/json' --data '{"op":"list"}' \
    "$url/api/table" 2>/dev/null | grep -q '"CS2"'
}
if ! check_mingju_arena; then
  if /usr/sbin/lsof -nP -iTCP:8814 -sTCP:LISTEN >/dev/null; then
    echo "8814 端口已被占用。请先保存当前对局并关闭旧服务。"
    exit 1
  fi
  cmake -S brain -B "$out" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$out" --target region_exam mingju_match mingju_audit --parallel 4
  # Keep the original paired experiment binary together with its history.
  match="$PWD/build/b14/mingju_match"
  if [[ ! -x "$match" || ! -x "${match:h}/mingju_audit" ]]; then match="$out/mingju_match"; fi
  python_bin="$PWD/build/external-env/bin/python"
  if [[ ! -x "$python_bin" ]]; then python_bin="$PWD/.venv/bin/python"; fi
  if [[ ! -x "$python_bin" ]]; then python_bin="$(command -v python3)"; fi
  launchctl submit -l "local.mingju.arena.8814.$UID" \
    -o "$out/arena-8814.log" -e "$out/arena-8814.error.log" -- \
    /usr/bin/env "PATH=$PATH" "$python_bin" -B -u "$PWD/brain/arena/server.py" \
    --binary "$match" --regional-binary "$out/region_exam" \
    --store "$PWD/build/b14/arena" --regional-dir "$PWD/build/regional-reports" --port 8814
  for n in {1..60}; do
    if check_mingju_arena; then break; fi
    sleep .25
  done
fi
if ! check_mingju_arena; then
  echo "竞技场启动失败。请检查 $out/arena-8814.error.log。"
  exit 1
fi
if [[ "${1:-}" != "--server-only" ]]; then open "$url/"; fi
