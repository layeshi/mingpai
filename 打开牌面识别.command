#!/bin/zsh
set -eu
cd "${0:A:h}"
profile=v14
case "${1:-}" in
  --v14|--v15|--v15b|--v15c|--v16|--v17|--v18|--v182|--v183|--v184|--v19|--v20|--v21) profile=${1#--}; shift ;;
esac
name="local.mingju.tiles.$profile.$UID"
if [[ "$profile" == v14 ]]; then name="local.mingju.tiles.$UID"; fi
check_mingju_tiles() {
  local health
  health=$(curl -fsS --noproxy '*' --max-time 1 "http://127.0.0.1:$port/health" 2>/dev/null) || return 1
  [[ $health == *'"mingju-tiles-v1"'* && $health == *"\"profile\": \"$profile\""* ]]
}
# Prefer the running version even if an earlier port has since become free.
available=""
for port in 8779 8780 8781 8782 8783 8784 8785 8786 8787 8788 8789 8790 8791 8792 8793; do
  if check_mingju_tiles; then break; fi
  if [[ -z "$available" ]] && ! lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    available="$port"
  fi
done
if ! check_mingju_tiles; then
  if [[ -z "$available" ]]; then
    echo "本机 8779 至 8793 端口已占用，旧会话仍可继续使用。"
    exit 1
  fi
  port="$available"
  viewer=("$PWD/brain/vision/tiles/web.py" --profile "$profile")
  if [[ "$profile" == v18 || "$profile" == v182 || "$profile" == v183 || "$profile" == v184 || "$profile" == v19 || "$profile" == v20 || "$profile" == v21 ]]; then
    core=build/v18/core
    if [[ "$profile" == v21 ]]; then core=build/v21/core; fi
    cmake -S brain -B "$core" -DCMAKE_BUILD_TYPE=Release >&2
    cmake --build "$core" --target mingju_review --parallel 4 >&2
    viewer=("$PWD/brain/vision/tiles/replay_server.py" --profile "$profile")
  fi
  mkdir -p build/vision
  launchctl submit -l "$name" -o "$PWD/build/vision/tiles-$profile.log" -e "$PWD/build/vision/tiles-$profile-error.log" -- "$PWD/.venv/bin/python" -B "${viewer[@]}" --port "$port"
  for n in {1..40}; do
    if check_mingju_tiles; then break; fi
    sleep .25
  done
fi
if ! check_mingju_tiles; then
  tail -10 "build/vision/tiles-$profile-error.log"
  echo "请检查本机 $port 端口、OpenCV 和识别模型。"
  exit 1
fi
url="http://127.0.0.1:$port"
print -r -- "$url"
if [[ "${1:-}" != "--server-only" ]]; then open "$url/"; fi
