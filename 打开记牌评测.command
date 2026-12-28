#!/bin/zsh
# Open the offline comparison. Keep the original V06 report and evaluation available.
set -eu
cd "${0:A:h}"
profile=v15c
root="$PWD/outputs/vision-reconcile/final"
case "${1:-}" in
  --v18|--v182|--v183)
    profile=${1#--}
    root="$PWD/outputs/vision-replay"
    shift
    if [[ "$#" -eq 0 || "${1:-}" == "--check" ]]; then
      flags=()
      if [[ "$profile" == v182 || "$profile" == v183 ]]; then flags=("--$profile"); fi
      report=$("$PWD/.venv/bin/python" -B brain/vision/tiles/replay_report.py "${flags[@]}")
      if [[ "${1:-}" == "--check" ]]; then
        test -s "$report"
        print -r -- "$report"
      else
        open "$report"
      fi
      exit 0
    fi
    # A single studio job uses the shared vision observer. V18.3 changes
    # the desktop book, and has no separate entry in blind.py.
    if [[ "$profile" == v183 ]]; then
      root="$PWD/outputs/vision-continuity"
      profile=v182
      echo "单盘开发报告核对 V18.2 与 V18.3 共用的逐帧视觉。查看两版弃牌比较请运行 ./打开记牌评测.command --v183"
    fi
    ;;
  --v06) profile=v06; shift ;;
  --v07) profile=v07; root="$PWD/outputs/vision-retrain"; shift ;;
  --v08) profile=v08; root="$PWD/outputs/vision-actions"; shift ;;
  --v09) profile=v09; root="$PWD/outputs/vision-claims"; shift ;;
  --v10) profile=v10; root="$PWD/outputs/vision-identity"; shift ;;
  --v11) profile=v11; root="$PWD/outputs/vision-settling"; shift ;;
  --v12) profile=v12; root="$PWD/outputs/vision-packs"; shift ;;
  --v13) profile=v13; root="$PWD/outputs/vision-moves"; shift ;;
  --v14) profile=v14; root="$PWD/outputs/vision-rivers"; shift ;;
  --v15) profile=v15; root="$PWD/outputs/vision-reconcile"; shift ;;
  --v15b) profile=v15b; root="$PWD/outputs/vision-reconcile/recheck"; shift ;;
  --v15c) shift ;;
  --v16|--v17)
    profile=${1#--}
    shift
    batch=rounds
    case "${1:-}" in
      --stress|--repeat) batch=${1#--}; shift ;;
    esac
    study=vision-recovery
    if [[ "$profile" == v17 ]]; then study=vision-verify; fi
    root="$PWD/outputs/$study/$batch"
    ;;
esac
if [[ "${1:-}" == "--stress" && ( "$profile" == v15 || "$profile" == v15b || "$profile" == v15c ) ]]; then
  root="$root/stress"
  shift
fi
target="$root/index.html"
if [[ ( "$profile" == v16 || "$profile" == v17 ) && "${1:-}" == "--previous" ]]; then
  target="$root/previous.html"
  shift
fi
if [[ "$profile" == v06 ]]; then
  root="$PWD/outputs/vision-evaluation"
  target="$root/rounds/index.html"
fi
if [[ "$#" -gt 0 ]]; then
  if [[ "$1" == "--check" ]]; then
    test -s "$target"
    if [[ "$profile" != v06 ]]; then
      games=2
      if [[ "$profile" == v12 || "$profile" == v13 || "$profile" == v14 || "$profile" == v15 || "$profile" == v15b || "$profile" == v15c || ( "$profile" == v16 || "$profile" == v17 ) ]]; then games=8; fi
      versions=(baseline current)
      if [[ ( "$profile" == v16 || "$profile" == v17 ) ]]; then
        versions+=(previous)
        test -s "$root/previous.html"
      fi
      for version in ${versions[@]}; do
        test -s "$root/$version/index.html"
        for ((i=1; i<=games; i++)); do
          [[ -s "$root/$version/$i/video.mp4" && -s "$root/$version/$i/report.json" ]]
        done
      done
    else
      [[ -s "$root/rounds/1/video.mp4" && -s "$root/rounds/2/video.mp4" ]]
    fi
    print -r -- "$target"
    exit 0
  fi
  job="${1:A}"
  if [[ "${job:t}" == "video.mp4" ]]; then job="${job:h}"; fi
  if [[ ( "$profile" == v16 || "$profile" == v17 ) && "${job:h:h}" == "$PWD/build/$profile" && ! -f "$job/frames.jsonl" && -s "$job/frames.jsonl.gz" ]]; then
    echo "正在核对三版预测并恢复本轮标注。"
    .venv/bin/python -B -c 'import sys; from pathlib import Path; sys.path.insert(0,"brain/vision/tiles"); from recovery_report import restore_scored_job,RECOVERY,VERIFY; restore_scored_job(Path(sys.argv[2]),VERIFY if sys.argv[1]=="v17" else RECOVERY)' "$profile" "$job"
  fi
  if [[ ! -s "$job/video.mp4" || ! -s "$job/frames.jsonl" || ! -s "$job/plan.json" ]]; then
    echo "请指定已完成的虚拟摄影台录像目录，保留视频和对应标注。"
    exit 1
  fi
  mkdir -p "$root"
  output=$(mktemp -d "$root/replay-XXXXXXXX")
  echo "正在逐帧识别并生成本机开发回归报告。"
  .venv/bin/python -B brain/vision/tiles/blind.py "$job/video.mp4" "$output/predictions/${job:t}" --profile "$profile"
  .venv/bin/python -B brain/vision/tiles/assessment.py "$job" --development --predictions "$output/predictions" --out "$output/report"
  target="$output/report/index.html"
  if [[ "${2:-}" == "--check" ]]; then
    test -s "$target"
    print -r -- "$target"
    exit 0
  fi
fi
if [[ ! -s "$target" ]]; then
  echo "本机尚未生成整盘报告。可把摄影台录像目录作为参数传入，或按操作说明重建整盘测试。"
  if [[ "$profile" == v15b || "$profile" == v15c ]]; then profile=v15; fi
  open "$PWD/brain/vision/tiles/${(U)profile}.md"
  exit 1
fi
open "$target"
