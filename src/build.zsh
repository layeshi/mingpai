#!/bin/zsh
set -eu
cd "${0:A:h:h}"
mkdir -p build/{mats,sound,frames,base}
if [[ ! -x .venv/bin/python ]]; then
  uv venv --python 3.12 .venv
  uv pip install pillow numpy scipy opencv-python-headless edge-tts soundfile
fi
.venv/bin/python src/mats.py
.venv/bin/python src/voice.py
.venv/bin/python src/mix.py
export STEP=4
SIZE=88 SAMPLES=6 ONLY=optic,audio blender -b --factory-startup -t 8 -P src/glass.py
SIZE=100 SAMPLES=8 ONLY=intro,end blender -b --factory-startup -t 8 -P src/glass.py
SIZE=89 SAMPLES=7 blender -b --factory-startup -t 8 -P src/table.py
GAME=cards SIZE=89 SAMPLES=7 blender -b --factory-startup -t 8 -P src/table.py
SIZE=86 SAMPLES=5 blender -b --factory-startup -t 6 -P src/phone.py
.venv/bin/python src/sequence.py
.venv/bin/python src/finish.py compose
ffmpeg -y -hide_banner -loglevel error -ss 5 -i 明局-AI智能眼镜-产品概念片.mp4 -frames:v 1 -q:v 1 -update 1 明局-封面.jpg
