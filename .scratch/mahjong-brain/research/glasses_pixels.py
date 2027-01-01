"""Run from any directory with Python 3.10+. Geometry only, no inference."""
import json
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path

groups = defaultdict(list)
frames = 0
with zipfile.ZipFile(Path(__file__).resolve().parents[3] / 'outputs/vision-moves/reproduce.zip') as archive:
    for path in archive.namelist():
        if not path.endswith('/frames.jsonl'):
            continue
        folder = path.rsplit("/", 1)[0]
        viewer = json.loads(archive.read(folder + "/plan.json"))["config"]["seat"]
        assert json.loads(archive.read(folder + "/settings.json"))["format"] == [1024, 576, 5]
        for line in archive.open(path):
            frames += 1
            for t in json.loads(line)['tiles']:
                key = (t['zone'], (t['seat'] - viewer) % 4)
                if key not in [('hand', 0), ('river', 0), ('river', 2), ('meld', 2)]:
                    continue
                if t['surface'] != 'face' or t['in_frame'] != 80 or t['visible'] < 64:
                    continue
                q = t['quad_px']
                area = abs(sum(x*v-y*u for (x,y),(u,v) in zip(q,q[1:]+q[:1]))) / 2
                groups[key].append(area)
print('frames', frames)
for key, areas in sorted(groups.items()):
    print(key, len(areas))
    for width in (640, 960, 1024, 1280, 1920):
        scaled = [a * (width / 1024)**2 for a in areas]
        print(width, round(statistics.median(scaled)), round(100*sum(a >= 320 for a in scaled)/len(areas),1))
