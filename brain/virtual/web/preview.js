// Fast projection of the exact world tracks used by Cycles. No game logic here.
const { PI, cos, sin, max, min } = Math;
const canvas = document.querySelector("canvas"),
  c = canvas.getContext("2d");
const images = {};
function image(style, k) {
  const id = style + k;
  if (!images[id]) {
    const im = (images[id] = new Image());
    im.src =
      "/" +
      (style === "jade" ? "faces" : "ocean") +
      "/" +
      "WBT"[Math.floor(k / 9)] +
      ((k % 9) + 1) +
      ".png";
  }
  return images[id];
}
export async function prepare(p) {
  const style = p.config.style;
  await Promise.all(
    Array.from({ length: 27 }, async (_, i) => {
      // Drop failed requests so one interrupted load cannot poison later previews.
      for (let attempt = 0; attempt < 2; ++attempt) {
        const tile = image(style, i);
        try {
          return await tile.decode();
        } catch {
          delete images[style + i];
        }
      }
      throw Error("牌面图片 " + "WBT"[Math.floor(i / 9)] + ((i % 9) + 1) + " 加载失败，请重试。");
    }),
  );
}
function ease(a, b, t) {
  let u = max(0, min(1, (t - a) / (b - a)));
  return u * u * (3 - 2 * u);
}
function pose(track, t, version, scale) {
  let j = 0;
  while (j + 1 < track.length && track[j + 1][0] <= t) j++;
  const [a, b, , zone, p, h, d] = track[j];
  if (!j || b <= t) return p;
  const q = track[j - 1][4],
    u = ease(a, b, t),
    k = h ? ease(a + 0.18 * (b - a), b - 0.18 * (b - a), t) : u;
  const pt = [
    q[0] + (p[0] - q[0]) * k + d * sin(k * PI),
    q[1] + (p[1] - q[1]) * k,
    q[2] + (p[2] - q[2]) * u + h * sin(u * PI),
    q[3] + (p[3] - q[3]) * u,
    q[4] + u * (((p[4] - q[4] + PI * 5) % (2 * PI)) - PI),
  ];
  if (version >= 2 && zone !== "wall") {
    if (h && zone === "hand" && q[3] > 1.5) {
      pt[4] =
        q[4] + ease(0, 0.55, u) * (((p[4] - q[4] + PI * 5) % (2 * PI)) - PI);
      pt[3] = q[3] + (p[3] - q[3]) * ease(0.58, 1, u);
    }
    pt[2] = max(
      pt[2],
      scale * (Math.abs(sin(pt[3])) * 1.11 + Math.abs(cos(pt[3])) * 2.1),
    );
  }
  return pt;
}
function polygon(pts, fill, stroke) {
  c.beginPath();
  for (const [x, y] of pts) c.lineTo(x, y);
  c.closePath();
  c.fillStyle = fill;
  c.fill();
  if (stroke) {
    c.lineWidth = 0.9;
    c.strokeStyle = stroke;
    c.stroke();
  }
}
export function draw(p, t) {
  const n = min(Math.floor(t * 12), p.view.length - 2);
  const [ex, ey, ez, pitch, yaw, roll] = p.view[n].map(
    (v, i) => v + (p.view[n + 1][i] - v) * (t * 12 - n),
  );
  const h = (yaw * PI) / 180,
    r = (roll * PI) / 180,
    b = (pitch * PI) / 180;
  function project(x, y, z) {
    x -= ex;
    y -= ey;
    z -= ez;
    const X = x * cos(h) - y * sin(h),
      Y = x * sin(h) + y * cos(h),
      v = Y * sin(b) + z * cos(b),
      dep = Y * cos(b) - z * sin(b),
      s = 768 / max(dep, 1);
    return [
      640 + s * (X * cos(r) + v * sin(r)),
      360 - s * (-X * sin(r) + v * cos(r)),
      dep,
    ];
  }
  const { style, room, light } = p.config;
  const scale = style === "jade" ? 1 : 38 / 42,
    W = 1.515 * scale,
    H = 2.1 * scale,
    B = 1.11 * scale;
  const jade = style === "jade" ? "#126954" : "#2a548b";
  const bg = c.createLinearGradient(0, 0, 0, 720);
  bg.addColorStop(0, room === "home" ? "#9e7756" : "#89694f");
  bg.addColorStop(0.5, "#473c32");
  bg.addColorStop(1, "#2c2720");
  c.fillStyle = bg;
  c.fillRect(0, 0, 1280, 720);
  for (let i = 0; i < 4; i++) {
    const v = project(sin((i * PI) / 2) * 72, cos((i * PI) / 2) * 72, 7);
    if (v[2] < 5) continue;
    const unit = 768 / v[2];
    c.fillStyle = "#463128";
    c.beginPath();
    c.roundRect(
      v[0] - unit * 24,
      v[1] - unit * 23,
      48 * unit,
      48 * unit,
      unit * 5,
    );
    c.fill();
  }
  function surface(z, w, color) {
    polygon(
      [
        project(-w, -w, z),
        project(w, -w, z),
        project(w, w, z),
        project(-w, w, z),
      ],
      color,
    );
  }
  surface(-2, 51, "#201a18");
  surface(0.1, 50, "#634532");
  surface(0.3, 45.3, "#bd995c");
  const felt = c.createRadialGradient(560, 320, 50, 640, 330, 800);
  felt.addColorStop(0, room === "home" ? "#236776" : "#226453");
  felt.addColorStop(1, room === "home" ? "#123443" : "#0c352c");
  surface(0, 45, felt);
  function disk(x, y, r, z, color) {
    polygon(
      Array.from({ length: 64 }, (_, i) =>
        project(x + r * cos((i * PI) / 32), y + r * sin((i * PI) / 32), z),
      ),
      color,
    );
  }
  disk(0, 0, 7, 0.12, "#c3a168");
  disk(0, 0, 6.85, 0.2, "#392f29");
  disk(0, 0, 3.5, 0.3, "#202529");
  for (let i = 0; i < 4; i++)
    disk(5 * cos((i * PI) / 2), 5 * sin((i * PI) / 2), 0.88, 0.4, "#92744b");
  const faces = [];
  for (let i = 0; i < 108; i++) {
    const [x, y, z, tilt, angle] = pose(p.tracks[i], t, p.version, scale);
    if (z < -1.2) continue;
    const ca = cos(angle),
      sa = sin(angle),
      ct = cos(tilt),
      st = sin(tilt);
    const X = ca * (ex - x) + sa * (ey - y),
      Y = -sa * (ex - x) + ca * (ey - y),
      Z = ez - z;
    const local = [X, Y * ct + Z * st, -Y * st + Z * ct];
    function corner(u, v, w) {
      const s = v * ct - w * st;
      return project(
        x + u * ca - s * sa,
        y + u * sa + s * ca,
        z + w * ct + v * st,
      );
    }
    let [cx, cy, depth] = project(x, y, z);
    if (depth < 4 || cx < -220 || cx > 1500 || cy < -220 || cy > 940) continue;
    disk(x + 0.2, y - 0.1, 1.96, 0.02, "#071b166b");
    function side(points, color, texture) {
      faces.push({
        points,
        color,
        texture,
        d: points.reduce((a, v) => a + v[2], 0) / 4,
      });
    }
    let back = local[1] > 0,
      front = back ? B : -B;
    side(
      [
        corner(-W, front, H),
        corner(W, front, H),
        corner(W, front, -H),
        corner(-W, front, -H),
      ],
      back ? jade : "#fff6df",
      !back && image(style, p.wall[i]),
    );
    for (const [v, u, color] of [
      [-B, 0.56 * B, "#e1d7c2"],
      [0.56 * B, B, jade],
    ]) {
      const k = local[0] > 0 ? W : -W,
        m = local[2] > 0 ? H : -H;
      side(
        [corner(k, v, H), corner(k, u, H), corner(k, u, -H), corner(k, v, -H)],
        color,
      );
      side(
        [corner(-W, v, m), corner(W, v, m), corner(W, u, m), corner(-W, u, m)],
        v < 0 ? "#eee6cf" : jade,
      );
    }
  }
  faces.sort((a, b) => b.d - a.d);
  for (const face of faces) {
    const [a, b, , d] = face.points;
    polygon(face.points, face.color, "#17271f93");
    if (face.texture && face.texture.complete) {
      c.save();
      c.clip();
      c.transform(
        b[0] - a[0],
        b[1] - a[1],
        d[0] - a[0],
        d[1] - a[1],
        a[0],
        a[1],
      );
      c.drawImage(face.texture, 0, 0, 1, 1);
      c.restore();
    }
  }
  if (light !== "day") {
    c.fillStyle = light === "warm" ? "#ffaf4324" : "#f8faff22";
    c.fillRect(0, 0, 1280, 720);
  }
}
