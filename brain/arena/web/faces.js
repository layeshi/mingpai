// Vector faces in a single inline sprite. The diagrams are drawn at 72×100.
const colors = ["#123652", "#00714e", "#be2124"];
const [ink, green, red] = colors;
export const name = (t) => (t < 0 ? "暗牌" : "一二三四五六七八九"[t % 9] + "万筒条"[Math.floor(t / 9)]);
export const code = (c) => "WBT".indexOf(c[0]) * 9 + Number(c[1]) - 1;
const pip = (x, y, r, color) => `<g transform="translate(${x} ${y}) scale(${r / 10})">
 <circle r="10" fill="${color}"/><circle r="7.6" fill="none" stroke="#fffcde" stroke-width=".72"/>
 <circle r="5.8" fill="none" stroke="#fffcde" stroke-width=".9" stroke-dasharray=".8 1.6"/>
 <circle r="3.9" fill="#fffcde"/><circle r="2.6" fill="${color}"/></g>`;
const reed = (
  x,
  y,
  scale,
  angle,
  color,
) => `<g transform="translate(${x} ${y}) rotate(${angle}) scale(${scale})">
 <path fill="${color}" d="M-5-12Q0-15 5-12L5-9 3-8 3-2 5-2 5 2 3 2 3 8 5 9 5 12Q0 15-5 12L-5 9-3 8-3 2-5 2-5-2-3-2-3-8-5-9Z"/>
 <path d="M-1-8V-3M-1 3V8" stroke="#fcfad7" stroke-width="1.3"/></g>`;
function bird() {
  return `<path d="M37 21Q25 4 49 8Q42 12 44 22M41 20Q56 0 60 12Q49 11 44 26" fill="${red}"/>
 <path d="M21 26L6 32 22 34" fill="${red}"/>
 <path d="M13 30C24 10 51 13 49 34Q48 44 57 52L66 59Q51 63 47 58L64 90Q48 87 34 62Q9 54 24 35L33 29Z" fill="${green}"/>
 <path d="M17 30Q36 12 44 32Q32 37 17 30" fill="${ink}"/><circle cx="31" cy="26" r="4" fill="#fffad9"/><circle cx="31" cy="26" r="2"/>
 <path d="M24 37Q16 57 35 61Q23 46 37 33M43 32Q47 51 62 54Q42 57 37 42" fill="#f9eed0"/>
 <path d="M38 40Q26 51 46 62L57 83Q49 48 38 40" fill="${ink}"/>
 <path d="M32 63L25 74H13M39 66L35 80H20" stroke="${red}" fill="none" stroke-width="4" stroke-linecap="round"/>
 <path d="M9 84Q29 80 46 90M16 92L25 82" stroke="${green}" stroke-width="4" fill="none"/>`;
}
function face(t) {
  const n = (t % 9) + 1;
  if (t < 9)
    return `<g font-family="Kaiti SC, STKaiti, KaiTi, Noto Serif CJK SC, serif" font-weight="900" text-anchor="middle" stroke-width="1.4">
 <text x="36" y="43" font-size="47" fill="${ink}" stroke="${ink}">${"一二三四五六七八九"[t]}</text>
 <text x="36" y="91" font-size="48" fill="${red}" stroke="${red}">萬</text></g>`;
  if (t === 9)
    return (
      pip(36, 50, 31, green) +
      pip(36, 50, 13, red) +
      Array.from(
        { length: 8 },
        (_, i) => `<g transform="rotate(${i * 45} 36 50)">${pip(36, 29, 5.8, ink)}</g>`,
      ).join("")
    );
  if (t === 18) return bird();
  const bamboo = t >= 18;
  if (bamboo && n === 8)
    return [0, 1]
      .map(
        (i) =>
          `<g transform="rotate(${i * 180} 36 50)">${reed(11, 28, 1.22, 0, green) + reed(61, 28, 1.22, 0, green) + reed(28, 31, 1.22, 24, ink) + reed(44, 31, 1.22, -24, ink)}</g>`,
      )
      .join("");
  const rows = [
    [],
    [],
    [1, 1],
    [1, 1, 1],
    [2, 2],
    [2, 1, 2],
    [2, 2, 2],
    [3, 2, 2],
    [2, 2, 2, 2],
    [3, 3, 3],
  ][n];
  const palette = (
    bamboo
      ? ["", "", "gg", "rgg", "gggg", "ggrgg", "gggggg", "rrrgggg", "", "gggrrrggg"]
      : ["", "", "gb", "bgr", "bggb", "bbrgg", "ggrrrr", "gggrrrr", "bbbbbbbb", "bbbrrrggg"]
  )[n];
  let out = "",
    k = 0;
  rows.forEach((num, i) => {
    for (let j = 0; j < num; j++) {
      let x = 36 + (j - (num - 1) / 2) * (num === 2 ? 30 : 21),
        y = 50 + (i - (rows.length - 1) / 2) * [0, 0, 40, 28, 21.5][rows.length];
      if (n === 3) x += (i - 1) * 16;
      if (n === 7 && i === 0) y += (j - 1) * 9;
      const c = { r: red, g: green, b: ink }[palette[k++]];
      out += bamboo
        ? reed(x, y, rows.length === 2 ? 1.44 : n === 7 ? 0.86 : 1, 0, c)
        : pip(x, y, [0, 0, 18, 14, 15, 14, 13, 10, 10, 10][n], c);
    }
  });
  return out;
}
export function installFaces() {
  const defs = Array.from(
    { length: 27 },
    (_, t) => `<symbol id="mj${t}" viewBox="0 0 72 100">${face(t)}</symbol>`,
  ).join("");
  document.body.insertAdjacentHTML(
    "afterbegin",
    `<svg width="0" height="0" class="face-defs" aria-hidden="true"><defs>${defs}</defs></svg>`,
  );
}
export function tile(t, cls = "") {
  return `<span class="tile ${t < 0 ? "back" : ""} ${cls}" data-t="${t}" role="img" aria-label="${name(t)}">${t < 0 ? "" : `<svg viewBox="0 0 72 100"><use href="#mj${t}"/></svg>`}</span>`;
}
