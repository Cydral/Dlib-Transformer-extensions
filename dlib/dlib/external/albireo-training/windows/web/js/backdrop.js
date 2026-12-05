// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.

/*
  The drawing behind the rail and the pages of the window, in thin lines of the current color, which the style sheet
  makes nearly transparent: a large wheel with cogs, a smaller one beside it, and documents and folders that come to
  the wheel along threads. Every shape is computed here; nothing comes from the page or the service.
*/

const r1 = (v) => Math.round(v * 10) / 10;

// The outline of a wheel of teeth cogs, as a path of SVG.
function gear(cx, cy, outer, inner, teeth) {
  const step = (2 * Math.PI) / teeth;
  let d = '';
  for (let i = 0; i < teeth; ++i) {
    const a = i * step;
    const points = [
      [inner, a - step * 0.32], [outer, a - step * 0.18], [outer, a + step * 0.18], [inner, a + step * 0.32],
    ];
    for (const [r, angle] of points) {
      const x = r1(cx + r * Math.cos(angle));
      const y = r1(cy + r * Math.sin(angle));
      d += (d ? ' L' : 'M') + x + ',' + y;
    }
    const next = a + step - step * 0.32;
    d += ' A' + inner + ',' + inner + ' 0 0 1 ' + r1(cx + inner * Math.cos(next)) + ',' +
      r1(cy + inner * Math.sin(next));
  }
  return d + ' Z';
}

// A document with its corner folded, its top left corner at x, y, turned by angle degrees.
function paper(x, y, angle) {
  return '<g transform="translate(' + x + ' ' + y + ') rotate(' + angle + ')">' +
    '<path d="M0,0 H30 L42,12 V54 H0 Z M30,0 V12 H42"/>' +
    '<path d="M8,22 H34 M8,31 H34 M8,40 H26"/></g>';
}

// A folder, its top left corner at x, y, turned by angle degrees.
function folder(x, y, angle) {
  return '<g transform="translate(' + x + ' ' + y + ') rotate(' + angle + ')">' +
    '<path d="M0,6 Q0,0 6,0 H20 L26,7 H52 Q58,7 58,13 V40 Q58,46 52,46 H6 Q0,46 0,40 Z M0,15 H58"/></g>';
}

// A thread from x, y to the rim of the wheel, with the small marks of what travels along it.
function thread(x, y, tx, ty, bend) {
  const mx = (x + tx) / 2;
  const my = (y + ty) / 2 + bend;
  let marks = '';
  for (const f of [0.3, 0.55, 0.8]) {
    const px = r1((1 - f) * (1 - f) * x + 2 * (1 - f) * f * mx + f * f * tx);
    const py = r1((1 - f) * (1 - f) * y + 2 * (1 - f) * f * my + f * f * ty);
    marks += '<circle cx="' + px + '" cy="' + py + '" r="3.2" class="mark"/>';
  }
  return '<path class="thread" d="M' + x + ',' + y + ' Q' + r1(mx) + ',' + r1(my) + ' ' + tx + ',' + ty + '"/>' +
    marks;
}

/*
  The drawing for the rail ("rail") or for the pages ("main"): an SVG of strokes only, which takes the color of its
  holder.
*/
export function backdrop(kind) {
  if (kind === 'rail') {
    return '<svg viewBox="0 0 260 360" preserveAspectRatio="xMidYMax meet" fill="none" stroke="currentColor" ' +
      'stroke-width="2" stroke-linejoin="round" stroke-linecap="round" focusable="false">' +
      '<path d="' + gear(150, 250, 92, 78, 12) + '"/>' +
      '<circle cx="150" cy="250" r="44"/><circle cx="150" cy="250" r="14"/>' +
      thread(30, 70, 112, 172, -30) + thread(20, 200, 64, 236, 20) +
      paper(10, 40, -12) + folder(0, 170, 8) + '</svg>';
  }
  return '<svg viewBox="0 0 1200 800" preserveAspectRatio="xMaxYMax meet" fill="none" stroke="currentColor" ' +
    'stroke-width="2" stroke-linejoin="round" stroke-linecap="round" focusable="false">' +
    '<path d="' + gear(900, 540, 250, 218, 16) + '"/>' +
    '<circle cx="900" cy="540" r="150"/><circle cx="900" cy="540" r="56"/><circle cx="900" cy="540" r="18"/>' +
    '<path d="' + gear(1100, 260, 104, 88, 10) + '"/>' +
    '<circle cx="1100" cy="260" r="40"/><circle cx="1100" cy="260" r="12"/>' +
    thread(230, 170, 690, 430, -60) + thread(160, 430, 660, 520, 40) + thread(420, 640, 680, 610, 30) +
    thread(520, 110, 760, 340, -40) + thread(300, 330, 670, 470, -20) +
    paper(170, 120, -14) + paper(470, 60, 9) + paper(240, 290, 6) + paper(360, 600, -8) +
    folder(90, 400, -6) + folder(560, 200, 12) +
    '<path class="thread" d="M40,760 C320,690 520,780 760,720"/>' +
    '<path class="thread" d="M0,620 C200,560 380,640 520,600"/></svg>';
}
