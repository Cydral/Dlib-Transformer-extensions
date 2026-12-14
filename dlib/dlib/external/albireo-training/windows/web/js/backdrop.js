// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

/*
  The drawing of the rail of the window, under its sections (0.11.0), in thin lines of the current color, which the
  style sheet makes faint: a large wheel with cogs, a smaller one beside it, and papers and a folder that come to the
  large wheel along threads. Every shape is computed here; nothing comes from the page or the service.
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
  The drawing of the rail under its title and its sections (0.11.0), scaled to the room they leave and set on the foot
  of that room: documents and a folder that come along threads to a large wheel, a smaller one beside it. An SVG of
  strokes only, which takes the color of its holder.
*/
export function backdrop() {
  return '<svg viewBox="0 0 252 420" preserveAspectRatio="xMidYMax meet" fill="none" stroke="currentColor" ' +
    'stroke-width="2" stroke-linejoin="round" stroke-linecap="round" focusable="false">' +
    '<path d="' + gear(150, 318, 80, 68, 14) + '"/>' +
    '<circle cx="150" cy="318" r="48"/><circle cx="150" cy="318" r="18"/><circle cx="150" cy="318" r="6"/>' +
    '<path d="' + gear(58, 232, 34, 28, 9) + '"/>' +
    '<circle cx="58" cy="232" r="13"/><circle cx="58" cy="232" r="4"/>' +
    thread(47, 80, 118, 250, 20) + thread(171, 64, 150, 236, -24) + thread(113, 144, 132, 240, 10) +
    thread(211, 174, 196, 254, 12) +
    paper(26, 24, -10) + paper(150, 8, 9) + paper(190, 118, 7) + folder(84, 96, -6) +
    '<path class="thread" d="M0,404 C70,380 150,420 252,392"/>' +
    '<path class="thread" d="M0,372 C40,350 90,380 130,366"/></svg>';
}
