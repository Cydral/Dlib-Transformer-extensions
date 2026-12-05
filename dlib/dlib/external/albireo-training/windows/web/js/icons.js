// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.

// Line icons of the window, drawn on a 24 unit grid like those of Albireo.
const paths = {
  home: '<path d="M4 11.5L12 5l8 6.5M6.5 10v9h4.2v-5.2h2.6V19h4.2v-9"/>',
  school: '<path d="M2.5 9.5L12 5l9.5 4.5L12 14z"/>' +
    '<path d="M6.5 11.5v4.3c1.6 1.5 3.5 2.2 5.5 2.2s3.9-.7 5.5-2.2v-4.3"/>' +
    '<path d="M21.5 9.5v5"/>',
  folder: '<path d="M3 7.5A2.5 2.5 0 0 1 5.5 5H9l2 2.2h7.5A2.5 2.5 0 0 1 21 9.7v7.8a2.5 2.5 0 0 1-2.5 2.5h-13A2.5 ' +
    '2.5 0 0 1 3 17.5z"/>',
  chart: '<path d="M4 19.5h16"/><path d="M5 15l4.5-5 3.5 3.2L19 6.5"/><path d="M15.5 6.5H19V10"/>',
  gear: '<circle cx="12" cy="12" r="3.2"/><path d="M12 2.8v2.6M12 18.6v2.6M4.3 4.3l1.9 1.9M17.8 17.8l1.9 1.9M2.8 ' +
    '12h2.6M18.6 12h2.6M4.3 19.7l1.9-1.9M17.8 6.2l1.9-1.9"/><circle cx="12" cy="12" r="6.6"/>',
  pulse: '<path d="M3 12h4l2.2-5.5 4.2 11 2.4-5.5H21"/>',
  computer: '<rect x="3.5" y="4.5" width="17" height="11.5" rx="2"/><path d="M8.5 20h7M12 16v4"/>',
  rounds: '<path d="M19.5 12a7.5 7.5 0 1 1-2.2-5.3"/><path d="M19.8 4.5v4.3h-4.3"/><circle cx="12" cy="12" r="2"/>',
  gauge: '<path d="M4.5 16.5a8 8 0 1 1 15 0"/><path d="M12 13.5l3.6-4.4"/><circle cx="12" cy="14" r="1.3"/>',
  disk: '<rect x="3.5" y="6" width="17" height="12" rx="2.4"/><path d="M3.5 13.5h17"/><circle cx="16.8" cy="15.8" ' +
    'r=".9" fill="currentColor"/>',
  list: '<path d="M9 7h11M9 12h11M9 17h11"/><circle cx="5" cy="7" r="1.1" fill="currentColor"/><circle cx="5" ' +
    'cy="12" r="1.1" fill="currentColor"/><circle cx="5" cy="17" r="1.1" fill="currentColor"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  clock: '<circle cx="12" cy="12" r="8"/><path d="M12 7.5V12l3 2"/>',
  people: '<circle cx="9" cy="9" r="3.2"/><path d="M3.5 19c.6-3.2 2.8-5 5.5-5s4.9 1.8 5.5 5"/><circle cx="16.5" ' +
    'cy="9.5" r="2.6"/><path d="M15.5 14.2c2.4-.2 4.4 1.3 5 4.3"/>',
  teacher: '<circle cx="9" cy="8" r="3.2"/><path d="M3.5 19c.6-3.3 2.8-5.2 5.5-5.2s4.9 1.9 5.5 5.2"/><path ' +
    'd="M15 6h6v6h-4"/>',
  chat: '<path d="M5 5h14a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H10l-5 4v-4a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1z"/>',
  spark: '<path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9z"/><path d="M18.5 15.5l.7 1.8 1.8.7' +
    '-1.8.7-.7 1.8-.7-1.8-1.8-.7 1.8-.7z"/>',
  link: '<path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1"/><path d="M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 ' +
    '0 0 0 5.7 5.7l1-1"/>',
  history: '<path d="M4.5 12a7.5 7.5 0 1 0 2.2-5.3"/><path d="M4.2 4.5v4.3h4.3"/><path d="M12 8v4.2l2.8 1.8"/>',
  files: '<path d="M8 3.5h6.5L19 8v10.5a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2v-13a2 2 0 0 1 2-2z"/><path ' +
    'd="M14.5 3.5V8H19M9 12.5h6M9 16h6"/>',
  mask: '<path d="M4 8.5c2.6-1.4 5.3-2 8-2s5.4.6 8 2c0 5.6-3.1 9.5-8 9.5s-8-3.9-8-9.5z"/><path d="M8 11.5c.7-.6 ' +
    '1.5-.9 2.3-.9M16 11.5c-.7-.6-1.5-.9-2.3-.9"/>',
  shield: '<path d="M12 3l7.5 2.8v5.7c0 4.6-3.2 7.9-7.5 9.5-4.3-1.6-7.5-4.9-7.5-9.5V5.8z"/><path d="M8.8 12l2.3 ' +
    '2.3 4.2-4.6"/>',
  transfer: '<path d="M7 7h12l-3.5-3.5M17 17H5l3.5 3.5"/>',
  heat: '<path d="M10 4.5a2 2 0 0 1 4 0v8.6a4 4 0 1 1-4 0z"/><path d="M12 9.5v5.5"/>',
  cycle: '<path d="M5 9a7.5 7.5 0 0 1 13.5-2.5M19 15a7.5 7.5 0 0 1-13.5 2.5"/><path d="M18.8 3.5v3.8H15M5.2 ' +
    '20.5v-3.8H9"/>',
  tune: '<path d="M5 7h9M18 7h1M5 17h3M12 17h7"/><circle cx="16" cy="7" r="2"/><circle cx="10" cy="17" r="2"/>',
  relay: '<circle cx="12" cy="12" r="2.6"/><path d="M6.3 6.3a8 8 0 0 0 0 11.4M17.7 6.3a8 8 0 0 1 0 11.4M8.8 ' +
    '8.8a4.5 4.5 0 0 0 0 6.4M15.2 8.8a4.5 4.5 0 0 1 0 6.4"/>',
  key: '<circle cx="8" cy="15.5" r="4"/><path d="M11 12.5l8.5-8.5M16.5 7l2.5 2.5M14 9.5l2 2"/>',
  info: '<circle cx="12" cy="12" r="8.5"/><path d="M12 11v5.5"/><circle cx="12" cy="7.8" r=".9" ' +
    'fill="currentColor"/>',
  download: '<path d="M12 4v11M7 10.5l5 5 5-5M5 19.5h14"/>',
  play: '<path d="M8.5 6.2v11.6L18 12z" fill="currentColor" stroke="none"/>',
  pause: '<rect x="7" y="6" width="3.4" height="12" rx="1" fill="currentColor" stroke="none"/><rect x="13.6" y="6" ' +
    'width="3.4" height="12" rx="1" fill="currentColor" stroke="none"/>',
  power: '<path d="M12 4v7"/><path d="M7.2 7.2a7 7 0 1 0 9.6 0"/>',
  plug: '<path d="M9 3.5v4M15 3.5v4M6.5 7.5h11v3a5.5 5.5 0 0 1-11 0zM12 16v4.5"/>',
  hourglass: '<path d="M7 4h10M7 20h10M8 4c0 4 4 5 4 8s-4 4-4 8M16 4c0 4-4 5-4 8s4 4 4 8"/>',
  copy: '<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V6a2 2 0 0 1 2-2h8"/>',
  check: '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
  chevron: '<path d="M6.5 9.5L12 15l5.5-5.5"/>',
  up: '<path d="M12 19V6M6.5 11.5L12 6l5.5 5.5"/>',
  alert: '<path d="M12 4l9 16H3z"/><path d="M12 10v4.5"/><circle cx="12" cy="17.3" r=".9" fill="currentColor"/>',
  close: '<path d="M6 6l12 12M18 6L6 18"/>',
  external: '<path d="M14 4h6v6M20 4l-9 9"/><path d="M18 14v4.5A1.5 1.5 0 0 1 16.5 20h-11A1.5 1.5 0 0 1 4 ' +
    '18.5v-11A1.5 1.5 0 0 1 5.5 6H10"/>',
  lock: '<rect x="5" y="10.5" width="14" height="10" rx="2"/><path d="M8.5 10.5V8a3.5 3.5 0 0 1 7 0v2.5"/>',
  admin: '<path d="M12 3l7.5 2.8v5.7c0 4.6-3.2 7.9-7.5 9.5-4.3-1.6-7.5-4.9-7.5-9.5V5.8z"/><path d="M12 8v5"/>' +
    '<circle cx="12" cy="16" r=".9" fill="currentColor"/>',
  trash: '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v6M14 11v6"/>',
};

export function icon(name, extra = '') {
  const body = paths[name] || paths.info;
  return '<svg class="icon ' + extra + '" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" ' +
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + body + '</svg>';
}
