// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.

/*
  The page of the window of Albireo-Training. The program of the window (albireo-training.exe --window) hosts it
  and gives it, through the messages of WebView2, the layout of the window in its language and the state of the
  service, both written by the portable model of the windows (windows/model/view.h): this script holds no sentence
  of its own and renders them. Every text it shows goes through textContent, never as markup. Its actions go back
  to the program, which builds their requests, sends them to the service and answers with what came of them.
*/

import { icon } from './icons.js';
import { backdrop } from './backdrop.js';

const bridge = window.chrome && window.chrome.webview ? window.chrome.webview : null;
let layout = null;
let state = null;
let currentPage = 'overview';
// The identifiers of the actions start at random, so that a page loaded again takes no answer of the former one.
let nextId = 1 + Math.floor(Math.random() * 1e9);
const pending = new Map();          // the actions sent, by their identifier: their name
const busy = new Set();             // the names of the actions under way, whose buttons wait
const rowUi = {};                   // the controls of each row, made once and kept across the pages
let selected = null;                // the computer chosen in the pool: {identity, key}
let schemaChoice = null;            // the schema the pages of the master show, null before any choice

const $ = (id) => document.getElementById(id);
// The most a message to the program may hold, in units of UTF-16: the program reads a megabyte at most.
const MESSAGE_MOST = 1000000;
// The most a value of a row may hold, in bytes of UTF-8, as the program reads it.
const FIELD_MOST = 16384;
// A text without a character of control, those of C1 included, as the guides of the rows ask it.
const PLAIN = '^[^\\u0000-\\u001f\\u007f-\\u009f]*$';
const encoder = new TextEncoder();
// A text with its spaces and tabs at both ends left out, as the program reads a row.
const trimmed = (v) => String(v).replace(/^[ \t]+|[ \t]+$/g, '');

function send(message) {
  if (bridge) bridge.postMessage(JSON.stringify(message));
}

function t(key) {
  return (layout && layout.texts && layout.texts[key]) || key;
}

// A text of the table with its marks ({a}, {b}, {n}) replaced by their values.
function fillText(key, values) {
  let text = t(key);
  for (const k of Object.keys(values)) text = text.split('{' + k + '}').join(String(values[k]));
  return text;
}

/*
  A field of a whole number with two arrows at its end, which step it within its bounds (g: min, max, step,
  zero_or_min), a press held repeating the step; the keys up and down of the field do the same.
*/
function stepper(input, g) {
  const box = element('span', 'stepper');
  box.appendChild(input);
  const steps = element('span', 'steps');
  const step = (direction) => {
    const unit = g.step || 1;
    const low = g.zero_or_min !== undefined ? 0 : g.min;
    const typed = Number(trimmed(input.value));
    let v = 0;
    // An empty field, or one that holds no number, takes its least value first.
    if (trimmed(input.value) === '' || !Number.isFinite(typed)) v = low !== undefined ? low : 0;
    else if (g.zero_or_min !== undefined && typed === 0 && direction > 0) v = g.zero_or_min;
    else if (g.zero_or_min !== undefined && typed <= g.zero_or_min && direction < 0) v = 0;
    else v = Math.round(typed / unit) * unit + direction * unit;
    if (low !== undefined) v = Math.max(low, v);
    if (g.max !== undefined) v = Math.min(g.max, v);
    if (String(v) === input.value) return;
    input.value = String(v);
    input.dispatchEvent(new Event('input', { bubbles: true }));
  };
  input.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
      e.preventDefault();
      step(e.key === 'ArrowUp' ? 1 : -1);
    }
  });
  // The wheel scrolls the page: over a field that has the focus, it would change its number unseen.
  input.addEventListener('wheel', () => {
    if (document.activeElement === input) input.blur();
  }, { passive: true });
  for (const direction of [1, -1]) {
    const b = element('button', direction > 0 ? 'step up' : 'step down');
    b.type = 'button';
    b.tabIndex = -1;
    b.setAttribute('aria-hidden', 'true');
    b.appendChild(iconElement('chevron'));
    let timer = null;
    const stop = () => {
      if (timer) clearTimeout(timer);
      timer = null;
    };
    const repeat = (delay) => {
      step(direction);
      timer = setTimeout(() => repeat(70), delay);
    };
    b.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      input.focus();
      repeat(420);
    });
    for (const end of ['pointerup', 'pointerleave', 'pointercancel']) b.addEventListener(end, stop);
    steps.appendChild(b);
  }
  box.appendChild(steps);
  return box;
}

// The items of the value of a list row, separated by semicolons.
function itemsOf(value) {
  return String(value).split(';').map((x) => x.trim()).filter((x) => x.length);
}

// A number as the language of the window writes it.
function numberText(n) {
  return Number(n).toLocaleString(layout.language);
}

function element(tag, className, text) {
  const e = document.createElement(tag);
  if (className) e.className = className;
  if (text !== undefined && text !== null) e.textContent = text;
  return e;
}

function iconElement(name, extra) {
  const span = element('span', 'icon-holder');
  span.innerHTML = icon(name, extra || '');
  return span.firstChild;
}

function pageOf(name) {
  return layout.pages[name];
}

// The pages of a section this computer shows: those of the master only where it leads its infrastructure.
function pagesOf(sectionId) {
  const section = layout.sections.find((s) => s.id === sectionId);
  const leads = state && state.leads;
  return section.pages.filter((p) => leads || !pageOf(p).master);
}

function show(pageName) {
  const target = pageOf(pageName) ? pageName : 'overview';
  const visible = pagesOf(pageOf(target).section);
  currentPage = visible.includes(target) ? target : visible[0];
  renderShell();
  renderPage();
  updatePage();
}

// The rail, the head and the tabs of the section of the page shown.
function renderShell() {
  const page = pageOf(currentPage);
  const section = layout.sections.find((s) => s.id === page.section);
  const nav = $('sections');
  nav.replaceChildren();
  for (const s of layout.sections) {
    const b = element('button', 'section-button' + (s.id === section.id ? ' current' : ''));
    b.appendChild(iconElement(s.icon));
    b.appendChild(element('span', '', s.name));
    if (s.id === section.id) b.setAttribute('aria-current', 'page');
    b.addEventListener('click', () => show(pagesOf(s.id)[0]));
    nav.appendChild(b);
  }
  $('title').textContent = section.name;
  $('note').textContent = section.note;
  const tabs = $('tabs');
  tabs.replaceChildren();
  const pages = pagesOf(section.id);
  tabs.hidden = pages.length < 2;
  for (const p of pages) {
    const b = element('button', 'tab' + (p === currentPage ? ' current' : ''), pageOf(p).name);
    b.setAttribute('role', 'tab');
    b.setAttribute('aria-selected', p === currentPage ? 'true' : 'false');
    b.addEventListener('click', () => show(p));
    tabs.appendChild(b);
  }
  send({ type: 'page', page: currentPage });
}

function renderMode() {
  const mode = $('mode');
  const key = JSON.stringify([state && state.administrator, state && state.service]);
  if (mode.dataset.shown === key) return;
  mode.dataset.shown = key;
  mode.replaceChildren();
  // The marks of the buttons an administrator runs show while the window runs without those rights.
  document.body.classList.toggle('administrator', !!(state && state.administrator));
  if (state && state.administrator) {
    const chip = element('span', 'chip admin');
    chip.appendChild(iconElement('admin'));
    chip.appendChild(element('span', '', t('ui_admin_mode')));
    mode.appendChild(chip);
  } else {
    const chip = element('span', 'chip read');
    chip.appendChild(iconElement('lock'));
    chip.appendChild(element('span', '', t('ui_read_mode')));
    mode.appendChild(chip);
    const b = element('button', 'button');
    b.appendChild(iconElement('admin', 'shield'));
    b.appendChild(element('span', '', t('ui_elevate')));
    b.addEventListener('click', elevate);
    mode.appendChild(b);
  }
  const line = $('service-line');
  const answers = state && state.service;
  line.querySelector('.dot').className = 'dot ' + (answers ? 'good' : 'critical');
  line.querySelector('.service-text').textContent = t(answers ? 'ui_service_runs' : 'ui_service_absent');
}

function elevate() {
  send({ type: 'elevate', page: currentPage });
}

// The cards folded by the user, by page and key, kept for the next openings where the browser keeps them.
function foldedCards() {
  try {
    const list = JSON.parse(window.localStorage.getItem('folded') || '[]');
    return Array.isArray(list) ? list.filter((x) => typeof x === 'string') : [];
  } catch (error) {
    return [];
  }
}

function setFolded(id, folded) {
  try {
    const list = foldedCards().filter((x) => x !== id);
    if (folded) list.push(id);
    window.localStorage.setItem('folded', JSON.stringify(list));
  } catch (error) {
    // Nothing kept: the card folds for this opening alone.
  }
}

// A card: its head with its icon, its heading, its badge and the button that folds it, then its body.
function cardElement(card) {
  const c = element('section', 'card' + (card.wide ? ' wide' : ''));
  c.dataset.key = card.key;
  const id = currentPage + '/' + card.key;
  if (foldedCards().includes(id)) c.classList.add('folded');
  const head = element('div', 'card-head');
  const box = element('span', 'icon-box');
  box.appendChild(iconElement(card.icon || 'info'));
  head.appendChild(box);
  const heading = element('h2', '', card.title);
  heading.id = 'card-' + card.key;
  head.appendChild(heading);
  const badge = element('span', 'badge');
  badge.hidden = true;
  head.appendChild(badge);
  // The button takes the name of the card, and says whether it is open.
  const fold = element('button', 'fold');
  fold.setAttribute('aria-expanded', c.classList.contains('folded') ? 'false' : 'true');
  fold.setAttribute('aria-labelledby', heading.id);
  fold.setAttribute('aria-controls', 'card-body-' + card.key);
  fold.title = t('ui_fold');
  fold.appendChild(iconElement('chevron'));
  fold.addEventListener('click', () => {
    const folded = c.classList.toggle('folded');
    fold.setAttribute('aria-expanded', folded ? 'false' : 'true');
    setFolded(id, folded);
  });
  head.appendChild(fold);
  c.appendChild(head);
  const body = element('div', 'card-body');
  body.id = 'card-body-' + card.key;
  c.appendChild(body);
  return c;
}

// A card of the page shown opened again, and kept open.
function unfold(c) {
  if (!c || !c.classList.contains('folded')) return;
  c.classList.remove('folded');
  const fold = c.querySelector('.card-head .fold');
  if (fold) fold.setAttribute('aria-expanded', 'true');
  setFolded(currentPage + '/' + c.dataset.key, false);
}

function renderPage() {
  const page = pageOf(currentPage);
  const cards = $('cards');
  cards.replaceChildren();
  const bar = $('schema-bar');
  bar.replaceChildren();
  bar.hidden = !page.master;
  if (page.master) {
    const label = element('div', 'label');
    label.appendChild(iconElement('school'));
    label.appendChild(element('span', '', layout.rows.schema.label));
    bar.appendChild(label);
    bar.appendChild(rowControl('schema').control);
    bar.appendChild(element('div', 'hint', layout.rows.schema.hint));
  }
  for (const card of page.cards) {
    const c = cardElement(card);
    const body = c.querySelector('.card-body');
    if (card.kind === 'form') {
      const rows = element('div', 'rows');
      for (const label of card.rows) rows.appendChild(rowElement(label));
      body.appendChild(rows);
      body.appendChild(element('div', 'facts-slot'));
    }
    if (card.actions.length) {
      const actions = element('div', 'actions');
      for (const name of card.actions) actions.appendChild(actionButton(name));
      c.appendChild(actions);
    }
    cards.appendChild(c);
  }
  const footer = $('bar');
  footer.replaceChildren();
  footer.hidden = page.bar.length === 0;
  for (const name of page.bar) footer.appendChild(actionButton(name));
}

// The controls of a row, made once: an edit, a list, a switch, or folders with the buttons that choose them.
function rowControl(label) {
  if (rowUi[label]) return rowUi[label];
  const spec = layout.rows[label];
  const ui = { label, spec, filled: null, edited: false, value: spec.initial || '' };
  const control = element('div', 'control');
  ui.control = control;
  const id = 'row-' + label;
  if (spec.kind === 'toggle') {
    const s = element('button', 'switch');
    s.id = id;
    s.setAttribute('role', 'switch');
    s.setAttribute('aria-checked', ui.value === 'yes' ? 'true' : 'false');
    s.addEventListener('click', () => {
      setRowValue(ui, ui.value === 'yes' ? 'no' : 'yes');
      ui.edited = true;
    });
    ui.input = s;
    control.appendChild(s);
  } else if (spec.kind === 'choice') {
    const select = element('select');
    select.id = id;
    select.addEventListener('change', () => {
      ui.value = select.value;
      ui.edited = true;
      onChoice(ui);
    });
    ui.input = select;
    control.appendChild(select);
    if (spec.choices) fillList(ui, spec.choices);
  } else if (spec.kind === 'folder' && !spec.single) {
    const list = element('div', 'folders');
    ui.list = list;
    control.appendChild(list);
    const add = element('button', 'button small');
    add.appendChild(iconElement('plus'));
    add.appendChild(element('span', '', t('ui_add_folder')));
    add.addEventListener('click', () => pick(ui, 'folder'));
    control.appendChild(add);
    ui.input = add;
  } else if (spec.kind === 'options') {
    // The values of a fixed list in a list two lines high, each selected or not by a click, or by the arrows and the
    // space bar. The list scrolls a whole line at a time by the wheel, the keys or the two arrows at its end, which dim
    // at its ends, and the edge beyond which values remain fades.
    const frame = element('div', 'multi-frame');
    const list = element('div', 'multi');
    list.id = id;
    list.tabIndex = 0;
    list.setAttribute('role', 'listbox');
    list.setAttribute('aria-multiselectable', 'true');
    list.setAttribute('aria-label', spec.label);
    const choices = spec.choices || { values: [], lines: [] };
    ui.items = [];
    let active = 0;
    // The item marked for the keys; the list scrolls to it for a key alone, never under the pointer.
    const activate = (i, scroll) => {
      active = Math.max(0, Math.min(ui.items.length - 1, i));
      ui.items.forEach((item, k) => item.classList.toggle('active', k === active));
      if (ui.items[active]) {
        list.setAttribute('aria-activedescendant', ui.items[active].id);
        if (scroll) ui.items[active].scrollIntoView({ block: 'nearest' });
      }
    };
    const toggle = (i) => {
      const item = ui.items[i];
      item.setAttribute('aria-selected', item.getAttribute('aria-selected') === 'true' ? 'false' : 'true');
      ui.value = ui.items.filter((x) => x.getAttribute('aria-selected') === 'true').map((x) => x.dataset.value)
        .join(';');
      ui.edited = true;
      ui.invalid = false;
      validateRow(ui);
      if (label === 'languages' && rowUi.tasks) validateRow(rowUi.tasks);
    };
    choices.values.forEach((value, i) => {
      const item = element('div', 'multi-item');
      item.id = id + '-' + value;
      item.dataset.value = value;
      item.setAttribute('role', 'option');
      item.setAttribute('aria-selected', 'false');
      item.appendChild(iconElement('check'));
      item.appendChild(element('span', '', choices.lines[i]));
      // The item under the pointer is marked before the list takes the focus, which then scrolls nothing.
      item.addEventListener('pointerdown', () => activate(i, false));
      item.addEventListener('click', () => {
        activate(i, false);
        toggle(i);
      });
      ui.items.push(item);
      list.appendChild(item);
    });
    list.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault();
        activate(active + (e.key === 'ArrowDown' ? 1 : -1), true);
      } else if (e.key === 'Home' || e.key === 'End') {
        e.preventDefault();
        activate(e.key === 'Home' ? 0 : ui.items.length - 1, true);
      } else if ((e.key === ' ' || e.key === 'Enter') && ui.items.length) {
        e.preventDefault();
        toggle(active);
      }
    });
    // Whether an item shows whole in the list.
    const whole = (item) => item.offsetTop >= list.scrollTop &&
      item.offsetTop + item.offsetHeight <= list.scrollTop + list.clientHeight;
    // Reached by the tab key, the list marks the first value in view when the one marked scrolled out of it.
    list.addEventListener('focus', () => {
      if (ui.items[active] && !whole(ui.items[active])) {
        const first = ui.items.findIndex(whole);
        if (first >= 0) active = first;
      }
      activate(active, false);
    });
    list.addEventListener('blur', () => ui.items.forEach((item) => item.classList.remove('active')));
    const steps = element('span', 'steps');
    const arrows = [];
    // Which ends of the list hold values out of its view.
    const edges = () => {
      const above = list.scrollTop > 1;
      const below = list.scrollTop + list.clientHeight < list.scrollHeight - 1;
      frame.classList.toggle('more-above', above);
      frame.classList.toggle('more-below', below);
      frame.classList.toggle('fits', !above && !below);
      arrows[0].disabled = !above;
      arrows[1].disabled = !below;
    };
    // A line further in a direction, the lines kept whole; false when the list cannot move that way.
    const lineHeight = () => (ui.items.length ? ui.items[0].offsetHeight : 0);
    const moves = (direction) => {
      const most = list.scrollHeight - list.clientHeight;
      return lineHeight() > 0 && (direction > 0 ? list.scrollTop < most - 1 : list.scrollTop > 1);
    };
    const scrollLine = (direction) => {
      const line = lineHeight();
      const most = list.scrollHeight - list.clientHeight;
      list.scrollTop = Math.max(0, Math.min(most, (Math.round(list.scrollTop / line) + direction) * line));
      edges();
    };
    for (const direction of [-1, 1]) {
      const b = element('button', direction < 0 ? 'step up' : 'step down');
      b.type = 'button';
      b.tabIndex = -1;
      b.setAttribute('aria-hidden', 'true');
      b.appendChild(iconElement('chevron'));
      // The press leaves the focus where it is.
      b.addEventListener('pointerdown', (e) => {
        e.preventDefault();
        if (e.button === 0 && moves(direction)) scrollLine(direction);
      });
      arrows.push(b);
      steps.appendChild(b);
    }
    /*
      A notch of the wheel over the list or its arrows moves a line, as the arrows, so that no value is passed over;
      the small steps of a touchpad add up to a line. At an end of the list, the wheel scrolls the page. A page that
      the wheel scrolls goes on under the list as long as the turns of the wheel follow each other (pageWheelAt):
      the list scrolls the page itself, since the browser, given such a turn, may scroll the list.
    */
    let wheelRest = 0;
    frame.addEventListener('wheel', (e) => {
      if (!e.cancelable || e.ctrlKey || !e.deltaY) return;
      if (e.timeStamp - pageWheelAt < 300) {
        e.preventDefault();
        pageWheelAt = e.timeStamp;
        const content = $('content');
        const unit = e.deltaMode === 0 ? 1 : e.deltaMode === 1 ? 40 : content.clientHeight;
        content.scrollBy({ top: e.deltaY * unit, behavior: 'instant' });
        return;
      }
      const direction = e.deltaY > 0 ? 1 : -1;
      if (!moves(direction)) {
        wheelRest = 0;
        return;
      }
      e.preventDefault();
      const line = lineHeight();
      const delta = e.deltaMode === 0 ? e.deltaY : direction * line;
      if (Math.sign(wheelRest) !== direction) wheelRest = 0;
      wheelRest += delta;
      if (Math.abs(delta) >= line / 2 || Math.abs(wheelRest) >= line) {
        wheelRest = 0;
        scrollLine(direction);
      }
    }, { passive: false });
    // A value the service sets brings its first value selected into view, once the list is drawn.
    ui.reveal = () => {
      ui.revealDue = !list.clientHeight;
      if (ui.revealDue) return;
      const first = ui.items.find((x) => x.getAttribute('aria-selected') === 'true');
      if (first && !whole(first)) list.scrollTop = first.offsetTop - ui.items[0].offsetTop;
      edges();
    };
    list.addEventListener('scroll', edges, { passive: true });
    // Drawn again after it was hidden, as when its card opens, the list shows its first value selected anew.
    let shown = false;
    new ResizeObserver(() => {
      const now = list.clientHeight > 0;
      if (now && (!shown || ui.revealDue)) ui.reveal();
      else edges();
      shown = now;
    }).observe(list);
    ui.input = list;
    frame.appendChild(list);
    frame.appendChild(steps);
    control.appendChild(frame);
  } else if (spec.kind === 'tags') {
    // Texts added one at a time, each checked before it joins the list.
    const list = element('div', 'folders');
    ui.list = list;
    control.appendChild(list);
    const entry = element('div', 'tag-entry');
    const input = element('input');
    input.type = 'text';
    input.id = id;
    input.spellcheck = false;
    input.autocomplete = 'off';
    const add = element('button', 'button small');
    add.appendChild(iconElement('plus'));
    add.appendChild(element('span', '', t('ui_add')));
    const addItem = () => {
      const item = input.value.trim();
      if (!item) return;
      const g = spec.guide || {};
      const items = itemsOf(ui.value);
      let error = '';
      if (item.includes(';')) error = t('guide_semicolon');
      else if (!new RegExp(PLAIN, 'u').test(item)) error = t('guide_plain');
      else if (g.max_bytes && encoder.encode(item).length > g.max_bytes) error = fillText('guide_bytes',
        { n: g.max_bytes });
      else if (items.some((x) => x.toLowerCase() === item.toLowerCase())) error = t('guide_duplicate');
      else if (g.max_items && items.length >= g.max_items) error = fillText('guide_items', { n: g.max_items });
      if (error) {
        sayGuide(ui, error);
        return;
      }
      items.push(item);
      setRowValue(ui, items.join('; '));
      ui.edited = true;
      input.value = '';
      validateRow(ui);
    };
    add.addEventListener('click', addItem);
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.isComposing) {
        e.preventDefault();
        addItem();
      }
    });
    // A text typed and not added holds the actions back (pendingError()).
    input.addEventListener('input', () => {
      ui.edited = true;
      validateRow(ui);
    });
    entry.appendChild(input);
    entry.appendChild(add);
    control.appendChild(entry);
    ui.input = input;
  } else if (spec.kind === 'teachers') {
    // The teachers chosen in the list above the row, each with its weight.
    const list = element('div', 'teachers');
    list.id = id;
    list.tabIndex = -1;
    list.setAttribute('role', 'group');
    list.setAttribute('aria-label', spec.label);
    ui.list = list;
    control.appendChild(list);
    ui.input = list;
  } else {
    const g = spec.guide || {};
    const input = element('input', spec.kind === 'number' ? 'number' : '');
    input.type = spec.kind === 'number' ? 'number' : 'text';
    input.id = id;
    input.spellcheck = false;
    input.autocomplete = 'off';
    if (spec.kind === 'number') {
      // A whole number within the bounds the service takes, which the arrows of the field keep.
      if (g.min !== undefined) input.min = String(g.zero_or_min !== undefined ? 0 : g.min);
      if (g.max !== undefined) input.max = String(g.max);
      input.step = String(g.step || 1);
      input.inputMode = 'numeric';
    }
    input.value = ui.value;
    input.addEventListener('input', () => {
      // A fingerprint is written in lower case, without spaces.
      if (g.lower) {
        const clean = input.value.toLowerCase().replace(/\s+/g, '');
        if (clean !== input.value) input.value = clean;
      }
      ui.value = input.value;
      ui.edited = true;
      ui.invalid = false;
      validateRow(ui);
    });
    ui.input = input;
    control.appendChild(spec.kind === 'number' && g.min !== undefined ? stepper(input, g) : input);
    if (spec.unit) control.appendChild(element('span', 'unit', spec.unit));
    if (spec.kind === 'folder' || spec.kind === 'file') {
      // A path is chosen, never typed: the dialog of Windows, or the browser of the page for an administrator, fills
      // the field, which a button empties.
      input.readOnly = true;
      const b = element('button', 'button small');
      b.appendChild(iconElement(spec.kind === 'folder' ? 'folder' : 'files'));
      b.appendChild(element('span', '', t('ui_browse')));
      b.addEventListener('click', () => pick(ui, spec.kind));
      control.appendChild(b);
      const clear = element('button', 'button small');
      clear.title = t('ui_clear');
      clear.setAttribute('aria-label', t('ui_clear') + ' ' + spec.label);
      clear.appendChild(iconElement('close'));
      clear.addEventListener('click', () => {
        setRowValue(ui, '');
        ui.edited = true;
        validateRow(ui);
      });
      control.appendChild(clear);
    }
  }
  rowUi[label] = ui;
  setRowValue(ui, ui.value);
  return ui;
}

function rowElement(label) {
  const ui = rowControl(label);
  const spec = ui.spec;
  // The rows whose value or whose choices are long take the width of their card, their control under their name.
  const wide = spec.kind === 'folder' || spec.kind === 'file' || label === 'teachers' || label === 'grant' ||
    label === 'master_fingerprint' || label === 'relay_url' || label === 'refused_licenses' || label === 'protection' ||
    label === 'objective' || label === 'teacher_pick' || label === 'teacher_rule';
  const row = element('div', 'row' + (wide ? ' full' : ''));
  const text = element('div', 'text');
  const name = element('label', 'label', spec.label);
  name.htmlFor = 'row-' + label;
  text.appendChild(name);
  if (spec.hint && spec.hint !== label + '_hint') text.appendChild(element('div', 'hint', spec.hint));
  // What the guide of the row says of the value typed, under its hint.
  const guide = element('div', 'guide-error');
  guide.hidden = !ui.guideError;
  guide.textContent = ui.guideError || '';
  guide.setAttribute('aria-live', 'polite');
  text.appendChild(guide);
  ui.guide = guide;
  row.appendChild(text);
  row.appendChild(ui.control);
  ui.row = row;
  markRow(ui);
  return row;
}

/*
  What breaks the guide of a row, which the layout gives (window_model::layout_json()): the bounds of a number, the
  length in bytes and the form of a text, the items of a list; empty when the value keeps to it. The service checks
  every value again.
*/
function guideError(ui) {
  const spec = ui.spec;
  const g = spec.guide || {};
  const v = String(ui.value);
  if (spec.kind === 'number') {
    if (g.min === undefined) return '';
    // A whole number in digits, as the window reads it: neither "100.0" nor "1e3".
    const typed = trimmed(v);
    const n = Number(typed);
    const zero = g.zero_or_min !== undefined;
    const bad = !/^[+-]?[0-9]+$/.test(typed) || !Number.isSafeInteger(n) || n > g.max ||
      (zero ? n !== 0 && n < g.zero_or_min : n < g.min);
    if (!bad) return '';
    return zero ? fillText('guide_zero_or', { a: numberText(g.zero_or_min), b: numberText(g.max) }) :
      fillText('guide_range', { a: numberText(g.min), b: numberText(g.max) });
  }
  // Nothing the program would refuse as too long goes.
  if (encoder.encode(v).length > FIELD_MOST) return t('ui_too_long');
  if (spec.kind === 'text') {
    // Weighed as the window reads it, its spaces and tabs at both ends left out.
    const w = trimmed(v);
    if (g.max_bytes && encoder.encode(w).length > g.max_bytes) return fillText('guide_bytes', { n: g.max_bytes });
    if ((w !== '' || g.required) && g.pattern && !new RegExp(g.pattern, 'u').test(w))
      return g.form || '';
    return '';
  }
  if (spec.kind === 'options') {
    const ticked = itemsOf(v);
    if (g.least && ticked.length < g.least) return t('guide_least');
    if (ui.label === 'tasks' && ticked.length === 1 && ticked[0] === 'translation' &&
        itemsOf(rowControl('languages').value).length < 2) return t('guide_translation_two');
    return '';
  }
  if (spec.kind === 'tags' || spec.kind === 'teachers' || (spec.kind === 'folder' && !spec.single)) {
    const items = itemsOf(v);
    if (g.max_items && items.length > g.max_items) return fillText('guide_items', { n: g.max_items });
    if (spec.kind === 'teachers') {
      for (const item of items) {
        const at = item.lastIndexOf(':');
        const w = at < 0 ? 1 : Number(item.slice(at + 1));
        if (!Number.isInteger(w) || w < (g.min || 1) || w > (g.max || 100))
          return fillText('guide_range', { a: numberText(g.min || 1), b: numberText(g.max || 100) });
      }
    }
  }
  return '';
}

// A text typed in the editor of a list and not added to it, which an action would leave out.
function pendingError(ui) {
  return ui.spec.kind === 'tags' && ui.input && trimmed(ui.input.value) !== '' ? t('guide_pending') : '';
}

// The row marked while a refusal of the service or its guide holds against it.
function markRow(ui) {
  if (ui.row) ui.row.classList.toggle('invalid', !!(ui.invalid || ui.guideError));
}

// The guide of a row weighed against the value typed, and said under its hint.
function validateRow(ui) {
  ui.guideError = ui.edited ? guideError(ui) : '';
  if (ui.guide) {
    ui.guide.textContent = ui.guideError;
    ui.guide.hidden = !ui.guideError;
  }
  markRow(ui);
  return !ui.guideError;
}

// A word of the guide under a row, which the value of the row does not break (an item refused before it joins).
function sayGuide(ui, text) {
  if (!ui.guide) return;
  ui.guide.textContent = text;
  ui.guide.hidden = false;
}

// The value of a row, shown in its control.
function setRowValue(ui, value) {
  ui.value = value === undefined || value === null ? '' : String(value);
  const spec = ui.spec;
  if (spec.kind === 'toggle') {
    ui.input.setAttribute('aria-checked', ui.value === 'yes' ? 'true' : 'false');
  } else if (spec.kind === 'choice') {
    if (Array.from(ui.input.options).some((o) => o.value === ui.value)) ui.input.value = ui.value;
  } else if (spec.kind === 'options') {
    const ticked = new Set(itemsOf(ui.value).map((x) => x.toLowerCase()));
    for (const item of ui.items) item.setAttribute('aria-selected', ticked.has(item.dataset.value) ? 'true' : 'false');
    ui.reveal();
  } else if (spec.kind === 'tags') {
    ui.list.replaceChildren();
    const items = itemsOf(ui.value);
    if (!items.length) ui.list.appendChild(element('span', 'none', t('ui_no_license')));
    for (const item of items) {
      const chip = element('span', 'folder-chip tag');
      chip.appendChild(element('span', '', item));
      const remove = element('button');
      remove.title = t('ui_remove');
      remove.setAttribute('aria-label', t('ui_remove') + ' ' + item);
      remove.appendChild(iconElement('close'));
      remove.addEventListener('click', () => {
        setRowValue(ui, items.filter((x) => x !== item).join('; '));
        ui.edited = true;
        validateRow(ui);
      });
      chip.appendChild(remove);
      ui.list.appendChild(chip);
    }
  } else if (spec.kind === 'teachers') {
    ui.list.replaceChildren();
    const items = itemsOf(ui.value).map((item) => {
      const at = item.lastIndexOf(':');
      return at < 0 ? { model: item, weight: '1' } :
        { model: item.slice(0, at).trim(), weight: item.slice(at + 1).trim() };
    });
    const write = () => {
      ui.value = items.map((x) => x.model + ':' + x.weight).join('; ');
    };
    if (!items.length) ui.list.appendChild(element('span', 'none', t('ui_no_teacher')));
    const g = spec.guide || {};
    for (const item of items) {
      const chip = element('span', 'teacher-chip');
      chip.appendChild(element('span', 'name', item.model));
      const weight = element('input', 'weight');
      weight.type = 'number';
      weight.min = String(g.min || 1);
      weight.max = String(g.max || 100);
      weight.step = '1';
      weight.value = item.weight;
      weight.title = t('ui_weight');
      weight.setAttribute('aria-label', t('ui_weight') + ' ' + item.model);
      weight.addEventListener('input', () => {
        item.weight = weight.value;
        write();
        ui.edited = true;
        ui.invalid = false;
        validateRow(ui);
      });
      chip.appendChild(stepper(weight, { min: g.min || 1, max: g.max || 100, step: 1 }));
      const remove = element('button');
      remove.title = t('ui_remove');
      remove.setAttribute('aria-label', t('ui_remove') + ' ' + item.model);
      remove.appendChild(iconElement('close'));
      remove.addEventListener('click', () => {
        setRowValue(ui, items.filter((x) => x !== item).map((x) => x.model + ':' + x.weight).join('; '));
        ui.edited = true;
        validateRow(ui);
      });
      chip.appendChild(remove);
      ui.list.appendChild(chip);
    }
  } else if (spec.kind === 'folder' && !spec.single) {
    ui.list.replaceChildren();
    const folders = ui.value.split(';').map((f) => f.trim()).filter((f) => f.length);
    if (!folders.length) ui.list.appendChild(element('span', 'none', t('ui_no_folder')));
    for (const folder of folders) {
      const chip = element('span', 'folder-chip');
      const name = element('span', '', folder);
      name.title = folder;
      chip.appendChild(name);
      const remove = element('button');
      remove.title = t('ui_remove');
      remove.setAttribute('aria-label', t('ui_remove') + ' ' + folder);
      remove.appendChild(iconElement('close'));
      remove.addEventListener('click', () => {
        setRowValue(ui, folders.filter((f) => f !== folder).join('; '));
        ui.edited = true;
      });
      chip.appendChild(remove);
      ui.list.appendChild(chip);
    }
  } else if (ui.input.value !== ui.value) {
    ui.input.value = ui.value;
  }
}

// The lines of a list and the value each stands for; the choice made stays while its value is listed.
function fillList(ui, list) {
  const select = ui.input;
  const known = JSON.stringify(list);
  if (ui.listed === known) return;
  const first = ui.listed === undefined;
  const before = first ? [] : JSON.parse(ui.listed).values;
  ui.listed = known;
  // The choice made stays while its value is listed; the first list of the schemas shows the default one, before
  // the entry of a new schema.
  let chosen = !first ? select.value : ui.label === 'schema' ? (list.values.length ? list.values[0] : '') :
    ui.value;
  // On the entry of a new schema, the schema that its session made comes into the list: the bar shows it.
  if (ui.label === 'schema' && chosen === layout.new_schema) {
    const made = list.values.find((v) => v !== layout.new_schema && !before.includes(v));
    if (made !== undefined) chosen = made;
  }
  select.replaceChildren();
  if (ui.label === 'teacher_pick') {
    const placeholder = element('option', '', t('ui_pick_teacher'));
    placeholder.value = '';
    select.appendChild(placeholder);
  }
  list.lines.forEach((line, i) => {
    const o = element('option', '', line);
    o.value = list.values[i];
    select.appendChild(o);
  });
  if (list.values.includes(chosen)) select.value = chosen;
  else if (ui.label === 'teacher_pick') select.value = '';
  else if (list.values.length) select.value = list.values[0];
  ui.value = select.value;
  if (ui.label === 'schema' && ui.value !== schemaChoice) {
    schemaChoice = ui.value;
    send({ type: 'select', schema: schemaChoice });
  }
}

function onChoice(ui) {
  if (ui.label === 'schema') {
    schemaChoice = ui.value;
    send({ type: 'select', schema: ui.value });
  } else if (ui.label === 'teacher_pick' && ui.value) {
    // A teacher chosen joins the teachers of the row, once.
    const teachers = rowControl('teachers');
    const items = itemsOf(teachers.value);
    const most = (teachers.spec.guide && teachers.spec.guide.max_items) || 8;
    const model = (x) => (x.lastIndexOf(':') < 0 ? x : x.slice(0, x.lastIndexOf(':'))).trim();
    const full = !items.some((x) => model(x) === ui.value) && items.length >= most;
    if (!full && !items.some((x) => model(x) === ui.value)) items.push(ui.value + ':1');
    setRowValue(teachers, items.join('; '));
    teachers.edited = true;
    validateRow(teachers);
    if (full) sayGuide(teachers, fillText('guide_items', { n: most }));
    ui.input.value = '';
    ui.value = '';
  }
}

function pick(ui, kind) {
  const id = nextId++;
  pending.set(id, { pick: ui.label });
  const initial = ui.spec.single ? ui.value : '';
  if (state && state.administrator) openBrowser(id, kind, initial);
  else send({ type: 'pick', id, kind, row: ui.label, initial });
}

function actionButton(name) {
  const spec = layout.actions[name];
  const b = element('button', 'button ' + spec.style);
  b.dataset.action = name;
  if (spec.reach === 'administrator') {
    const shield = iconElement('admin', 'shield');
    shield.classList.add('admin-mark');
    b.appendChild(shield);
  }
  b.appendChild(element('span', '', spec.label));
  b.addEventListener('click', () => ask(name));
  if (busy.has(name)) {
    b.classList.add('busy');
    b.disabled = true;
  }
  return b;
}

// The buttons of an action, waiting while it runs, and as the state allows them otherwise.
function markButtons(name) {
  for (const b of document.querySelectorAll('button[data-action="' + name + '"]')) {
    const waiting = busy.has(name);
    b.classList.toggle('busy', waiting);
    b.disabled = waiting || !!(state && state.actions && state.actions[name] === false);
  }
}

// What the rows of the window hold, by their names, for the requests of an action.
function fields() {
  const out = {};
  for (const label of Object.keys(layout.rows)) out[label] = rowControl(label).value;
  return out;
}

function ask(name) {
  const spec = layout.actions[name];
  if (spec.reach === 'administrator' && !(state && state.administrator)) {
    dialog(spec.label, t('ui_needs_admin'), null, [
      { text: t('ui_elevate'), style: 'primary', icon: 'admin', run: elevate },
      { text: t('ui_cancel') },
    ]);
    return;
  }
  // The rows it reads keep to their guides before any question is asked.
  if (!guidesHold(name)) return;
  const go = () => {
    if (name === 'export') {
      const id = nextId++;
      pending.set(id, { exportFolder: true });
      if (state && state.administrator) openBrowser(id, 'folder', '');
      else send({ type: 'pick', id, kind: 'folder', row: '', initial: '' });
      return;
    }
    run(name, {});
  };
  if (spec.confirm) {
    dialog(spec.label, spec.confirm, null, [
      { text: spec.label, style: spec.style === 'danger' ? 'danger' : 'primary', run: go },
      { text: t('ui_cancel') },
    ]);
  } else {
    go();
  }
}

/*
  Whether the rows an action reads (layout.actions[name].reads, which the model names), wherever they show, keep to
  their guides, a text typed in the editor of a list included: one that breaks it holds the action back, marked, and
  the page of the first one shows with that row in view.
*/
function guidesHold(name) {
  let first = null;
  for (const label of layout.actions[name].reads || []) {
    if (!layout.rows[label]) continue;
    const ui = rowControl(label);
    const error = (ui.edited ? guideError(ui) : '') || pendingError(ui);
    if (!error) continue;
    ui.guideError = error;
    if (ui.guide) {
      ui.guide.textContent = error;
      ui.guide.hidden = false;
    }
    markRow(ui);
    if (!first) first = ui;
  }
  if (!first) return true;
  toast('critical', t('guide_fix_rows'));
  if (pageOf(first.spec.page) && first.spec.page !== currentPage) show(first.spec.page);
  if (first.row && first.row.isConnected) {
    // The guide of the row is said again on the page drawn anew.
    first.guide.textContent = first.guideError;
    first.guide.hidden = false;
    markRow(first);
    unfold(first.row.closest('.card'));
    first.row.scrollIntoView({ block: 'center' });
  }
  if (first.input && first.input.focus) first.input.focus();
  return false;
}

function run(name, extra) {
  if (!guidesHold(name)) return;
  const id = nextId++;
  for (const ui of Object.values(rowUi)) {
    ui.invalid = false;
    markRow(ui);
  }
  // The level of protection chosen anew, by its value; -1 keeps the one of the policy.
  const protection = rowControl('protection');
  const level = protection.edited && /^[0-3]$/.test(protection.value) ? Number(protection.value) : -1;
  const message = JSON.stringify(Object.assign({
    type: 'action', id, action: name, fields: fields(), schema: schemaChoice === null ? '' : schemaChoice,
    identity: selected ? selected.identity : '', key: selected ? selected.key : '',
    teacher: rowControl('teacher_assigned').value, protection: level,
    policy_read: state ? state.policy_read || '' : '', folders_known: !!(state && state.folders_known),
  }, extra));
  // An action the program would not read goes nowhere, and says so.
  if (message.length > MESSAGE_MOST) {
    toast('critical', t('ui_too_long'));
    return;
  }
  pending.set(id, { action: name });
  busy.add(name);
  markButtons(name);
  if (bridge) bridge.postMessage(message);
}

function finish(message) {
  const entry = pending.get(message.id);
  pending.delete(message.id);
  if (!entry || !entry.action) return;
  busy.delete(entry.action);
  markButtons(entry.action);
  // What a success leaves as the service holds it: the grant, which the service never gives back, and the level of
  // protection, which follows the policy again.
  if (message.ok && (entry.action === 'save' || entry.action === 'remove_grant')) {
    const grant = rowControl('grant');
    setRowValue(grant, '');
    grant.edited = false;
  }
  if (message.ok && entry.action === 'save_policy') rowControl('protection').edited = false;
  // The row a refusal names, shown on its page and marked.
  if (message.row && rowUi[message.row]) {
    const ui = rowUi[message.row];
    ui.invalid = true;
    if (pageOf(ui.spec.page) && ui.spec.page !== currentPage) show(ui.spec.page);
    if (ui.row && ui.row.isConnected) {
      markRow(ui);
      unfold(ui.row.closest('.card'));
      ui.row.scrollIntoView({ block: 'center' });
      // Under an open dialog, the row takes the focus once the dialog closes.
      if ($('dialog').hidden) {
        if (ui.input && ui.input.focus) ui.input.focus();
      } else if (ui.input) {
        dialogReturn = ui.input;
      }
    }
  }
  if (message.force) {
    dialog(layout.actions[entry.action].label, message.message, message.detail, [
      { text: t('ui_force'), style: 'danger', run: () => run(entry.action, { force: true }) },
      { text: t('ui_cancel') },
    ]);
    return;
  }
  // A report of the check of the confinement, line by line; nothing to say for a link opened.
  if (message.message) toast(message.ok ? 'good' : 'critical', message.message, message.detail, message.report);
}

function picked(message) {
  const entry = pending.get(message.id);
  pending.delete(message.id);
  if (!entry || !message.path) return;
  if (entry.exportFolder) {
    run('export', { folder: message.path });
    return;
  }
  const ui = rowUi[entry.pick];
  if (!ui) return;
  if (ui.spec.kind === 'folder' && !ui.spec.single) {
    const folders = ui.value.split(';').map((f) => f.trim()).filter((f) => f.length);
    const most = (ui.spec.guide && ui.spec.guide.max_items) || 256;
    if (folders.some((f) => f.toLowerCase() === message.path.toLowerCase())) {
      sayGuide(ui, t('guide_duplicate'));
      return;
    }
    if (folders.length >= most) {
      sayGuide(ui, fillText('guide_items', { n: most }));
      return;
    }
    folders.push(message.path);
    setRowValue(ui, folders.join('; '));
  } else {
    setRowValue(ui, message.path);
  }
  ui.edited = true;
  validateRow(ui);
}

// The control the open dialog gives the focus back to, and what closes it.
let dialogReturn = null;
let dialogClose = null;
/*
  The second press of a double click that closed a dialog, a file of the browser chosen included, lands on the page
  under it: until swallowDoubleUntil, a press where the closing one was and the second click reach nothing, neither a
  list nor the arrows of a number.
*/
let swallowDoubleUntil = 0;
let swallowAt = { x: 0, y: 0 };
let lastPress = { x: 0, y: 0, at: 0 };
window.addEventListener('pointerdown', (e) => {
  if (Date.now() < swallowDoubleUntil && Math.abs(e.clientX - swallowAt.x) < 12 &&
      Math.abs(e.clientY - swallowAt.y) < 12) {
    e.stopPropagation();
    e.preventDefault();
    return;
  }
  lastPress = { x: e.clientX, y: e.clientY, at: Date.now() };
}, true);
for (const type of ['mousedown', 'click']) {
  window.addEventListener(type, (e) => {
    if (e.detail >= 2 && Date.now() < swallowDoubleUntil) {
      e.stopPropagation();
      e.preventDefault();
    }
  }, true);
}

// The dialogs asked while one is open, shown in their order once it closes.
const dialogQueue = [];

/*
  A dialog: its title, its text, a detail and its buttons; Escape closes it, calling onCancel when given.
*/
function dialog(title, text, detail, buttons, onCancel) {
  if (!$('dialog').hidden) {
    dialogQueue.push([title, text, detail, buttons, onCancel]);
    return;
  }
  dialogReturn = document.activeElement;
  $('dialog-title').textContent = title;
  $('dialog-text').textContent = text || '';
  const pre = $('dialog-detail');
  pre.hidden = !detail;
  pre.textContent = detail || '';
  $('dialog-list').hidden = true;
  $('dialog-list').replaceChildren();
  const actions = $('dialog-actions');
  actions.replaceChildren();
  const close = () => {
    dialogClose = null;
    // A dialog closed by a press of the pointer, which a second press may follow.
    if (Date.now() - lastPress.at < 1000) {
      swallowDoubleUntil = Date.now() + 600;
      swallowAt = { x: lastPress.x, y: lastPress.y };
    }
    $('dialog').hidden = true;
    document.removeEventListener('keydown', onKey);
    if (dialogReturn && document.contains(dialogReturn)) dialogReturn.focus();
    dialogReturn = null;
    if (dialogQueue.length) dialog(...dialogQueue.shift());
  };
  // Escape closes it; the tabulation stays among its controls.
  const onKey = (e) => {
    if (e.key === 'Escape') {
      close();
      if (onCancel) onCancel();
      return;
    }
    if (e.key === 'Tab') {
      const all = Array.from($('dialog').querySelectorAll('button')).filter((x) => !x.disabled &&
        x.offsetParent !== null);
      const at = all.indexOf(document.activeElement);
      e.preventDefault();
      if (all.length) all[(at + (e.shiftKey ? all.length - 1 : 1)) % all.length].focus();
    }
  };
  for (const b of buttons) {
    const button = element('button', 'button ' + (b.style || 'standard'));
    if (b.icon) button.appendChild(iconElement(b.icon, 'shield'));
    button.appendChild(element('span', '', b.text));
    button.addEventListener('click', () => {
      close();
      if (b.run) b.run();
    });
    actions.appendChild(button);
  }
  $('dialog').hidden = false;
  dialogClose = close;
  document.addEventListener('keydown', onKey);
  actions.lastChild.focus();
}

/*
  A folder or a file chosen in the page: the window of an administrator opens no dialog of Windows, whose menus start
  programs with its rights. The program lists the drives of the computer and the folders of a folder, links and files
  of the system left out; a folder is chosen as it is shown, a file by a click, then picked() as for a dialog of
  Windows.
*/
let browsing = null;   // {id, kind, path}: the browser open

function openBrowser(id, kind, initial) {
  browsing = { id, kind, path: '' };
  const parent = (p) => p.replace(/\\[^\\]*$/, '\\');
  const start = /^[A-Za-z]:\\/.test(initial || '') ? (kind === 'file' ? parent(initial) : initial) : '';
  const buttons = [];
  if (kind !== 'file')
    buttons.push({ text: t('ui_browse_choose'), style: 'primary', run: () => {
      // A folder as Windows writes it, without its last separator but at the root of a drive.
      const chosen = (browsing && browsing.path) || '';
      browsing = null;
      picked({ id, path: chosen.length > 3 ? chosen.replace(/\\$/, '') : chosen });
    } });
  buttons.push({ text: t('ui_cancel'), run: () => {
    browsing = null;
    picked({ id, path: '' });
  } });
  dialog(t(kind === 'file' ? 'ui_browse_file' : 'ui_browse_folder'), t('ui_browse_note'), null,
    buttons, () => {
      browsing = null;
      picked({ id, path: '' });
    });
  $('dialog-list').hidden = false;
  browse(start);
}

function browse(path) {
  if (!browsing) return;
  // The list takes no click until the listing asked comes.
  $('dialog-list').inert = true;
  send({ type: 'browse', id: browsing.id, kind: browsing.kind, path });
}

// What the program listed of a folder, shown in the browser open.
function listed(message) {
  if (!browsing || message.id !== browsing.id) return;
  browsing.path = message.path || '';
  const choose = $('dialog-actions').querySelector('.primary');
  if (choose) choose.disabled = !message.path;
  const list = $('dialog-list');
  list.replaceChildren();
  list.inert = false;
  // Where the browser stands, then the folder above it, the folders and the files.
  list.appendChild(element('div', 'browse-path', message.path || t('ui_browse_drives')));
  const entry = (name, kind, go) => {
    const b = element('button', 'browse-entry');
    b.appendChild(iconElement(kind));
    b.appendChild(element('span', '', name));
    // The second click of a double click lands on the list that the first one asked for: it does nothing.
    b.addEventListener('click', (e) => {
      if (e.detail <= 1) go();
    });
    list.appendChild(b);
  };
  if (message.path) entry(t('ui_browse_up'), 'up', () => browse(message.parent || ''));
  if (message.error) list.appendChild(element('div', 'empty', t('ui_browse_unreadable')));
  for (const name of message.folders || [])
    entry(name, 'folder', () => browse(message.path ? message.path + name + '\\' : name));
  for (const name of message.files || [])
    entry(name, 'files', () => {
      const id = browsing.id;
      browsing = null;
      if (dialogClose) dialogClose();
      picked({ id, path: message.path + name });
    });
  if (!message.error && !(message.folders || []).length && !(message.files || []).length)
    list.appendChild(element('div', 'empty', t('ui_browse_empty')));
  if (message.truncated) list.appendChild(element('div', 'empty', t('ui_browse_truncated')));
  const first = list.querySelector('button');
  if (first) first.focus();
}

function toast(tone, text, detail, report) {
  // Four notices at most, the oldest going first.
  const holder = $('toasts');
  while (holder.children.length >= 4) holder.firstChild.remove();
  const box = element('div', 'toast ' + tone);
  box.appendChild(iconElement(tone === 'good' ? 'check' : tone === 'critical' ? 'alert' : 'info'));
  const body = element('div');
  body.appendChild(element('div', '', text));
  if (detail) body.appendChild(element('div', 'detail', detail));
  if (report && report.length) {
    const facts = element('div', 'facts');
    for (const f of report) facts.appendChild(factElement(f));
    body.appendChild(facts);
  }
  box.appendChild(body);
  const close = element('button');
  close.setAttribute('aria-label', t('ui_close'));
  close.appendChild(iconElement('close'));
  close.addEventListener('click', () => box.remove());
  box.appendChild(close);
  $('toasts').appendChild(box);
  if (tone === 'good' && !report) setTimeout(() => box.remove(), 6000);
}

function factElement(f) {
  const line = element('div', 'fact');
  line.appendChild(element('div', 'label', f.label));
  const value = element('div', 'value' + (f.tone ? ' tone-' + f.tone : ''));
  const mono = /^[0-9a-f]{16,}$/.test(f.value) || /^[A-Za-z]:\\|^\\\\/.test(f.value);
  if (mono) value.classList.add('mono');
  value.textContent = f.value;
  if (f.bar !== undefined) {
    const meter = element('div', 'meter ' + (f.tone || 'info'));
    const fill = element('span');
    fill.style.width = Math.round(100 * Math.max(0, Math.min(1, f.bar))) + '%';
    meter.appendChild(fill);
    value.appendChild(meter);
  }
  line.appendChild(value);
  return line;
}

// The facts of a card, its badge, its note and its detail.
function renderFacts(card, slot, content) {
  slot.replaceChildren();
  const badge = card.querySelector('.badge');
  if (content && content.badge) {
    badge.hidden = false;
    badge.className = 'badge ' + (content.badge_tone || 'neutral');
    badge.textContent = content.badge;
  } else {
    badge.hidden = true;
  }
  if (!content) return;
  if (content.facts && content.facts.length) {
    const facts = element('div', 'facts');
    for (const f of content.facts) facts.appendChild(factElement(f));
    slot.appendChild(facts);
  }
  if (content.note) slot.appendChild(element('p', 'note ' + (content.note_tone || 'plain'), content.note));
  if (content.detail) slot.appendChild(element('div', 'detail', content.detail));
}

function renderHero(card, body) {
  const h = state.hero;
  body.replaceChildren();
  const hero = element('div', 'hero');
  const mark = element('div', 'hero-mark ' + h.tone);
  mark.appendChild(iconElement(h.icon));
  hero.appendChild(mark);
  const words = element('div');
  words.appendChild(element('h2', '', h.title));
  words.appendChild(element('p', '', h.detail));
  if ((h.reasons && h.reasons.length) || (h.missing && h.missing.length)) {
    const reasons = element('div', 'reasons');
    for (const r of h.reasons || []) reasons.appendChild(element('span', 'reason', r));
    for (const m of h.missing || []) reasons.appendChild(element('span', 'reason missing', m));
    words.appendChild(reasons);
  }
  hero.appendChild(words);
  // The buttons of the card, made with it, move into the head and stay there at every reading.
  if (!card.heroActions) card.heroActions = card.querySelector('.actions');
  if (card.heroActions) {
    card.heroActions.classList.add('hero-actions');
    hero.appendChild(card.heroActions);
  }
  if (h.banner) {
    const banner = element('div', 'banner ' + h.banner.tone);
    banner.appendChild(iconElement(h.banner.tone === 'critical' ? 'alert' : h.banner.tone === 'good' ? 'download' :
      'info'));
    const text = element('div', '', h.banner.text);
    if (h.banner.detail) text.appendChild(element('div', 'detail', h.banner.detail));
    banner.appendChild(text);
    hero.appendChild(banner);
  }
  body.appendChild(hero);
}

function renderGauges(body, all) {
  body.replaceChildren();
  const gauges = element('div', 'gauges');
  const list = all ? state.gauges : state.gauges.slice(0, 4);
  for (const g of list) {
    const box = element('div', 'gauge');
    box.appendChild(element('div', 'label', g.label));
    box.appendChild(element('div', 'value tone-' + (g.tone === 'neutral' ? 'plain' : g.tone), g.value));
    const meter = element('div', 'meter ' + g.tone);
    const fill = element('span');
    fill.style.width = Math.round(100 * g.part) + '%';
    meter.appendChild(fill);
    box.appendChild(meter);
    if (g.note) box.appendChild(element('p', 'note', g.note));
    gauges.appendChild(box);
  }
  if (!list.length) body.appendChild(element('div', 'empty', t('hero_no_service')));
  else body.appendChild(gauges);
}

function localTime(iso) {
  const d = new Date(iso);
  if (isNaN(d.getTime())) return '';
  return d.toLocaleString(layout.language, { day: '2-digit', month: '2-digit', hour: '2-digit', minute: '2-digit' });
}

function renderEvents(body, most) {
  body.replaceChildren();
  const events = state.events.slice(0, most);
  if (!events.length) {
    body.appendChild(element('div', 'empty', t('no_events')));
    return;
  }
  const list = element('div', 'events');
  for (const e of events) {
    const line = element('div', 'event');
    line.appendChild(element('div', 'time', e.time ? localTime(e.time) : ''));
    const tone = e.role === 'master' ? 'master' : e.role === 'student' ? 'student' : 'neutral';
    line.appendChild(element('span', 'badge ' + tone, t('event_' + e.role)));
    line.appendChild(element('div', 'text', e.text));
    list.appendChild(line);
  }
  body.appendChild(list);
}

function renderPool(body) {
  // The line that held the focus takes it back once the table is drawn again.
  const focused = document.activeElement && document.activeElement.dataset ?
    document.activeElement.dataset.identity : undefined;
  body.replaceChildren();
  const pool = state.pool;
  if (!pool.lines.length) {
    body.appendChild(element('div', 'empty', pool.empty || ''));
    selected = null;
    return;
  }
  // The computer chosen stays while its identity is listed, with the key of its line: a move gives it a new one.
  if (selected) {
    const line = pool.lines.find((l) => l.identity === selected.identity);
    selected = line ? { identity: line.identity, key: line.key } : null;
  }
  const wrap = element('div', 'pool-wrap');
  const table = element('table', 'pool');
  const head = element('tr');
  for (const c of pool.columns) head.appendChild(element('th', '', c));
  const thead = element('thead');
  thead.appendChild(head);
  table.appendChild(thead);
  const tbody = element('tbody');
  for (const line of pool.lines) {
    const tr = element('tr', 'line' + (selected && selected.identity === line.identity ? ' selected' : ''));
    tr.tabIndex = 0;
    tr.dataset.identity = line.identity;
    line.cells.forEach((cell, i) => {
      const td = element('td', i === 1 ? 'identity' : '');
      if (i === 2) td.appendChild(element('span', 'badge ' + line.tone, cell));
      else td.textContent = cell;
      tr.appendChild(td);
    });
    const choose = () => {
      selected = { identity: line.identity, key: line.key };
      for (const other of tbody.children) other.classList.remove('selected');
      tr.classList.add('selected');
    };
    tr.addEventListener('click', choose);
    tr.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        choose();
      }
    });
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  wrap.appendChild(table);
  body.appendChild(wrap);
  if (focused !== undefined)
    for (const tr of tbody.children)
      if (tr.dataset.identity === focused) tr.focus();
}

const SVG = 'http://www.w3.org/2000/svg';
function svg(tag, attributes, text) {
  const e = document.createElementNS(SVG, tag);
  for (const k of Object.keys(attributes || {})) e.setAttribute(k, attributes[k]);
  if (text !== undefined) e.textContent = text;
  return e;
}

function renderGraph(body) {
  body.replaceChildren();
  const g = state.graph;
  if (!g.any) {
    body.appendChild(element('div', 'empty', g.empty));
    return;
  }
  const box = element('div', 'graph');
  const drawing = svg('svg', { viewBox: '0 0 360 250', role: 'img', 'aria-label': g.caption });
  const masterColor = g.leads ? 'var(--master)' : 'var(--student)';
  // A master sees its members at work and the computers that wait for its decision; a student, itself.
  const boxes = g.leads ? [{ x: 100, count: g.at_work, label: g.work_label, waiting: false },
    { x: 260, count: g.waiting, label: g.waiting_label, waiting: true }] :
    [{ x: 180, count: g.at_work, label: g.work_label, waiting: false }];
  for (const b of boxes) {
    const path = 'M180,62 C180,95 ' + b.x + ',95 ' + b.x + ',128';
    drawing.appendChild(svg('path', { d: path, fill: 'none', stroke: 'var(--border-strong)', 'stroke-width': 3,
      'stroke-dasharray': b.waiting ? '5 6' : '' }));
    if (!b.waiting && b.count > 0 && g.running)
      drawing.appendChild(svg('path', { d: path, fill: 'none', stroke: 'var(--blue-strong)', 'stroke-width': 3,
        'stroke-dasharray': '4 8', class: 'flow' }));
  }
  drawing.appendChild(svg('circle', { cx: 180, cy: 40, r: 22, fill: masterColor, opacity: 0.18 }));
  drawing.appendChild(svg('circle', { cx: 180, cy: 40, r: 14, fill: masterColor }));
  drawing.appendChild(svg('circle', { cx: 180, cy: 40, r: 5, fill: '#ffffff' }));
  drawing.appendChild(svg('text', { x: 212, y: 45, class: 'svg-text' }, g.master_label));
  for (const b of boxes) {
    drawing.appendChild(svg('rect', { x: b.x - 75, y: 128, width: 150, height: 82, rx: 14,
      fill: b.waiting ? 'transparent' : 'var(--bg-sunken)', stroke: b.waiting && b.count > 0 ? 'var(--gold-strong)' :
        'var(--border-strong)', 'stroke-dasharray': b.waiting ? '5 4' : '' }));
    drawing.appendChild(svg('text', { x: b.x, y: 166, 'text-anchor': 'middle', class: 'svg-strong' },
      String(b.count)));
    drawing.appendChild(svg('text', { x: b.x, y: 190, 'text-anchor': 'middle', class: 'svg-text small' }, b.label));
  }
  box.appendChild(drawing);
  box.appendChild(element('div', 'caption', g.caption));
  box.appendChild(element('div', 'caption', g.footer));
  body.appendChild(box);
}

// The computers that wait for the decision of the master, with their schema and what they declared.
function renderWaiting(body) {
  body.replaceChildren();
  const w = state.waiting;
  if (!w.lines.length) {
    body.appendChild(element('div', 'empty', w.empty || ''));
    return;
  }
  const wrap = element('div', 'pool-wrap');
  const table = element('table', 'pool');
  const head = element('tr');
  for (const c of w.columns) head.appendChild(element('th', '', c));
  const thead = element('thead');
  thead.appendChild(head);
  table.appendChild(thead);
  const tbody = element('tbody');
  for (const line of w.lines) {
    const tr = element('tr');
    line.cells.forEach((cell, i) => {
      const td = element('td', i === 1 ? 'identity' : '');
      if (i === 3) td.appendChild(element('span', 'badge ' + line.tone, cell));
      else td.textContent = cell;
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  wrap.appendChild(table);
  body.appendChild(wrap);
  if (w.note) body.appendChild(element('p', 'note info', w.note));
}

function renderLoss(body) {
  body.replaceChildren();
  const l = state.loss;
  if (!l.losses.length) {
    body.appendChild(element('div', 'empty', l.empty));
    return;
  }
  const box = element('div', 'loss');
  const head = element('div', 'loss-head');
  head.appendChild(element('span', 'last', l.last));
  if (l.delta) head.appendChild(element('span', 'delta' + (l.better ? ' better' : ''), l.delta));
  box.appendChild(head);
  const w = 360, h = 130, pad = 8;
  const drawing = svg('svg', { viewBox: '0 0 ' + w + ' ' + h, preserveAspectRatio: 'none' });
  const values = l.losses;
  let low = Math.min(...values), high = Math.max(...values);
  if (high - low < 1e-6) high = low + 1;
  for (let i = 0; i < 3; ++i) {
    const y = pad + (h - 2 * pad) * i / 2;
    drawing.appendChild(svg('line', { x1: 0, y1: y, x2: w, y2: y, stroke: 'var(--border)', 'stroke-width': 1 }));
  }
  const points = values.map((v, i) => {
    const x = values.length === 1 ? w / 2 : pad + (w - 2 * pad) * i / (values.length - 1);
    const y = h - pad - (h - 2 * pad) * (v - low) / (high - low);
    return [x, y];
  });
  if (points.length > 1) {
    const area = 'M' + points[0][0] + ',' + (h - pad) + ' ' + points.map((p) => 'L' + p[0] + ',' + p[1]).join(' ') +
      ' L' + points[points.length - 1][0] + ',' + (h - pad) + ' Z';
    drawing.appendChild(svg('path', { d: area, fill: 'var(--bg-active)' }));
    drawing.appendChild(svg('polyline', { points: points.map((p) => p.join(',')).join(' '), fill: 'none',
      stroke: 'var(--blue-strong)', 'stroke-width': 2.2, 'stroke-linejoin': 'round' }));
  }
  const last = points[points.length - 1];
  drawing.appendChild(svg('circle', { cx: last[0], cy: last[1], r: 4, fill: 'var(--blue-strong)' }));
  box.appendChild(drawing);
  const strip = element('div', 'strip');
  for (const ok of l.accepted) strip.appendChild(element('span', ok ? '' : 'refused'));
  box.appendChild(strip);
  box.appendChild(element('div', 'caption', l.caption));
  body.appendChild(box);
}

function renderGeneration(body) {
  body.replaceChildren();
  const g = state.generation;
  if (!g.active) {
    body.appendChild(element('div', 'empty', g.empty));
    return;
  }
  const box = element('div', 'generation');
  const line = element('div', 'head-line');
  line.appendChild(element('span', 'badge ' + g.tone, g.step));
  if (g.teacher) line.appendChild(element('span', '', g.teacher));
  if (g.download !== undefined) line.appendChild(element('span', 'tone-info', g.download + ' %'));
  box.appendChild(line);
  const meter = element('div', 'meter ' + (g.tone === 'critical' ? 'critical' : 'accent'));
  const fill = element('span');
  fill.style.width = Math.round(100 * g.part) + '%';
  meter.appendChild(fill);
  box.appendChild(meter);
  box.appendChild(element('div', 'counts', g.counts));
  if (g.refused && g.refused.length) {
    const r = element('div', 'refusals');
    for (const x of g.refused) r.appendChild(element('span', '', x));
    box.appendChild(r);
  }
  if (g.error) box.appendChild(element('div', 'detail', g.error));
  body.appendChild(box);
}

function renderFamilies(card, body) {
  body.replaceChildren();
  const families = element('div', 'families');
  for (const f of state.families) families.appendChild(element('span', 'family', f));
  body.appendChild(families);
  const slot = element('div');
  body.appendChild(slot);
  renderFacts(card, slot, state.cards[card.dataset.key]);
}

// What the state gives the page shown: the cards, the rows and the buttons.
// The part of the state a card shows, which it is drawn again for when it changes alone.
function cardContent(card) {
  switch (card.kind) {
    case 'hero': return state.hero;
    case 'gauges': return [state.gauges, card.wide];
    case 'events': return state.events.slice(0, currentPage === 'overview' ? 6 : 200);
    case 'pool': return state.pool;
    case 'waiting': return state.waiting;
    case 'graph': return state.graph;
    case 'loss': return state.loss;
    case 'generation': return state.generation;
    case 'families': return [state.families, state.cards[card.key]];
    default: return state.cards[card.key] || null;
  }
}

function updatePage() {
  if (!state) return;
  renderMode();
  const page = pageOf(currentPage);
  for (const card of page.cards) {
    const el = document.querySelector('.card[data-key="' + card.key + '"]');
    if (!el) continue;
    // A card whose part of the state did not change keeps its elements, its focus and its selection.
    const shown = JSON.stringify(cardContent(card));
    if (el.dataset.shown === shown) continue;
    el.dataset.shown = shown;
    const body = el.querySelector('.card-body');
    if (card.kind === 'hero') renderHero(el, body);
    else if (card.kind === 'facts') renderFacts(el, body, state.cards[card.key]);
    else if (card.kind === 'form') renderFacts(el, body.querySelector('.facts-slot'), state.cards[card.key]);
    else if (card.kind === 'gauges') renderGauges(body, card.wide);
    else if (card.kind === 'events') renderEvents(body, currentPage === 'overview' ? 6 : 200);
    else if (card.kind === 'pool') renderPool(body);
    else if (card.kind === 'waiting') renderWaiting(body);
    else if (card.kind === 'graph') renderGraph(body);
    else if (card.kind === 'loss') renderLoss(body);
    else if (card.kind === 'generation') renderGeneration(body);
    else if (card.kind === 'families') renderFamilies(el, body);
  }
  // Each button that does not apply to the state is disabled, and waits while its action runs; the two of the
  // activation show one at a time.
  for (const b of document.querySelectorAll('button[data-action]')) {
    const name = b.dataset.action;
    const applies = state.actions[name];
    if (name === 'enable' || name === 'disable') b.hidden = applies === false;
    b.disabled = busy.has(name) || applies === false;
  }
}

// The values the service gives the rows: a row the user changed keeps its change while the service keeps the value
// it had when the row was filled, and takes the new one once it changes.
function updateRows() {
  for (const label of Object.keys(state.lists || {})) {
    const ui = rowControl(label);
    fillList(ui, state.lists[label]);
  }
  for (const label of Object.keys(state.values || {})) {
    const ui = rowControl(label);
    const v = String(state.values[label]);
    if (!ui.edited || v !== ui.filled) {
      // A value the row shows already is not drawn again, so that its chips keep the focus.
      if (v !== ui.value) setRowValue(ui, v);
      ui.edited = false;
      if (ui.guideError && !pendingError(ui)) validateRow(ui);
    } else if (ui.value === v) {
      ui.edited = false;
      if (ui.guideError && !pendingError(ui)) validateRow(ui);
    }
    ui.filled = v;
  }
  const protection = rowControl('protection');
  if (state.protection_read !== undefined && state.protection_read >= 0 && !protection.edited &&
      protection.input.options.length > state.protection_read)
    protection.input.selectedIndex = state.protection_read;
  else if (state.protection_read === -1 && !protection.edited && protection.input.options.length)
    protection.input.selectedIndex = protection.input.options.length - 1;
  protection.value = protection.input.value;
}

function onState(next) {
  const leadsBefore = state ? state.leads : null;
  state = next;
  updateRows();
  if (leadsBefore !== null && leadsBefore !== state.leads) {
    show(currentPage);
    return;
  }
  updatePage();
}

function onLayout(next) {
  layout = next;
  document.documentElement.lang = layout.language;
  document.title = layout.product;
  $('product').textContent = layout.product;
  $('version').textContent = layout.version;
  $('sections').setAttribute('aria-label', t('ui_sections'));
  $('starting').hidden = true;
  $('app').hidden = false;
  show(currentPage);
}

function dispatch(message) {
  if (message.type === 'layout') onLayout(message.layout);
  else if (message.type === 'state' && layout) onState(message.state);
  else if (message.type === 'result') finish(message);
  else if (message.type === 'picked') picked(message);
  else if (message.type === 'listing') listed(message);
  else if (message.type === 'show' && layout) show(message.page);
  else if (message.type === 'notice' && layout) toast(message.tone || 'info', message.message, message.detail);
}

// The drawing behind the rail and the pages, made once.
$('rail-backdrop').innerHTML = backdrop('rail');
$('main-backdrop').innerHTML = backdrop('main');

if (bridge) {
  bridge.addEventListener('message', (e) => {
    let message = null;
    try {
      message = typeof e.data === 'string' ? JSON.parse(e.data) : e.data;
    } catch (error) {
      return;
    }
    if (message && typeof message === 'object') dispatch(message);
  });
}
document.addEventListener('contextmenu', (e) => {
  if (!(e.target instanceof HTMLInputElement)) e.preventDefault();
});
// The inputs of the user, said to the program at most every half minute: the window of an administrator gives its
// place back to the window of the user after ten minutes without one.
let inputSaid = 0;
const onInput = () => {
  const now = Date.now();
  if (now - inputSaid >= 30000) {
    inputSaid = now;
    send({ type: 'input' });
  }
};
document.addEventListener('pointerdown', onInput, true);
document.addEventListener('keydown', onInput, true);
document.addEventListener('wheel', onInput, { capture: true, passive: true });
// The moment of the last turn of the wheel that no list took, which went to the page.
let pageWheelAt = -Infinity;
document.addEventListener('wheel', (e) => {
  if (!e.defaultPrevented) pageWheelAt = e.timeStamp;
}, { passive: true });
send({ type: 'ready' });
