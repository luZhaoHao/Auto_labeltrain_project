/*
 * Minimal, dependency-free DOM + fetch driver for real behavioural tests of
 * auto_tune/ui/static/hpo.js.
 *
 * The HPO front-end is an IIFE that talks to `document`, `window`, `fetch`,
 * `setInterval`/`clearInterval`. This module supplies just enough of those to
 * execute the *real* script (no string assertions) and to control async
 * ordering deterministically:
 *
 *   - elements are built by parsing the real single_page.html template, so the
 *     ids/classes/defaults under test are the ones that ship;
 *   - `fetch` never performs I/O: every request is queued until the scenario
 *     resolves it, which is what makes out-of-order/stale replies testable;
 *   - timers never fire on their own, so polling cannot interleave.
 *
 * No npm packages, no jsdom.
 */

'use strict';

const fs = require('fs');
const path = require('path');
const vm = require('vm');

// Character references are handled like a real HTML parser does: the page
// escapes a value with ``_escapeHtml()``, the escaped string is parsed back to
// DOM, and reading the text must show the original characters again. Without
// the decoding half, a behavioural test could not tell "the untrusted name is
// displayed as plain text" from "the untrusted name was swallowed".
const NAMED_ENTITIES = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ' };

function decodeEntities(text) {
  return text.replace(/&(#[0-9]+|#x[0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]*);/g, (match, body) => {
    if (body.charAt(0) === '#') {
      const hex = body.charAt(1) === 'x' || body.charAt(1) === 'X';
      const code = parseInt(hex ? body.slice(2) : body.slice(1), hex ? 16 : 10);
      return Number.isFinite(code) && code > 0 && code <= 0x10ffff
        ? String.fromCodePoint(code) : match;
    }
    const named = NAMED_ENTITIES[body.toLowerCase()];
    return named === undefined ? match : named;
  });
}

function escapeHtmlText(value) {
  return String(value == null ? '' : value)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

const VOID_TAGS = new Set(['area', 'base', 'br', 'col', 'embed', 'hr', 'img',
  'input', 'link', 'meta', 'param', 'source', 'track', 'wbr']);

/** Serialise one element the way ``innerHTML`` would report it. */
function serializeElement(el) {
  const tag = String(el.tagName).toLowerCase();
  const attrs = [];
  if (el.className) attrs.push('class="' + escapeHtmlText(el.className) + '"');
  for (const key of Object.keys(el.attributes)) {
    if (key !== 'class') attrs.push(key + '="' + escapeHtmlText(el.attributes[key]) + '"');
  }
  const open = '<' + tag + (attrs.length ? ' ' + attrs.join(' ') : '') + '>';
  if (VOID_TAGS.has(tag)) return open;
  return open + el.children.map(serializeElement).join('') + escapeHtmlText(el._text) +
    '</' + tag + '>';
}

class Element {
  constructor(tag) {
    this.tagName = String(tag).toUpperCase();
    this.children = [];
    this.parentNode = null;
    this.style = {};
    this.attributes = {};
    this.listeners = {};
    this.disabled = false;
    this.type = '';
    this.checked = false;
    this._text = '';
    this._className = '';
    this._classList = null;
    this.defaultValue = '';
    this.value = '';
    this.options = this.tagName === 'SELECT' ? [] : undefined;
  }

  get className() { return this._className; }
  set className(value) { this._className = value == null ? '' : String(value); this._classList = null; }

  _tokens() { return this._className.split(/\s+/).filter(Boolean); }

  get classList() {
    if (!this._classList) {
      const el = this;
      this._classList = {
        add: function () {
          const t = new Set(el._tokens());
          for (const n of arguments) t.add(n);
          el._className = Array.from(t).join(' ');
        },
        remove: function () {
          const t = new Set(el._tokens());
          for (const n of arguments) t.delete(n);
          el._className = Array.from(t).join(' ');
        },
        contains: function (n) { return el._tokens().indexOf(n) >= 0; },
        toggle: function (n, force) {
          const t = new Set(el._tokens());
          let on;
          if (force === true) on = true;
          else if (force === false) on = false;
          else on = !t.has(n);
          if (on) t.add(n); else t.delete(n);
          el._className = Array.from(t).join(' ');
          return on;
        },
      };
    }
    return this._classList;
  }

  get textContent() {
    const nested = this.children.map((c) => c.textContent).join('');
    return nested + this._text;
  }

  set textContent(value) {
    this.children = [];
    this._text = value == null ? '' : String(value);
  }

  // Parts of the tuning result card are rendered by assigning an HTML string.
  // Parse that string into real child elements (same parser as the template) so
  // behavioural tests can read the text and the attributes the renderer really
  // produced, instead of searching the source template for those strings.
  set innerHTML(html) {
    const parsed = buildDom(String(html == null ? '' : html));
    this.children = [];
    this._text = '';
    for (const el of parsed.all) {
      if (!el.parentNode) this.appendChild(el);
    }
  }

  // The page's ``_escapeHtml()`` assigns ``textContent`` and reads the escaped
  // result back through ``innerHTML``. Without a getter it would silently be
  // ``undefined``, so a renderer that forgot to escape could never be caught.
  get innerHTML() {
    return this.children.map(serializeElement).join('') + escapeHtmlText(this._text);
  }

  get firstChild() { return this.children[0] || null; }
  get childNodes() { return this.children; }
  get firstElementChild() { return this.children[0] || null; }

  appendChild(child) {
    if (child.tagName === '#FRAGMENT') {
      // DocumentFragment semantics: appending moves its children into this node.
      for (const kid of child.children.slice()) this.appendChild(kid);
      return child;
    }
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.children.push(child);
    if (this.tagName === 'SELECT' && child.tagName === 'OPTION') this.options.push(child);
    return child;
  }

  removeChild(child) {
    const i = this.children.indexOf(child);
    if (i >= 0) this.children.splice(i, 1);
    if (this.options) {
      const oi = this.options.indexOf(child);
      if (oi >= 0) this.options.splice(oi, 1);
    }
    child.parentNode = null;
    return child;
  }

  addEventListener(type, fn) {
    (this.listeners[type] = this.listeners[type] || []).push(fn);
  }

  dispatch(type, event) {
    const fns = this.listeners[type] || [];
    for (const fn of fns) fn(event || {});
  }

  setAttribute(key, value) { this.attributes[key] = String(value); }
  getAttribute(key) { return this.attributes[key] === undefined ? null : this.attributes[key]; }
  removeAttribute(key) { delete this.attributes[key]; }

  // ``dataset`` and ``getAttribute('data-*')`` must be one store: the renderers
  // set one and the click handlers read the other (``this.dataset.trainName``),
  // so a value written through either accessor has to be visible in both.
  get dataset() {
    const el = this;
    const keyFor = (prop) => 'data-' + String(prop).replace(/[A-Z]/g, (c) => '-' + c.toLowerCase());
    return new Proxy({}, {
      get(target, prop) {
        if (typeof prop !== 'string') return undefined;
        const value = el.attributes[keyFor(prop)];
        return value === undefined ? undefined : value;
      },
      set(target, prop, value) {
        el.setAttribute(keyFor(String(prop)), value == null ? '' : value);
        return true;
      },
    });
  }

  querySelectorAll() { return []; }
  querySelector() { return null; }
  focus() { this._focused = true; }
  click() { this.dispatch('click', {}); }
}

function buildDom(html) {
  const registry = {};
  const all = [];        // every parsed element (class selectors must find them)
  const inOrder = [];    // every parsed element, in real document order
  const tagRe = /<(\/?)([a-zA-Z][a-zA-Z0-9]*)((?:"[^"]*"|[^>"])*)>/g;
  let match;
  let lastSelect = null;
  let cursor = 0;
  const stack = [];
  // Server-rendered text between tags is real content (e.g. the monitor cards),
  // so capture it onto the innermost open element.
  const flushText = (end) => {
    const raw = html.slice(cursor, end);
    const el = stack[stack.length - 1];
    if (!raw || !el || el.tagName === 'SCRIPT' || el.tagName === 'STYLE') return;
    // Parsed text is decoded, exactly like a parser feeding ``textContent``.
    const text = decodeEntities(raw).replace(/\s+/g, ' ').trim();
    // Append to the element's own text instead of replacing it: setting
    // ``textContent`` would drop the element children parsed so far.
    if (text) el._text = el._text ? el._text + ' ' + text : text;
  };
  while ((match = tagRe.exec(html)) !== null) {
    flushText(match.index);
    cursor = tagRe.lastIndex;
    const closing = match[1] === '/';
    const tag = match[2];
    const attrs = match[3] || '';
    const tagLower = tag.toLowerCase();
    if (closing) {
      if (stack.length) stack.pop();
      continue;
    }

    if (tagLower === 'select') lastSelect = null;
    if (tagLower === 'option' && lastSelect) {
      const opt = new Element('option');
      const om = /value="([^"]*)"/.exec(attrs);
      opt.value = om ? om[1] : '';
      if (/(?:^|\s)selected(?:\s|=|$)/.test(attrs)) opt.selected = true;
      if (/(?:^|\s)disabled(?:\s|=|$)/.test(attrs)) opt.disabled = true;
      for (const dm of attrs.matchAll(/\s(data-[a-z0-9-]+)="([^"]*)"/g)) {
        opt.setAttribute(dm[1], dm[2]);
      }
      const tm = /<option[^>]*>([^<]*)/.exec(html.slice(match.index, match.index + 400));
      opt.textContent = tm ? tm[1] : '';
      lastSelect.appendChild(opt);
      all.push(opt);
      inOrder.push(opt);
      continue;
    }

    const el = new Element(tag);
    const clsMatch = /class="([^"]+)"/.exec(attrs);
    if (clsMatch) el.className = clsMatch[1];
    inOrder.push(el);
    // Every parsed element is addressable, exactly like a browser: a
    // class-selector must find class-only elements too (not just id-bearing ones).
    all.push(el);
    const idMatch = /id="([^"]+)"/.exec(attrs);
    if (idMatch) {
      el.id = idMatch[1];
      registry[el.id] = el;
    }
    const typeMatch = /type="([^"]+)"/.exec(attrs);
    if (typeMatch) el.type = typeMatch[1];
    // Bare boolean attributes must behave like a browser: `<button disabled>` is
    // disabled before any script touches it (the create gate depends on this).
    if (/(?:^|\s)disabled(?:\s|=|$)/.test(attrs)) el.disabled = true;
    const valMatch = /value="([^"]*)"/.exec(attrs);
    if (valMatch) { el.value = valMatch[1]; el.defaultValue = valMatch[1]; }
    for (const key of ['name', 'placeholder', 'min', 'max', 'step', 'form', 'onclick']) {
      const m = new RegExp(key + '="([^"]*)"').exec(attrs);
      if (m) el.setAttribute(key, m[1]);
    }
    // ``data-*`` carries behaviour-relevant state (e.g. which run a button is
    // bound to), so it must be readable exactly like in a browser.
    for (const dm of attrs.matchAll(/\s(data-[a-z0-9-]+)="([^"]*)"/g)) {
      el.setAttribute(dm[1], dm[2]);
    }
    if (tagLower === 'select') lastSelect = el;
    // Build a real tree: the parent is the innermost open element. Static
    // markup therefore supports the same parentNode/children walks the front
    // end uses (placeMonitor, collectButtons, scoping assertions).
    const parent = stack[stack.length - 1];
    if (parent) parent.appendChild(el);
    if (!VOID_TAGS.has(tagLower) && !attrs.endsWith('/')) stack.push(el);
  }
  flushText(html.length);

  // A <select> whose options carry no ``selected`` reports its first option in a
  // browser. The template relies on that for the frozen default mode: dry_run is
  // the first option and no option is marked selected. (Only static markup is
  // defaulted — a select whose options are appended by script keeps the explicit
  // value the script assigns.)
  for (const el of all) {
    if (el.tagName !== 'SELECT' || !el.options.length || el.value) continue;
    const chosen = el.options.find((opt) => opt.selected) || el.options[0];
    el.value = chosen.value;
  }

  const document = {
    _registry: registry,
    _all: all,
    _domReady: [],
    _listeners: {},
    getElementById(id) { return Object.prototype.hasOwnProperty.call(registry, id) ? registry[id] : null; },
    createElement(tag) { const el = new Element(tag); all.push(el); return el; },
    createDocumentFragment() { return new Element('#fragment'); },
    querySelectorAll(selector) {
      const parts = String(selector).trim().split(/\s+/);
      const cls = parts[0].replace(/^\./, '');
      return all.filter((el) => el.classList.contains(cls));
    },
    querySelector(selector) {
      const found = document.querySelectorAll(selector);
      return found.length ? found[0] : null;
    },
    addEventListener(type, fn) {
      if (type === 'DOMContentLoaded') document._domReady.push(fn);
      else (document._listeners[type] = document._listeners[type] || []).push(fn);
    },
    dispatch(type, event) {
      for (const fn of document._listeners[type] || []) fn(event || {});
    },
    fireDomReady() {
      for (const fn of document._domReady) fn();
    },
  };
  document.body = all.find((el) => el.tagName === 'BODY') || null;
  document.documentElement = all.find((el) => el.tagName === 'HTML') || null;
  return { document, registry, all, inOrder };
}

/**
 * Collect the page's script blocks in document order.
 *
 * ``src`` is kept for external scripts so the caller can load them exactly like
 * the browser would (``/static/x.js`` → ``ui/static/x.js``).
 */
function extractScripts(html) {
  const blocks = [];
  const re = /<script([^>]*)>([\s\S]*?)<\/script>/g;
  let match;
  while ((match = re.exec(html)) !== null) {
    const srcMatch = /src="([^"]+)"/.exec(match[1] || '');
    blocks.push({ src: srcMatch ? srcMatch[1] : null, code: match[2] });
  }
  return blocks;
}

function createHarness(options) {
  const options_ = options || {};
  const uiDir = options_.uiDir;
  // pageHtml: a *rendered* single_page.html. When given, the harness executes the
  // page's real scripts (inline + /static/*.js) in document order, so scenarios can
  // drive the production training-monitor code, not a reimplementation of it.
  const pageHtml = options_.pageHtml || null;
  const html = pageHtml
    ? fs.readFileSync(pageHtml, 'utf8')
    : fs.readFileSync(path.join(uiDir, 'templates', 'single_page.html'), 'utf8');
  const { document, registry, all, inOrder } = buildDom(html);

  const fetchQueue = [];
  const requestLog = [];
  const downloads = [];
  const alerts = [];
  const storage = {};
  const timers = [];
  const listeners = {};
  const clipboardWrites = [];
  let timerSeq = 0;

  const sandbox = {
    document,
    fetch(url, opts) {
      return new Promise((resolve, reject) => {
        const entry = { url: String(url), opts: opts || {}, resolve, reject };
        requestLog.push(String(url));
        fetchQueue.push(entry);
        const signal = entry.opts.signal;
        if (signal && typeof signal.addEventListener === 'function') {
          // Honour AbortController like the browser: a superseded stream rejects.
          signal.addEventListener('abort', () => {
            const i = fetchQueue.indexOf(entry);
            if (i >= 0) fetchQueue.splice(i, 1);
            const err = new Error('aborted');
            err.name = 'AbortError';
            reject(err);
          });
        }
      });
    },
    setInterval(fn) { timerSeq += 1; const token = { id: timerSeq, fn, interval: true }; timers.push(token); return token; },
    // Synthetic like setInterval: the front-end only uses setTimeout for
    // fire-and-forget UI work (auto-hide, reload, batched log flush), so keeping
    // it from firing on its own makes scenarios deterministic. `flushTimeouts()`
    // fires them on demand, which is what a browser would eventually do.
    setTimeout(fn) { timerSeq += 1; const token = { id: timerSeq, fn, interval: false }; timers.push(token); return token; },
    clearInterval(token) {
      const i = timers.indexOf(token);
      if (i >= 0) timers.splice(i, 1);
    },
    clearTimeout(token) { const i = timers.indexOf(token); if (i >= 0) timers.splice(i, 1); },
    AbortController,
    URLSearchParams,
    TextDecoder,
    TextEncoder,
    alert(msg) { alerts.push(String(msg)); },
    addEventListener(type, fn) { (listeners[type] = listeners[type] || []).push(fn); },
    location: {
      _href: '',
      get href() { return this._href; },
      set href(value) { this._href = String(value); downloads.push(String(value)); },
    },
    localStorage: {
      getItem(k) { return Object.prototype.hasOwnProperty.call(storage, k) ? storage[k] : null; },
      setItem(k, v) { storage[k] = String(v); },
      removeItem(k) { delete storage[k]; },
    },
    navigator: {
      clipboard: {
        writeText(text) {
          clipboardWrites.push(String(text));
          return Promise.resolve();
        },
      },
    },
    console,
    Promise,
    Date,
    Number,
    String,
    Boolean,
    Array,
    Object,
    JSON,
    Math,
    RegExp,
    Error,
    isFinite,
    parseFloat,
    parseInt,
  };
  // In a browser `window` *is* the global object, so `window.hpoX = fn` makes a
  // bare `hpoX()` call resolve. Mirror that faithfully.
  sandbox.window = sandbox;
  sandbox.globalThis = sandbox;

  // ── FormData ────────────────────────────────────────────────────────
  // A form-associated control is either inside the form's subtree or points at
  // it with `form="<id>"` while being rendered elsewhere — exactly the case
  // that made the mode select invisible to `new FormData(tuningForm)`.
  const formOwns = (el, form) => {
    const owner = el.getAttribute('form');
    if (owner) return owner === form.id;
    for (let node = el.parentNode; node; node = node.parentNode) {
      if (node === form) return true;
    }
    return false;
  };
  const collectEntries = (form) => {
    const rows = [];
    for (const el of all) {
      const name = el.getAttribute && el.getAttribute('name');
      if (!name || el.disabled) continue;
      if (!formOwns(el, form)) continue;
      if (el.tagName === 'SELECT') {
        rows.push([name, el.value == null ? '' : String(el.value)]);
      } else if (el.tagName === 'TEXTAREA') {
        rows.push([name, String(el.value == null ? '' : el.value)]);
      } else if (el.tagName === 'INPUT') {
        const type = String(el.type || 'text').toLowerCase();
        if (type === 'checkbox' || type === 'radio') {
          if (el.checked) rows.push([name, el.value || 'on']);
        } else if (type === 'file') {
          if (el.files && el.files.length) rows.push([name, el.files[0]]);
        } else {
          rows.push([name, String(el.value == null ? '' : el.value)]);
        }
      }
    }
    return rows;
  };
  sandbox.FormData = class FormData {
    constructor(form) { this._entries = form ? collectEntries(form) : []; }
    append(name, value) { this._entries.push([String(name), value]); }
    set(name, value) { this.delete(name); this.append(name, value); }
    delete(name) { this._entries = this._entries.filter(([k]) => k !== String(name)); }
    has(name) { return this._entries.some(([k]) => k === String(name)); }
    get(name) {
      const hit = this._entries.find(([k]) => k === String(name));
      return hit ? hit[1] : null;
    }
    getAll(name) { return this._entries.filter(([k]) => k === String(name)).map(([, v]) => v); }
    entries() { return this._entries.slice(); }
  };

  vm.createContext(sandbox);
  if (pageHtml) {
    for (const block of extractScripts(html)) {
      const code = block.src
        ? fs.readFileSync(path.join(uiDir, 'static', path.basename(block.src)), 'utf8')
        : block.code;
      vm.runInContext(code, sandbox, { filename: block.src || 'single_page.html' });
    }
  } else {
    vm.runInContext(fs.readFileSync(path.join(uiDir, 'static', 'hpo.js'), 'utf8'),
      sandbox, { filename: 'hpo.js' });
  }

  // Inline `onclick="..."` is real markup, so activate it like the browser does
  // (evaluated at click time, never at parse time). A submit button activates
  // its form, which is what makes the shared primary action testable.
  for (const el of all) {
    const code = el.getAttribute && el.getAttribute('onclick');
    if (code) {
      el.addEventListener('click', () => {
        vm.runInContext(code, sandbox, { filename: 'onclick' });
      });
    }
    if (el.tagName === 'BUTTON' && el.type === 'submit') {
      el.addEventListener('click', () => {
        let form = null;
        const owner = el.getAttribute('form');
        if (owner) {
          form = document.getElementById(owner);
        } else {
          for (let node = el.parentNode; node && !form; node = node.parentNode) {
            if (node.tagName === 'FORM') form = node;
          }
        }
        if (form) form.dispatch('submit', { preventDefault() {} });
      });
    }
  }

  const api = {
    document,
    window: sandbox,
    // The same constructor the page itself calls (scenario bodies run in Node
    // scope, so they must reach it through the api).
    FormData: sandbox.FormData,
    registry,
    all,
    order: inOrder,
    pending() { return fetchQueue.map((e) => e.url); },
    pendingCount() { return fetchQueue.length; },
    requestLog,
    downloads,
    alerts,
    clipboardWrites,
    timers,
    state: sandbox._hpoState,
    fireDomReady() {
      document.fireDomReady();
      // Scenarios represent an operator who reviewed and confirmed the
      // inherited formal-training conditions. The explicit gate test unchecks
      // this afterwards.
      const formalConfirm = document.getElementById('hpoFormalConfirm');
      if (formalConfirm) formalConfirm.checked = true;
      const llmConfirm = document.getElementById('llmConditionConfirm');
      if (llmConfirm) llmConfirm.checked = true;
    },

    /** Inspect the first queued request matching `pattern` (url + parsed body). */
    queued(pattern) {
      const matcher = typeof pattern === 'function' ? pattern : (url) => url.indexOf(pattern) >= 0;
      const entry = fetchQueue.find((e) => matcher(e.url));
      if (!entry) return null;
      const raw = entry.opts && entry.opts.body;
      let body = null;
      try { body = JSON.parse(raw || 'null'); } catch (err) { body = null; }
      // A multipart upload sends the sandbox FormData itself: expose its entries
      // so a test can assert which file/fields were actually appended.
      const form = raw instanceof sandbox.FormData ? raw.entries() : null;
      return { url: entry.url, method: (entry.opts && entry.opts.method) || 'GET',
               body: body, form: form, headers: (entry.opts && entry.opts.headers) || {} };
    },

    /** Resolve the first queued request whose url matches `pattern`. */
    respond(pattern, status, body) {
      const matcher = typeof pattern === 'function' ? pattern : (url) => url.indexOf(pattern) >= 0;
      const i = fetchQueue.findIndex((e) => matcher(e.url));
      if (i < 0) {
        throw new Error('no queued request matching ' + String(pattern) +
          '; pending=' + JSON.stringify(fetchQueue.map((e) => e.url)));
      }
      const entry = fetchQueue.splice(i, 1)[0];
      entry.resolve({
        ok: status >= 200 && status < 300,
        status,
        json: () => Promise.resolve(body === undefined ? {} : body),
      });
      return api.drain();
    },

    /** Resolve a request whose body cannot be parsed as JSON. */
    respondInvalidJson(pattern, status) {
      const matcher = typeof pattern === 'function' ? pattern : (url) => url.indexOf(pattern) >= 0;
      const i = fetchQueue.findIndex((e) => matcher(e.url));
      if (i < 0) {
        throw new Error('no queued request matching ' + String(pattern) +
          '; pending=' + JSON.stringify(fetchQueue.map((e) => e.url)));
      }
      const entry = fetchQueue.splice(i, 1)[0];
      entry.resolve({
        ok: (status || 200) >= 200 && (status || 200) < 300,
        status: status || 200,
        json: () => Promise.reject(new SyntaxError('invalid json')),
      });
      return api.drain();
    },

    /**
     * Answer every pending request via `handler(url) -> {status, body}` until
     * the front-end stops issuing requests (i.e. the page is quiescent).
     */
    async settle(handler) {
      for (let guard = 0; guard < 80; guard++) {
        await api.drain();
        if (!fetchQueue.length) return;
        const entry = fetchQueue.shift();
        const res = (handler && handler(entry.url)) || { status: 200, body: {} };
        entry.resolve({
          ok: res.status >= 200 && res.status < 300,
          status: res.status,
          json: () => Promise.resolve(res.body === undefined ? {} : res.body),
        });
      }
      throw new Error('settle did not quiesce; pending=' +
        JSON.stringify(fetchQueue.map((e) => e.url)));
    },

    /**
     * Resolve the first queued request matching `pattern` with a fake SSE body.
     * `chunks` are strings (encoded) or Uint8Arrays, fed one per `reader.read()`.
     */
    respondStream(pattern, chunks, opts) {
      const matcher = typeof pattern === 'function' ? pattern : (url) => url.indexOf(pattern) >= 0;
      const i = fetchQueue.findIndex((e) => matcher(e.url));
      if (i < 0) {
        throw new Error('no queued request matching ' + String(pattern) +
          '; pending=' + JSON.stringify(fetchQueue.map((e) => e.url)));
      }
      const entry = fetchQueue.splice(i, 1)[0];
      let next = 0;
      const reader = {
        read() {
          if (next >= chunks.length) return Promise.resolve({ done: true, value: undefined });
          const chunk = chunks[next++];
          return Promise.resolve({
            done: false,
            value: typeof chunk === 'string' ? new TextEncoder().encode(chunk) : chunk,
          });
        },
        // A real browser's ``reader.cancel()`` returns a Promise that may reject;
        // the front-end must swallow that rejection (no unhandled rejection).
        cancel() {
          if (opts && opts.cancelRejects) return Promise.reject(new TypeError('cancel failed'));
          return Promise.resolve();
        },
      };
      entry.resolve({
        ok: true,
        status: 200,
        json: () => Promise.resolve({}),
        body: { getReader: () => reader },
      });
      return api.drain();
    },

    /**
     * Resolve the first queued request matching `pattern` with an SSE body the
     * *test* drives: nothing is delivered until ``push(chunk)`` is called and the
     * stream never ends until ``end()``. This is what makes "an event arrives
     * after the subscription was superseded" deterministically testable — the
     * old reader stays open across a study switch instead of being exhausted by
     * the harness itself.
     */
    respondStreamHold(pattern) {
      const matcher = typeof pattern === 'function' ? pattern : (url) => url.indexOf(pattern) >= 0;
      const i = fetchQueue.findIndex((e) => matcher(e.url));
      if (i < 0) {
        throw new Error('no queued request matching ' + String(pattern) +
          '; pending=' + JSON.stringify(fetchQueue.map((e) => e.url)));
      }
      const entry = fetchQueue.splice(i, 1)[0];
      const buffered = [];
      const waiters = [];
      let closed = false;
      const deliver = () => {
        while (waiters.length && buffered.length) {
          waiters.shift()({ done: false, value: buffered.shift() });
        }
        if (!buffered.length && closed) {
          while (waiters.length) waiters.shift()({ done: true, value: undefined });
        }
      };
      const reader = {
        read() {
          if (buffered.length) return Promise.resolve({ done: false, value: buffered.shift() });
          if (closed) return Promise.resolve({ done: true, value: undefined });
          return new Promise((resolve) => { waiters.push(resolve); deliver(); });
        },
      };
      entry.resolve({
        ok: true,
        status: 200,
        json: () => Promise.resolve({}),
        body: { getReader: () => reader },
      });
      return {
        push(chunk) {
          buffered.push(typeof chunk === 'string' ? new TextEncoder().encode(chunk) : chunk);
          deliver();
          return api.drain();
        },
        end() { closed = true; deliver(); return api.drain(); },
        // A transport failure, not a clean EOF: the pending reader rejects.
        fail(message) {
          closed = true;
          const err = new TypeError(message || 'network error');
          while (waiters.length) waiters.shift()(Promise.reject(err));
          return api.drain();
        },
      };
    },

    /** Reject the first queued request matching `pattern` (network failure). */
    reject(pattern) {
      const matcher = typeof pattern === 'function' ? pattern : (url) => url.indexOf(pattern) >= 0;
      const i = fetchQueue.findIndex((e) => matcher(e.url));
      if (i < 0) {
        throw new Error('no queued request matching ' + String(pattern) +
          '; pending=' + JSON.stringify(fetchQueue.map((e) => e.url)));
      }
      const entry = fetchQueue.splice(i, 1)[0];
      entry.reject(new TypeError('Failed to fetch'));
      return api.drain();
    },

    respondAll(status, body) {
      const entries = fetchQueue.splice(0, fetchQueue.length);
      for (const entry of entries) {
        entry.resolve({
          ok: status >= 200 && status < 300,
          status,
          json: () => Promise.resolve(body === undefined ? {} : body),
        });
      }
      return api.drain();
    },

    /**
     * Fire the pending ``setTimeout`` callbacks once — exactly what a browser
     * does a few milliseconds later. Intervals (status polling) deliberately
     * stay pending so a scenario keeps deciding when a poll round happens.
     */
    flushTimeouts() {
      const due = timers.filter((t) => !t.interval);
      for (const token of due) {
        const i = timers.indexOf(token);
        if (i >= 0) timers.splice(i, 1);
        token.fn();
      }
      return api.drain();
    },

    /**
     * Advance the fake clock by one polling period: every pending interval
     * callback fires once. Intervals stay scheduled exactly like in a browser,
     * so a callback that clears its own token really stops future ticks.
     */
    tickIntervals() {
      const due = timers.filter((t) => t.interval);
      for (const token of due) {
        if (timers.indexOf(token) < 0) continue;   // cleared by an earlier tick
        token.fn();
      }
      return api.drain();
    },

    /** How many interval timers are currently scheduled. */
    intervalCount() { return timers.filter((t) => t.interval).length; },

    /**
     * Answer every queued request except the run event streams (`/api/runs/`),
     * which the scenario holds open itself. Used by the polling scenarios: the
     * *implementation* decides which requests a polling round issues, the test
     * only answers them, so the assertions stay about automatic behaviour.
     */
    async settleExceptStream(handler) {
      for (let guard = 0; guard < 80; guard++) {
        await api.drain();
        const url = api.pending().find((u) => u.indexOf('/api/runs/') < 0);
        if (!url) return;
        const res = (handler && handler(url)) || { status: 200, body: {} };
        await api.respond(url, res.status, res.body);
      }
      throw new Error('settleExceptStream did not quiesce; pending=' +
        JSON.stringify(api.pending()));
    },

    drain() {
      // Flush the microtask queue a bounded number of times (promise chains in
      // hpo.js are at most a handful of links deep).
      let chain = Promise.resolve();
      for (let i = 0; i < 40; i++) chain = chain.then(() => undefined);
      return chain;
    },

    $(id) { return document.getElementById(id); },
    text(id) {
      const el = document.getElementById(id);
      return el ? String(el.textContent) : null;
    },
    visible(id) {
      const el = document.getElementById(id);
      if (!el) return false;
      return el.style.display !== 'none' && !el.classList.contains('hidden');
    },
    setInput(id, value) {
      const el = document.getElementById(id);
      if (!el) throw new Error('missing input ' + id);
      el.value = String(value);
    },
  };
  return api;
}

module.exports = { createHarness, Element };

// ── scenario runner ─────────────────────────────────────────────────

const ID_A = 'hpo_' + 'a'.repeat(32);
const ID_B = 'hpo_' + 'b'.repeat(32);
const ID_C = 'hpo_' + 'c'.repeat(32);

// 受控权重库 fixture：客户端只看到 model_id，服务器路径永远不出现
const MODEL_ID_MANAGED = 'sha256:' + '1'.repeat(64);
const MODEL_ID_LEGACY = 'sha256:' + '2'.repeat(64);

function modelLibraryPayload() {
  return {
    models: [
      { model_id: MODEL_ID_MANAGED, name: 'yolov8n.pt', size_bytes: 6549796,
        sha256: '1'.repeat(64), origin: 'managed', available: true },
      { model_id: MODEL_ID_LEGACY, name: 'yolov8s.pt', size_bytes: 22588772,
        sha256: '2'.repeat(64), origin: 'legacy', available: true },
    ],
  };
}

// F1.2-A 导出状态的安全投影：与 UI 期望一致（没有路径、没有子进程细节）。
// 默认“可导出、尚无任何导出、半精度未验证”，与当前产品默认一致。
function exportStatusPayload(modelId, overrides) {
  const base = {
    model_id: modelId || MODEL_ID_MANAGED,
    origin: 'managed',
    exportable: true,
    fp16_available: false,
    exports: { fp32: null, fp16: null },
  };
  return Object.assign(base, overrides || {});
}

function exportedOnnx(modelId, precision, name, size, url) {
  return { model_id: modelId, precision: precision, name: name,
           size_bytes: size, download_url: url };
}

function defaultsPayload() {
  return {
    dataset: { registered: true, display_name: 'demo', reason_code: 'REGISTERED_SNAPSHOT',
      needs_user_confirmation: false,
      snapshot: { snapshot_id: 'd'.repeat(64), short_id: 'dddddddd', dataset_name: 'demo',
        source_root: 'E:/data/demo', created_at: '2026-09-14T00:00:00Z',
        train_count: 184, val_count: 46, background_count: 99, image_count: 230 } },
    // 安全投影：只给 model_id 与显示名，绝不给服务器路径
    model: { model_id: MODEL_ID_MANAGED, name: 'yolov8n.pt', source: 'project.model',
      available: true, reason_code: 'MODEL_BOUND' },
    search: { sampler: 'tpe', budget: 5, epochs: 25, seed: 42, timeout_seconds: 3600,
      train_ratio_percent: 50, evaluation_mode: 'comprehensive', batch: 16,
      imgsz: 640, device: '0' },
    formal: { epochs: 100, batch: 16, imgsz: 640, device: '0' },
    // 已探测设备：GPU 编号列表 + 权威默认（GPU 可用时必须是 GPU，绝不静默回退 CPU）
    devices: { gpus: [0], default: '0' },
    device_notice: null,
    config_warnings: [],
  };
}

// 普通训练默认初始权重：与 HPO 一样只给安全 model_id + 显示名。
function trainingDefaultsPayload(overrides) {
  const base = {
    model: { model_id: MODEL_ID_MANAGED, name: 'yolov8m.pt',
             source: 'project.model', available: true,
             reason_code: 'MODEL_BOUND' },
  };
  return Object.assign(base, overrides || {});
}

function statusPayload(studyId, overrides) {
  const base = {
    study_id: studyId,
    execution_status: 'READY',
    execution_revision: 1,
    stop_reason: null,
    budget: 10,
    claimed_count: 0,
    terminal_count: 0,
    success_count: 0,
    failed_count: 0,
    cancelled_count: 0,
    interrupted_count: 0,
    running_count: 0,
    remaining_count: 10,
    evaluation_mode: 'comprehensive',
    objective: 'comprehensive_composite_best_epoch_v1',
    current_trial_number: null,
    control_active: false,
    can_stop: false,
    can_resume: false,
    error_code: null,
    next_action: null,
    sampler: 'tpe',
    seed: 42,
    trials: [],
    ranking: [],
    has_success: false,
    snapshot_id: 'd'.repeat(64),
    model_display: 'yolov8n.pt',
    created_at: '2026-09-14T00:00:00Z',
    revision: 1,
    study_epochs: 30,
    snapshot_short_id: 'dddddddd',
    batch: 16,
    imgsz: 640,
    device: 'cpu',
    timeout_seconds: 3600,
    search_space: { sampler: 'tpe', evaluation_mode: 'comprehensive',
      evaluation_mode_label: '全面（四指标）',
      objective: 'comprehensive_composite_best_epoch_v1',
      objective_label: '全面综合分数', direction: 'maximize',
      score: { objective: 'comprehensive_composite_best_epoch_v1',
        tie_break: 'earliest_best_epoch',
        weights: { 'metrics/mAP50(B)': 0.10, 'metrics/mAP50-95(B)': 0.50,
                   'metrics/precision(B)': 0.20, 'metrics/recall(B)': 0.20 } },
      search_space_version: 'v1', parameters: {}, fixed: { epochs: 30, batch: 16,
        imgsz: 640, device: 'cpu', seed: 42, snapshot: 'dddddddd', model: 'yolov8n.pt' } },
    approved_for_formal_training: false,
    best: null,
    // 服务端投影的试验状态轨道与最近事件（默认：预算内全部等待）
    trial_states: trialRail(10, ['WAITING'], {}),
    recent_events: recentEvents([{ kind: 'study_status', trial_number: null,
      state: 'READY', message: '研究已就绪，等待启动。' }]),
  };
  return Object.assign(base, overrides || {});
}

/** 按预算顺序构造轨道：stateFor(n) 为状态名，或按 index 循环取值。 */
function trialRail(budget, cycle, statesByNumber) {
  const rows = [];
  for (let n = 1; n <= budget; n++) {
    const state = (statesByNumber && statesByNumber[n])
      || cycle[(n - 1) % cycle.length];
    rows.push({ trial_number: n, state: state });
  }
  return rows;
}

function recentEvents(rows) {
  return rows.slice(-3).map((row, i) => ({
    event_id: 'ev:' + i, kind: row.kind, trial_number: row.trial_number,
    state: row.state, message: row.message,
  }));
}

/** 读取渲染后的轨道（格内文案 + 状态 class）与最近事件。 */
function readRail(api) {
  const rail = api.$('hpoTrialRail');
  const events = api.$('hpoRecentEvents');
  return {
    rail: rail ? rail.children.map((c) => String(c.textContent).trim()) : null,
    classes: rail ? rail.children.map((c) => String(c.className)) : null,
    states: rail ? rail.children.map((c) => c.getAttribute('data-state')) : null,
    events: events ? events.children.map((c) => String(c.textContent)) : null,
    eventKinds: events ? events.children.map((c) => c.getAttribute('data-kind')) : null,
  };
}

function railClasses(api) {
  const rail = api.$('hpoTrialRail');
  return rail ? rail.children.map((c) => String(c.className)) : null;
}

function bestPayload(studyId) {
  return {
    study_id: studyId,
    trial_id: studyId + '_t0001',
    trial_number: 1,
    trial_display_number: 2,
    value: 0.9,
    epoch: 5,
    evaluation_mode: 'comprehensive',
    objective: 'comprehensive_composite_best_epoch_v1',
    metrics: { 'metrics/mAP50(B)': 0.9, 'metrics/mAP50-95(B)': 0.9,
               'metrics/precision(B)': 0.9, 'metrics/recall(B)': 0.9 },
    search: { optimizer: 'SGD', lr0: 0.01, lrf: 0.01, momentum: 0.9,
      weight_decay: 0.0005, warmup_epochs: 0 },
    ranked_count: 2,
    is_tie: false,
    artifacts: { best_pt_available: true, last_pt_available: false },
  };
}

const EXPERIMENT_RUN_ID = 'manual:11111111-2222-3333-4444-555555555555';

/**
 * Five linked formal runs covering the identity matrix the third rework must
 * get right:
 *   train2  running,     runtime + index identity resolved
 *   train3  completed,   runtime + index identity resolved
 *   train9  unknown,     no runtime in the source metadata, index has nothing
 *   train10 completed,   legacy metadata (no runtime) but the index holds it
 *   train11 completed,   runtime present but the index row is ambiguous
 */
function formalRuns() {
  return [
    { train_name: 'train2', runtime_run_id: 'manual:uuid-2',
      runtime_identity_missing: false, history_run_id: 'manual:train2',
      experiment_run_id: 'manual:uuid-2', experiment_identity_reason: null,
      status: 'running', result_available: false, source_readable: true,
      metrics: { mAP50: 0.12, mAP50_95: 0.03 }, best_pt_available: false,
      source_trial_number: 1, training_config: { epochs: 2, batch: 1, imgsz: 96, device: '0' } },
    { train_name: 'train3', runtime_run_id: 'manual:uuid-3',
      runtime_identity_missing: false, history_run_id: 'manual:train3',
      experiment_run_id: 'manual:uuid-3', experiment_identity_reason: null,
      status: 'completed', result_available: true, source_readable: true,
      metrics: { mAP50: 0.71, mAP50_95: 0.44 }, best_pt_available: true,
      source_trial_number: 1, training_config: { epochs: 2, batch: 1, imgsz: 96, device: '0' } },
    { train_name: 'train9', runtime_run_id: null,
      runtime_identity_missing: true, history_run_id: null,
      experiment_run_id: null, experiment_identity_reason: 'EXPERIMENT_NOT_INDEXED',
      status: 'unknown', result_available: false, metrics: {}, source_readable: true,
      best_pt_available: false, source_trial_number: 1,
      training_config: { epochs: 2, batch: 1, imgsz: 96, device: 'cpu' } },
    { train_name: 'train10', runtime_run_id: null,
      runtime_identity_missing: true, history_run_id: 'manual:train10',
      experiment_run_id: EXPERIMENT_RUN_ID, experiment_identity_reason: null,
      status: 'completed', result_available: true, source_readable: true,
      metrics: { mAP50: 0.63, mAP50_95: 0.31 }, best_pt_available: true,
      source_trial_number: 1, training_config: { epochs: 2, batch: 1, imgsz: 96, device: 'cpu' } },
    { train_name: 'train11', runtime_run_id: 'manual:uuid-11',
      runtime_identity_missing: false, history_run_id: 'manual:train11',
      experiment_run_id: null, experiment_identity_reason: 'EXPERIMENT_AMBIGUOUS',
      status: 'completed', result_available: true, source_readable: true,
      metrics: { mAP50: 0.55, mAP50_95: 0.21 }, best_pt_available: false,
      source_trial_number: 1, training_config: { epochs: 2, batch: 1, imgsz: 96, device: 'cpu' } },
  ];
}

/** 正式训练“打开结果文件夹”场景的夹具：覆盖可打开与不可打开的每一种终态。 */
function folderRuns() {
  const base = {
    runtime_identity_missing: false, experiment_identity_reason: null,
    source_trial_number: 1, source_readable: true,
    training_config: { epochs: 2, batch: 1, imgsz: 96, device: '0' },
  };
  return [
    Object.assign({}, base, { train_name: 'train2', status: 'running',
      runtime_run_id: 'manual:uuid-2', history_run_id: 'manual:train2',
      experiment_run_id: 'manual:uuid-2', result_available: false, metrics: {},
      best_pt_available: false }),
    Object.assign({}, base, { train_name: 'train3', status: 'completed',
      runtime_run_id: 'manual:uuid-3', history_run_id: 'manual:train3',
      experiment_run_id: 'manual:uuid-3', result_available: true,
      metrics: { mAP50: 0.71, mAP50_95: 0.44 }, best_pt_available: true }),
    Object.assign({}, base, { train_name: 'train4', status: 'failed',
      runtime_run_id: 'manual:uuid-4', history_run_id: 'manual:train4',
      experiment_run_id: 'manual:uuid-4', result_available: false, metrics: {},
      best_pt_available: false }),
    // 已完成但没有 best.pt：结果目录仍然可以打开（只是没有可下载的权重）
    Object.assign({}, base, { train_name: 'train5', status: 'completed',
      runtime_run_id: 'manual:uuid-5', history_run_id: 'manual:train5',
      experiment_run_id: 'manual:uuid-5', result_available: true,
      metrics: { mAP50: 0.5, mAP50_95: 0.2 }, best_pt_available: false }),
    Object.assign({}, base, { train_name: 'train6', status: 'stopping',
      runtime_run_id: 'manual:uuid-6', history_run_id: 'manual:train6',
      experiment_run_id: 'manual:uuid-6', result_available: false, metrics: {},
      best_pt_available: false }),
    // 来源事实不合法（服务端受控扫描不会返回这类行；这里锁定前端不得放行）
    Object.assign({}, base, { train_name: 'train7', status: 'completed',
      runtime_run_id: 'manual:uuid-7', history_run_id: 'manual:train7',
      experiment_run_id: 'manual:uuid-7', result_available: true, metrics: {},
      best_pt_available: false, source_readable: false }),
  ];
}

function defaultHandler(url) {
  if (url.indexOf('/api/training/defaults') >= 0) {
    return { status: 200, body: trainingDefaultsPayload() };
  }
  if (url.indexOf('/api/hpo/defaults') >= 0) return { status: 200, body: defaultsPayload() };
  if (url.indexOf('/api/hpo/snapshots') >= 0) {
    const snap = defaultsPayload().dataset.snapshot;
    return { status: 200, body: { snapshots: [Object.assign({ readable: true,
      selectable: true, reason_code: null }, snap)], count: 1 } };
  }
  if (url.indexOf('/api/hpo/local-models') >= 0) {
    return { status: 200, body: modelLibraryPayload() };
  }
  if (url.indexOf('/api/models/upload') >= 0) {
    return { status: 200, body: { status: 'exists', model: modelLibraryPayload().models[0] } };
  }
  // 导出状态先于 /api/models 匹配：两者前缀相同，顺序错了会拿到权重列表体
  if (url.indexOf('/api/models/export') >= 0) {
    return { status: 200, body: exportStatusPayload() };
  }
  if (url.indexOf('/api/models') >= 0) return { status: 200, body: modelLibraryPayload() };
  if (url.indexOf('/formal-runs') >= 0) {
    return { status: 200, body: { runs: [], count: 0, warnings: [], truncated: false } };
  }
  if (url.indexOf('/api/hpo/studies?') >= 0) return { status: 200, body: { studies: [], count: 0 } };
  if (url.indexOf('/studies/' + ID_A) >= 0) return { status: 200, body: statusPayload(ID_A) };
  if (url.indexOf('/studies/' + ID_B) >= 0) return { status: 200, body: statusPayload(ID_B) };
  if (url.indexOf('/studies/' + ID_C) >= 0) return { status: 200, body: statusPayload(ID_C) };
  return { status: 200, body: {} };
}

async function bootstrap(api) {
  api.setInput('tuningModeSelect', 'hpo');
  api.fireDomReady();
  await api.settle(defaultHandler);
  // A real operator confirms the formal-training conditions; scenarios that
  // exercise the submission do the same unless they test the gate itself.
  const confirm = api.$('hpoFormalConfirm');
  if (confirm) confirm.checked = true;
}

function collectButtons(node) {
  const found = [];
  const walk = (el) => {
    for (const child of el.children) {
      if (child.tagName === 'BUTTON') found.push(child);
      walk(child);
    }
  };
  walk(node);
  return found;
}

/** Select study A, answer its status with `overrides`, then answer formal-runs. */
async function selectStudyWithRuns(api, overrides, runs, warnings) {
  api.window.hpoSelectStudy(ID_A);
  await api.drain();
  await api.respond('/studies/' + ID_A, 200, statusPayload(ID_A, overrides));
  await api.drain();
  await api.respond('/formal-runs', 200, {
    study_id: ID_A, count: runs.length, truncated: false,
    warnings: warnings || [], runs: runs,
  });
  await api.settle(defaultHandler);
  const confirm = api.$('hpoFormalConfirm');
  if (confirm) confirm.checked = true;
}

// ── training monitor helpers (page mode) ───────────────────────────

const RUN_A = 'manual:aaaaaaaa-1111-4111-8111-111111111111';

function sse(payload) {
  return 'data: ' + JSON.stringify(payload) + '\n\n';
}

/**
 * A terminal ``result`` exactly as ``finalize_training_run()`` emits it: the
 * epoch KPI is the *structured* ``{configured, completed, best}`` object (never
 * a scalar) and the metrics use the mapped report keys. Fixtures must mirror
 * the production shape, otherwise the tests pass while real training shows “—”.
 */
function finalizedResult(runName, epochs, metrics) {
  return {
    run_name: runName,
    params: { epochs: epochs },
    epochs: { configured: epochs, completed: epochs, best: epochs },
    metrics: metrics || { mAP50: 0.00037, mAP50_95: 0.00007,
                          precision: 0.00066, recall: 0.06452 },
    artifacts: { report_path: 'log/' + runName + '_report.json' },
  };
}

/** The four monitor cards plus the report link, read from the real DOM. */
function readMonitorCards(api) {
  const link = api.$('monitorReportLink');
  return {
    epochs: api.text('monitorEpochs'),
    map50: api.text('monitorMap50'),
    map5095: api.text('monitorMap5095'),
    pr: api.text('monitorPR'),
    reportVisible: !!(link && link.style.display !== 'none'),
    reportHref: link ? (link.href || null) : null,
  };
}

/**
 * 同条件验证场景的公共布景：进入 HPO，选中一个研究，其正式训练 A 已完成并
 * 已把 A 的指标/日志投影到公共监控（这正是“旧身份”的来源）。返回该研究的
 * 正式运行投影与响应处理器，供后续点击验证时复用。
 */
async function setupHpoWithCompletedFormal(api, opts) {
  const handler = (url) => pageHandler(url);
  api.setInput('tuningModeSelect', 'hpo');
  api.fireDomReady();
  await api.settle(handler);
  const formal = {
    train_name: opts.trainName, runtime_run_id: opts.runId,
    runtime_identity_missing: false, history_run_id: 'manual:' + opts.trainName,
    experiment_run_id: opts.runId, experiment_identity_reason: null,
    status: 'completed', result_available: true, metrics: opts.metrics,
    epochs: { configured: 10, completed: 10, best: 10 },
    best_pt_available: true, source_trial_number: 1,
    training_config: { epochs: 10, batch: 2, imgsz: 96, device: '0' },
  };
  api.window.hpoSelectStudy(opts.studyId);
  await api.drain();
  await api.respond('/studies/' + opts.studyId, 200, statusPayload(opts.studyId, {
    execution_status: 'COMPLETED', success_count: 1, has_success: true,
    approved_for_formal_training: true, best: bestPayload(opts.studyId),
  }));
  await api.drain();
  await api.respond('/formal-runs', 200, {
    study_id: opts.studyId, count: 1, truncated: false, warnings: [], runs: [formal],
  });
  await api.drain();
  await api.respondStream('/api/runs/', [
    sse({ event: 'training_log', run_id: opts.runId, event_seq: 1,
          message: opts.trainName + ' epoch 10/10' }),
    sse({ status: 'completed', run_id: opts.runId, event_seq: 2,
          result: finalizedResult(opts.trainName, 10, opts.metrics) }),
  ]);
  await api.settle(handler);
  await api.flushTimeouts();
  return { handler, formal };
}

/** 公共监控当前可见事实的快照（身份 + 四卡 + 徽章 + 停止按钮 + 两套日志）。 */
function readVerificationFacts(api) {
  return {
    monitorRunId: api.state.monitorRunId,
    verificationRunId: api.state.verificationRunId,
    cards: readMonitorCards(api),
    badge: { text: api.text('statusBadge'), cls: api.$('statusBadge').className },
    stopDisplay: api.$('stopTrainingBtn').style.display,
    note: api.text('runStateNote'),
    log: api.text('monitorLog'),
    fullLog: api.text('monitorFullLog'),
  };
}

/** Startup endpoints of the rendered page (never a live stream by default). */
function pageHandler(url) {
  if (url.indexOf('/api/training/running') >= 0) {
    return { status: 200, body: { running: false } };
  }
  if (url.indexOf('/api/tuning/status') >= 0) return { status: 200, body: {} };
  return defaultHandler(url);
}

/**
 * A stale stream-loss status query from run A answers only *after* run B was
 * accepted and completed. The late failure must not touch B's terminal state.
 */
async function staleLossQuery(api, failLateStatus) {
  const runA = 'tuning:19191919-2020-4020-8020-202020202020';
  const runB = 'tuning:21212121-2222-4222-8222-222222222222';
  api.window.localStorage.setItem('autoTune.selectedMode', 'full');
  api.fireDomReady();
  await api.settle(pageHandler);
  api.$('tuningForm').dispatch('submit', { preventDefault() {} });
  await api.drain();
  const holdA = api.respondStreamHold('/tuning/start');
  await api.drain();
  await holdA.push(sse({ status: 'running', run_id: runA, event_seq: 1, message: '任务 A' }));
  await api.flushTimeouts();
  // A's stream ends without a terminal -> one status query is left pending.
  await holdA.end();
  await api.drain();
  // Run B is accepted and completes while A's query is still in flight.
  api.$('tuningForm').dispatch('submit', { preventDefault() {} });
  await api.drain();
  const holdB = api.respondStreamHold('/tuning/start');
  await api.drain();
  await holdB.push(sse({ status: 'running', run_id: runB, event_seq: 1, message: '任务 B' }));
  await holdB.push(sse({ status: 'completed', run_id: runB, event_seq: 2,
                         message: '调优完成',
                         result: { best_iteration: 1, best_train_name: 'train_B',
                                   best_metrics: { mAP50: 0.9 }, eval_mode: 'quick' } }));
  await api.flushTimeouts();
  const beforeLate = {
    statusText: api.text('tuningStatus'),
    startVisible: api.visible('startTuningBtn'),
    stopVisible: api.visible('stopTuningBtn'),
    bestVisible: api.visible('bestResult'),
  };
  await failLateStatus();
  await api.drain();
  await api.settle(pageHandler);
  return {
    beforeLate: beforeLate,
    statusText: api.text('tuningStatus'),
    startVisible: api.visible('startTuningBtn'),
    stopVisible: api.visible('stopTuningBtn'),
    bestVisible: api.visible('bestResult'),
    saveTarget: api.$('saveReportBtn').dataset.trainName || null,
    noteText: api.text('tuningRecoveryNote'),
    startRequests: api.requestLog.filter((u) => u.indexOf('/tuning/start') >= 0).length,
  };
}

/**
 * Answer one study's authority round (status + formal-runs) without touching any
 * other pending request. The held ``/api/training/start`` stream must stay
 * pending here: a generic ``settle()`` would resolve it with an empty response
 * and hide the very race this fixture is meant to reproduce.
 */
async function answerStudyRound(api, studyId, status, runs) {
  await api.drain();
  if (api.pending().some((u) => u.indexOf('/studies/' + studyId) >= 0)) {
    await api.respond('/studies/' + studyId, 200, status);
  }
  await api.drain();
  if (api.pending().some((u) => u.indexOf('/formal-runs') >= 0)) {
    await api.respond('/formal-runs', 200, {
      study_id: studyId, count: runs.length, truncated: false,
      warnings: [], runs: runs,
    });
  }
  await api.drain();
}

/**
 * Start a same-condition verification on study A, let the start stream stay
 * pending, move the user's focus elsewhere (switch study / round-trip / leave
 * HPO / explicit formal view), then deliver the *old* start result. Nothing on
 * a stale response may claim the monitor, write localStorage, or touch the
 * hint/button of the new focus.
 */
async function lateVerificationScenario(api, opts) {
  const RUN_LATE = 'manual:77777777-3333-4333-8333-333333333333';
  const { formal } = await setupHpoWithCompletedFormal(api, {
    studyId: ID_A, runId: RUN_A, trainName: 'train8',
    metrics: { mAP50: 0.81, mAP50_95: 0.62, precision: 0.7, recall: 0.6 } });
  const before = readVerificationFacts(api);
  api.window.hpoStartVerification();
  await api.drain();
  var startQueued = api.pending().some(function (u) {
    return u.indexOf('/api/training/start') >= 0;
  });

  if (opts.leave === 'switch') {
    api.window.hpoSelectStudy(ID_B);
    await answerStudyRound(api, ID_B, statusPayload(ID_B), []);
  } else if (opts.leave === 'roundtrip') {
    api.window.hpoSelectStudy(ID_B);
    await answerStudyRound(api, ID_B, statusPayload(ID_B), []);
    api.window.hpoSelectStudy(ID_A);
    await answerStudyRound(api, ID_A, statusPayload(ID_A, {
      execution_status: 'COMPLETED', success_count: 1, has_success: true,
      approved_for_formal_training: true, best: bestPayload(ID_A) }), [formal]);
  } else if (opts.leave === 'mode') {
    api.window.onTuningModeChange('full');
    await api.drain();
  } else if (opts.leave === 'formal_view') {
    const box = api.$('hpoFormalRunsList');
    const view = collectButtons(box).filter((b) =>
      b.textContent === '监控已结束' || b.textContent === '查看监控')[0];
    if (view) view.dispatch('click');
    await api.drain();
    if (api.pending().some((u) => u.indexOf('/api/runs/') >= 0)) {
      await api.respondStream('/api/runs/', [
        sse({ event: 'training_log', run_id: RUN_A, event_seq: 1,
              message: 'A explicit view epoch 10/10' })]);
    }
    await api.drain();
  }

  // The state the new focus legitimately owns: none of these may change.
  const hintBeforeLate = api.text('hpoVerifyHint');
  const verifyDisabledBeforeLate = api.$('hpoVerifyBtn').disabled;
  const storedBeforeLate = api.window.localStorage.getItem('autoTune.hpo.verificationRun');

  if (opts.result === 'success') {
    await api.respondStream('/api/training/start', [
      sse({ status: 'running', run_id: RUN_LATE, event_seq: 1, message: '迟到 A 启动' })]);
  } else if (opts.result === 'http_error') {
    await api.respond('/api/training/start', 500, { error: 'server error' });
  } else if (opts.result === 'network_error') {
    await api.reject('/api/training/start');
  } else if (opts.result === 'eof') {
    await api.respondStream('/api/training/start', []);
  } else if (opts.result === 'invalid_json') {
    await api.respondStream('/api/training/start', ['data: {not json\n\n']);
  }
  await api.drain();
  await api.flushTimeouts();

  const facts = readVerificationFacts(api);
  return {
    startQueued,
    leave: opts.leave,
    result: opts.result,
    before: before,
    hintBeforeLate: hintBeforeLate,
    verifyDisabledBeforeLate: verifyDisabledBeforeLate,
    storedBeforeLate: storedBeforeLate,
    studyId: api.state.studyId,
    verificationStudyId: api.state.verificationStudyId,
    verificationRunId: api.state.verificationRunId,
    monitorRunId: api.state.monitorRunId,
    hint: api.text('hpoVerifyHint'),
    verifyDisabled: api.$('hpoVerifyBtn').disabled,
    stored: api.window.localStorage.getItem('autoTune.hpo.verificationRun'),
    expectedLateRun: RUN_LATE,
    lateRunStreamRequested: api.requestLog.map((u) => decodeURIComponent(u))
      .some((u) => u.indexOf('/api/runs/') >= 0 && u.indexOf(RUN_LATE) >= 0),
    facts: facts,
  };
}

const SCENARIOS = {
  /* C1: A→B switch while A's status request is still in flight. */
  async switch_coalesce(api) {
    await bootstrap(api);
    api.window.hpoSelectStudy(ID_A);
    await api.drain();
    const pendingAfterA = api.pending().slice();
    // Switch to B before A answers: B's round must be queued, not dropped.
    api.window.hpoSelectStudy(ID_B);
    await api.drain();
    // Answer A first (stale generation): its 100% progress must not leak into B.
    await api.respond('/studies/' + ID_A, 200,
      statusPayload(ID_A, { execution_status: 'COMPLETED', terminal_count: 10,
                            budget: 10 }));
    const statusTextAfterStaleA = api.text('hpoStatusText');
    const percentAfterStaleA = api.text('hpoProgressPercent');
    // Let everything else settle; B's status must be asked for and rendered.
    await api.settle((url) => {
      if (url.indexOf('/studies/' + ID_B) >= 0) {
        return { status: 200, body: statusPayload(ID_B, {
          execution_status: 'RUNNING', control_active: true, can_stop: true,
          terminal_count: 4, budget: 10 }) };
      }
      return defaultHandler(url);
    });
    return {
      pendingAfterA: pendingAfterA,
      bStatusWasAsked: api.requestLog.some((u) => u.indexOf(ID_B) >= 0),
      statusTextAfterStaleA: statusTextAfterStaleA,
      statusTextAfterB: api.text('hpoStatusText'),
      percentAfterStaleA: percentAfterStaleA,
      percentAfterB: api.text('hpoProgressPercent'),
      studyId: api.state.studyId,
      stuckReading: /正在读取/.test(api.text('hpoStatusText') || ''),
    };
  },

  /* C1 (busy variant): B arrives while A's round is mid-flight and B must render. */
  async switch_while_round_busy(api) {
    await bootstrap(api);
    api.window.hpoSelectStudy(ID_A);
    await api.drain();
    // A's round is still in flight (status unanswered) when B is selected.
    api.window.hpoSelectStudy(ID_B);
    await api.drain();
    // Answer A: stale reply must be dropped AND B must still be fetched.
    await api.respond('/studies/' + ID_A, 200, statusPayload(ID_A));
    await api.settle((url) => {
      if (url.indexOf('/studies/' + ID_B) >= 0) {
        return { status: 200, body: statusPayload(ID_B, {
          execution_status: 'COMPLETED', success_count: 2, has_success: true }) };
      }
      return defaultHandler(url);
    });
    return {
      askedB: api.requestLog.some((u) => u.indexOf(ID_B) >= 0),
      statusText: api.text('hpoStatusText'),
      stuckReading: /正在读取/.test(api.text('hpoStatusText') || ''),
      studyId: api.state.studyId,
    };
  },

  /* C2: a stale train-best reply must not touch the newly selected study. */
  async formal_response_guard(api) {
    await bootstrap(api);
    api.window.hpoSelectStudy(ID_A);
    await api.settle((url) => {
      if (url.indexOf('/studies/' + ID_A) >= 0) {
        return { status: 200, body: statusPayload(ID_A, {
          execution_status: 'COMPLETED', success_count: 2, has_success: true,
          approved_for_formal_training: true, best: bestPayload(ID_A),
          ranking: [{ rank: 1, trial_number: 2, number: 1, value: 0.9, epoch: 5 }],
        }) };
      }
      return defaultHandler(url);
    });
    const btnEnabledForA = !api.$('hpoFormalBestBtn').disabled;
    api.window.hpoStartFormalTraining();
    await api.drain();
    const trainBestQueued = api.pending().some((u) => u.indexOf('/train-best') >= 0);
    // Switch to B before the submission answers: B has no best at all. Only the
    // B round is answered here; the train-best request deliberately stays queued.
    api.window.hpoSelectStudy(ID_B);
    await api.drain();
    await api.respond('/studies/' + ID_B, 200, statusPayload(ID_B));
    await api.respond('/formal-runs', 200,
      { runs: [], count: 0, warnings: [], truncated: false });
    await api.respond('/api/hpo/studies?', 200, { studies: [], count: 0 });
    const statusBeforeLateReply = api.text('hpoFormalStatus');
    const buttonBeforeLateReply = api.$('hpoFormalBestBtn').disabled;
    // Late 202 for A.
    await api.respond('/train-best', 202, {
      status: 'accepted', run_id: 'manual:uuid-a', train_name: 'train1',
      mode: 'formal', source: { study_id: ID_A, trial_id: ID_A + '_t0001',
        trial_number: 1, value: 0.9, epoch: 5 },
      training_config: { epochs: 2, batch: 1, imgsz: 96, device: '0' },
      differences: {}, links: {}, error_code: null, error: null, next_action: null,
    });
    await api.drain();
    return {
      btnEnabledForA: btnEnabledForA,
      trainBestQueued: trainBestQueued,
      statusBeforeLateReply: statusBeforeLateReply,
      buttonBeforeLateReply: buttonBeforeLateReply,
      formalStatusAfterLateReply: api.text('hpoFormalStatus'),
      buttonAfterLateReply: api.$('hpoFormalBestBtn').disabled,
      bestAfterSwitch: api.state.best,
      watchFormalAfterLateReply: api.state.watchFormal,
      studyId: api.state.studyId,
      trainBestRequests: api.requestLog.filter((u) => u.indexOf('/train-best') >= 0).length,
    };
  },

  /* C3: a successful poll must not erase a user-operation error. */
  async operation_error_survives_poll(api) {
    await bootstrap(api);
    api.window.hpoSelectStudy(ID_A);
    await api.settle(defaultHandler);

    api.window.hpoStartStudy();
    await api.drain();
    await api.respond('/start', 500, { error_code: 'HPO_EXECUTION_ERROR',
      error: '启动失败：执行器暂不可用。', next_action: '请稍后重试。' });
    const afterFailure = api.text('hpoStudyDetailError');

    // a normal poll round with a healthy status
    api.window.hpoRefreshRound(api.state.studyId, true);
    await api.settle(defaultHandler);
    const afterPoll = api.text('hpoStudyDetailError');

    // a new explicit operation clears only the operation half
    api.window.hpoStartStudy();
    await api.drain();
    await api.respond('/start', 202, { study_id: ID_A, started: true });
    await api.drain();
    const afterNewOperation = api.text('hpoStudyDetailError');
    return {
      afterFailure: afterFailure,
      afterPoll: afterPoll,
      afterNewOperation: afterNewOperation,
      operationError: api.state.operationError,
      serverDetailHidden: api.$('hpoStudyDetailError').classList.contains('hidden'),
    };
  },

  /* B3 + B5 + B6: first read of formal runs, identities, warnings, actions. */
  async formal_runs_first_read(api) {
    await bootstrap(api);
    api.window.hpoSelectStudy(ID_A);
    await api.drain();
    const watchFormalBefore = api.state.watchFormal;
    await api.respond('/studies/' + ID_A, 200, statusPayload(ID_A, {
      execution_status: 'COMPLETED', success_count: 1, has_success: true,
      approved_for_formal_training: true, best: bestPayload(ID_A),
    }));
    await api.drain();
    const askedFormalRuns = api.pending().some((u) => u.indexOf('/formal-runs') >= 0);
    await api.respond('/formal-runs', 200, {
      study_id: ID_A, count: 5, truncated: false,
      warnings: [{ code: 'FORMAL_SOURCE_UNREADABLE', train_name: 'train7' },
                 { code: 'FORMAL_RUNS_TRUNCATED', train_name: null }],
      runs: formalRuns(),
    });
    await api.settle(defaultHandler);
    const box = api.$('hpoFormalRunsList');
    const rows = [];
    for (const child of box.children) {
      const btns = collectButtons(child);
      rows.push({
        text: child.textContent,
        buttons: btns.map((b) => ({ label: b.textContent, disabled: b.disabled })),
      });
    }
    return {
      watchFormalBefore: watchFormalBefore,
      askedFormalRuns: askedFormalRuns,
      rows: rows,
      warningText: api.text('hpoFormalRunsWarning'),
      warningHidden: api.$('hpoFormalRunsWarning').classList.contains('hidden'),
      watchFormalAfter: api.state.watchFormal,
      timersRunning: api.timers.length,
      // 六参数表与搜索阶段模型下载默认折叠；关联结果/警告在 best 区之外始终可见
      bestDetailsOpen: !!api.$('hpoBestDetails').open,
      bestBodyHidden: api.$('hpoBestBody').classList.contains('hidden'),
      formalRunsInsideBestBody: (() => {
        let node = api.$('hpoFormalRuns');
        while (node) {
          if (node === api.$('hpoBestBody')) return true;
          node = node.parentNode;
        }
        return false;
      })(),
    };
  },

  /* 正式训练就地停止：只携带该 run 的 runtime 身份，请求中防重，终态确认才显示已取消。 */
  async formal_stop_run_bound(api) {
    await bootstrap(api);
    const RUN = 'manual:aaaaaaaa-1111-4111-8111-111111111111';
    const activeRun = {
      train_name: 'train2', runtime_run_id: RUN, runtime_identity_missing: false,
      history_run_id: 'manual:train2', experiment_run_id: RUN,
      experiment_identity_reason: null, status: 'running',
      result_available: false, source_readable: true, metrics: {},
      best_pt_available: false, source_trial_number: 1,
      training_config: { epochs: 2, batch: 1, imgsz: 96, device: '0' },
    };
    await selectStudyWithRuns(api, {
      execution_status: 'RUNNING', success_count: 0, has_success: false,
      approved_for_formal_training: false, best: null,
    }, [activeRun], []);
    const buttons = () => collectButtons(api.$('hpoFormalRunsList'));
    const stop = () => buttons().find((b) => b.textContent === '停止训练');
    const initialStop = !!stop();
    stop().dispatch('click');
    await api.drain();
    if (api.pending().some((u) => u.indexOf('/formal-runs') >= 0)) {
      await api.respond('/formal-runs', 200, {
        study_id: ID_A, count: 1, truncated: false, warnings: [], runs: [activeRun],
      });
      await api.drain();
    }
    const request = api.queued('/api/training/stop');
    const pendingLabels = buttons().map((b) => b.textContent);
    const pendingBtn = buttons().find((b) => b.textContent.indexOf('正在停止') >= 0);
    if (pendingBtn) pendingBtn.dispatch('click');   // 请求中重复点击
    await api.drain();
    const requestsWhilePending = api.requestLog.filter(
      (u) => u.indexOf('/api/training/stop') >= 0).length;
    await api.respond('/api/training/stop', 200, {
      status: 'stopped', running: false, run_id: RUN, status_message: 'cancelled',
    });
    await api.drain();
    if (api.pending().some((u) => u.indexOf('/formal-runs') >= 0)) {
      const done = Object.assign({}, activeRun, { status: 'cancelled' });
      await api.respond('/formal-runs', 200, {
        study_id: ID_A, count: 1, truncated: false, warnings: [], runs: [done],
      });
    }
    await api.settle(defaultHandler);
    return {
      initialStop: initialStop,
      stopRunId: request && request.body && request.body.run_id,
      expectedRunId: RUN,
      pendingLabels: pendingLabels,
      requestsWhilePending: requestsWhilePending,
      text: api.$('hpoFormalRunsList').textContent,
      stopAfterTerminal: !!stop(),
    };
  },

  /* 停止失败：保留停止/刷新入口并显示稳定原因，不伪装成已取消。 */
  async formal_stop_failure_keeps_retry(api) {
    await bootstrap(api);
    const RUN = 'manual:bbbbbbbb-2222-4222-8222-222222222222';
    const activeRun = {
      train_name: 'train2', runtime_run_id: RUN, runtime_identity_missing: false,
      history_run_id: 'manual:train2', experiment_run_id: RUN,
      experiment_identity_reason: null, status: 'running',
      result_available: false, source_readable: true, metrics: {},
      best_pt_available: false, source_trial_number: 1,
      training_config: { epochs: 2, batch: 1, imgsz: 96, device: '0' },
    };
    await selectStudyWithRuns(api, {
      execution_status: 'RUNNING', success_count: 0, has_success: false,
      approved_for_formal_training: false, best: null,
    }, [activeRun], []);
    const buttons = () => collectButtons(api.$('hpoFormalRunsList'));
    const stop = () => buttons().find((b) => b.textContent === '停止训练');
    stop().dispatch('click');
    await api.drain();
    if (api.pending().some((u) => u.indexOf('/formal-runs') >= 0)) {
      await api.respond('/formal-runs', 200, {
        study_id: ID_A, count: 1, truncated: false, warnings: [], runs: [activeRun],
      });
      await api.drain();
    }
    await api.respond('/api/training/stop', 409, {
      error_code: 'RUN_ID_MISMATCH', error: '该运行已不是当前训练，未执行停止',
    });
    await api.drain();
    if (api.pending().some((u) => u.indexOf('/formal-runs') >= 0)) {
      await api.respond('/formal-runs', 200, {
        study_id: ID_A, count: 1, truncated: false, warnings: [], runs: [activeRun],
      });
    }
    await api.settle(defaultHandler);
    return {
      text: api.$('hpoFormalRunsList').textContent,
      stopVisible: !!stop(),
      refreshVisible: !!buttons().find((b) => b.textContent === '刷新'),
    };
  },

  /* 同条件验证必须按本次真实 runtime 身份接管监控：旧正式 run A 已完成时，
     点击验证后监控改跟 B（清空旧指标/日志/报告），A 的后台轮询迟到也不能抢占；
     B 的终态只投影它自己的日志与指标。 */
  async verification_takeover(api) {
    const RUN_A = 'manual:aaaaaaaa-1111-4111-8111-111111111111';
    const RUN_B = 'manual:bbbbbbbb-2222-4222-8222-222222222222';
    const METRICS_A = { mAP50: 0.81, mAP50_95: 0.62, precision: 0.7, recall: 0.6 };
    const METRICS_B = { mAP50: 0.55, mAP50_95: 0.4, precision: 0.6, recall: 0.5 };
    const { handler, formal } = await setupHpoWithCompletedFormal(api, {
      studyId: ID_A, runId: RUN_A, trainName: 'train8', metrics: METRICS_A });
    const before = readVerificationFacts(api);

    api.window.hpoStartVerification();
    await api.drain();
    const startQueued = api.pending().some((u) => u.indexOf('/api/training/start') >= 0);
    await api.respondStream('/api/training/start', [
      sse({ status: 'running', run_id: RUN_B, event_seq: 1, message: '启动训练: train9' }),
    ]);
    await api.drain();
    const bStream = api.respondStreamHold('/api/runs/');
    await api.drain();
    await bStream.push(sse({ event: 'training_log', run_id: RUN_B, event_seq: 1,
                             message: 'B epoch 1/10' }));
    await api.flushTimeouts();
    const afterClaim = readVerificationFacts(api);

    // 旧正式 A 的轮询迟到：再次返回 A 的权威投影，绝不能把监控抢回 A。
    api.window.hpoRefreshRound(api.state.studyId, true);
    await api.drain();
    await api.settle((url) => (url.indexOf('/formal-runs') >= 0)
      ? { status: 200, body: { study_id: ID_A, count: 1, truncated: false,
                               warnings: [], runs: [formal] } }
      : handler(url));
    await api.flushTimeouts();
    const afterLateA = readVerificationFacts(api);

    // B 的终态只属于 B。
    await bStream.push(sse({ event: 'training_log', run_id: RUN_B, event_seq: 2,
                             message: 'B epoch 10/10' }));
    await bStream.push(sse({ status: 'completed', run_id: RUN_B, event_seq: 3,
                             result: finalizedResult('train9', 10, METRICS_B) }));
    await api.settle(handler);
    await api.flushTimeouts();
    const bTerminal = readVerificationFacts(api);

    return {
      startQueued,
      before,
      afterClaim,
      afterLateA,
      bTerminal,
      log: api.text('monitorLog'),
      runBStreamRequested: api.requestLog.some((u) =>
        u.indexOf('/api/runs/') >= 0 && decodeURIComponent(u).indexOf(RUN_B) >= 0),
      // 仅初始绑定 A 时订阅一次；验证运行期间即使 A 的轮询迟到，也不得再订阅 A。
      runAStreamRequests: api.requestLog
        .map((u) => decodeURIComponent(u))
        .filter((u) => u.indexOf('/api/runs/') >= 0 && u.indexOf(RUN_A) >= 0).length,
    };
  },

  /* 同条件验证被取消：监控只显示 B 自己的“已取消”，停止按钮隐藏，不残留 A。 */
  async verification_cancel(api) {
    const RUN_A = 'manual:cccccccc-1111-4111-8111-111111111111';
    const RUN_B = 'manual:dddddddd-2222-4222-8222-222222222222';
    const { handler } = await setupHpoWithCompletedFormal(api, {
      studyId: ID_A, runId: RUN_A, trainName: 'train8',
      metrics: { mAP50: 0.81, mAP50_95: 0.62, precision: 0.7, recall: 0.6 } });
    api.window.hpoStartVerification();
    await api.drain();
    await api.respondStream('/api/training/start', [
      sse({ status: 'running', run_id: RUN_B, event_seq: 1, message: '启动训练: train9' }),
    ]);
    await api.drain();
    const bStream = api.respondStreamHold('/api/runs/');
    await api.drain();
    await bStream.push(sse({ event: 'training_log', run_id: RUN_B, event_seq: 1,
                             message: 'B epoch 1/10' }));
    await bStream.push(sse({ status: 'cancelled', run_id: RUN_B, event_seq: 2,
                             message: '训练已取消' }));
    await api.settle(handler);
    await api.flushTimeouts();
    return { facts: readVerificationFacts(api), log: api.text('monitorLog') };
  },

  /* 验证启动请求网络失败：不接管监控、不伪造成功；保留原 A 并恢复按钮。 */
  async verification_start_failure(api) {
    const RUN_A = 'manual:eeeeeeee-1111-4111-8111-111111111111';
    await setupHpoWithCompletedFormal(api, {
      studyId: ID_A, runId: RUN_A, trainName: 'train8',
      metrics: { mAP50: 0.81, mAP50_95: 0.62, precision: 0.7, recall: 0.6 } });
    const before = readVerificationFacts(api);
    api.window.hpoStartVerification();
    await api.drain();
    await api.reject('/api/training/start');
    await api.drain();
    return {
      before,
      after: readVerificationFacts(api),
      hint: api.text('hpoVerifyHint'),
      verifyDisabled: api.$('hpoVerifyBtn').disabled,
      stateRunId: api.state.verificationRunId,
    };
  },

  /* 刷新后重连：验证运行 B 的身份已持久化，首屏只恢复 B 的监控，
     研究关联的旧正式 A 不得在首轮刷新时抢占。 */
  async verification_refresh_reconnect(api) {
    const RUN_A = 'manual:ffffffff-1111-4111-8111-111111111111';
    const RUN_B = 'manual:99999999-2222-4222-8222-222222222222';
    api.window.localStorage.setItem('autoTune.selectedMode', 'hpo');
    api.window.localStorage.setItem('hpo.selectedStudy', ID_A);
    api.window.localStorage.setItem('autoTune.hpo.verificationRun', JSON.stringify(
      { study_id: ID_A, run_id: RUN_B }));
    const handler = (url) => pageHandler(url);
    api.fireDomReady();
    await api.drain();
    // restoreSelection 的刷新轮：状态 + 当前研究。
    if (api.pending().some((u) => u.indexOf('/studies/' + ID_A) >= 0)) {
      await api.respond('/studies/' + ID_A, 200, statusPayload(ID_A, {
        execution_status: 'COMPLETED', success_count: 1, has_success: true,
        approved_for_formal_training: true, best: bestPayload(ID_A),
      }));
    }
    await api.drain();
    // 研究关联的旧正式 A 已完成。
    if (api.pending().some((u) => u.indexOf('/formal-runs') >= 0)) {
      await api.respond('/formal-runs', 200, {
        study_id: ID_A, count: 1, truncated: false, warnings: [],
        runs: [{ train_name: 'train8', runtime_run_id: RUN_A,
          runtime_identity_missing: false, history_run_id: 'manual:train8',
          experiment_run_id: RUN_A, experiment_identity_reason: null,
          status: 'completed', result_available: true,
          metrics: { mAP50: 0.81, mAP50_95: 0.62, precision: 0.7, recall: 0.6 },
          best_pt_available: true, source_trial_number: 1,
          training_config: { epochs: 10, batch: 2, imgsz: 96, device: '0' } }],
      });
    }
    await api.drain();
    // 首屏恢复的订阅目标是 B，而不是 A。
    const bStream = api.respondStreamHold('/api/runs/');
    await api.drain();
    await bStream.push(sse({ event: 'training_log', run_id: RUN_B, event_seq: 1,
                             message: '恢复连接 B epoch 3/10' }));
    await api.settle(handler);
    await api.flushTimeouts();
    return {
      facts: readVerificationFacts(api),
      log: api.text('monitorLog'),
      requestedRuns: api.requestLog.map((u) => decodeURIComponent(u))
        .filter((u) => u.indexOf('/api/runs/') >= 0),
      runARequested: api.requestLog.map((u) => decodeURIComponent(u))
        .some((u) => u.indexOf('/api/runs/') >= 0 && u.indexOf(RUN_A) >= 0),
    };
  },

  /* 共享监控的“停止”只针对当前验证运行 B：请求携带 B 的 runtime 身份；停止
     失败时保留按钮并说明稳定原因，绝不通过关闭流或隐藏按钮冒充已停止。 */
  async verification_stop_targets_run(api) {
    const RUN_A = 'manual:12121212-1111-4111-8111-111111111111';
    const RUN_B = 'manual:34343434-2222-4222-8222-222222222222';
    await setupHpoWithCompletedFormal(api, {
      studyId: ID_A, runId: RUN_A, trainName: 'train8',
      metrics: { mAP50: 0.81, mAP50_95: 0.62, precision: 0.7, recall: 0.6 } });
    api.window.hpoStartVerification();
    await api.drain();
    await api.respondStream('/api/training/start', [
      sse({ status: 'running', run_id: RUN_B, event_seq: 1, message: '启动训练: train9' }),
    ]);
    await api.drain();
    const bStream = api.respondStreamHold('/api/runs/');
    await api.drain();
    await bStream.push(sse({ event: 'training_log', run_id: RUN_B, event_seq: 1,
                             message: 'B epoch 1/10' }));
    await api.flushTimeouts();
    const stopVisibleBefore = api.$('stopTrainingBtn').style.display;

    api.window.stopFirstTraining();
    await api.drain();
    const request = api.queued('/api/training/stop');
    const requestedRunId = request && request.body ? request.body.run_id : null;
    const visibleWhilePending = api.$('stopTrainingBtn').style.display;
    const disabledWhilePending = api.$('stopTrainingBtn').disabled;

    await api.respond('/api/training/stop', 409, {
      error_code: 'RUN_ID_MISMATCH', error: '该运行已不是当前训练，未执行停止' });
    await api.drain();
    return {
      stopVisibleBefore,
      requestedRunId,
      expectedRunId: RUN_B,
      visibleWhilePending,
      disabledWhilePending,
      stopAfterFailure: api.$('stopTrainingBtn').style.display,
      disabledAfterFailure: api.$('stopTrainingBtn').disabled,
      note: api.text('runStateNote'),
    };
  },

  /* 迟到的同条件验证启动成功（A→B）：切成 B 之后旧 A 的流才回传 runtime 身份，
     绝不能再认领监控、写 localStorage 或改写 B 的提示/按钮。 */
  async verification_late_success_study_switch(api) {
    return lateVerificationScenario(api, { leave: 'switch', result: 'success' });
  },

  /* 迟到 HTTP 失败：同一切换规则，旧失败不得改写新研究的提示或重新启用按钮。 */
  async verification_late_http_error_study_switch(api) {
    return lateVerificationScenario(api, { leave: 'switch', result: 'http_error' });
  },

  /* 迟到网络失败：捕获分支同样只在仍属于当前关注对象时才改 UI。 */
  async verification_late_network_error_study_switch(api) {
    return lateVerificationScenario(api, { leave: 'switch', result: 'network_error' });
  },

  /* 迟到 EOF（未取得身份）：旧的“事件流已结束”提示不得写进新研究。 */
  async verification_late_eof_study_switch(api) {
    return lateVerificationScenario(api, { leave: 'switch', result: 'eof' });
  },

  /* 迟到无效 JSON：解析失败静默继续，EOF 分支仍受同一归属约束。 */
  async verification_late_invalid_json_study_switch(api) {
    return lateVerificationScenario(api, { leave: 'switch', result: 'invalid_json' });
  },

  /* A→B→A：仅比较 study 字符串不足以判定归属，旧请求必须被判为过期。 */
  async verification_late_after_roundtrip(api) {
    return lateVerificationScenario(api, { leave: 'roundtrip', result: 'success' });
  },

  /* 离开 HPO：验证归属被释放，旧启动流不得把监控抢回到 HPO。 */
  async verification_late_after_mode_leave(api) {
    return lateVerificationScenario(api, { leave: 'mode', result: 'success' });
  },

  /* 显式查看正式 run：焦点转移后，旧验证启动流不得重新抢占监控。 */
  async verification_late_after_formal_view(api) {
    return lateVerificationScenario(api, { leave: 'formal_view', result: 'success' });
  },

  /* 新验证请求替换旧请求：旧流先回传身份也不得认领，新流按自己的身份绑定。 */
  async verification_new_request_replaces_old(api) {
    const RUN_OLD = 'manual:66666666-1111-4111-8111-111111111111';
    const RUN_NEW = 'manual:88888888-2222-4222-8222-222222222222';
    await setupHpoWithCompletedFormal(api, {
      studyId: ID_A, runId: RUN_A, trainName: 'train8',
      metrics: { mAP50: 0.81, mAP50_95: 0.62, precision: 0.7, recall: 0.6 } });
    api.window.hpoStartVerification();
    await api.drain();
    api.window.hpoStartVerification();
    await api.drain();
    const startRequests = api.pending().filter((u) => u.indexOf('/api/training/start') >= 0).length;

    // 旧请求先回传合法 runtime 身份：已被新请求顶替，必须丢弃。
    await api.respondStream('/api/training/start', [
      sse({ status: 'running', run_id: RUN_OLD, event_seq: 1, message: '旧请求启动' })]);
    await api.drain();
    const afterOld = {
      verificationRunId: api.state.verificationRunId,
      verificationStudyId: api.state.verificationStudyId,
      monitorRunId: api.state.monitorRunId,
      stored: api.window.localStorage.getItem('autoTune.hpo.verificationRun'),
    };

    // 新请求回传它自己的身份：正常认领。
    await api.respondStream('/api/training/start', [
      sse({ status: 'running', run_id: RUN_NEW, event_seq: 1, message: '新请求启动' })]);
    await api.drain();
    const stream = api.respondStreamHold('/api/runs/');
    await api.drain();

    const decoded = api.requestLog.map((u) => decodeURIComponent(u));
    return {
      startRequests,
      afterOld,
      expectedOldRun: RUN_OLD,
      expectedNewRun: RUN_NEW,
      final: {
        verificationRunId: api.state.verificationRunId,
        verificationStudyId: api.state.verificationStudyId,
        monitorRunId: api.state.monitorRunId,
        stored: api.window.localStorage.getItem('autoTune.hpo.verificationRun'),
      },
      oldRunStreamRequested: decoded.some((u) =>
        u.indexOf('/api/runs/') >= 0 && u.indexOf(RUN_OLD) >= 0),
      newRunStreamRequested: decoded.some((u) =>
        u.indexOf('/api/runs/') >= 0 && u.indexOf(RUN_NEW) >= 0),
      streamHeld: !!stream,
    };
  },

  /* reader.cancel() 在真实浏览器里返回 Promise 且可能被拒绝：认领后断开启动流
     产生的拒绝必须被安全吞掉，不得成为未处理拒绝（进程级监听计数为 0）。 */
  async verification_cancel_rejection_is_handled(api) {
    const RUN_B = 'manual:55555555-2222-4222-8222-222222222222';
    const unhandled = [];
    const onUnhandled = (reason) => unhandled.push(String(reason));
    process.on('unhandledRejection', onUnhandled);
    try {
      await setupHpoWithCompletedFormal(api, {
        studyId: ID_A, runId: RUN_A, trainName: 'train8',
        metrics: { mAP50: 0.81, mAP50_95: 0.62, precision: 0.7, recall: 0.6 } });
      api.window.hpoStartVerification();
      await api.drain();
      await api.respondStream('/api/training/start', [
        sse({ status: 'running', run_id: RUN_B, event_seq: 1, message: '启动训练' })],
        { cancelRejects: true });
      await api.drain();
      const claimed = {
        verificationRunId: api.state.verificationRunId,
        monitorRunId: api.state.monitorRunId,
      };
      const stream = api.respondStreamHold('/api/runs/');
      await api.drain();
      // Give Node a macrotask so an unhandled rejection would be surfaced.
      await new Promise((resolve) => setImmediate(resolve));
      return {
        claimed: claimed,
        expectedRun: RUN_B,
        unhandledCount: unhandled.length,
        streamHeld: !!stream,
      };
    } finally {
      process.removeListener('unhandledRejection', onUnhandled);
    }
  },

  async ratio_hpo_20(api) { return captureSubmittedRatio(api, 'hpo', 20); },
  async ratio_hpo_37(api) { return captureSubmittedRatio(api, 'hpo', 37); },
  async ratio_hpo_100(api) { return captureSubmittedRatio(api, 'hpo', 100); },
  async ratio_llm_20(api) { return captureSubmittedRatio(api, 'llm', 20); },
  async ratio_llm_37(api) { return captureSubmittedRatio(api, 'llm', 37); },
  async ratio_llm_100(api) { return captureSubmittedRatio(api, 'llm', 100); },

  /* HPO 与 LLM 的训练比例默认值互相独立：HPO 50%，LLM 100%。 */
  async llm_ratio_independent(api) {
    await bootstrap(api);
    const read = () => ({
      hpo: api.$('hpoTrainRatio') ? api.$('hpoTrainRatio').value : null,
      llm: api.$('llmTrainRatio') ? api.$('llmTrainRatio').value : null,
    });
    const initial = read();
    api.setInput('hpoTrainRatio', '80');
    api.setInput('llmTrainRatio', '37');
    api.setInput('tuningModeSelect', 'full');
    api.window.onTuningModeChange('full');
    await api.drain();
    const afterLlm = read();
    api.setInput('tuningModeSelect', 'hpo');
    api.window.onTuningModeChange('hpo');
    await api.drain();
    const afterHpo = read();
    return { initial: initial, afterLlm: afterLlm, afterHpo: afterHpo };
  },

  /* 正式训练提交前必须显式确认条件；未勾选不发起任何请求。 */
  async formal_confirmation_required(api) {
    await bootstrap(api);
    await selectStudyWithRuns(api, {
      execution_status: 'COMPLETED', success_count: 2, has_success: true,
      approved_for_formal_training: true, best: bestPayload(ID_A),
    }, []);
    api.$('hpoFormalConfirm').checked = false;
    api.window.hpoStartFormalTraining();
    await api.drain();
    const queued = api.pending().some((u) => u.indexOf('/train-best') >= 0);
    return {
      queued: queued,
      statusText: api.text('hpoFormalStatus'),
    };
  },

  /* “查看结果”必须传权威实验详情身份，而不是 JSON 历史 ID。 */
  async formal_runs_result_identity(api) {
    await bootstrap(api);
    const opened = [];
    api.window.showExperimentDetail = function (id) { opened.push(String(id)); };
    const runs = formalRuns();
    await selectStudyWithRuns(api, {
      execution_status: 'COMPLETED', success_count: 1, has_success: true,
      approved_for_formal_training: true, best: bestPayload(ID_A),
    }, runs);
    const box = api.$('hpoFormalRunsList');
    const rows = [];
    for (const child of box.children) {
      const result = collectButtons(child).find((b) => b.textContent === '查看结果');
      rows.push({
        trainName: String(runs[rows.length].train_name),
        disabled: result.disabled,
        title: result.title || null,
        clicked: (() => {
          if (result.disabled) return null;
          const before = opened.length;
          result.dispatch('click');
          return opened.length > before ? opened[opened.length - 1] : null;
        })(),
      });
    }
    return {
      opened: opened,
      rows: rows,
      historyIdsNeverOpened: opened.filter((id) => /^manual:train/.test(id)).length,
    };
  },

  /* 第三轮返修：已声明的 runtime 身份失配时不得改绑——监控只认 runtime 身份，
     结果只认实验索引身份，不可用时禁用入口并说明原因，绝不退回 JSON 历史 ID。 */
  async formal_runs_identity_guard(api) {
    await bootstrap(api);
    const monitored = [];
    const opened = [];
    api.window.locateTrainingRun = function (id) { monitored.push(String(id)); return true; };
    api.window.showExperimentDetail = function (id) { opened.push(String(id)); };
    const runs = formalRuns().concat([{
      // 声明了 runtime 身份但索引里没有它（另有一条同名同目录实验）：不得改绑
      train_name: 'train12',
      runtime_run_id: 'manual:11111111-1111-4111-8111-111111111111',
      runtime_identity_missing: false, history_run_id: 'manual:train12',
      experiment_run_id: null, experiment_identity_reason: 'EXPERIMENT_NOT_INDEXED',
      status: 'running', result_available: false, metrics: {},
      best_pt_available: false, source_trial_number: 1,
      training_config: { epochs: 2, batch: 1, imgsz: 96, device: 'cpu' },
    }, {
      // 终态：metadata 只有非法 runtime（manual:train13）且无活动控制器 →
      // 监控身份为 null，两个入口都必须禁用，历史 ID 只作展示
      train_name: 'train13', runtime_run_id: null, runtime_identity_missing: true,
      history_run_id: 'manual:train13', experiment_run_id: null,
      experiment_identity_reason: 'EXPERIMENT_NOT_INDEXED',
      status: 'completed', result_available: true,
      metrics: { mAP50: 0.5, mAP50_95: 0.3 }, best_pt_available: false,
      source_trial_number: 1,
      training_config: { epochs: 2, batch: 1, imgsz: 96, device: 'cpu' },
    }]);
    await selectStudyWithRuns(api, {
      execution_status: 'COMPLETED', success_count: 1, has_success: true,
      approved_for_formal_training: true, best: bestPayload(ID_A),
    }, runs);
    // 进入研究时会按权威投影自动订阅一次；之后只记录显式点击，两者的身份断言分开
    const autoSubscribed = monitored.slice();
    monitored.length = 0;
    const box = api.$('hpoFormalRunsList');
    const rows = [];
    for (let i = 0; i < box.children.length; i++) {
      const buttons = collectButtons(box.children[i]);
      const monitor = buttons.find((b) => b.textContent === '查看监控');
      const result = buttons.find((b) => b.textContent === '查看结果');
      const row = {
        trainName: String(runs[i].train_name),
        text: box.children[i].textContent,
        buttons: buttons.map((b) => ({ label: b.textContent, disabled: b.disabled })),
        monitorDisabled: monitor ? monitor.disabled : null,
        resultDisabled: result ? result.disabled : null,
        resultTitle: (result && result.title) || null,
        monitored: null,
        clicked: null,
      };
      if (monitor && !monitor.disabled) {
        const before = monitored.length;
        monitor.dispatch('click');
        if (monitored.length > before) row.monitored = monitored[monitored.length - 1];
      }
      if (result && !result.disabled) {
        const before = opened.length;
        result.dispatch('click');
        if (opened.length > before) row.clicked = opened[opened.length - 1];
      }
      rows.push(row);
    }
    return {
      rows: rows,
      autoSubscribed: autoSubscribed,
      monitored: monitored,
      opened: opened,
      historyIdsOpenedAsDetail: opened.filter((id) => /^manual:train/.test(id)).length,
      historyIdsOpenedAsMonitor: monitored.filter((id) => /^manual:train/.test(id)).length,
    };
  },

  /* 第五轮 Task 1：正式训练“打开结果文件夹”。
     身份只能来自当前页面的完整 studyId 与当前行的 train_name；请求期间不可重复
     提交、只影响当前记录；失败进既有操作错误区；迟到响应不改写当前研究。 */
  async formal_folder_open(api) {
    await bootstrap(api);
    const FOLDER = '打开结果文件夹';
    const runs = folderRuns();
    const studyStatus = {
      execution_status: 'COMPLETED', success_count: 2, has_success: true,
      approved_for_formal_training: true, best: bestPayload(ID_A),
    };
    await selectStudyWithRuns(api, studyStatus, runs);

    const box = () => api.$('hpoFormalRunsList');
    const folderBtn = (i) => collectButtons(box().children[i])
      .find((b) => b.textContent === FOLDER) || null;
    const rowLabels = (i) => collectButtons(box().children[i]).map((b) => b.textContent);
    const openCalls = () => api.requestLog.filter((u) => u.indexOf('/open-folder') >= 0);
    const rowText = (i) => box().children[i].textContent;

    const states = runs.map((run, i) => {
      const btn = folderBtn(i);
      return {
        trainName: run.train_name, status: run.status,
        present: !!btn, disabled: btn ? btn.disabled : null,
        labels: rowLabels(i),
      };
    });
    // 只有 completed + 来源事实合法 + best.pt 存在/缺失都无所谓 → 可打开
    const completedLabels = rowLabels(1);
    const completedBtnIndex = completedLabels.indexOf(FOLDER);
    const downloadIndex = completedLabels.indexOf('下载最终 best.pt');
    const resultsIndex = completedLabels.indexOf('查看结果');

    // 不符合规则的记录：即使绕过浏览器语义派发点击，也不得发出任何请求
    const refused = [];
    runs.forEach((run, i) => {
      const btn = folderBtn(i);
      if (btn && btn.disabled) { btn.dispatch('click'); refused.push(run.train_name); }
    });
    await api.drain();
    const refusedRequests = openCalls().length;

    // ── 成功路径：当前行 train3（completed，best.pt 存在）──
    const before = openCalls().length;
    const btn3 = folderBtn(1);
    if (btn3) btn3.dispatch('click');
    await api.drain();
    const firstRequest = {
      requests: openCalls().length - before,
      url: openCalls()[before] || null,
      body: (api.queued('/open-folder') || {}).body,
      pendingDisabled: btn3 ? btn3.disabled : null,
      // 一条记录的请求不得影响其他记录（train5 仍可点击）
      otherRowDisabled: folderBtn(3) ? folderBtn(3).disabled : null,
    };
    if (btn3) btn3.dispatch('click');       // pending 期间重复点击
    await api.drain();
    const afterRepeat = openCalls().length - before;

    if (api.pending().some((u) => u.indexOf('train3/open-folder') >= 0)) {
      await api.respond(ID_A + '/formal-runs/train3/open-folder', 200, {
        study_id: ID_A, train_name: 'train3', opened: true,
        error_code: null, error: null, next_action: null });
    }
    const afterSuccess = {
      disabled: btn3 ? btn3.disabled : null,
      hint: rowText(1),
      error: api.text('hpoStudyDetailError'),
      errorHidden: api.$('hpoStudyDetailError').classList.contains('hidden'),
    };

    // ── 失败路径：当前行 train5（completed，但服务端拒绝）──
    const failedBefore = openCalls().length;
    const btn5 = folderBtn(3);
    if (btn5) btn5.dispatch('click');
    await api.drain();
    const failureRequests = openCalls().length - failedBefore;
    if (api.pending().some((u) => u.indexOf('train5/open-folder') >= 0)) {
      await api.respond(ID_A + '/formal-runs/train5/open-folder', 409, {
        error_code: 'HPO_ARTIFACT_IDENTITY_MISMATCH',
        error: '该产物不属于当前研究或训练，未返回任何文件。',
        next_action: '请刷新界面后重新选择研究与试验。' });
    }
    const afterFailure = {
      disabled: btn5 ? btn5.disabled : null,
      errorHidden: api.$('hpoStudyDetailError').classList.contains('hidden'),
      errorText: api.text('hpoStudyDetailError'),
      errorInsideDetails: (() => {
        let node = api.$('hpoStudyDetailError');
        while (node) {
          if (node.tagName === 'DETAILS') return true;
          node = node.parentNode;
        }
        return false;
      })(),
      // 错误文案里绝不出现任何物理路径
      hasPath: /[A-Za-z]:[\\/]/.test(api.text('hpoStudyDetailError')),
      // 失败行自己不带成功提示，也不抹掉另一条记录已有的成功提示
      failedRowText: rowText(3),
      otherRowText: rowText(1),
    };

    // ── 迟到响应：切到研究 B 之后 A 的回复才到达 ──
    await selectStudyWithRuns(api, studyStatus, runs);
    if (folderBtn(1)) folderBtn(1).dispatch('click');
    await api.drain();
    const pendingForA = openCalls().length;
    api.window.hpoSelectStudy(ID_B);
    await api.drain();
    await api.respond('/studies/' + ID_B, 200, statusPayload(ID_B));
    await api.respond(ID_B + '/formal-runs', 200,
      { study_id: ID_B, count: 0, truncated: false, warnings: [], runs: [] });
    const errorBeforeStale = api.text('hpoStudyDetailError');
    await api.settle((url) => (url.indexOf('/open-folder') >= 0)
      ? { status: 200, body: { study_id: ID_A, train_name: 'train3', opened: true } }
      : defaultHandler(url));
    const afterStale = {
      studyId: api.state.studyId,
      errorBeforeStale: errorBeforeStale,
      errorAfterStale: api.text('hpoStudyDetailError'),
      listText: api.text('hpoFormalRunsList'),
    };

    return {
      states: states,
      completedOrder: { folder: completedBtnIndex, results: resultsIndex,
                        download: downloadIndex },
      refused: refused,
      refusedRequests: refusedRequests,
      firstRequest: firstRequest,
      afterRepeat: afterRepeat,
      afterSuccess: afterSuccess,
      failureRequests: failureRequests,
      afterFailure: afterFailure,
      pendingForA: pendingForA,
      afterStale: afterStale,
    };
  },

  /* 第五轮 Task 2：五项技术设置默认收进“高级技术选项”折叠区。
     默认值/设备探测/校验/提交字段不变，主摘要仍反映真实选择。 */
  async draft_collapsed_settings(api) {
    // 服务端探测到两张卡：设备只能在这些编号之间切换（没有 CPU 选项）
    const handler = (url) => {
      if (url.indexOf('/api/hpo/defaults') >= 0) {
        const payload = defaultsPayload();
        payload.devices = { gpus: [0, 1], default: '0' };
        return { status: 200, body: payload };
      }
      return defaultHandler(url);
    };
    api.setInput('tuningModeSelect', 'hpo');
    api.fireDomReady();
    await api.drain();
    const beforeDefaults = {
      open: !!api.$('hpoDraftDetails').open,
      device: api.$('hpoDevice').value,
    };
    await api.settle(handler);
    const readCodings = () => ({
      open: !!api.$('hpoDraftDetails').open,
      sampler: api.$('hpoSampler').value,
      evaluationMode: api.$('hpoEvaluationMode').value,
      device: api.$('hpoDevice').value,
      imgsz: api.$('hpoImgsz').value,
      batch: api.$('hpoBatch').value,
      budget: api.$('hpoBudget').value,
      epochs: api.$('hpoEpochs').value,
      seed: api.$('hpoSeed').value,
      timeout: api.$('hpoTimeout').value,
      snapshot: api.$('hpoSnapshotSelect').value,
      model: api.$('hpoModelSelect').value,
      summary: api.$('hpoMainSummary').textContent,
      createDisabled: api.$('hpoCreateAndStartBtn').disabled,
    });
    const collapsed = readCodings();

    // 展开并逐项修改：主摘要必须立即反映真实选择
    api.$('hpoDraftDetails').open = true;
    await api.drain();
    const afterExpand = { summary: api.$('hpoMainSummary').textContent };
    api.setInput('hpoSampler', 'random');
    api.$('hpoSampler').dispatch('change');
    await api.drain();
    const afterSampler = api.$('hpoMainSummary').textContent;
    api.setInput('hpoImgsz', '320');
    api.$('hpoImgsz').dispatch('change');
    await api.drain();
    const afterImgsz = api.$('hpoMainSummary').textContent;
    api.setInput('hpoBatch', '8');
    api.$('hpoBatch').dispatch('change');
    await api.drain();
    const afterBatch = api.$('hpoMainSummary').textContent;
    api.setInput('hpoDevice', '1');
    api.$('hpoDevice').dispatch('change');
    await api.drain();
    const afterDevice = api.$('hpoMainSummary').textContent;
    api.setInput('hpoEvaluationMode', 'quick');
    api.$('hpoEvaluationMode').dispatch('change');
    await api.drain();
    const afterMode = api.$('hpoMainSummary').textContent;

    // 创建请求仍携带完整配置
    api.window.hpoCreateAndStart();
    await api.drain();
    const createBody = (api.queued('/api/hpo/studies') || {}).body;
    await api.settle((url) => (url.indexOf('/start') >= 0)
      ? { status: 202, body: { started: true } } : handler(url));

    // 切换模式并重新进入 HPO：不得复制控件，也不得丢掉草稿值
    api.window.onTuningModeChange('full');
    api.window.onTuningModeChange('hpo');
    await api.settle(handler);
    const afterModeSwitch = {
      sampler: api.$('hpoSampler').value,
      evaluationMode: api.$('hpoEvaluationMode').value,
      device: api.$('hpoDevice').value,
      imgsz: api.$('hpoImgsz').value,
      batch: api.$('hpoBatch').value,
      // 每个控件在整页中仍然只有一个实例
      counts: ['hpoSampler', 'hpoEvaluationMode', 'hpoDevice', 'hpoImgsz',
               'hpoBatch', 'hpoBudget', 'hpoEpochs', 'hpoSeed', 'hpoTimeout',
               'hpoCreateConfirmDetail', 'hpoFieldError', 'hpoDraftDetails']
        .map((id) => api.all.filter((e) => e.id === id).length),
    };

    return {
      beforeDefaults: beforeDefaults,
      collapsed: collapsed,
      afterExpand: afterExpand,
      afterSampler: afterSampler,
      afterImgsz: afterImgsz,
      afterBatch: afterBatch,
      afterDevice: afterDevice,
      afterMode: afterMode,
      createBody: createBody,
      afterModeSwitch: afterModeSwitch,
    };
  },

  /* 第五轮 Task 2：折叠区内的字段校验失败时必须自动展开并在折叠区外报错，
     且不发送创建请求、不清除已选的数据快照与权重。 */
  async draft_hidden_field_error(api) {
    api.setInput('tuningModeSelect', 'hpo');
    api.fireDomReady();
    await api.settle(defaultHandler);
    const before = {
      open: !!api.$('hpoDraftDetails').open,
      snapshot: api.$('hpoSnapshotSelect').value,
      model: api.$('hpoModelSelect').value,
    };
    const read = () => ({
      open: !!api.$('hpoDraftDetails').open,
      errorHidden: api.$('hpoFieldError').classList.contains('hidden'),
      errorText: api.text('hpoFieldError'),
      errorInsideDetails: (() => {
        let node = api.$('hpoFieldError');
        while (node) {
          if (node.tagName === 'DETAILS') return true;
          node = node.parentNode;
        }
        return false;
      })(),
      snapshot: api.$('hpoSnapshotSelect').value,
      model: api.$('hpoModelSelect').value,
    });
    const createCalls = () =>
      api.requestLog.filter((u) => u === '/api/hpo/studies').length;

    // imgsz 不是 32 的整数倍（折叠区内字段）
    api.setInput('hpoImgsz', '100');
    api.window.hpoCreateAndStart();
    await api.drain();
    const badImgsz = read();
    const imgszCalls = createCalls();

    // Batch 越界
    api.setInput('hpoImgsz', '640');
    api.setInput('hpoBatch', '999');
    // 折叠区由用户收起后再次提交：必须再次自动展开
    api.$('hpoDraftDetails').open = false;
    api.window.hpoCreateAndStart();
    await api.drain();
    const badBatch = read();
    const batchCalls = createCalls();

    // 评价模式非法（取值不在允许集合内）
    api.setInput('hpoBatch', '16');
    api.$('hpoEvaluationMode').value = 'legacy_map50_95';
    api.$('hpoDraftDetails').open = false;
    api.window.hpoCreateAndStart();
    await api.drain();
    const badMode = read();
    const modeCalls = createCalls();

    // 未取得合法设备
    api.setInput('hpoEvaluationMode', 'comprehensive');
    api.$('hpoDevice').value = '';
    api.$('hpoDraftDetails').open = false;
    api.window.hpoCreateAndStart();
    await api.drain();
    const badDevice = read();
    const deviceCalls = createCalls();

    // 服务端字段错误同样必须展开折叠区（采样器不在前端校验范围内）
    api.setInput('hpoDevice', '0');
    api.$('hpoDraftDetails').open = false;
    api.window.hpoCreateAndStart();
    await api.drain();
    const queuedCreate = api.pending().some((u) => u === '/api/hpo/studies');
    await api.respond('/api/hpo/studies', 422, {
      error_code: 'INVALID_HPO_FIELD', field: 'sampler', reason_code: 'FIELD_VALUE',
      error: '取值不在允许的选项内，请从界面提供的选项中选择。',
      next_action: '请检查并修正输入后重试。' });
    const serverSampler = read();

    return {
      before: before,
      badImgsz: badImgsz, imgszCalls: imgszCalls,
      badBatch: badBatch, batchCalls: batchCalls,
      badMode: badMode, modeCalls: modeCalls,
      badDevice: badDevice, deviceCalls: deviceCalls,
      queuedCreate: queuedCreate,
      serverSampler: serverSampler,
    };
  },

  /* P1b：训练监控首屏（服务端渲染的“最近有效训练”投影）。 */
  async monitor_first_paint(api) {
    api.fireDomReady();
    await api.settle(pageHandler);
    return { cards: readMonitorCards(api) };
  },

  /* P1b：重连终态事件把结果投影到监控卡片；他 run / 重复 / 乱序事件不得污染。 */
  async monitor_terminal_metrics(api) {
    api.fireDomReady();
    await api.settle(pageHandler);
    const beforeSwitch = readMonitorCards(api);
    api.window.locateTrainingRun(RUN_A);
    await api.drain();
    await api.respondStream('/api/runs/', [
      sse({ event: 'training_log', run_id: RUN_A, event_seq: 1, message: 'epoch 1/2' }),
      sse({ status: 'completed', run_id: RUN_A, event_seq: 2, message: '训练完成',
            result: finalizedResult('train9', 2) }),
      // 另一条 run 的迟到事件：绝不能改变当前卡片
      sse({ status: 'completed', run_id: 'manual:bbbbbbbb-2222-4222-8222-222222222222',
            event_seq: 1, result: finalizedResult('train3', 9) }),
      // 重复/乱序 seq：不得重复处理，也不得回滚已投影的指标
      sse({ status: 'completed', run_id: RUN_A, event_seq: 2,
            result: finalizedResult('train9', 7) }),
      sse({ status: 'completed', run_id: RUN_A, event_seq: 1,
            result: finalizedResult('train9', 4) }),
    ]);
    await api.settle(pageHandler);
    return {
      beforeSwitch: beforeSwitch,
      afterTerminal: readMonitorCards(api),
      logText: api.text('monitorLog'),
    };
  },

  /* P1b：共用投影的取值规则（真实 0 / 缺失 / 报告链接）——使用真实最终化结构。 */
  async monitor_result_projection(api) {
    api.fireDomReady();
    await api.settle(pageHandler);
    const apply = api.window.TrainingMonitor.applyResultToMonitor;
    apply({ run_name: 'train1', params: { epochs: 0 },
            epochs: { configured: 0, completed: 0, best: 0 },
            metrics: { mAP50: 0, mAP50_95: 0, precision: 0, recall: 0 },
            artifacts: { report_path: 'log/train1_report.json' } });
    const zeros = readMonitorCards(api);
    apply({ run_name: 'train2', params: { epochs: 3 },
            epochs: { configured: 3, completed: 3, best: 2 },
            metrics: { mAP50: 0.5 }, artifacts: {} });
    const partial = readMonitorCards(api);
    apply({ run_name: 'train3', params: { epochs: 2 },
            epochs: { configured: 2, completed: 2, best: 2 },
            metrics: { mAP50: 0.12345, mAP50_95: 0.98765,
                       precision: 0.1234, recall: 0.9876 },
            artifacts: { report_path: 'log/train3_report.json' } });
    const rounded = readMonitorCards(api);
    return { zeros: zeros, partial: partial, rounded: rounded };
  },

  /* epochs 卡片的取值契约：结构化对象优先 configured，逐级回退，缺失诚实显示“—”。
     这正是“真实终态事件把 epochs 显示成 —”所对应的行为。 */
  async monitor_epochs_contract(api) {
    api.fireDomReady();
    await api.settle(pageHandler);
    const apply = api.window.TrainingMonitor.applyResultToMonitor;
    const read = () => api.text('monitorEpochs');
    const facts = {};
    // 1. 真实最终化结构：configured 优先（即使 completed/best/params 不同）
    apply({ run_name: 't1', params: { epochs: 9 },
            epochs: { configured: 2, completed: 5, best: 4 } });
    facts.configuredPreferred = read();
    // 2. configured 缺失 → completed
    apply({ run_name: 't2', params: { epochs: 9 },
            epochs: { completed: 5, best: 4 } });
    facts.completedFallback = read();
    // 3. configured/completed 都缺失 → params.epochs
    apply({ run_name: 't3', params: { epochs: 9 }, epochs: { best: 4 } });
    facts.paramsFallback = read();
    // 4. 真实 0 是有效值，不得当成缺失
    apply({ run_name: 't4', params: { epochs: 0 },
            epochs: { configured: 0, completed: 0, best: 0 } });
    facts.realZero = read();
    // 5. 整个 epochs 结构缺失 → 诚实显示“—”，绝不补造
    apply({ run_name: 't5', params: {}, metrics: {} });
    facts.missingStructure = read();
    // 6. 旧标量事件仍然兼容
    apply({ run_name: 't6', epochs: 3 });
    facts.legacyScalar = read();
    // 7. 候选值全部非法 → “—”，不回退成 0
    apply({ run_name: 't7', params: { epochs: 'none' },
            epochs: { configured: 'unknown', completed: null, best: 'x' } });
    facts.allIllegal = read();
    return facts;
  },

  /* P1b：普通训练原始流与重连流必须得到一致的 DOM 结果。 */
  async monitor_stream_parity(api) {
    api.fireDomReady();
    await api.settle(pageHandler);
    const result = finalizedResult('train5', 2,
      { mAP50: 0.1234, mAP50_95: 0.5678, precision: 0.891, recall: 0.234 });
    // A. 重连流（页面刷新 / 从关联结果定位）
    api.window.locateTrainingRun(RUN_A);
    await api.drain();
    await api.respondStream('/api/runs/', [
      sse({ status: 'completed', run_id: RUN_A, event_seq: 1, result: result }),
    ]);
    await api.settle(pageHandler);
    const reconnect = readMonitorCards(api);

    // B. 普通训练原始响应流（同一份 result）
    api.setInput('trainDataYaml', 'E:/data/data.yaml');
    api.setInput('trainModelSelect', MODEL_ID_MANAGED);   // 受控权重标识，不是路径
    api.setInput('trainEpochs', '2');
    api.setInput('trainImgsz', '96');
    api.setInput('trainBatch', '1');
    api.window.startTraining();
    await api.drain();
    await api.respondStream('/api/training/start', [
      sse({ status: 'done', run_id: 'manual:cccccccc-3333-4333-8333-333333333333',
            event_seq: 1, result: result }),
    ]);
    await api.settle(pageHandler);
    return { reconnect: reconnect, legacy: readMonitorCards(api) };
  },

  /* P1 返修：PAUSED 后的“检查并恢复”必须可见且可点击，pending 期间不可重复提交。 */
  async resume_button_state(api) {
    await bootstrap(api);
    // can_resume=false：入口隐藏，不留无意义的禁用按钮
    await selectStudyWithRuns(api, {
      execution_status: 'PAUSED', can_resume: false, terminal_count: 1 }, []);
    const notResumable = {
      visible: api.visible('hpoResumeBtn'),
      disabled: api.$('hpoResumeBtn').disabled,
    };
    // can_resume=true：可见且可用
    await selectStudyWithRuns(api, {
      execution_status: 'PAUSED', control_active: false, can_resume: true,
      terminal_count: 1, budget: 2 }, []);
    const resumable = {
      visible: api.visible('hpoResumeBtn'),
      disabled: api.$('hpoResumeBtn').disabled,
      label: api.$('hpoResumeBtn').textContent,
    };

    const resumeUrls = () => api.requestLog.filter((u) => u.indexOf('/resume') >= 0);
    api.window.hpoResumeStudy();
    await api.drain();
    const firstClick = {
      requests: resumeUrls().length,
      url: resumeUrls()[0] || null,
      // 提交后立即进入 pending：不能重复点击
      disabled: api.$('hpoResumeBtn').disabled,
      label: api.$('hpoResumeBtn').textContent,
      status: api.text('hpoStatusText'),
    };
    api.window.hpoResumeStudy();
    await api.drain();
    const afterSecondClick = resumeUrls().length;

    // 服务端接受后等待轮询收敛为 RUNNING：恢复入口消失，绝不伪造已恢复
    await api.settle((url) => {
      if (url.indexOf('/resume') >= 0) {
        return { status: 202, body: { status: 'accepted' } };
      }
      if (url.indexOf('/studies/' + ID_A) >= 0) {
        return { status: 200, body: statusPayload(ID_A, {
          execution_status: 'RUNNING', control_active: true, can_stop: true,
          can_resume: false }) };
      }
      return defaultHandler(url);
    });
    return {
      notResumable: notResumable,
      resumable: resumable,
      firstClick: firstClick,
      afterSecondClick: afterSecondClick,
      studyId: api.state.studyId,
      running: {
        visible: api.visible('hpoResumeBtn'),
        statusText: api.text('hpoStatusText'),
        stopVisible: api.visible('hpoStopBtn'),
      },
    };
  },

  /* P1 返修：恢复失败或结果未知时，按钮必须重新可操作且错误保持可见。 */
  async resume_failure_reenables(api) {
    await bootstrap(api);
    await selectStudyWithRuns(api, {
      execution_status: 'PAUSED', control_active: false, can_resume: true,
      terminal_count: 1 }, []);
    api.window.hpoResumeStudy();
    await api.drain();
    await api.settle((url) => {
      if (url.indexOf('/resume') >= 0) {
        return { status: 409, body: {
          error_code: 'HPO_EXECUTION_CONFLICT', error: '该研究当前不可恢复。',
          next_action: '请稍后重试。' } };
      }
      return defaultHandler(url);
    });
    const afterServerError = {
      disabled: api.$('hpoResumeBtn').disabled,
      visible: api.visible('hpoResumeBtn'),
      errorHidden: api.$('hpoStudyDetailError').classList.contains('hidden'),
      errorText: api.text('hpoStudyDetailError'),
    };

    // 网络结果未知：同样必须重新可操作，错误替换为未知结果提示
    api.window.hpoResumeStudy();
    await api.drain();
    await api.reject('/resume');
    const afterNetworkError = {
      disabled: api.$('hpoResumeBtn').disabled,
      errorText: api.text('hpoStudyDetailError'),
      resumeRequests: api.requestLog.filter((u) => u.indexOf('/resume') >= 0).length,
    };
    // 操作错误必须留在折叠区之外
    const inDetails = (() => {
      let node = api.$('hpoStudyDetailError');
      while (node) {
        if (node.tagName === 'DETAILS') return true;
        node = node.parentNode;
      }
      return false;
    })();
    return {
      afterServerError: afterServerError,
      afterNetworkError: afterNetworkError,
      errorInsideDetails: inDetails,
    };
  },

  /* 少选择：可靠绑定只留摘要；缺失/不合法才自动展开并说明原因。 */
  async binding_convergence(api) {
    await bootstrap(api);
    const reliable = {
      noticeHidden: api.$('hpoBindingNotice').classList.contains('hidden'),
      modelSelectValue: api.$('hpoModelSelect').value,
      modelSelectVisible: !api.$('hpoModelSelect').classList.contains('hidden'),
      snapshotSelectVisible: !api.$('hpoSnapshotSelect').classList.contains('hidden'),
      draftDetailsOpen: !!api.$('hpoDraftDetails').open,
      createConfirm: api.$('hpoCreateConfirm').textContent,
      datasetSummary: api.text('hpoDatasetSummary'),
      modelSummary: api.text('hpoModelSummary'),
    };
    // 绑定只能来自受控列表：选择即成为提交值（安全 model_id，不是路径），
    // 主摘要只显示模型名称
    api.setInput('hpoModelSelect', MODEL_ID_LEGACY);
    api.$('hpoModelSelect').dispatch('change');
    await api.drain();
    const afterSelect = {
      selectValue: api.$('hpoModelSelect').value,
      draftModel: api.state ? null : null,
      modelSummary: api.text('hpoModelSummary'),
      confirm: api.$('hpoCreateConfirm').textContent,
    };
    return {
      reliable: reliable,
      afterSelect: afterSelect,
      modelPathExists: api.all.filter((e) => e.id === 'hpoModelPath').length,
    };
  },

  /* 绑定缺失/不合法：自动展开必要选择并显示原因，且不自动换数据/权重。 */
  async binding_missing_is_explained(api) {
    const missing = defaultsPayload();
    missing.dataset = { registered: true, display_name: null, snapshot: null,
      reason_code: 'NO_MATCHING_SNAPSHOT', needs_user_confirmation: true };
    missing.model = { model_id: null, name: null, source: null, available: false,
      reason_code: 'MODEL_CONFIG_INVALID' };
    api.setInput('tuningModeSelect', 'hpo');
    api.fireDomReady();
    await api.settle((url) => {
      if (url.indexOf('/api/hpo/defaults') >= 0) return { status: 200, body: missing };
      if (url.indexOf('/api/hpo/snapshots') >= 0) {
        return { status: 200, body: { snapshots: [], count: 0 } };
      }
      return defaultHandler(url);
    });
    return {
      noticeHidden: api.$('hpoBindingNotice').classList.contains('hidden'),
      noticeText: api.$('hpoBindingNotice').textContent,
      modelValue: api.$('hpoModelSelect').value,
      snapshotValue: api.$('hpoSnapshotSelect').value,
      snapshotSelectVisible: !api.$('hpoSnapshotSelect').classList.contains('hidden'),
      modelSelectVisible: !api.$('hpoModelSelect').classList.contains('hidden'),
      mainSummary: api.$('hpoMainSummary').textContent,
    };
  },

  /* 公共控制区位置：DOM 顺序上必须排在 LLM/HPO 可变内容之前；无任务不显示
     停止/恢复/启动按钮。像素几何由 Codex 用真实浏览器验收。 */
  async control_bar_position(api) {
    await bootstrap(api);
    const common = api.$('tuningCommonControls');
    const idx = (el) => api.order.indexOf(el);
    const firstWithClass = (cls) =>
      api.order.filter((e) => e.classList.contains(cls))[0] || null;
    const llmCard = firstWithClass('llm-only');
    const order = {
      beforeModeSelect: idx(common) < idx(api.$('tuningModeSelect')),
      beforeLlmSuggestion: llmCard !== null && idx(common) < idx(llmCard),
      beforeSearchConfig: idx(common) < idx(api.$('hpoSearchConfig')),
      beforeBestArea: idx(common) < idx(api.$('hpoBestArea')),
      beforeDraft: idx(common) < idx(api.$('hpoCreateDraft')),
      beforeProgressCard: idx(common) < idx(api.$('hpoProgressCard')),
      beforeHpoMainSummary: idx(common) < idx(api.$('hpoMainSummary')),
    };
    const buttons = {
      start: api.visible('hpoStartBtn'),
      stop: api.visible('hpoStopBtn'),
      resume: api.visible('hpoResumeBtn'),
    };
    // READY 且无活动控制器：允许显式启动，因此“启动此任务”出现，停止/恢复不出现
    await selectStudyWithRuns(api, { execution_status: 'READY' }, []);
    const afterReady = {
      start: api.visible('hpoStartBtn'),
      stop: api.visible('hpoStopBtn'),
      resume: api.visible('hpoResumeBtn'),
    };
    await selectStudyWithRuns(api, {
      execution_status: 'RUNNING', control_active: true, can_stop: true }, []);
    const running = {
      start: api.visible('hpoStartBtn'),
      stop: api.visible('hpoStopBtn'),
      resume: api.visible('hpoResumeBtn'),
    };
    return { order: order, buttons: buttons, afterReady: afterReady, running: running };
  },

  /* 列表读取失败也不得丢掉已绑定/权威默认的数据与权重。 */
  async binding_survives_a_failed_listing(api) {
    api.setInput('tuningModeSelect', 'hpo');
    api.fireDomReady();
    await api.settle((url) => {
      if (url.indexOf('/api/hpo/defaults') >= 0) return { status: 200, body: defaultsPayload() };
      if (url.indexOf('/api/hpo/snapshots') >= 0) return { status: 500, body: { error: 'x' } };
      if (url.indexOf('/api/models') >= 0) return { status: 500, body: { error: 'x' } };
      return defaultHandler(url);
    });
    return {
      snapshotValue: api.$('hpoSnapshotSelect').value,
      snapshotHint: api.$('hpoSnapshotHint').textContent,
      modelSelectValue: api.$('hpoModelSelect').value,
      modelSummary: api.text('hpoModelSummary'),
      datasetSummary: api.text('hpoDatasetSummary'),
      noticeHidden: api.$('hpoBindingNotice').classList.contains('hidden'),
    };
  },

  /* 错误与 warnings 始终可见：即使折叠、即使轮询成功也不消失。 */
  async errors_survive_collapse_and_poll(api) {
    await bootstrap(api);
    await selectStudyWithRuns(api, { execution_status: 'READY' },
      [], [{ code: 'FORMAL_SOURCE_UNREADABLE', train_name: 'train7' }]);
    const warning = {
      hidden: api.$('hpoFormalRunsWarning').classList.contains('hidden'),
      text: api.$('hpoFormalRunsWarning').textContent,
      bestDetailsOpen: !!api.$('hpoBestDetails').open,
      formalRunsHidden: api.$('hpoFormalRuns').classList.contains('hidden'),
    };
    api.window.hpoStartStudy();
    await api.drain();
    await api.respond('/start', 500, { error_code: 'HPO_EXECUTION_ERROR',
      error: '启动失败：执行器暂不可用。', next_action: '请稍后重试。' });
    const afterFailure = api.text('hpoStudyDetailError');
    // 一次正常轮询不得抹掉用户操作错误
    api.window.hpoRefreshRound(ID_A, true);
    await api.settle(defaultHandler);
    return {
      warning: warning,
      afterFailure: afterFailure,
      detailErrorHidden: api.$('hpoStudyDetailError').classList.contains('hidden'),
      afterPoll: api.text('hpoStudyDetailError'),
    };
  },

  /* 第四轮 Task 2：评价模式进入创建请求；正式训练条件与搜索阶段锁定一致。 */
  async evaluation_mode_and_locked_formal(api) {
    await bootstrap(api);
    const modeSelect = api.$('hpoEvaluationMode');
    // 新建研究选择器只有全面/快速两项（legacy 只能被读取与展示）
    const selectorValues = modeSelect.options.map((o) => o.value);
    // 默认全面模式（服务端权威默认）
    const defaultMode = modeSelect.value;
    api.setInput('hpoEvaluationMode', 'quick');
    api.$('hpoEvaluationMode').dispatch('change');
    await api.drain();
    api.window.hpoCreateAndStart();
    await api.drain();
    const createRequest = api.queued('/api/hpo/studies');
    await api.settle((url) => (url.indexOf('/resume') >= 0 || url.indexOf('/start') >= 0)
      ? { status: 202, body: { started: true } } : defaultHandler(url));
    const quickBody = createRequest ? createRequest.body : null;

    // 已批准切换契约：模型/尺寸/batch/轮数由用户确认；device 仍来自研究。
    await selectStudyWithRuns(api, {
      execution_status: 'COMPLETED', success_count: 2, has_success: true,
      approved_for_formal_training: true, best: bestPayload(ID_A),
      batch: 4, imgsz: 96, device: '0'}, []);
    api.setInput('hpoFormalEpochs', '7');
    api.setInput('hpoFormalImgsz', '128');
    api.setInput('hpoFormalBatch', '8');
    api.setInput('hpoFormalModel', MODEL_ID_MANAGED);
    const formalConfirm = api.$('hpoFormalConfirm');
    if (formalConfirm) formalConfirm.checked = true;
    api.window.hpoStartFormalTraining();
    await api.drain();
    const formalRequest = api.queued('/train-best');
    await api.respond('/train-best', 202, {
      status: 'accepted', run_id: RUN_A, train_name: 'train1', mode: 'formal',
      source: {}, training_config: { epochs: 7, batch: 4, imgsz: 96, device: '0' },
      differences: { epochs: { original: 30, requested: 7 } }, links: {},
      error_code: null, error: null, next_action: null });
    await api.settle(defaultHandler);
    return {
      selectorValues: selectorValues,
      defaultMode: defaultMode,
      quickBody: quickBody,
      formalBody: formalRequest ? formalRequest.body : null,
      formalStatus: api.text('hpoFormalStatus'),
    };
  },

  /* 第四轮 Task 3：进度只来自服务端事实；当前项缺失诚实显示“—”。 */
  async progress_panel(api) {
    await bootstrap(api);
    const read = () => ({
      status: api.text('hpoProgressStatus'),
      counts: api.text('hpoProgressCounts'),
      percent: api.text('hpoProgressPercent'),
      width: api.$('hpoProgressBar').style.width,
      current: api.text('hpoProgressCurrent'),
      tally: api.text('hpoProgressTally'),
      best: api.text('hpoProgressBest'),
      message: api.text('hpoProgressMessage'),
      ranking: api.text('hpoRanking'),
      rankingNote: api.text('hpoRankingNote'),
      visible: api.visible('hpoProgress'),
    });
    await selectStudyWithRuns(api, {
      execution_status: 'RUNNING', control_active: true, can_stop: true,
      budget: 10, terminal_count: 4, success_count: 3, failed_count: 1,
      cancelled_count: 0, interrupted_count: 0, running_count: 1,
      remaining_count: 6, current_trial_number: 5,
      evaluation_mode: 'comprehensive', best: bestPayload(ID_A),
      // 同分排名：诚实说明按编号优先，绝不声称精度更高
      ranking: [{ rank: 1, trial_number: 2, number: 1, value: 0.9, epoch: 5 },
                { rank: 2, trial_number: 1, number: 0, value: 0.9, epoch: 3 }]}, []);
    const running = read();
    await selectStudyWithRuns(api, {
      execution_status: 'PAUSED', can_resume: true, budget: 10,
      terminal_count: 4, success_count: 3, evaluation_mode: 'comprehensive'}, []);
    const paused = read();
    await selectStudyWithRuns(api, {
      execution_status: 'COMPLETED', budget: 10, terminal_count: 10,
      success_count: 9, remaining_count: 0,
      evaluation_mode: 'comprehensive', best: bestPayload(ID_A)}, []);
    const completed = read();
    await selectStudyWithRuns(api, {
      execution_status: 'BLOCKED', budget: 10, terminal_count: 4,
      failed_count: 4, current_trial_number: null,
      evaluation_mode: 'comprehensive'}, []);
    const blocked = read();
    return {
      running: running, paused: paused, completed: completed, blocked: blocked,
      trialsBodyCount: api.all.filter((e) => e.id === 'hpoTrialsBody').length,
      trialTableElements: api.all.filter((e) => e.id === 'hpoTrialsTable').length,
    };
  },

  /* 第四轮 Task 3：HPO 历史记录入口默认收起，展开后可翻页与选择。 */
  async history_toggle(api) {
    await bootstrap(api);
    const initial = {
      sectionVisible: api.visible('hpoHistorySection'),
      toggleVisible: api.visible('hpoHistoryToggle'),
      label: api.$('hpoHistoryToggle').textContent,
    };
    api.window.hpoToggleHistory();
    await api.settle((url) => {
      if (url.indexOf('/api/hpo/studies?') >= 0) {
        return { status: 200, body: { count: 3, offset: 0, limit: 20, studies: [
          { study_id: ID_A, readable: true, transient: false,
            created_at: '2026-09-15T10:00:00Z', sampler: 'tpe', budget: 10,
            execution_status: 'COMPLETED', execution_error_code: null,
            terminal_count: 6, success_count: 5, dataset_name: 'demo',
            evaluation_mode: 'comprehensive' },
          { study_id: ID_B, readable: true, transient: false,
            created_at: '2026-09-14T10:00:00Z', sampler: 'random', budget: 4,
            execution_status: 'COMPLETED', execution_error_code: null,
            terminal_count: 4, success_count: 2, dataset_name: 'legacy-ds',
            evaluation_mode: 'legacy_map50_95' },
          // 旧记录：无法解析数据集名称 → 诚实缺失文案，绝不显示短身份
          { study_id: ID_C, readable: true, transient: false,
            created_at: '2026-09-13T10:00:00Z', sampler: 'tpe', budget: 2,
            execution_status: 'COMPLETED', execution_error_code: null,
            terminal_count: 2, success_count: 1, dataset_name: null,
            evaluation_mode: 'legacy_map50_95' },
          // 损坏记录：可见但不可选，且绝不冒充“数据集不可用”或提供入口
          { study_id: 'hpo_' + 'e'.repeat(32), readable: false, transient: false,
            created_at: null, sampler: null, budget: null,
            execution_status: null, execution_error_code: 'HPO_CORRUPT_STUDY',
            terminal_count: null, success_count: null, dataset_name: null,
            evaluation_mode: null },
        ] } };
      }
      return defaultHandler(url);
    });
    const opened = {
      sectionVisible: api.visible('hpoHistorySection'),
      label: api.$('hpoHistoryToggle').textContent,
      rows: api.$('hpoHistoryList').children.map((c) => c.textContent),
    };
    // 可选择的“查看”按钮只属于可读记录：损坏记录行没有任何入口
    // （必须在选择之前读取：选择会重新渲染列表，children 是活动数组）
    const listRows = api.$('hpoHistoryList').children.slice();
    const selectableRows = listRows
      .map((child, idx) => ({ idx: idx, buttons: collectButtons(child).length }))
      .filter((r) => r.buttons > 0)
      .map((r) => r.idx);
    const lastRowHasButton = collectButtons(listRows[listRows.length - 1]).length;
    const target = collectButtons(api.$('hpoHistoryList'))[0];
    target.dispatch('click');
    await api.settle(defaultHandler);
    const afterSelect = { studyId: api.state.studyId };
    api.window.hpoToggleHistory();
    const collapsed = { sectionVisible: api.visible('hpoHistorySection') };
    return {
      initial: initial, opened: opened, afterSelect: afterSelect,
      collapsed: collapsed,
      selectableRows: selectableRows,
      lastRowHasButton: lastRowHasButton,
      pageButtons: ['hpoStudyPagePrev', 'hpoStudyPageNext']
        .map((id) => api.all.filter((e) => e.id === id).length),
    };
  },

  /* 最终返修 Task 3：结果操作区只在真正完成后出现（不是只禁用），
     且主界面不再有冗长的技术解释。 */
  async best_result_actions(api) {
    await bootstrap(api);
    const read = () => ({
      region: api.visible('hpoResultActions'),
      openFolder: api.$('hpoOpenResultFolder').disabled,
      download: api.$('hpoDownloadBest').disabled,
      hint: api.text('hpoBestArtifactHint'),
      hintVisible: api.visible('hpoBestArtifactHint'),
      text: api.$('hpoBestArea').textContent,
      labels: collectButtons(api.$('hpoBestArea')).map((b) => b.textContent),
    });
    // RUNNING：仍有阶段性 best，但研究未完成 → 整个操作区不可见
    await selectStudyWithRuns(api, {
      execution_status: 'RUNNING', control_active: true, can_stop: true,
      success_count: 1, has_success: true,
      approved_for_formal_training: false, best: bestPayload(ID_A),
      ranking: [{ rank: 1, trial_number: 2, number: 1, value: 0.9, epoch: 5 }]}, []);
    const staged = read();
    // PAUSED：可恢复但未完成 → 不可见
    await selectStudyWithRuns(api, {
      execution_status: 'PAUSED', can_resume: true, success_count: 1,
      has_success: true, approved_for_formal_training: false,
      best: bestPayload(ID_A)}, []);
    const paused = read();
    // FAILED/BLOCKED：有历史成功结果也不算完成 → 不可见
    await selectStudyWithRuns(api, {
      execution_status: 'BLOCKED', success_count: 1, has_success: true,
      approved_for_formal_training: false, best: bestPayload(ID_A)}, []);
    const failed = read();
    // 已完成但没有 rank-1 成功试验 → 不可见
    await selectStudyWithRuns(api, {
      execution_status: 'COMPLETED', success_count: 0, has_success: false,
      approved_for_formal_training: false, best: null}, []);
    const noBest = read();

    await selectStudyWithRuns(api, {
      execution_status: 'COMPLETED', success_count: 2, has_success: true,
      approved_for_formal_training: true, best: bestPayload(ID_A)}, []);
    const approved = read();
    // 下载只提交研究/试验/白名单产物名身份，绝不提交路径
    api.window.hpoDownloadBestPt();
    const downloadUrl = api.downloads[api.downloads.length - 1] || null;

    // best.pt 缺失：仍可打开结果文件夹，但下载入口禁用且安全 warning 可见
    const missing = bestPayload(ID_A);
    missing.artifacts = { best_pt_available: false, last_pt_available: true };
    await selectStudyWithRuns(api, {
      execution_status: 'COMPLETED', success_count: 2, has_success: true,
      approved_for_formal_training: true, best: missing}, []);
    const noBestPt = read();
    return {
      staged: staged,
      paused: paused,
      failed: failed,
      noBest: noBest,
      approved: approved,
      noBestPt: noBestPt,
      downloadUrl: downloadUrl,
      downloads: api.downloads.length,
      resultActionsCount: api.all.filter((e) => e.id === 'hpoResultActions').length,
    };
  },

  /* 第四轮 Task 3：HPO 模式隐藏训练分析目录输入，其它模式保持原功能。 */
  async training_analysis_card_visibility(api) {
    const display = () => {
      let node = api.$('trainingPathInput');
      while (node && !(node.classList && node.classList.contains('card'))) {
        node = node.parentNode;
      }
      return node ? node.style.display : null;
    };
    api.setInput('tuningModeSelect', 'hpo');
    api.fireDomReady();
    await api.settle(defaultHandler);
    const hpo = { inputDisplay: display(), mode: api.$('tuningModeSelect').value };
    api.window.onTuningModeChange('dry_run');
    const other = { inputDisplay: display() };
    api.window.onTuningModeChange('hpo');
    const backToHpo = { inputDisplay: display() };
    return { hpo: hpo, other: other, backToHpo: backToHpo };
  },

  /* 最终返修 Task 1：HPO 模式只显示 HPO 内容。
     非 HPO 区块（训练总结 / LLM 分析卡 / 视觉分析卡 / 逐项“调优历史” /
     训练目录输入）必须整体不可见，而不是只折叠；切回其它模式后恢复。 */
  async hpo_mode_isolation(api) {
    // 文本定位：取包含该文本的最内层元素，再沿真实祖先链判断是否可见
    function probe(text) {
      let found = null;
      for (const el of api.all) {
        const t = el.textContent;
        if (t && t.indexOf(text) >= 0 &&
            (!found || t.length < found.textContent.length)) {
          found = el;
        }
      }
      if (!found) return { found: false, visible: false };
      let node = found;
      while (node) {
        if (node.classList && node.classList.contains('hidden')) {
          return { found: true, visible: false };
        }
        if (node.style && node.style.display === 'none') {
          return { found: true, visible: false };
        }
        node = node.parentNode;
      }
      return { found: true, visible: true };
    }
    const read = () => ({
      trainingSummary: probe('Training Summary'),
      llmAnalysis: probe('LLM Analysis Report'),
      visionAnalysis: probe('Vision Analysis'),
      tuningHistory: probe('Tuning History'),
      trainingAnalysisInput: probe('Enter the path to a YOLO train directory'),
      historyToggle: api.visible('hpoHistoryToggle'),
      historySection: api.visible('hpoHistorySection'),
      historyRows: api.$('hpoHistoryList').children.map((c) => c.textContent),
    });
    api.setInput('tuningModeSelect', 'hpo');
    api.fireDomReady();
    await api.settle(defaultHandler);
    const hpo = read();
    api.window.hpoToggleHistory();
    await api.settle((url) => {
      if (url.indexOf('/api/hpo/studies?') >= 0) {
        return { status: 200, body: { count: 1, offset: 0, limit: 20, studies: [
          { study_id: ID_A, readable: true, transient: false,
            created_at: '2026-09-15T10:00:00Z', sampler: 'tpe', budget: 2,
            execution_status: 'COMPLETED', execution_error_code: null,
            terminal_count: 1, success_count: 1, dataset_name: 'real-ds',
            evaluation_mode: 'comprehensive' },
        ] } };
      }
      return defaultHandler(url);
    });
    const historyOpen = read();
    api.window.onTuningModeChange('full');
    const full = read();
    api.window.onTuningModeChange('hpo');
    await api.settle(defaultHandler);
    const backToHpo = read();
    return { hpo: hpo, historyOpen: historyOpen, full: full, backToHpo: backToHpo };
  },

  /* F1.1-A 最终返修 Task 2：HPO 模式必须整体隐藏 LLM 调优区域。
     调优进度卡（五阶段 / LLM 日志 / 最佳迭代）此前只由 hidden 类控制：LLM 调优跑过
     一次之后切到 HPO，它整块仍留在页面上。这里断言它在 HPO 模式下整体不可见、
     切回其它模式能恢复，且公共正式训练监控没有被误伤（同一组唯一 ID、仍归 HPO 宿主）。 */
  async llm_regions_hidden_in_hpo_mode(api) {
    // 可见性按真实祖先链判断：任一父级的 class/style 都会隐藏子元素
    function visible(elId) {
      let node = api.$(elId);
      if (!node) return false;
      while (node) {
        if (node.classList && node.classList.contains('hidden')) return false;
        if (node.style && node.style.display === 'none') return false;
        node = node.parentNode;
      }
      return true;
    }
    const read = () => ({
      tuningProgress: visible('tuningProgress'),
      pipeline: visible('pipelineIndicator'),
      tuningLog: visible('tuningLog'),
      tuningFullLog: visible('tuningFullLog'),
      bestResult: visible('bestResult'),
      hpoCreateDraft: visible('hpoCreateDraft'),
      hpoProgressCard: visible('hpoProgressCard'),
      hpoSearchConfig: visible('hpoSearchConfig'),
      hpoBestArea: visible('hpoBestArea'),
      monitorVisible: visible('sharedMonitorBlock') && visible('monitorEpochs'),
      monitorHost: api.$('sharedMonitorBlock')
        ? api.$('sharedMonitorBlock').parentNode.id : null,
    });
    const leaveLlmTrace = () => {
      const progress = api.$('tuningProgress');
      progress.classList.remove('hidden');
      progress.style.display = '';
      api.$('bestResult').classList.remove('hidden');
      api.$('tuningLog').textContent = '大模型调优日志：epoch 1/1';
      api.$('tuningFullLog').textContent = '大模型调优完整日志';
      api.$('bestResultContent').textContent = '最佳迭代 #1（mAP50 0.9000）';
    };

    // (1) 刷新后直接以 HPO 初始化：DOM 里带着上一次 LLM 调优留下的可见残留
    leaveLlmTrace();
    api.setInput('tuningModeSelect', 'hpo');
    api.fireDomReady();
    await api.settle(pageHandler);
    const afterRefresh = read();

    // (2) 选中一个研究：HPO 进度卡按权威事实出现（不是“无任务”空态）
    await selectStudyWithRuns(api, {
      execution_status: 'RUNNING', control_active: true, can_stop: true }, []);
    const hpoWithStudy = read();

    // (3) 切到 full：LLM 区域恢复显示（上一次 LLM 运行的进度/日志/最佳迭代仍在）
    api.window.onTuningModeChange('full');
    leaveLlmTrace();
    const inFullMode = read();

    // (4) 切回 HPO：LLM 区域必须立即整体隐藏，HPO 创建/进度/搜索/最佳区域可见
    api.window.onTuningModeChange('hpo');
    await api.settle(defaultHandler);
    const inHpoMode = read();

    // (5) 再切回 full：原有 LLM 状态恢复显示，HPO 专属区域隐藏
    api.window.onTuningModeChange('full');
    const backToFull = read();

    return {
      afterRefresh: afterRefresh,
      hpoWithStudy: hpoWithStudy,
      inFullMode: inFullMode,
      inHpoMode: inHpoMode,
      backToFull: backToFull,
      // 公共监控与 LLM 调优区域各自唯一，移动绝不复制节点
      monitorIdCounts: ['sharedMonitorBlock', 'monitorEpochs', 'monitorMap50',
                        'monitorMap5095', 'monitorPR', 'monitorLog']
        .map((id) => api.all.filter((e) => e.id === id).length),
      llmIdCounts: ['tuningProgress', 'bestResult', 'tuningLog']
        .map((id) => api.all.filter((e) => e.id === id).length),
      monitorHostAfterHpo: inHpoMode.monitorHost,
    };
  },

  /* 第四轮 Task 5：HPO 正式训练的 202 自动选中同一 runtime run 并订阅监控。 */
  async formal_monitor_reuse(api) {
    api.setInput('tuningModeSelect', 'hpo');
    api.fireDomReady();
    await api.settle(pageHandler);
    await bootstrap(api);
    let formalResolve = null;
    const realFetch = api.window.fetch;
    api.window.fetch = function (url, opts) {
      const u = String(url);
      if (u.indexOf('/train-best') >= 0) {
        return new Promise(function (resolve) { formalResolve = resolve; });
      }
      return realFetch(url, opts);
    };
    await selectStudyWithRuns(api, {
      execution_status: 'COMPLETED', success_count: 2, has_success: true,
      approved_for_formal_training: true, best: bestPayload(ID_A)}, []);
    const hostBefore = api.$('sharedMonitorBlock').parentNode.id;
    api.window.hpoStartFormalTraining();
    await api.drain();
    formalResolve({ ok: true, status: 202, json: () => Promise.resolve({
      status: 'accepted', run_id: RUN_A, train_name: 'train1', mode: 'formal',
      source: {}, training_config: { epochs: 2, batch: 1, imgsz: 96, device: '0' },
      differences: { epochs: { original: 30, requested: 2 } }, links: {},
      error_code: null, error: null, next_action: null }) });
    await api.drain();
    const hostAfter = api.$('sharedMonitorBlock').parentNode.id;
    // 运行身份在 URL 里被 encodeURIComponent 编码（manual%3A…），按前缀判定
    const subscribed = api.pending().some((u) => u.indexOf('/api/runs/') >= 0)
      && api.requestLog.some((u) => u.indexOf('/api/runs/') >= 0
        && u.indexOf('aaaaaaaa-1111-4111-8111') >= 0);
    // 另一条 run 的迟到事件与重复事件都不得污染当前卡片
    await api.respondStream('/api/runs/', [
      sse({ status: 'completed', run_id: RUN_A, event_seq: 1,
            result: finalizedResult('train1', 2) }),
      sse({ status: 'completed',
            run_id: 'manual:bbbbbbbb-2222-4222-8222-222222222222', event_seq: 1,
            result: finalizedResult('train9', 9) }),
      sse({ status: 'completed', run_id: RUN_A, event_seq: 1,
            result: finalizedResult('train1', 7) }),
    ]);
    await api.settle(pageHandler);
    return {
      hostBefore: hostBefore,
      hostAfter: hostAfter,
      subscribed: subscribed,
      cards: readMonitorCards(api),
      monitorIdCounts: ['monitorEpochs', 'monitorMap50', 'monitorMap5095',
                        'monitorPR', 'monitorLog']
        .map((id) => api.all.filter((e) => e.id === id).length),
      monitorInsideFormalHost: (function () {
        let node = api.$('sharedMonitorBlock');
        while (node) {
          if (node.id === 'hpoFormalMonitorHost') return true;
          node = node.parentNode;
        }
        return false;
      })(),
      formalStatus: api.text('hpoFormalStatus'),
    };
  },

  /* 最终返修 Task 4：HPO 正式训练监控必须归属于当前 study/runtime。
     进入 HPO 或切换研究时收敛所有权；有关联正式训练时只认权威投影里的
     合法 runtime 身份并恢复其状态/日志/终态指标；离开 HPO 恢复原投影。 */
  async hpo_monitor_ownership(api) {
    const RUN_C = 'manual:cccccccc-3333-4333-8333-333333333333';
    const OTHER_RUN = 'manual:bbbbbbbb-2222-4222-8222-222222222222';
    // 首屏：全局最近有效训练 run A 已投影到公共监控
    api.fireDomReady();
    await api.settle(pageHandler);
    const firstPaint = {
      cards: readMonitorCards(api),
      log: api.text('monitorLog'),
    };

    // 进入 HPO：立即收敛监控所有权（不保留全局最近运行）
    api.setInput('tuningModeSelect', 'hpo');
    api.window.onTuningModeChange('hpo');
    await api.settle(defaultHandler);
    const hpoEntry = { cards: readMonitorCards(api), log: api.text('monitorLog') };

    // study B：没有关联正式训练 → 保持空状态
    api.window.hpoSelectStudy(ID_A);
    await api.settle(defaultHandler);
    const studyB = { cards: readMonitorCards(api), log: api.text('monitorLog') };

    // study C：有已完成且可恢复的关联正式运行 C1
    api.window.hpoSelectStudy(ID_B);
    await api.drain();
    await api.respond('/studies/' + ID_B, 200, statusPayload(ID_B, {
      execution_status: 'COMPLETED', success_count: 1, has_success: true,
      approved_for_formal_training: true, best: bestPayload(ID_B),
      batch: 1, imgsz: 96, device: '0' }));
    await api.drain();
    await api.respond('/formal-runs', 200, {
      study_id: ID_B, count: 1, truncated: false, warnings: [],
      runs: [{
        train_name: 'train5', runtime_run_id: RUN_C,
        runtime_identity_missing: false, history_run_id: 'manual:train5',
        experiment_run_id: RUN_C, experiment_identity_reason: null,
        status: 'completed', result_available: true,
        metrics: { mAP50: 0.71, mAP50_95: 0.44, precision: 0.62, recall: 0.55 },
        epochs: { configured: 2, completed: 2, best: 2 },
        best_pt_available: true, source_trial_number: 1,
        training_config: { epochs: 2, batch: 1, imgsz: 96, device: '0' },
      }] });
    await api.drain();
    const subscribed = api.requestLog.some((u) => u.indexOf('/api/runs/') >= 0
      && u.indexOf('cccccccc-3333-4333-8333') >= 0);
    await api.respondStream('/api/runs/', [
      sse({ event: 'training_log', run_id: RUN_C, event_seq: 1, message: 'epoch 1/2' }),
      sse({ event: 'training_log', run_id: RUN_C, event_seq: 2, message: 'epoch 2/2' }),
      // 其它 run 的终态事件：绝不改变当前卡片
      sse({ status: 'completed', run_id: OTHER_RUN, event_seq: 1,
            result: finalizedResult('train9', 9) }),
    ]);
    await api.settle(defaultHandler);
    const studyC = { cards: readMonitorCards(api), log: api.text('monitorLog') };

    // 从 C 切回 B（无关联正式训练）：立即清空并收敛，C 的订阅被断开
    api.window.hpoSelectStudy(ID_A);
    await api.settle(defaultHandler);
    const backToB = {
      cards: readMonitorCards(api),
      log: api.text('monitorLog'),
      pendingRunStreams: api.pending().filter((u) => u.indexOf('/api/runs/') >= 0).length,
    };

    // 离开 HPO：其它三模式恢复进入前的公共监控投影
    api.window.onTuningModeChange('full');
    const leftHpo = { cards: readMonitorCards(api), log: api.text('monitorLog') };

    return {
      firstPaint: firstPaint,
      hpoEntry: hpoEntry,
      studyB: studyB,
      subscribed: subscribed,
      studyC: studyC,
      backToB: backToB,
      leftHpo: leftHpo,
      monitorRunId: api.state.monitorRunId,
      monitorIdCounts: ['monitorEpochs', 'monitorMap50', 'monitorMap5095',
                        'monitorPR', 'monitorLog']
        .map((id) => api.all.filter((e) => e.id === id).length),
    };
  },

  /* 第二轮返修 Task 1+2：公共监控以**完整状态**为单位被 HPO 接管、清空与恢复。
     首屏是运行中的普通训练 A（指标 / 状态徽章 / 提示 / 停止按钮 / 报告链接 /
     两套日志）；进入 HPO 并选择没有关联正式训练的研究后，上述每一项都必须收敛
     为空状态；绑定正式运行 B1 后状态、日志、指标只属于 B1；切换研究后 B1 的迟到
     终态无权更新任何字段；离开 HPO 完整恢复 A；第二次进出 HPO 必须恢复“新的 B”
     而不是第一次的旧快照 A。 */
  async hpo_monitor_full_state(api) {
    const RUN_A = 'manual:aaaaaaaa-1111-4111-8111-111111111111';
    const RUN_B = 'manual:bbbbbbbb-2222-4222-8222-222222222222';
    const RUN_B1 = 'manual:dddddddd-4444-4444-8444-444444444444';
    // 全局最近有效训练（普通训练/LLM 调参的事实来源）
    const GLOBAL = { status: 'completed', running: false, run_id: RUN_A,
                     updated_at: '2026-09-15T09:00:00Z' };
    const handler = (url) => {
      if (url.indexOf('/api/training/running') >= 0) return { status: 200, body: GLOBAL };
      return pageHandler(url);
    };
    const read = () => ({
      cards: readMonitorCards(api),
      badge: { text: api.text('statusBadge'), cls: api.$('statusBadge').className },
      note: { text: api.text('runStateNote'),
              display: api.$('runStateNote').style.display },
      stopDisplay: api.$('stopTrainingBtn').style.display,
      log: api.text('monitorLog'),
      fullLog: api.text('monitorFullLog'),
    });
    const monitorIdCounts = () => ['monitorEpochs', 'monitorMap50', 'monitorMap5095',
                                   'monitorPR', 'monitorLog', 'monitorFullLog']
      .map((id) => api.all.filter((e) => e.id === id).length);

    // 首屏：普通训练 A 由真实的断线重连流投影（指标、两套日志、报告链接）
    api.fireDomReady();
    await api.settle(handler);
    api.window.locateTrainingRun(RUN_A);
    await api.drain();
    await api.respondStream('/api/runs/', [
      sse({ event: 'training_log', run_id: RUN_A, event_seq: 1, message: 'epoch 1/2' }),
      sse({ event: 'training_log', run_id: RUN_A, event_seq: 2,
            message: 'epoch 2/2', detail: 'A full detail line' }),
      sse({ status: 'completed', run_id: RUN_A, event_seq: 3,
            result: finalizedResult('train9', 7, { mAP50: 0.31, mAP50_95: 0.11,
                                                   precision: 0.4, recall: 0.5 }) }),
    ]);
    await api.settle(handler);
    // 普通训练 A 仍在进行：徽章与停止按钮按权威运行状态显示
    GLOBAL.status = 'running';
    GLOBAL.running = true;
    api.window.refreshRunState();
    await api.settle(handler);
    const beforeHpo = read();

    // 进入 HPO：以完整状态为单位接管
    api.setInput('tuningModeSelect', 'hpo');
    api.window.onTuningModeChange('hpo');
    await api.settle(handler);
    const hpoEntry = read();

    // 选择一个没有关联正式训练的研究：绝不能留下 A 的任何字段
    api.window.hpoSelectStudy(ID_A);
    await api.settle(handler);
    const emptyStudy = read();
    emptyStudy.pendingRunStreams =
      api.pending().filter((u) => u.indexOf('/api/runs/') >= 0).length;

    // 换到绑定正式运行 B1 的研究（B1 仍在运行）
    api.window.hpoSelectStudy(ID_B);
    await api.drain();
    await api.respond('/studies/' + ID_B, 200, statusPayload(ID_B, {
      execution_status: 'COMPLETED', success_count: 1, has_success: true,
      approved_for_formal_training: true, best: bestPayload(ID_B),
      batch: 1, imgsz: 96, device: '0' }));
    await api.drain();
    await api.respond('/formal-runs', 200, {
      study_id: ID_B, count: 1, truncated: false, warnings: [],
      runs: [{ train_name: 'train5', runtime_run_id: RUN_B1,
        runtime_identity_missing: false, history_run_id: 'manual:train5',
        experiment_run_id: RUN_B1, experiment_identity_reason: null,
        status: 'running', result_available: false, metrics: {},
        best_pt_available: false, source_trial_number: 1,
        training_config: { epochs: 2, batch: 1, imgsz: 96, device: '0' } }] });
    await api.drain();
    // 该 run 的流由测试自己驱动：它必须在切换研究之后仍然“在途”
    const stream = api.respondStreamHold('/api/runs/');
    const b1Bound = read();
    await stream.push(sse({ event: 'training_log', run_id: RUN_B1, event_seq: 1,
                            message: 'B1 epoch 1/2' }));
    // 日志按批渲染（浏览器里由 setTimeout 触发）：这里显式让定时器到期
    await api.flushTimeouts();
    const b1Log = api.text('monitorLog');
    // 第二批日志仍缓冲在旧订阅的渲染器里（浏览器里尚未到期），
    // 它同时也是“旧订阅收尾不得写入当前日志”的探针
    await stream.push(sse({ event: 'training_log', run_id: RUN_B1, event_seq: 2,
                            message: 'B1 epoch 2/2' }));
    // B1 的终态事件：此时全局最近运行仍是 A，徽章必须是 B1 自己的终态
    await stream.push(sse({ status: 'failed', run_id: RUN_B1, event_seq: 3,
                            message: 'B1 训练失败' }));
    await api.settle(handler);
    const b1Terminal = read();

    // 切换到另一个研究（无关联正式训练）：B1 的订阅被断开
    api.window.hpoSelectStudy(ID_C);
    await api.settle(handler);
    const switched = read();
    // B1 的迟到终态（旧订阅仍在途）：不得更新任何监控字段
    await stream.push(sse({ status: 'completed', run_id: RUN_B1, event_seq: 4,
                            message: 'B1 迟到终态',
                            result: finalizedResult('train5', 9, { mAP50: 0.99 }) }));
    await api.settle(handler);
    const afterLateB1 = read();
    // 旧订阅在切换之后才结束：它的收尾也不得把缓冲行写进当前监控日志
    await stream.end();
    await api.settle(handler);
    await api.flushTimeouts();
    const afterStaleEnd = read();

    // 离开 HPO：完整恢复进入前的 A
    api.window.onTuningModeChange('full');
    await api.settle(handler);
    const leftHpo = read();

    // 此后普通监控形成新的事实 B：第二次进入 HPO 必须重新捕获基线
    GLOBAL.status = 'completed';
    GLOBAL.running = false;
    GLOBAL.run_id = RUN_B;
    api.window.locateTrainingRun(RUN_B);
    await api.drain();
    await api.respondStream('/api/runs/', [
      sse({ event: 'training_log', run_id: RUN_B, event_seq: 1, message: 'B epoch 1/30' }),
      sse({ event: 'training_log', run_id: RUN_B, event_seq: 2,
            message: 'B epoch 2/30', detail: 'B full detail line' }),
    ]);
    await api.settle(handler);
    api.window.renderRunState({ status: 'completed', running: false });
    api.window.TrainingMonitor.applyResultToMonitor(
      finalizedResult('train3', 30, { mAP50: 0.5, mAP50_95: 0.4,
                                      precision: 0.6, recall: 0.7 }));
    const beforeHpo2 = read();

    // 第二次进入 HPO，并在 HPO 内连续切换两个研究
    api.window.onTuningModeChange('hpo');
    await api.settle(handler);
    api.window.hpoSelectStudy(ID_A);
    await api.settle(handler);
    api.window.hpoSelectStudy(ID_C);
    await api.settle(handler);
    // 离开 HPO：必须恢复 B，而不是 HPO 空状态或第一次的旧快照 A
    api.window.onTuningModeChange('full');
    await api.settle(handler);
    const leftHpo2 = read();

    return {
      beforeHpo: beforeHpo,
      hpoEntry: hpoEntry,
      emptyStudy: emptyStudy,
      b1Bound: b1Bound,
      b1Log: b1Log,
      b1Terminal: b1Terminal,
      switched: switched,
      afterLateB1: afterLateB1,
      afterStaleEnd: afterStaleEnd,
      leftHpo: leftHpo,
      beforeHpo2: beforeHpo2,
      leftHpo2: leftHpo2,
      monitorIdCounts: monitorIdCounts(),
    };
  },

  /* 第三轮 P1：同一 runtime_run_id 的**权威状态与结果**必须随每次
     /formal-runs 响应收敛，绝不被“监控身份未变化”的提前返回吞掉。
     身份只决定是否重新订阅/清空；同一身份的状态变化只刷新事实与结果投影。 */
  async hpo_formal_monitor_convergence(api) {
    const RUN_A = 'manual:aaaaaaaa-1111-4111-8111-111111111111';
    const RUN_B = 'manual:bbbbbbbb-2222-4222-8222-222222222222';
    const RUN_C = 'manual:cccccccc-3333-4333-8333-333333333333';
    const NEW_RUN_A = 'aaaaaaaa-1111-4111-8111-111111111111';
    const NEW_RUN_B = 'bbbbbbbb-2222-4222-8222-222222222222';
    const NEW_RUN_C = 'cccccccc-3333-4333-8333-333333333333';

    function formalRun(name, runId, status, overrides) {
      const base = {
        train_name: name, runtime_run_id: runId, runtime_identity_missing: false,
        history_run_id: 'manual:' + name, experiment_run_id: runId,
        experiment_identity_reason: null, status: status,
        result_available: status === 'completed', metrics: {}, epochs: null,
        best_pt_available: status === 'completed', source_trial_number: 1,
        training_config: { epochs: 2, batch: 1, imgsz: 96, device: '0' },
      };
      return Object.assign(base, overrides || {});
    }
    function runsPayload(runs) {
      return { study_id: ID_A, count: runs.length, truncated: false,
               warnings: [], runs: runs };
    }
    const runA1 = formalRun('train1', RUN_A, 'completed', {
      metrics: { mAP50: 0.7, mAP50_95: 0.4, precision: 0.6, recall: 0.5 },
      epochs: { configured: 2, completed: 2, best: 2 } });
    const runBRunning = formalRun('train2', RUN_B, 'running');
    const runBCompleted = formalRun('train2', RUN_B, 'completed', {
      result_available: true,
      metrics: { mAP50: 0.66, mAP50_95: 0.33, precision: 0.51, recall: 0.42 },
      epochs: { configured: 5, completed: 5, best: 4 } });
    // 订阅次数按 URL 里的完整 UUID 统计（路径参数被 encodeURIComponent 编码）
    const subscriptions = (uuid) =>
      api.requestLog.filter((u) => u.indexOf('/api/runs/') >= 0 && u.indexOf(uuid) >= 0).length;
    const read = () => ({
      badge: { text: api.text('statusBadge'), cls: api.$('statusBadge').className },
      cards: readMonitorCards(api),
      log: api.text('monitorLog'),
      fullLog: api.text('monitorFullLog'),
      stopDisplay: api.$('stopTrainingBtn').style.display,
      monitorRunId: api.state.monitorRunId,
      streamsA: subscriptions(NEW_RUN_A),
      streamsB: subscriptions(NEW_RUN_B),
      streamsC: subscriptions(NEW_RUN_C),
    });

    const studyStatus = statusPayload(ID_A, {
      execution_status: 'COMPLETED', success_count: 2, has_success: true,
      approved_for_formal_training: true, best: bestPayload(ID_A),
      batch: 1, imgsz: 96, device: '0' });
    // 一次真实的轮询回合：状态与关联结果都来自服务端权威投影
    // （浏览器里由 2s 定时器触发，这里由测试决定何时发生）
    async function pollRound(runs) {
      api.window.hpoRefreshRound(ID_A, true);
      await api.settle((url) => {
        if (url.indexOf('/formal-runs') >= 0) {
          return { status: 200, body: runsPayload(runs) };
        }
        if (url.indexOf('/studies/' + ID_A) >= 0) {
          return { status: 200, body: studyStatus };
        }
        return pageHandler(url);
      });
    }

    api.setInput('tuningModeSelect', 'hpo');
    api.fireDomReady();
    await api.settle(pageHandler);

    // 研究 A：已完成正式运行 A1 已绑定到公共监控（徽章/指标/日志都属于 A1）
    api.window.hpoSelectStudy(ID_A);
    await api.drain();
    await api.respond('/studies/' + ID_A, 200, studyStatus);
    await api.drain();
    await api.respond('/formal-runs', 200, runsPayload([runA1]));
    await api.drain();
    const staleStream = api.respondStreamHold('/api/runs/');
    await staleStream.push(sse({ event: 'training_log', run_id: RUN_A, event_seq: 1,
                                 message: 'A1 epoch 1/2' }));
    await api.flushTimeouts();
    const beforeSubmit = read();

    // 提交新的正式训练 B：202 之后、任何流事件到达之前就必须收敛到 B
    api.setInput('hpoFormalEpochs', '5');
    api.window.hpoStartFormalTraining();
    await api.drain();
    await api.respond('/train-best', 202, {
      status: 'accepted', run_id: RUN_B, train_name: 'train2', mode: 'formal',
      source: {}, training_config: { epochs: 5, batch: 1, imgsz: 96, device: '0' },
      differences: {}, links: {}, error_code: null, error: null, next_action: null });
    await api.drain();
    const accepted = read();

    // B 自己的流：先给一条日志，用于验证同一身份的状态刷新不清空日志
    const streamB = api.respondStreamHold('/api/runs/');
    await streamB.push(sse({ event: 'training_log', run_id: RUN_B, event_seq: 1,
                             message: 'B epoch 1/5' }));
    await api.flushTimeouts();
    const bLogBeforePoll = api.text('monitorLog');

    // 同一身份的权威状态刷新：running/result_available=false
    await pollRound([runBRunning, runA1]);
    const bRunning = read();

    // 同一身份由 running 收敛为 completed + 最终结果
    await pollRound([runBCompleted, runA1]);
    const bCompleted = read();

    // 完全重复的轮询必须幂等：不重复订阅、不重置日志、不重复投影
    await pollRound([runBCompleted, runA1]);
    const repeated = read();

    // 上一订阅（A1）的迟到事件：不得更新任何监控字段
    await staleStream.push(sse({ status: 'completed', run_id: RUN_A, event_seq: 2,
                                 message: 'A1 迟到终态',
                                 result: finalizedResult('train1', 9, { mAP50: 0.99 }) }));
    await api.settle(pageHandler);
    const afterLateA = read();

    // 切换到绑定另一正式运行 C 的研究：B 被清空、B 的订阅失效、只订阅 C
    api.window.hpoSelectStudy(ID_B);
    await api.drain();
    await api.respond('/studies/' + ID_B, 200, statusPayload(ID_B));
    await api.drain();
    await api.respond('/formal-runs', 200, {
      study_id: ID_B, count: 1, truncated: false, warnings: [],
      runs: [formalRun('train7', RUN_C, 'running')] });
    await api.drain();
    const switchedToC = read();
    // B 的迟到终态（旧订阅仍在途）：不得更新任何监控字段
    await streamB.push(sse({ status: 'completed', run_id: RUN_B, event_seq: 9,
                             message: 'B 迟到终态',
                             result: finalizedResult('train2', 9, { mAP50: 0.99 }) }));
    await api.settle(pageHandler);
    const afterLateB = read();

    return {
      beforeSubmit: beforeSubmit,
      accepted: accepted,
      bLogBeforePoll: bLogBeforePoll,
      bRunning: bRunning,
      bCompleted: bCompleted,
      repeated: repeated,
      afterLateA: afterLateA,
      switchedToC: switchedToC,
      afterLateB: afterLateB,
    };
  },

  /* 第三轮 P1：同一 runtime_run_id 由 running → failed 也必须收敛为终态，
     不重新订阅、不清空该 run 已有的日志。 */
  async hpo_formal_monitor_failure(api) {
    const RUN_B = 'manual:bbbbbbbb-2222-4222-8222-222222222222';
    const uuid = 'bbbbbbbb-2222-4222-8222-222222222222';
    const subscriptions = () =>
      api.requestLog.filter((u) => u.indexOf('/api/runs/') >= 0 && u.indexOf(uuid) >= 0).length;
    const read = () => ({
      badge: { text: api.text('statusBadge'), cls: api.$('statusBadge').className },
      cards: readMonitorCards(api),
      log: api.text('monitorLog'),
      stopDisplay: api.$('stopTrainingBtn').style.display,
      monitorRunId: api.state.monitorRunId,
      streams: subscriptions(),
    });

    api.setInput('tuningModeSelect', 'hpo');
    api.fireDomReady();
    await api.settle(pageHandler);
    api.window.hpoSelectStudy(ID_A);
    await api.drain();
    await api.respond('/studies/' + ID_A, 200, statusPayload(ID_A, {
      execution_status: 'COMPLETED', success_count: 2, has_success: true,
      approved_for_formal_training: true, best: bestPayload(ID_A),
      batch: 1, imgsz: 96, device: '0' }));
    await api.drain();
    await api.respond('/formal-runs', 200, {
      study_id: ID_A, count: 1, truncated: false, warnings: [],
      runs: [{ train_name: 'train2', runtime_run_id: RUN_B,
        runtime_identity_missing: false, history_run_id: 'manual:train2',
        experiment_run_id: RUN_B, experiment_identity_reason: null,
        status: 'running', result_available: false, metrics: {},
        epochs: null, best_pt_available: false, source_trial_number: 1,
        training_config: { epochs: 2, batch: 1, imgsz: 96, device: '0' } }] });
    await api.drain();
    const stream = api.respondStreamHold('/api/runs/');
    await stream.push(sse({ event: 'training_log', run_id: RUN_B, event_seq: 1,
                            message: 'B epoch 1/5' }));
    await api.flushTimeouts();
    const running = read();

    // 下一次轮询回合：该 runtime 的权威状态已变为 failed
    const failedRun = { train_name: 'train2', runtime_run_id: RUN_B,
      runtime_identity_missing: false, history_run_id: 'manual:train2',
      experiment_run_id: RUN_B, experiment_identity_reason: null,
      status: 'failed', result_available: false, metrics: {},
      epochs: null, best_pt_available: false, source_trial_number: 1,
      training_config: { epochs: 2, batch: 1, imgsz: 96, device: '0' } };
    api.window.hpoRefreshRound(ID_A, true);
    await api.settle((url) => {
      if (url.indexOf('/formal-runs') >= 0) {
        return { status: 200, body: { study_id: ID_A, count: 1, truncated: false,
                                      warnings: [], runs: [failedRun] } };
      }
      return pageHandler(url);
    });
    const failed = read();
    return { running: running, failed: failed };
  },

  /* 第四轮 P1：从**已完成研究**启动正式训练后，202 必须自动建立唯一的 2 秒轮询，
     并在该 run 收敛为终态后自动停止。全程只推进 fake clock、应答实现自己发出的
     请求，绝不调用任何手动刷新入口（hpoRefreshFormalRuns / hpoRefreshRound）。 */
  async hpo_formal_polling_after_accept(api) {
    const RUN_A1 = 'manual:aaaaaaaa-1111-4111-8111-111111111111';
    const RUN_B = 'manual:bbbbbbbb-2222-4222-8222-222222222222';
    const UUID_B = 'bbbbbbbb-2222-4222-8222-222222222222';

    function formalRun(name, runId, status, overrides) {
      const base = {
        train_name: name, runtime_run_id: runId, runtime_identity_missing: false,
        history_run_id: 'manual:' + name, experiment_run_id: runId,
        experiment_identity_reason: null, status: status,
        result_available: status === 'completed', metrics: {}, epochs: null,
        best_pt_available: status === 'completed', source_trial_number: 1,
        training_config: { epochs: 5, batch: 1, imgsz: 96, device: '0' },
      };
      return Object.assign(base, overrides || {});
    }
    const runA1 = formalRun('train1', RUN_A1, 'completed', {
      metrics: { mAP50: 0.7, mAP50_95: 0.4, precision: 0.6, recall: 0.5 },
      epochs: { configured: 2, completed: 2, best: 2 } });
    const runBRunning = formalRun('train2', RUN_B, 'running');
    const runBDone = formalRun('train2', RUN_B, 'completed', {
      result_available: true, best_pt_available: true,
      metrics: { mAP50: 0.66, mAP50_95: 0.33, precision: 0.51, recall: 0.42 },
      epochs: { configured: 5, completed: 5, best: 4 } });
    const runsBody = (runs) => ({ study_id: ID_A, count: runs.length, truncated: false,
                                  warnings: [], runs: runs });
    const studyStatus = statusPayload(ID_A, {
      execution_status: 'COMPLETED', success_count: 2, has_success: true,
      approved_for_formal_training: true, best: bestPayload(ID_A),
      batch: 1, imgsz: 96, device: '0' });

    const subscriptions = () => api.requestLog.filter((u) =>
      u.indexOf('/api/runs/') >= 0 && u.indexOf(UUID_B) >= 0).length;
    const formalCount = () =>
      api.requestLog.filter((u) => u.indexOf(ID_A + '/formal-runs') >= 0).length;
    const refreshHandler = (url, runs) => {
      if (url.indexOf(ID_A + '/formal-runs') >= 0) {
        return { status: 200, body: runsBody(runs) };
      }
      if (url.indexOf('/api/hpo/studies/' + ID_A) >= 0) {
        return { status: 200, body: studyStatus };
      }
      return pageHandler(url);
    };
    const read = () => {
      const box = api.$('hpoFormalRunsList');
      const first = box.children[0];
      return {
        badge: { text: api.text('statusBadge'), cls: api.$('statusBadge').className },
        cards: readMonitorCards(api),
        log: api.text('monitorLog'),
        stopDisplay: api.$('stopTrainingBtn').style.display,
        list: api.text('hpoFormalRunsList'),
        rowCount: box.children.length,
        buttons: first ? collectButtons(first).map((b) =>
          ({ label: b.textContent, disabled: b.disabled })) : [],
        timers: api.intervalCount(),
        watchFormal: api.state.watchFormal,
        monitorRunId: api.state.monitorRunId,
      };
    };

    api.setInput('tuningModeSelect', 'hpo');
    api.fireDomReady();
    await api.settle(pageHandler);

    // 已完成研究：一条已完成的正式运行 A1 已投影；无活动控制器/正式训练 → 无轮询
    api.window.hpoSelectStudy(ID_A);
    await api.drain();
    await api.respond('/studies/' + ID_A, 200, studyStatus);
    await api.drain();
    await api.respond(ID_A + '/formal-runs', 200, runsBody([runA1]));
    await api.settle(pageHandler);
    const beforeSubmit = read();

    // 提交正式训练（只改轮数）：202 之后不调用任何手动刷新入口
    api.setInput('hpoFormalEpochs', '5');
    api.window.hpoStartFormalTraining();
    await api.drain();
    await api.respond('/train-best', 202, {
      status: 'accepted', run_id: RUN_B, train_name: 'train2', mode: 'formal',
      source: {}, training_config: { epochs: 5, batch: 1, imgsz: 96, device: '0' },
      differences: {}, links: {}, error_code: null, error: null, next_action: null });
    // 202 自己发起的首次关联刷新：测试只做应答
    await api.settleExceptStream((url) => refreshHandler(url, [runBRunning, runA1]));
    // 该 run 的实时流：只订阅一次，并留一条日志用于验证终态轮询不清空日志
    let stream = null;
    if (api.pending().some((u) => u.indexOf('/api/runs/') >= 0)) {
      stream = api.respondStreamHold('/api/runs/');
      await stream.push(sse({ event: 'training_log', run_id: RUN_B, event_seq: 1,
                              message: 'B epoch 1/5' }));
      await api.flushTimeouts();
    }
    const accepted = read();
    const logBeforePoll = api.text('monitorLog');

    // 只推进 fake clock（超过 2 秒）→ 该 run 的权威终态
    await api.tickIntervals();
    await api.settleExceptStream((url) => refreshHandler(url, [runBDone, runA1]));
    const converged = read();

    // 终态后必须自动停止：继续推进时钟不得产生任何新请求
    const afterTerminal = { timers: api.intervalCount(), formal: formalCount(),
                            total: api.requestLog.length };
    await api.tickIntervals();
    await api.settle(pageHandler);
    const afterExtraTick = { timers: api.intervalCount(), formal: formalCount(),
                             total: api.requestLog.length };

    return {
      beforeSubmit: beforeSubmit,
      accepted: accepted,
      logBeforePoll: logBeforePoll,
      converged: converged,
      afterTerminal: afterTerminal,
      afterExtraTick: afterExtraTick,
      subscriptions: subscriptions(),
      streamOpen: !!stream,
    };
  },

  /* 第四轮 P1：202 后的首次关联刷新仍在途时，interval tick 必须走既有的
     refreshing/pendingRefresh 合并机制——不并发发出第二次请求，也不丢最后一次刷新。 */
  async hpo_formal_polling_coalesces_inflight_tick(api) {
    const RUN_B = 'manual:bbbbbbbb-2222-4222-8222-222222222222';

    function formalRun(name, runId, status, overrides) {
      const base = {
        train_name: name, runtime_run_id: runId, runtime_identity_missing: false,
        history_run_id: 'manual:' + name, experiment_run_id: runId,
        experiment_identity_reason: null, status: status,
        result_available: status === 'completed', metrics: {}, epochs: null,
        best_pt_available: status === 'completed', source_trial_number: 1,
        training_config: { epochs: 5, batch: 1, imgsz: 96, device: '0' },
      };
      return Object.assign(base, overrides || {});
    }
    const runBRunning = formalRun('train2', RUN_B, 'running');
    const runsBody = (runs) => ({ study_id: ID_A, count: runs.length, truncated: false,
                                  warnings: [], runs: runs });
    // 研究仍在搜索：活动控制器 → 已存在唯一轮询定时器
    const studyStatus = statusPayload(ID_A, {
      execution_status: 'RUNNING', control_active: true, can_stop: true,
      success_count: 1, has_success: true, approved_for_formal_training: true,
      best: bestPayload(ID_A), batch: 1, imgsz: 96, device: '0' });

    const formalCount = () =>
      api.requestLog.filter((u) => u.indexOf(ID_A + '/formal-runs') >= 0).length;
    const read = () => ({
      badge: { text: api.text('statusBadge'), cls: api.$('statusBadge').className },
      list: api.text('hpoFormalRunsList'),
      timers: api.intervalCount(),
      watchFormal: api.state.watchFormal,
      monitorRunId: api.state.monitorRunId,
    });

    api.setInput('tuningModeSelect', 'hpo');
    api.fireDomReady();
    await api.settle(pageHandler);
    api.window.hpoSelectStudy(ID_A);
    await api.drain();
    await api.respond('/studies/' + ID_A, 200, studyStatus);
    await api.drain();
    await api.respond(ID_A + '/formal-runs', 200, runsBody([]));
    await api.settle(pageHandler);
    const beforeSubmit = read();

    // 提交正式训练：202 后实现自己发起首次关联刷新，此时该刷新仍在途
    api.setInput('hpoFormalEpochs', '5');
    api.window.hpoStartFormalTraining();
    await api.drain();
    await api.respond('/train-best', 202, {
      status: 'accepted', run_id: RUN_B, train_name: 'train2', mode: 'formal',
      source: {}, training_config: { epochs: 5, batch: 1, imgsz: 96, device: '0' },
      differences: {}, links: {}, error_code: null, error: null, next_action: null });
    await api.drain();
    const inflight = { formal: formalCount(), pending: api.pendingCount() };

    // 时钟推进落在在途刷新上：必须被合并，绝不并发
    await api.tickIntervals();
    const afterTick = { formal: formalCount(), pending: api.pendingCount() };

    // 应答在途刷新；被合并的那一次随后补跑（最后一次刷新不丢）
    await api.settleExceptStream((url) => {
      if (url.indexOf(ID_A + '/formal-runs') >= 0) {
        return { status: 200, body: runsBody([runBRunning]) };
      }
      if (url.indexOf('/api/hpo/studies/' + ID_A) >= 0) {
        return { status: 200, body: studyStatus };
      }
      return pageHandler(url);
    });
    const coalesced = read();

    return {
      beforeSubmit: beforeSubmit,
      inflight: inflight,
      afterTick: afterTick,
      coalesced: coalesced,
      formalAfterSettle: formalCount(),
    };
  },

  /* 第四轮 P1：训练期间切换研究——旧研究的定时器与响应必须失效，
     新研究没有活动控制器或关联正式训练时不得继续旧轮询。 */
  async hpo_formal_polling_switch_study(api) {
    const RUN_B = 'manual:bbbbbbbb-2222-4222-8222-222222222222';

    function formalRun(name, runId, status, overrides) {
      const base = {
        train_name: name, runtime_run_id: runId, runtime_identity_missing: false,
        history_run_id: 'manual:' + name, experiment_run_id: runId,
        experiment_identity_reason: null, status: status,
        result_available: status === 'completed', metrics: {}, epochs: null,
        best_pt_available: status === 'completed', source_trial_number: 1,
        training_config: { epochs: 5, batch: 1, imgsz: 96, device: '0' },
      };
      return Object.assign(base, overrides || {});
    }
    const runBRunning = formalRun('train2', RUN_B, 'running');
    const runBDone = formalRun('train2', RUN_B, 'completed', {
      result_available: true, best_pt_available: true,
      metrics: { mAP50: 0.66, mAP50_95: 0.33, precision: 0.51, recall: 0.42 },
      epochs: { configured: 5, completed: 5, best: 4 } });
    const runsBody = (runs) => ({ study_id: ID_A, count: runs.length, truncated: false,
                                  warnings: [], runs: runs });
    const studyStatus = statusPayload(ID_A, {
      execution_status: 'RUNNING', control_active: true, can_stop: true,
      success_count: 1, has_success: true, approved_for_formal_training: true,
      best: bestPayload(ID_A), batch: 1, imgsz: 96, device: '0' });

    const read = () => ({
      badge: { text: api.text('statusBadge'), cls: api.$('statusBadge').className },
      list: api.text('hpoFormalRunsList'),
      timers: api.intervalCount(),
      watchFormal: api.state.watchFormal,
      monitorRunId: api.state.monitorRunId,
      pendingRunStreams: api.pending().filter((u) => u.indexOf('/api/runs/') >= 0).length,
    });

    api.setInput('tuningModeSelect', 'hpo');
    api.fireDomReady();
    await api.settle(pageHandler);

    // 研究 A 仍在搜索（有活动控制器）且绑定运行中的正式 run B → 唯一轮询 + 已订阅
    api.window.hpoSelectStudy(ID_A);
    await api.drain();
    await api.respond('/studies/' + ID_A, 200, studyStatus);
    await api.drain();
    await api.respond(ID_A + '/formal-runs', 200, runsBody([runBRunning]));
    await api.drain();
    const stream = api.respondStreamHold('/api/runs/');
    await api.settle(pageHandler);
    const training = read();

    // 一次 tick：该轮的状态请求被应答，关联结果请求留在途
    await api.tickIntervals();
    await api.respond('/studies/' + ID_A, 200, studyStatus);
    await api.drain();
    const inflightFormal =
      api.pending().some((u) => u.indexOf(ID_A + '/formal-runs') >= 0);

    // 训练期间切换研究：新研究没有活动控制器、也没有关联正式训练
    api.window.hpoSelectStudy(ID_C);
    await api.drain();
    const afterSwitch = read();
    // 旧研究关联结果的迟到响应（本身会改变监控事实）必须被丢弃
    await api.respond(ID_A + '/formal-runs', 200, runsBody([runBDone]));
    await api.drain();
    const afterLateA = read();
    await api.settle(pageHandler);
    const switched = read();

    // 再推进时钟：不得复活旧轮询，也不得产生任何新请求
    const beforeFinalTick = api.requestLog.length;
    await api.tickIntervals();
    await api.settle(pageHandler);
    const afterFinalTick = { timers: api.intervalCount(),
                             total: api.requestLog.length };

    return {
      training: training,
      inflightFormal: inflightFormal,
      afterSwitch: afterSwitch,
      afterLateA: afterLateA,
      switched: switched,
      beforeFinalTick: beforeFinalTick,
      afterFinalTick: afterFinalTick,
      ranStream: !!stream,
    };
  },

  /* 最终返修 Task 5 + F1.2-C P1：GPU 默认来自服务端最终事实；设备是明确选择
     控件且只列服务端探测到的 GPU 编号（不含 CPU）；defaults 到达前不得有任何
     可提交暂存值；创建必须等事实加载完成。 */
  async hpo_device_defaults(api) {
    const deviceEl = () => api.$('hpoDevice');
    const read = () => ({
      tag: deviceEl().tagName,
      value: deviceEl().value,
      options: (deviceEl().options || []).map((o) => o.value),
      createDisabled: api.$('hpoCreateAndStartBtn').disabled,
      notice: api.text('hpoMainSummary'),
      bindingNotice: api.text('hpoBindingNotice'),
    });
    const createCalls = () => api.requestLog.filter((u) => u === '/api/hpo/studies').length;

    api.setInput('tuningModeSelect', 'hpo');
    api.fireDomReady();
    await api.drain();
    // defaults / 快照 / 权重都还没回来：设备没有可提交值，创建按钮必须禁用
    const pending = read();
    // 立刻点击（快速切换 HPO 后马上操作）：绝不发出一次创建请求
    api.window.hpoCreateAndStart();
    await api.drain();
    const afterEarlyClick = { createCalls: createCalls(), createDisabled: read().createDisabled };

    await api.settle((url) => {
      if (url.indexOf('/api/hpo/defaults') >= 0) {
        const payload = defaultsPayload();
        // 服务端探测到两张卡：选项必须与探测结果逐一对应
        payload.devices = { gpus: [0, 1], default: '0' };
        payload.search.device = '0';
        payload.formal.device = '0';
        return { status: 200, body: payload };
      }
      return defaultHandler(url);
    });
    const gpu = read();

    // 用户在加载完成后主动改选 GPU 1：后续无关异步响应不得覆盖
    api.setInput('hpoDevice', '1');
    deviceEl().dispatch('change');
    await api.drain();
    await api.settle(defaultHandler);
    const afterUserChoice = read();

    // 提交值就是用户选定的 GPU 编号，且创建按钮可用
    api.window.hpoCreateAndStart();
    await api.drain();
    const createRequest = api.queued('/api/hpo/studies');
    await api.settle((url) => (url.indexOf('/start') >= 0)
      ? { status: 202, body: { started: true } } : defaultHandler(url));
    return {
      pending: pending,
      afterEarlyClick: afterEarlyClick,
      gpu: gpu,
      afterUserChoice: afterUserChoice,
      createDevice: createRequest ? createRequest.body.execution_config.device : null,
    };
  },

  /* F1.2-C P1：设备控件里没有 CPU 这个选项——即使被外部塞进 cpu 也不得提交。 */
  async hpo_device_rejects_cpu(api) {
    api.setInput('tuningModeSelect', 'hpo');
    api.fireDomReady();
    await api.settle((url) => {
      if (url.indexOf('/api/hpo/defaults') >= 0) return { status: 200, body: defaultsPayload() };
      return defaultHandler(url);
    });
    const options = (api.$('hpoDevice').options || []).map((o) => o.value);
    const selected = api.$('hpoDevice').value;

    // 绕过选择器把设备值改成 cpu（等价于伪造/旧草稿）：前端校验必须拦住，
    // 不允许发出任何创建请求
    api.setInput('hpoDevice', 'cpu');
    api.$('hpoDevice').dispatch('change');
    await api.drain();
    api.window.hpoCreateAndStart();
    await api.drain();
    return {
      options: options,
      selected: selected,
      createCalls: api.requestLog.filter((u) => u === '/api/hpo/studies').length,
      errorText: api.text('hpoFieldError'),
      errorHidden: api.$('hpoFieldError').classList.contains('hidden'),
      deviceExpanded: !!api.$('hpoDraftDetails').open,
    };
  },

  /* 无 GPU：没有可提交设备 + 可见提示 + 零创建；defaults 失败同样零创建。 */
  async hpo_device_no_gpu(api) {
    api.setInput('tuningModeSelect', 'hpo');
    api.fireDomReady();
    await api.settle((url) => {
      if (url.indexOf('/api/hpo/defaults') >= 0) {
        const payload = defaultsPayload();
        payload.search.device = null;
        payload.formal.device = null;
        payload.devices = { gpus: [], default: null };
        payload.device_notice = { code: 'GPU_NOT_AVAILABLE',
          message: '未检测到可用的 GPU：本版本只交付 GPU 训练，不提供 CPU 运行模式。' };
        return { status: 200, body: payload };
      }
      return defaultHandler(url);
    });
    const state = {
      tag: api.$('hpoDevice').tagName,
      value: api.$('hpoDevice').value,
      options: (api.$('hpoDevice').options || []).map((o) => o.value),
      createDisabled: api.$('hpoCreateAndStartBtn').disabled,
      notice: api.text('hpoMainSummary'),
      noticeVisible: api.visible('hpoMainSummary'),
      bindingNotice: api.text('hpoBindingNotice'),
    };

    api.window.hpoCreateAndStart();
    await api.drain();
    const request = api.queued('/api/hpo/studies');
    return {
      noGpu: state,
      createDevice: request ? request.body.execution_config.device : null,
      createCalls: api.requestLog.filter((u) => u === '/api/hpo/studies').length,
    };
  },

  /* defaults 请求失败：可见可操作的错误 + 零创建，绝不悄悄启用 CPU 创建。 */
  async hpo_device_defaults_failure(api) {
    api.setInput('tuningModeSelect', 'hpo');
    api.fireDomReady();
    await api.settle((url) => {
      if (url.indexOf('/api/hpo/defaults') >= 0) {
        return { status: 500, body: { error: 'x' } };
      }
      return defaultHandler(url);
    });
    const read = () => ({
      value: api.$('hpoDevice').value,
      createDisabled: api.$('hpoCreateAndStartBtn').disabled,
      bindingNotice: api.text('hpoBindingNotice'),
      bindingNoticeVisible: api.visible('hpoBindingNotice'),
    });
    const failed = read();
    api.window.hpoCreateAndStart();
    await api.drain();
    return {
      failed: failed,
      createCalls: api.requestLog.filter((u) => u === '/api/hpo/studies').length,
    };
  },

  /* A2/A3/B1/B2: layout order, single primary action, collapse defaults. */
  /* F1.1-A Task 1: the mode select is rendered outside #tuningForm, so only an
     explicit form association reaches ``new FormData(tuningForm)``.
     F1.1-C Task 1: the page offers the four approved modes again (dry_run,
     keep_params, hpo, full). The expectation is read from the real select
     rather than hard-coded, so an option that disappears from the DOM can never
     be submitted again. */
  async mode_submission(api) {
    api.fireDomReady();
    await api.settle(pageHandler);

    const form = api.$('tuningForm');
    const select = api.$('tuningModeSelect');
    const createBtn = api.$('hpoCreateAndStartBtn');
    // Read the untouched default before anything changes it: no option carries
    // ``selected``, so the browser picks the first one (dry_run). F1.1-C freezes
    // that decision instead of leaving it implicit.
    const initialMode = select.value;
    const visibleModes = select.options.map(function (o) { return o.value; });

    const modeValues = visibleModes.map(function (mode) {
      select.value = mode;
      return new api.FormData(form).get('mode');
    });

    const llmRequests = [];
    const llmBodies = [];
    let llmNullModes = 0;
    let hpoCreateCount = 0;

    // Answer everything the page asks for until it is quiescent again. Creates
    // are counted (never auto-retried); the LLM branch answers the same 422 the
    // reported INVALID_MODE bug produced, so the handler stays bounded.
    async function settleRound() {
      for (let guard = 0; guard < 60; guard++) {
        await api.drain();
        const urls = api.pending();
        if (!urls.length) return;
        for (const url of urls) {
          if (url.indexOf('/tuning/start') >= 0) {
            const entry = api.queued(url);
            const mode = entry && entry.body ? entry.body.mode : null;
            llmRequests.push(mode);
            llmBodies.push(entry && entry.body ? entry.body : null);
            if (mode == null) llmNullModes += 1;
            await api.respond(url, 422, { error_code: 'INVALID_MODE',
                                          error: '未知训练模式: ' + mode });
          } else if (/\/api\/hpo\/studies$/.test(url)) {
            hpoCreateCount += 1;
            await api.respond(url, 201, { study_id: ID_A,
                                          execution_status: 'READY' });
          } else {
            const res = defaultHandler(url);
            await api.respond(url, res.status, res.body);
          }
        }
      }
      throw new Error('mode_submission did not quiesce; pending=' +
        JSON.stringify(api.pending()));
    }

    // Every non-HPO page mode goes through the shared submit button and must
    // submit its complete value through the shared form association.
    const llmModes = visibleModes.filter(function (m) { return m !== 'hpo'; });
    for (const mode of llmModes) {
      select.value = mode;
      api.window.onTuningModeChange(mode);
      await api.drain();
      const llmConfirm = api.$('llmConditionConfirm');
      if (llmConfirm) llmConfirm.checked = true;
      api.$('startTuningBtn').dispatch('click');
      await settleRound();
    }

    // HPO has its own entry point and must never reach /tuning/start.
    select.value = 'hpo';
    api.window.onTuningModeChange('hpo');
    await settleRound();
    const llmStartVisible = api.visible('startTuningBtn');
    const hpoStartVisible = api.visible('hpoCreateAndStartBtn');

    createBtn.dispatch('click');
    await api.drain();
    const afterFirst = api.pending().filter((u) => /\/api\/hpo\/studies$/.test(u)).length;
    createBtn.dispatch('click');     // repeat click while the create is pending
    await api.drain();
    const afterSecond = api.pending().filter((u) => /\/api\/hpo\/studies$/.test(u)).length;
    const duplicateClicksWhilePending = afterSecond - afterFirst;
    await settleRound();

    return {
      visibleModes: visibleModes,
      initialMode: initialMode,
      dryRunOptionPresent: visibleModes.indexOf('dry_run') >= 0,
      modeValues: modeValues,
      llmRequests: llmRequests,
      llmBodies: llmBodies,
      llmNullModes: llmNullModes,
      hpoCreateCount: hpoCreateCount,
      duplicateClicksWhilePending: duplicateClicksWhilePending,
      llmStartVisible: llmStartVisible,
      hpoStartVisible: hpoStartVisible,
    };
  },

  /* F1.1-C Task 2: ``kept_reference_baseline === true`` 表示没有任何调优轮次严格超过
     会话开始时的原参考训练，后端此时仍把原参考运行作为总体最佳。页面必须跟着走：
     主卡写明总体最佳是原参考训练、评分取原参考分数（缺失显示 '-'，不伪造 0）、
     查看与保存都绑定到原参考运行；调优轮次的最佳只能作为次级信息。
     ``kept_reference_baseline !== true`` 时保持原有调优最佳行为。

     完成态的结果卡是 innerHTML 字符串拼装，运行名是后端给的动态文本：后端只拒绝
     路径分隔符/冒号/方括号/空字符，`<`、`>`、引号都能通过校验，所以显示文本必须转义。
     卡片结构（后代标签序列）与干净用例逐项相同即证明没有节点被注入。 */
  async reference_baseline_best(api) {
    api.fireDomReady();
    await api.settle(pageHandler);

    function findButton(node) {
      for (const child of node.children) {
        if (child.tagName === 'BUTTON') return child;
        const nested = findButton(child);
        if (nested) return nested;
      }
      return null;
    }

    function descendants(node, out) {
      for (const child of node.children) {
        out.push(child);
        descendants(child, out);
      }
      return out;
    }

    // 按钮的 data-train-name 对查看入口是 encodeURIComponent 后的值；语义必须仍是
    // 原始运行名（保存入口保存原值）。
    function decodeTarget(value) {
      if (value == null) return null;
      try { return decodeURIComponent(value); } catch (err) { return value; }
    }

    function datasetValue(el) {
      return el && el.dataset ? el.dataset.trainName : null;
    }

    async function render(result) {
      const select = api.$('tuningModeSelect');
      select.value = 'keep_params';
      api.window.onTuningModeChange('keep_params');
      await api.drain();
      const llmConfirm = api.$('llmConditionConfirm');
      if (llmConfirm) llmConfirm.checked = true;
      api.$('startTuningBtn').dispatch('click');
      await api.drain();
      await api.respondStream('/tuning/start', [
        sse({ status: 'completed', run_id: RUN_A, event_seq: 1, result: result }),
      ]);
      await api.settle(pageHandler);
      const content = api.$('bestResultContent');
      const viewBtn = findButton(content);
      const saveBtn = api.$('saveReportBtn');
      const titleEl = api.$('bestResultTitle');
      const nodes = descendants(content, []);
      const onAttrs = [];
      for (const node of nodes) {
        for (const key of Object.keys(node.attributes)) {
          if (/^on/.test(key) && onAttrs.indexOf(key) < 0) onAttrs.push(key);
        }
      }
      return {
        visible: api.visible('bestResult'),
        title: titleEl ? titleEl.textContent : null,
        text: content.textContent,
        viewTarget: viewBtn ? viewBtn.getAttribute('data-train-name') : null,
        viewTargetDecoded: viewBtn ? decodeTarget(viewBtn.getAttribute('data-train-name')) : null,
        viewTargetDataset: datasetValue(viewBtn),
        saveTarget: saveBtn.getAttribute('data-train-name'),
        saveTargetDataset: datasetValue(saveBtn),
        tags: nodes.map((node) => node.tagName),
        onAttrs: onAttrs,
      };
    }

    const roundMetrics = { mAP50: 0.5, mAP50_95: 0.2, precision: 0.6, recall: 0.4 };
    // 原参考训练仍然是总体最佳，且能拿到真实分数
    const keptWithScore = await render({
      best_iteration: 2, best_train_name: 'train60', best_metrics: roundMetrics,
      eval_mode: 'comprehensive', kept_reference_baseline: true,
      baseline_run: 'train54', baseline_score: 0.9,
      reference_baseline: { run_name: 'train54', score: 0.9 },
    });
    // 同一状态但原参考分数缺失：只能显示 '-'，不得伪造 0
    const keptNoScore = await render({
      best_iteration: 2, best_train_name: 'train60', best_metrics: roundMetrics,
      eval_mode: 'comprehensive', kept_reference_baseline: true,
      baseline_run: 'train54', baseline_score: null,
      reference_baseline: { run_name: 'train54', score: null },
    });
    // 调优轮次确实超过原参考：保持原有调优最佳展示与绑定
    const improved = await render({
      best_iteration: 2, best_train_name: 'train60', best_metrics: roundMetrics,
      eval_mode: 'comprehensive', kept_reference_baseline: false,
      baseline_run: 'train60', baseline_score: 0.7,
      reference_baseline: { run_name: 'train54', score: 0.9 },
    });

    // 恶意/被篡改的运行名：闭合 span 后自带事件属性，任何未转义的插值都会把它
    // 变成真实节点。三个位置各自覆盖一次。
    const MALICIOUS = 'train54</span><img data-xss="1" src="x" onerror="alert(1)">';
    // 1. 总体最佳的原参考运行名本身是恶意的
    const maliciousOverall = await render({
      best_iteration: 2, best_train_name: 'train60', best_metrics: roundMetrics,
      eval_mode: 'comprehensive', kept_reference_baseline: true,
      baseline_run: MALICIOUS, baseline_score: 0.9,
      reference_baseline: { run_name: MALICIOUS, score: 0.9 },
    });
    // 2. 参考运行正常，但次级“本次调优轮次中最佳”的运行名是恶意的
    const maliciousRound = await render({
      best_iteration: 2, best_train_name: MALICIOUS, best_metrics: roundMetrics,
      eval_mode: 'comprehensive', kept_reference_baseline: true,
      baseline_run: 'train54', baseline_score: 0.9,
      reference_baseline: { run_name: 'train54', score: 0.9 },
    });
    // 3. 没有保留原参考（kept=false）时主分支显示的是 best_train_name
    const maliciousBest = await render({
      best_iteration: 2, best_train_name: MALICIOUS, best_metrics: roundMetrics,
      eval_mode: 'comprehensive', kept_reference_baseline: false,
      baseline_run: MALICIOUS, baseline_score: 0.7,
      reference_baseline: { run_name: 'train54', score: 0.9 },
    });

    // Terminal projection now carries the frozen exploration ratio/subset and
    // the confirmed training conditions.
    const withRatio = await render({
      best_iteration: 2, best_train_name: 'train60', best_metrics: roundMetrics,
      eval_mode: 'comprehensive', kept_reference_baseline: false,
      train_ratio_percent: 50,
      train_subset: { selected_count: 6, train_total: 12 },
      training_conditions: {
        model_id: MODEL_ID_MANAGED, model_name: 'yolov8m.pt',
        imgsz: 640, batch: 16,
        differences: { imgsz: { reference: 320, confirmed: 640 } },
      },
    });

    return {
      keptWithScore: keptWithScore, keptNoScore: keptNoScore, improved: improved,
      withRatio: withRatio,
      malicious: {
        name: MALICIOUS,
        overall: maliciousOverall,
        round: maliciousRound,
        best: maliciousBest,
      },
    };
  },

  /* F1.1-A Task 5: 试验状态轨道与最近事件只由响应整体重建。
     重复响应幂等、乱序/旧研究响应不得污染当前研究、不新增第二个轮询器。 */
  async progress_rail(api) {
    const completedRail = trialRail(4, ['SUCCESS', 'FAILED', 'SUCCESS', 'SUCCESS']);
    const completedEvents = recentEvents([
      { kind: 'trial_finished', trial_number: 2, state: 'FAILED',
        message: '试验 2 失败。' },
      { kind: 'trial_finished', trial_number: 4, state: 'SUCCESS',
        message: '试验 4 成功。' },
      { kind: 'study_status', trial_number: null, state: 'COMPLETED',
        message: '研究已完成。' },
    ]);

    const runningPayload = statusPayload(ID_A, {
      execution_status: 'RUNNING', budget: 4, terminal_count: 1,
      success_count: 1, running_count: 1, remaining_count: 2,
      current_trial_number: 2, control_active: true, can_stop: true,
      trial_states: trialRail(4, ['SUCCESS', 'RUNNING', 'WAITING', 'WAITING']),
      recent_events: recentEvents([
        { kind: 'trial_finished', trial_number: 1, state: 'SUCCESS',
          message: '试验 1 成功。' },
        { kind: 'trial_running', trial_number: 2, state: 'RUNNING',
          message: '试验 2 正在运行。' },
        { kind: 'study_status', trial_number: null, state: 'RUNNING',
          message: '研究正在运行。' },
      ]),
    });
    const completedPayload = statusPayload(ID_A, {
      execution_status: 'COMPLETED', budget: 4, terminal_count: 4,
      success_count: 3, failed_count: 1, remaining_count: 0,
      control_active: false, can_stop: false,
      trial_states: completedRail, recent_events: completedEvents,
    });

    await bootstrap(api);
    api.window.hpoSelectStudy(ID_A);
    await api.drain();
    // 运行中：4 个槽位 = 成功 / 运行中 / 等待 / 等待
    await api.respond('/studies/' + ID_A, 200, runningPayload);
    await api.settle(pageHandler);
    const running = readRail(api);
    // 单一轮询器：不新增第二个 setInterval
    const intervalCount = api.intervalCount();

    // 一次轮询周期后收敛到终态
    await api.tickIntervals();
    await api.respond('/studies/' + ID_A, 200, completedPayload);
    await api.settle(pageHandler);
    const completed = readRail(api);

    // 重复同一响应：整体重建，不追加、不重复
    api.window.hpoRefreshRound(ID_A, true);
    await api.drain();
    await api.respond('/studies/' + ID_A, 200, completedPayload);
    await api.settle(pageHandler);
    const repeated = readRail(api);

    // 切换研究：旧研究已在途的响应迟到返回时，绝不能污染当前研究
    api.window.hpoRefreshRound(ID_A, true);
    await api.drain();
    api.window.hpoSelectStudy(ID_B);
    await api.drain();
    await api.respond('/studies/' + ID_A, 200, runningPayload);
    await api.drain();
    const staleReply = readRail(api);

    await api.settle(defaultHandler);
    return {
      running: running,
      completed: completed,
      repeated: repeated,
      stale_reply: staleReply,
      intervalCount: intervalCount,
    };
  },

  /* F1.1-A Task 5: 七种研究状态的中文文案与轨道终态。 */
  async study_status_rail(api) {
    const cases = {
      READY: { message: '' },
      RUNNING: { message: '' },
      PAUSED: { message: '已暂停，可恢复' },
      INTERRUPTED: { message: '已中断，可恢复' },
      BLOCKED: { message: '需先处理才能继续' },
      COMPLETED: { message: '调优已完成' },
      FAILED: { message: '执行失败，请查看错误原因后重试或恢复' },
    };
    await bootstrap(api);
    api.window.hpoSelectStudy(ID_A);
    await api.drain();
    const facts = {};
    let first = true;
    for (const status of Object.keys(cases)) {
      const rail = status === 'COMPLETED'
        ? trialRail(2, ['SUCCESS'])
        : status === 'FAILED' ? trialRail(2, ['FAILED'])
        : status === 'BLOCKED' ? trialRail(2, ['INTERRUPTED'])
        : status === 'RUNNING' ? trialRail(2, ['RUNNING'])
        : trialRail(2, ['WAITING']);
      // 第一次的请求已经由 hpoSelectStudy 排队；其后每次显式起一轮
      if (!first) {
        api.window.hpoRefreshRound(ID_A, true);
        await api.drain();
      }
      first = false;
      await api.respond('/studies/' + ID_A, 200, statusPayload(ID_A, {
        execution_status: status, budget: 2, trial_states: rail,
        recent_events: recentEvents([{ kind: 'study_status', trial_number: null,
          state: status, message: '状态：' + status }]),
      }));
      await api.settle(pageHandler);
      facts[status] = {
        statusText: api.text('hpoProgressStatus'),
        messageText: api.text('hpoProgressMessage'),
        expectMessage: cases[status].message,
        classes: railClasses(api),
      };
    }
    return facts;
  },

  /* F1.1-A Task 5: 页面刷新后第一次权威响应即可完整重建轨道与事件。 */
  async progress_rail_after_refresh(api) {
    const rail = trialRail(3, ['SUCCESS', 'RUNNING', 'WAITING']);
    const events = recentEvents([
      { kind: 'trial_finished', trial_number: 1, state: 'SUCCESS',
        message: '试验 1 成功。' },
      { kind: 'trial_running', trial_number: 2, state: 'RUNNING',
        message: '试验 2 正在运行。' },
      { kind: 'best_updated', trial_number: 1, state: 'SUCCESS',
        message: '当前最佳来自试验 1（综合分数 0.9）。' },
    ]);
    // 冷启动：没有任何先前内存状态，只有一次权威响应
    api.setInput('tuningModeSelect', 'hpo');
    api.fireDomReady();
    await api.settle(defaultHandler);
    api.window.hpoSelectStudy(ID_A);
    await api.drain();
    await api.respond('/studies/' + ID_A, 200, statusPayload(ID_A, {
      execution_status: 'RUNNING', budget: 3, terminal_count: 1,
      success_count: 1, running_count: 1, remaining_count: 1,
      trial_states: rail, recent_events: events,
    }));
    await api.drain();
    const rebuilt = readRail(api);
    await api.settle(defaultHandler);
    return { rebuilt: rebuilt, intervalCount: api.intervalCount() };
  },

  /* F1.1-A Task 4: 受控权重库在真实页面上的可见性与提交值。
     选择器 value 只能是 model_id；LLM 配置区不得出现任何权重入口。 */
  async weight_library_ui(api) {

    api.fireDomReady();
    await api.settle(pageHandler);
    // HPO 模式才会应用服务端权威默认绑定（直接训练则在打开弹窗时刷新）
    api.window.onTuningModeChange('hpo');
    await api.settle(pageHandler);

    const ids = ['modelUploadInput', 'modelUploadBtn', 'hpoModelSelect',
                 'trainModelSelect', 'hpoPrimaryActionHost',
                 'llmPrimaryActionHost', 'hpoModelSelectBtn'];
    const counts = {};
    for (const id of ids) counts[id] = api.all.filter((e) => e.id === id).length;
    // 自由文本权重输入已不存在；整页只有一个文件控件
    counts.staleFreeTextInput = api.all.filter((e) => e.id === 'trainModel').length;
    counts.fileInputs = api.all.filter(
      (e) => e.tagName === 'INPUT' && String(e.type).toLowerCase() === 'file').length;

    // LLM 配置区里不得出现权重选择器或上传控件
    const llmWeightControls = [];
    const walk = (el) => {
      for (const child of el.children) {
        const childId = child.id || '';
        if (/Model/i.test(childId)
            || (child.tagName === 'INPUT' && String(child.type).toLowerCase() === 'file')) {
          llmWeightControls.push(childId || child.tagName);
        }
        walk(child);
      }
    };
    for (const region of api.all.filter((e) => e.classList.contains('llm-only'))) {
      walk(region);
    }

    const valuesOf = (id) => {
      const el = api.$(id);
      return el ? Array.prototype.map.call(el.options, (o) => o.value) : null;
    };
    const textsOf = (id) => {
      const el = api.$(id);
      return el ? Array.prototype.map.call(el.options, (o) => String(o.textContent)) : null;
    };
    const initialTrainValue = api.$('trainModelSelect').value;

    // 直接训练：选择受控权重后，提交体只带 model_id（绝不带 model/路径）
    api.setInput('trainDataYaml', 'E:/data/demo/data.yaml');
    api.setInput('trainModelSelect', MODEL_ID_LEGACY);
    api.window.startTraining();
    await api.drain();
    const trainRequest = api.queued('/api/training/start');
    const trainBody = trainRequest ? trainRequest.body : null;
    if (trainRequest) await api.reject('/api/training/start');
    await api.settle(pageHandler);

    return {
      counts: counts,
      llmWeightControls: llmWeightControls,
      hpoValues: valuesOf('hpoModelSelect'),
      trainValues: valuesOf('trainModelSelect'),
      trainTexts: textsOf('trainModelSelect'),
      hpoValue: api.$('hpoModelSelect').value,
      initialTrainValue: initialTrainValue,
      trainBody: trainBody,
    };
  },

  /* F1.1-A Task 4: 上传只安全保存文件，成功后刷新两个选择器并选中新权重；
     pending 期间重复点击只产生一次请求，失败不清空既有合法选项。 */
  async weight_upload(api) {
    api.fireDomReady();
    await api.settle(pageHandler);

    // 上传前先对一个旧权重确认过来源可信：新权重不得继承这次确认
    api.$('modelExportTrust').checked = true;
    api.$('modelExportTrust').dispatch('change');
    await api.drain();

    api.$('modelUploadInput').files = [{ name: 'custom.pt' }];
    api.window.uploadModelFile();
    await api.drain();
    const afterFirst = api.pending().filter((u) => u.indexOf('/api/models/upload') >= 0).length;
    api.window.uploadModelFile();          // pending 期间重复点击
    await api.drain();
    const afterSecond = api.pending().filter((u) => u.indexOf('/api/models/upload') >= 0).length;

    const queued = api.queued('/api/models/upload');
    const facts = {
      uploadQueued: queued !== null,
      formEntries: queued && queued.form
        ? queued.form.map(([k, v]) => [k, (v && v.name) || v]) : null,
      headers: queued ? Object.keys(queued.headers) : [],
      duplicateUploads: afterSecond - afterFirst,
    };
    await api.settle(pageHandler);
    facts.hpoValue = api.$('hpoModelSelect').value;
    facts.trainValue = api.$('trainModelSelect').value;
    facts.libraryValue = api.$('libraryModelSelect').value;
    facts.trustAfterUpload = api.$('modelExportTrust').checked;
    facts.status = api.text('modelUploadStatus');
    facts.btnDisabled = api.$('modelUploadBtn').disabled;
    facts.btnLabel = api.$('modelUploadBtn').textContent;

    // 列表失败时必须保留既有合法选项
    const kept = api.$('trainModelSelect').value;
    api.window.refreshModelLibrary();
    await api.drain();
    await api.respond('/api/models', 503, { error_code: 'MODEL_STORE_UNAVAILABLE',
                                            models: [] });
    await api.drain();
    facts.afterFailureValue = api.$('trainModelSelect').value;
    facts.keptValue = kept;
    facts.afterFailureStatus = api.text('modelUploadStatus');
    return facts;
  },

  /* F1.2-A：手动导出 ONNX。导出对象只是当前选中的受控权重（model_id），
     页面没有路径/输出目录输入；FP32 是默认精度，半精度只在服务端实测通过后
     出现；重复点击只发一次请求，失败只显示稳定错误码，成功后的下载入口来自
     磁盘事实（而不是那次响应）。 */
  async onnx_export_ui(api) {
    const facts = {};
    const exportGet = (url) => url.indexOf('/api/models/export?') === 0;
    const exportPost = (url) => url === '/api/models/export';
    const listGet = (url) => url === '/api/models';
    const selectLibraryModel = (modelId) => {
      api.setInput('libraryModelSelect', modelId);
      api.$('libraryModelSelect').dispatch('change');
    };

    api.fireDomReady();
    await api.settle(pageHandler);
    api.window.onTuningModeChange('hpo');
    await api.settle(pageHandler);
    // 切换到独立的“模型库”页：进入时按服务端事实刷新列表，再确认权重
    api.window.switchPage(5);
    await api.drain();
    await api.respond(listGet, 200, modelLibraryPayload());
    await api.drain();

    // ── 静态结构：唯一的导出控件，导出区内没有任何路径/参数输入 ──
    const exportBlock = api.$('modelExportBlock');
    const blockInputs = [];
    const blockTexts = [];
    const walkExport = (el) => {
      for (const child of el.children) {
        if (child.tagName === 'INPUT') blockInputs.push(child);
        if (child.tagName === 'TEXTAREA' || child.tagName === 'SELECT') blockInputs.push(child);
        blockTexts.push(String(child.textContent || ''));
        walkExport(child);
      }
    };
    walkExport(exportBlock);
    facts.structure = {
      exportBlocks: api.all.filter((e) => e.id === 'modelExportBlock').length,
      exportButtons: api.all.filter((e) => e.id === 'modelExportBtn').length,
      // 整页仍然只有一个文件控件（上传入口没有被复制）
      fileInputs: api.all.filter((e) => e.tagName === 'INPUT'
        && String(e.type).toLowerCase() === 'file').length,
      // 导出区内唯一的输入控件是“来源可信”勾选框，另有一个精度选择器
      blockInputs: blockInputs.map((e) => e.id + ':' + String(e.type || e.tagName)),
      blockText: blockTexts.join(' '),
      // 上传入口同样只有一份，且不复制出第二组 id
      uploadBlocks: api.all.filter((e) => e.id === 'modelUploadBlock').length,
      uploadInputs: api.all.filter((e) => e.id === 'modelUploadInput').length,
      uploadButtons: api.all.filter((e) => e.id === 'modelUploadBtn').length,
    };
    facts.precisionValues = Array.prototype.map.call(
      api.$('modelExportPrecision').options, (o) => o.value);
    facts.defaultPrecision = api.$('modelExportPrecision').value;
    facts.advancedHiddenWhenUnverified =
      api.$('modelExportAdvanced').classList.contains('hidden');
    facts.hintWithNoTrust = api.text('modelExportHint');
    facts.disabledWithNoTrust = api.$('modelExportBtn').disabled;

    // ── 受控权重：未确认来源可信前不可导出 ──
    selectLibraryModel(MODEL_ID_MANAGED);
    await api.drain();
    await api.respond(exportGet, 200, exportStatusPayload(MODEL_ID_MANAGED));
    await api.drain();
    facts.disabledBeforeTrust = api.$('modelExportBtn').disabled;
    facts.hintBeforeTrust = api.text('modelExportHint');
    facts.summaryManaged = api.text('libraryModelSummary');

    api.$('modelExportTrust').checked = true;
    api.$('modelExportTrust').dispatch('change');
    await api.drain();
    facts.managedEnabled = api.$('modelExportBtn').disabled === false;
    facts.managedHint = api.text('modelExportHint');

    // ── 确认绑定当前 model_id：换权重、换回、清空都必须重新确认 ──
    selectLibraryModel(MODEL_ID_LEGACY);
    await api.drain();
    await api.respond(exportGet, 200, exportStatusPayload(MODEL_ID_LEGACY, {
      origin: 'legacy', exportable: false }));
    await api.drain();
    facts.trustAfterSwitch = api.$('modelExportTrust').checked;
    facts.legacyDisabled = api.$('modelExportBtn').disabled;
    facts.legacyHint = api.text('modelExportHint');
    api.$('modelExportBtn').dispatch('click');
    await api.drain();
    facts.legacyRequests = api.pending().filter(exportPost).length;

    selectLibraryModel(MODEL_ID_MANAGED);
    await api.drain();
    await api.respond(exportGet, 200, exportStatusPayload(MODEL_ID_MANAGED));
    await api.drain();
    facts.trustAfterSwitchBack = api.$('modelExportTrust').checked;
    facts.disabledAfterSwitchBack = api.$('modelExportBtn').disabled;
    facts.hintAfterSwitchBack = api.text('modelExportHint');

    api.$('modelExportTrust').checked = true;
    api.$('modelExportTrust').dispatch('change');
    await api.drain();
    selectLibraryModel('');
    await api.drain();
    facts.trustAfterClear = api.$('modelExportTrust').checked;
    facts.disabledAfterClear = api.$('modelExportBtn').disabled;
    facts.summaryAfterClear = api.text('libraryModelSummary');
    facts.requestsWhileNoSelection = api.pending().filter(exportPost).length;

    // 重新选定并确认，继续导出主流程
    selectLibraryModel(MODEL_ID_MANAGED);
    await api.drain();
    await api.respond(exportGet, 200, exportStatusPayload(MODEL_ID_MANAGED));
    await api.drain();
    api.$('modelExportTrust').checked = true;
    api.$('modelExportTrust').dispatch('change');
    await api.drain();

    // ── 一次点击 = 一次请求；pending 期间重复点击不产生第二次 ──
    api.window.exportModelOnnx();
    await api.drain();
    const post = api.queued(exportPost);
    facts.request = post && {
      method: post.method,
      body: post.body,
      hasCsrf: !!post.headers['X-CSRF-Token'],
      contentType: post.headers['Content-Type'],
    };
    facts.pendingLabel = api.$('modelExportBtn').textContent;
    facts.pendingDisabled = api.$('modelExportBtn').disabled;
    api.window.exportModelOnnx();
    await api.drain();
    facts.requestsWhilePending = api.pending().filter(exportPost).length;

    // 冲突：不静默覆盖，只显示稳定错误码且不给出下载入口
    await api.respond(exportPost, 409, {
      error_code: 'MODEL_EXPORT_CONFLICT',
      error: '该权重已存在同精度的 ONNX 文件，请改名后重新上传权重。' });
    await api.drain();
    facts.conflictStatus = api.text('modelExportStatus');
    facts.conflictDownloadHidden =
      api.$('modelExportDownload').classList.contains('hidden');
    facts.conflictButtonEnabled = api.$('modelExportBtn').disabled === false;

    // 成功：状态来自响应，下载入口来自随后的磁盘事实
    api.window.exportModelOnnx();
    await api.drain();
    await api.respond(exportPost, 201, {
      status: 'exported',
      export: { model_id: MODEL_ID_MANAGED, precision: 'fp32',
                name: 'yolov8n.onnx', size_bytes: 12400000,
                download_url: '/api/models/export/download?model_id=x&precision=fp32' } });
    await api.drain();
    facts.successStatus = api.text('modelExportStatus');
    await api.respond(exportGet, 200, {
      model_id: MODEL_ID_MANAGED, origin: 'managed', exportable: true,
      fp16_available: false,
      exports: { fp32: { model_id: MODEL_ID_MANAGED, precision: 'fp32',
                         name: 'yolov8n.onnx', size_bytes: 12400000,
                         download_url: '/api/models/export/download?model_id='
                           + encodeURIComponent(MODEL_ID_MANAGED) + '&precision=fp32' },
                 fp16: null } });
    await api.drain();
    facts.afterSuccess = {
      downloadVisible: !api.$('modelExportDownload').classList.contains('hidden'),
      href: api.$('modelExportDownloadLink').getAttribute('href'),
      downloadAttr: api.$('modelExportDownloadLink').getAttribute('download'),
      buttonDisabled: api.$('modelExportBtn').disabled,
      hint: api.text('modelExportHint'),
      status: api.text('modelExportStatus'),
    };

    // 半精度实测通过后才出现：高级选项展开，切到 FP16 后不再沿用 FP32 的下载入口
    api.$('modelExportTrust').checked = true;
    api.$('modelExportTrust').dispatch('change');
    await api.drain();
    api.window.refreshExportStatus();
    await api.drain();
    await api.respond(exportGet, 200, {
      model_id: MODEL_ID_MANAGED, origin: 'managed', exportable: true,
      fp16_available: true,
      exports: { fp32: { model_id: MODEL_ID_MANAGED, precision: 'fp32',
                         name: 'yolov8n.onnx', size_bytes: 12400000,
                         download_url: '/api/models/export/download?model_id=m&precision=fp32' },
                 fp16: null } });
    await api.drain();
    facts.verified = {
      advancedHidden: api.$('modelExportAdvanced').classList.contains('hidden'),
      buttonEnabled: api.$('modelExportBtn').disabled === false,
      fp32DownloadVisible:
        !api.$('modelExportDownload').classList.contains('hidden'),
    };
    api.setInput('modelExportPrecision', 'fp16');
    api.$('modelExportPrecision').dispatch('change');
    await api.drain();
    facts.onFp16 = {
      buttonEnabled: api.$('modelExportBtn').disabled === false,
      downloadVisible: !api.$('modelExportDownload').classList.contains('hidden'),
    };
    return facts;
  },

  async layout_and_defaults(api) {
    await bootstrap(api);
    const draftEl = api.$('hpoCreateDraft');
    const commonEl = api.$('tuningCommonControls');
    const order = {
      modeIsInsideCommon: api.all.indexOf(api.$('tuningModeSelect')) >
        api.all.indexOf(commonEl),
      hpoDraftAfterCommon: api.all.indexOf(draftEl) > api.all.indexOf(commonEl),
      formalRunsListCount: api.all.filter((e) => e.id === 'hpoFormalRunsList').length,
    };
    // F1.1-A 最终返修 Task 3：HPO 区域在**真实 DOM 顺序**上是 1→2→3→4
    const at = (id) => {
      const el = api.$(id);
      return el ? api.order.indexOf(el) : -1;
    };
    const hpoOrder = {
      commonBeforeArea: at('tuningCommonControlsCard') < at('hpoWorkArea'),
      draftBeforeProgress: at('hpoCreateDraft') < at('hpoProgressCard'),
      areaBeforeSearch: at('hpoWorkArea') < at('hpoSearchConfig'),
      searchBeforeBest: at('hpoSearchConfig') < at('hpoBestArea'),
      createBtnBeforeProgress: at('hpoCreateAndStartBtn') < at('hpoProgressCard'),
      formalMonitorInsideBest: (function () {
        let node = api.$('hpoFormalMonitorHost');
        while (node) {
          if (node.id === 'hpoBestArea') return true;
          node = node.parentNode;
        }
        return false;
      })(),
      everySectionPresent: ['tuningCommonControlsCard', 'hpoWorkArea',
        'hpoSearchConfig', 'hpoBestArea'].every((id) => at(id) >= 0),
    };
    api.window.onTuningModeChange('hpo');
    await api.settle(defaultHandler);
    const hpoMode = { hpoBtnVisible: api.visible('hpoCreateAndStartBtn'),
      commonBtnVisible: api.visible('startTuningBtn') };
    api.window.onTuningModeChange('dry_run');
    const dryMode = { hpoBtnVisible: api.visible('hpoCreateAndStartBtn'),
      commonBtnVisible: api.visible('startTuningBtn') };
    api.window.onTuningModeChange('full');
    const fullMode = { hpoBtnVisible: api.visible('hpoCreateAndStartBtn'),
      commonBtnVisible: api.visible('startTuningBtn') };
    api.window.onTuningModeChange('hpo');
    await api.settle(defaultHandler);
    const details = {
      searchDetailsOpen: api.$('hpoSearchDetails').attributes.open !== undefined,
      draftDetailsOpen: api.$('hpoDraftDetails').attributes.open !== undefined,
      formalDetailsOpen: api.$('hpoFormalDetails') === null
        ? false : api.$('hpoFormalDetails').attributes.open !== undefined,
      bestDetailsOpen: !!api.$('hpoBestDetails').open,
      // 第四轮：绑定区不再折叠、也没有可编辑路径输入
      inputDetailsCount: api.all.filter((e) => e.id === 'hpoInputDetails').length,
      modelPathCount: api.all.filter((e) => e.id === 'hpoModelPath').length,
      trialsBodyCount: api.all.filter((e) => e.id === 'hpoTrialsBody').length,
      snapshotSelectEnabled: !api.$('hpoSnapshotSelect').disabled,
      modelSelectEnabled: !api.$('hpoModelSelect').disabled,
    };
    // 评价模式默认全面；设备默认来自服务端（本机 GPU 可用时为 "0"）
    const directInputs = {
      evaluationMode: api.$('hpoEvaluationMode').value,
      device: api.$('hpoDevice').value,
    };
    return {
      order: order,
      hpoOrder: hpoOrder,
      hpoMode: hpoMode,
      dryMode: dryMode,
      fullMode: fullMode,
      details: details,
      directInputs: directInputs,
      formalInputs: api.all.filter((e) => e.tagName === 'INPUT'
        && e.id && e.id.indexOf('hpoFormal') === 0).map((e) => e.id),
      formalConditions: api.text('hpoFormalConditions'),
      formalEpochs: api.$('hpoFormalEpochs').value,
      draftDefaults: {
        budget: api.$('hpoBudget').value,
        epochs: api.$('hpoEpochs').value,
        seed: api.$('hpoSeed').value,
        modelValue: api.$('hpoModelSelect').value,
      },
      datasetSummary: api.text('hpoDatasetSummary'),
      modelSummary: api.text('hpoModelSummary'),
      mainSummary: api.$('hpoMainSummary').textContent,
    };
  },

  /* F1.1 收尾：真实点击“创建并开始调优”后，页面必须自动从 READY 收敛到 RUNNING，
     不得依赖用户手动刷新整页。测试只应答实现自己发出的请求（绝不调用
     hpoRefreshRound/hpoFetchStatus 等人工刷新入口）：READY 首读必须先完整结束
     （此刻轮询器为 0），随后 /start 的 202 必须触发该研究的权威刷新并建立唯一轮询器。 */
  async create_start_converges_to_running(api) {
    const createUrl = '/api/hpo/studies';
    const detailUrl = '/api/hpo/studies/' + ID_A;
    const formalUrl = detailUrl + '/formal-runs';
    const historyUrl = (u) => u.indexOf('/api/hpo/studies?') === 0;
    const runsBody = (runs) => ({ study_id: ID_A, count: runs.length, truncated: false,
                                  warnings: [], runs: runs });
    const counts = () => ({
      detail: api.requestLog.filter((u) => u === detailUrl).length,
      create: api.requestLog.filter((u) => u === createUrl).length,
      start: api.requestLog.filter((u) => u.endsWith('/start')).length,
    });

    const runningPayload = statusPayload(ID_A, {
      execution_status: 'RUNNING', budget: 3, claimed_count: 1, terminal_count: 0,
      success_count: 0, running_count: 1, remaining_count: 2,
      current_trial_number: 1, control_active: true, can_stop: true,
      trial_states: trialRail(3, ['RUNNING', 'WAITING', 'WAITING']),
      recent_events: recentEvents([
        { kind: 'trial_running', trial_number: 1, state: 'RUNNING',
          message: '试验 1 开始运行。' },
      ]),
    });

    await bootstrap(api);
    const createDisabled = api.$('hpoCreateAndStartBtn').disabled;
    api.$('hpoCreateAndStartBtn').dispatch('click');   // 真实按钮（onclick 入口）
    await api.drain();
    const createBody = (api.queued((u) => u === createUrl) || {}).body;

    // 创建 201：返回完整 study_id；随后实现自己发出详情首读与启动请求
    await api.respond((u) => u === createUrl, 201,
                      { study_id: ID_A, execution_status: 'READY' });
    const afterCreate = {
      detailQueued: api.pending().some((u) => u === detailUrl),
      startQueued: api.pending().some((u) => u.endsWith('/start')),
      studyId: api.state.studyId,
    };

    // 首读先回来且是 READY：该刷新回合必须完整结束（关联记录 + 历史），此时没有轮询器
    await api.respond((u) => u === detailUrl, 200, statusPayload(ID_A));
    await api.respond((u) => u === formalUrl, 200, runsBody([]));
    await api.respond(historyUrl, 200, { studies: [], count: 0 });
    const afterReadyRound = {
      detailReads: counts().detail,
      timers: api.intervalCount(),
      startPending: api.pending().some((u) => u.endsWith('/start')),
      progressStatus: api.text('hpoProgressStatus'),
      statusText: api.text('hpoStatusText'),
    };

    // 服务端接受启动（202）：这是本场景里唯一允许触发后续刷新的来源
    await api.respond((u) => u.endsWith('/start'), 202,
                      { study_id: ID_A, started: true });
    const afterStartAccepted = {
      detailReads: counts().detail,
      create: counts().create,
      start: counts().start,
      detailQueued: api.pending().some((u) => u === detailUrl),
      timers: api.intervalCount(),
    };

    let converged = null;
    if (afterStartAccepted.detailQueued) {
      await api.respond((u) => u === detailUrl, 200, runningPayload);
      await api.respond((u) => u === formalUrl, 200, runsBody([]));
      await api.respond(historyUrl, 200, { studies: [], count: 0 });
      converged = {
        studyId: api.state.studyId,
        progressVisible: api.visible('hpoProgress'),
        progressCardVisible: api.visible('hpoProgressCard'),
        progressStatus: api.text('hpoProgressStatus'),
        progressCurrent: api.text('hpoProgressCurrent'),
        progressCounts: api.text('hpoProgressCounts'),
        statusText: api.text('hpoStatusText'),
        rail: readRail(api).rail,
        timers: api.intervalCount(),
        detailReads: counts().detail,
        create: counts().create,
        start: counts().start,
      };
      // 只推进 fake clock：唯一的轮询器必须真的指向当前研究
      await api.tickIntervals();
      await api.respond((u) => u === detailUrl, 200, runningPayload);
      await api.respond((u) => u === formalUrl, 200, runsBody([]));
      await api.respond(historyUrl, 200, { studies: [], count: 0 });
      converged.afterTick = { detailReads: counts().detail,
                              timers: api.intervalCount() };
    }

    return {
      createDisabled: createDisabled,
      createBody: createBody,
      afterCreate: afterCreate,
      afterReadyRound: afterReadyRound,
      afterStartAccepted: afterStartAccepted,
      converged: converged,
    };
  },

  /* F1.1 收尾：/start 的 202 落在 READY 首读仍在途时，必须走既有 refreshing/
     pendingRefresh 合并——绝不并发发出第二轮详情读取，也绝不丢掉启动后的那次权威
     刷新（合并后的回合随后补跑）。 */
  async create_start_coalesces_inflight_refresh(api) {
    const createUrl = '/api/hpo/studies';
    const detailUrl = '/api/hpo/studies/' + ID_A;
    const formalUrl = detailUrl + '/formal-runs';
    const historyUrl = (u) => u.indexOf('/api/hpo/studies?') === 0;
    const runsBody = (runs) => ({ study_id: ID_A, count: runs.length, truncated: false,
                                  warnings: [], runs: runs });
    const detailReads = () => api.requestLog.filter((u) => u === detailUrl).length;
    const pendingDetail = () => api.pending().filter((u) => u === detailUrl).length;

    const runningPayload = statusPayload(ID_A, {
      execution_status: 'RUNNING', budget: 3, claimed_count: 1, terminal_count: 0,
      running_count: 1, remaining_count: 2, current_trial_number: 1,
      control_active: true, can_stop: true,
      trial_states: trialRail(3, ['RUNNING', 'WAITING', 'WAITING']),
    });

    await bootstrap(api);
    api.$('hpoCreateAndStartBtn').dispatch('click');
    await api.drain();
    await api.respond((u) => u === createUrl, 201,
                      { study_id: ID_A, execution_status: 'READY' });

    // 启动响应先到，首读仍在途
    await api.respond((u) => u.endsWith('/start'), 202,
                      { study_id: ID_A, started: true });
    const inflight = {
      detailReads: detailReads(),
      pendingDetail: pendingDetail(),
      timers: api.intervalCount(),
    };

    // 应答在途的首读：回合结束后被合并的那一次随即补跑
    await api.respond((u) => u === detailUrl, 200, statusPayload(ID_A));
    await api.respond((u) => u === formalUrl, 200, runsBody([]));
    await api.respond(historyUrl, 200, { studies: [], count: 0 });
    const afterCoalescedRound = {
      detailReads: detailReads(),
      pendingDetail: pendingDetail(),
      timers: api.intervalCount(),
      progressStatus: api.text('hpoProgressStatus'),
    };

    let converged = null;
    if (afterCoalescedRound.pendingDetail > 0) {
      await api.respond((u) => u === detailUrl, 200, runningPayload);
      await api.respond((u) => u === formalUrl, 200, runsBody([]));
      await api.respond(historyUrl, 200, { studies: [], count: 0 });
      converged = {
        detailReads: detailReads(),
        progressStatus: api.text('hpoProgressStatus'),
        progressCurrent: api.text('hpoProgressCurrent'),
        timers: api.intervalCount(),
        create: api.requestLog.filter((u) => u === createUrl).length,
        start: api.requestLog.filter((u) => u.endsWith('/start')).length,
      };
    }

    return {
      inflight: inflight,
      afterCoalescedRound: afterCoalescedRound,
      converged: converged,
    };
  },

  /* F1.2-A 追加：同名不同内容时服务端自动命名保存（不再要求用户手工改名）。
     提示必须显示**实际**落盘的文件名，三个选择器仍选中这次上传的 model_id。 */
  async upload_autoname(api) {
    const AUTO_ID = 'sha256:' + '9'.repeat(64);
    const AUTO_NAME = 'best_a1b2c3d4e5f6.pt';
    const uploadPost = (url) => url.indexOf('/api/models/upload') >= 0;
    const listGet = (url) => url === '/api/models';
    const exportGet = (url) => url.indexOf('/api/models/export?') === 0;
    const autoRow = { model_id: AUTO_ID, name: AUTO_NAME, size_bytes: 7,
                      sha256: '9'.repeat(64), origin: 'managed',
                      available: true };

    api.fireDomReady();
    await api.settle(pageHandler);
    api.window.switchPage(5);
    await api.drain();
    await api.respond(listGet, 200, modelLibraryPayload());
    await api.drain();

    api.$('modelUploadInput').files = [{ name: 'best.pt' }];
    api.window.uploadModelFile();
    await api.drain();
    await api.respond(uploadPost, 201, { status: 'created', model: autoRow });
    await api.drain();
    // 上传成功后刷新列表：新权重以**自动命名**的身份出现在列表里
    await api.respond(listGet, 200, {
      models: modelLibraryPayload().models.concat([autoRow]) });
    await api.drain();
    await api.respond(exportGet, 200, exportStatusPayload(AUTO_ID));
    await api.drain();

    const facts = {
      autoId: AUTO_ID,
      autoName: AUTO_NAME,
      status: api.text('modelUploadStatus'),
      libraryValue: api.$('libraryModelSelect').value,
      hpoValue: api.$('hpoModelSelect').value,
      trainValue: api.$('trainModelSelect').value,
      libraryTexts: Array.prototype.map.call(api.$('libraryModelSelect').options,
        (o) => String(o.textContent)),
    };

    // 同名同内容（未改名）时仍是原来的“已上传/已存在”文案
    api.$('modelUploadInput').files = [{ name: AUTO_NAME }];
    api.window.uploadModelFile();
    await api.drain();
    await api.respond(uploadPost, 200, { status: 'exists', model: autoRow });
    await api.drain();
    await api.respond(listGet, 200, {
      models: modelLibraryPayload().models.concat([autoRow]) });
    await api.drain();
    await api.respond(exportGet, 200, exportStatusPayload(AUTO_ID));
    await api.drain();
    facts.unnamedStatus = api.text('modelUploadStatus');
    return facts;
  },

  /* F1.2-A 返修 4：顶部导航在“历史记录”之后新增同一排的“模型库”；上传、
     选择、来源可信确认、ONNX 导出状态与下载都集中在该独立页面，而直接训练与
     HPO 的初始权重选择器仍留在各自流程里，四种训练模式不受影响。 */
  async model_library_nav(api) {
    api.fireDomReady();
    await api.settle(pageHandler);

    const tabs = api.all.filter((e) => e.classList.contains('tab'));
    const pages = api.all.filter((e) => e.classList.contains('page'));
    const texts = tabs.map((t) => String(t.textContent).trim());
    const at = (el) => api.order.indexOf(el);
    const inside = (id, ancestorId) => {
      let node = api.$(id);
      while (node) {
        if (node.id === ancestorId) return true;
        node = node.parentNode;
      }
      return false;
    };

    const facts = {
      tabCount: tabs.length,
      tabTexts: texts,
      pageCount: pages.length,
      pageIds: pages.map((p) => p.id),
      // 六个页签在同一个容器里、同一排：switchPage 用同一下标驱动页签与页面
      oneRow: tabs.every((t) => t.parentNode === tabs[0].parentNode),
      libraryAfterHistory: at(tabs[texts.indexOf('模型库')])
        > at(tabs[texts.indexOf('历史记录')]),
      libraryIsAdjacentToHistory:
        texts[texts.indexOf('历史记录') + 1] === '模型库',
      // 四种训练模式的选择器与顺序不变
      modeValues: Array.prototype.map.call(
        api.$('tuningModeSelect').options, (o) => o.value),
    };

    facts.libraryPage = {
      upload: inside('modelUploadBlock', 'page5'),
      select: inside('libraryModelSelect', 'page5'),
      export: inside('modelExportBlock', 'page5'),
      uploadNotInHpoDraft: !inside('modelUploadBlock', 'hpoCreateDraft'),
      exportNotInHpoDraft: !inside('modelExportBlock', 'hpoCreateDraft'),
      // HPO 与直接训练各自的选择器仍然留在各自流程里
      hpoSelectStillBound: inside('hpoModelSelect', 'tuningForm'),
      hpoSelectNotOnLibraryPage: !inside('hpoModelSelect', 'page5'),
      trainSelectPresent: api.$('trainModelSelect') !== null,
      pageIsNotModeScoped: !api.$('page5').classList.contains('hpo-only')
        && !api.$('page5').classList.contains('non-hpo-only'),
    };

    // 模式切换只影响各自的配置区，不得把模型库里的控件一起显隐
    const displayOf = (id) => String(api.$(id).style.display || '');
    api.window.onTuningModeChange('hpo');
    await api.settle(pageHandler);
    const displayHpo = displayOf('modelExportBlock');
    const displayUploadHpo = displayOf('modelUploadBlock');
    api.window.onTuningModeChange('dry_run');
    await api.settle(pageHandler);
    facts.displayByMode = {
      hpo: displayHpo,
      dryRun: displayOf('modelExportBlock'),
      uploadHpo: displayUploadHpo,
      uploadDryRun: displayOf('modelUploadBlock'),
    };

    // 进入模型库页：刷新列表，页面成为唯一活动页
    api.window.switchPage(5);
    await api.drain();
    await api.respond((url) => url === '/api/models', 200, modelLibraryPayload());
    await api.drain();
    facts.activePageIds = pages.filter((p) => p.classList.contains('active'))
      .map((p) => p.id);
    facts.libraryValues = Array.prototype.map.call(
      api.$('libraryModelSelect').options, (o) => o.value);
    facts.reloadCalls = api.requestLog.filter((u) => u === '/api/models').length;
    // 模型库页自己的动态文案（选择器占位、来源标签、摘要、上传/导出提示与下载）：
    // 全部来自服务端按当前语言注入的词条，脚本里不写死任何一种语言。
    api.$('libraryModelSelect').value = MODEL_ID_MANAGED;
    api.$('libraryModelSelect').dispatch('change');
    await api.drain();
    await api.respond((url) => url.indexOf('/api/models/export?') === 0, 200,
      exportStatusPayload(MODEL_ID_MANAGED, {
        exports: { fp32: { model_id: MODEL_ID_MANAGED, precision: 'fp32',
                           name: 'yolov8n.onnx', size_bytes: 12400000,
                           download_url: '/api/models/export/download?model_id=x&precision=fp32' },
                   fp16: null } }));
    await api.drain();
    facts.libraryTexts = {
      placeholder: String(api.$('libraryModelSelect').options[0].textContent),
      options: Array.prototype.map.call(api.$('libraryModelSelect').options,
        (o) => String(o.textContent)),
      summary: api.text('libraryModelSummary'),
      exportHint: api.text('modelExportHint'),
      uploadStatus: api.text('modelUploadStatus'),
      downloadText: String(api.$('modelExportDownloadLink').textContent),
      uploadButton: String(api.$('modelUploadBtn').textContent),
      exportButton: String(api.$('modelExportBtn').textContent),
    };
    return facts;
  },

  /* A1: LLM tuning keeps its stream across a page-tab round trip. */
  async llm_scene_tab_roundtrip(api) {
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.fireDomReady();
    await api.settle(pageHandler);
    api.$('tuningForm').dispatch('submit', { preventDefault() {} });
    await api.drain();
    const hold = api.respondStreamHold('/tuning/start');
    await api.drain();
    await hold.push(sse({ status: 'running', run_id: 'tuning:aaaaaaaa-1111-4111-8111-111111111111',
                          event_seq: 1, message: '感知完成', step: 'perception' }));
    await api.flushTimeouts();
    const before = api.text('tuningLog');
    api.window.switchPage(0);
    await api.drain();
    api.window.switchPage(2);
    await api.drain();
    await hold.push(sse({ status: 'running', run_id: 'tuning:aaaaaaaa-1111-4111-8111-111111111111',
                          event_seq: 2, message: '决策完成', step: 'decision' }));
    await api.flushTimeouts();
    return {
      before: before,
      after: api.text('tuningLog'),
      progressVisible: api.visible('tuningProgress'),
      stopVisible: api.visible('stopTuningBtn'),
      startRequests: api.requestLog.filter((u) => u.indexOf('/tuning/start') >= 0).length,
      storedMode: api.window.localStorage.getItem('autoTune.selectedMode'),
    };
  },

  /* A2: an HPO formal-training monitor owns the shared monitor stream; a late
     LLM tuning event must still update the LLM card and must not be claimed by
     the HPO run's identity. */
  async llm_scene_hpo_roundtrip(api) {
    const llmRun = 'tuning:aaaaaaaa-1111-4111-8111-111111111111';
    const hpoRun = 'manual:bbbbbbbb-2222-4222-8222-222222222222';
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.fireDomReady();
    await api.settle(pageHandler);
    api.$('tuningForm').dispatch('submit', { preventDefault() {} });
    await api.drain();
    const hold = api.respondStreamHold('/tuning/start');
    await api.drain();
    await hold.push(sse({ status: 'running', run_id: llmRun, event_seq: 1,
                          message: '第一轮', step: 'perception' }));
    await api.flushTimeouts();

    api.setInput('tuningModeSelect', 'hpo');
    api.window.onTuningModeChange('hpo');
    await api.settle(defaultHandler);
    api.window.locateTrainingRun(hpoRun);
    await api.drain();
    const hpoHold = api.respondStreamHold((url) => url.indexOf('/api/runs/') >= 0);
    await api.drain();
    await hpoHold.push(sse({ event: 'training_log', run_id: hpoRun, event_seq: 1,
                             message: 'HPO 正式训练日志' }));
    await api.flushTimeouts();

    await hold.push(sse({ status: 'running', run_id: llmRun, event_seq: 2,
                          message: '第二轮', step: 'decision' }));
    await api.flushTimeouts();
    const llmLogWhileHpo = api.text('tuningLog');
    const monitorLog = api.text('monitorLog');

    api.setInput('tuningModeSelect', 'full');
    api.window.onTuningModeChange('full');
    await api.settle(pageHandler);
    return {
      llmLogWhileHpo: llmLogWhileHpo,
      llmLogAfterReturn: api.text('tuningLog'),
      monitorLog: monitorLog,
      llmProgressVisible: api.visible('tuningProgress'),
      hpoProgressVisible: api.visible('hpoProgressCard'),
      startRequests: api.requestLog.filter((u) => u.indexOf('/tuning/start') >= 0).length,
      storedMode: api.window.localStorage.getItem('autoTune.selectedMode'),
    };
  },

  /* A3: a page reload re-attaches to the server-owned tuning run, replays its
     events read-only and renders the terminal report card. */
  async llm_refresh_recovery(api) {
    const llmRun = 'tuning:aaaaaaaa-1111-4111-8111-111111111111';
    const state = { running: true, run_id: llmRun, run_kind: 'tuning',
                    status: 'running', phase: 'executing',
                    last_event: { seq: 5, type: 'run_event', at: '2026-11-19T00:00:00Z',
                                  message: '训练中' },
                    terminal_reason: null, run_name: null,
                    updated_at: '2026-11-19T00:00:00Z' };
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.window.localStorage.setItem('autoTune.lastTuningRunId', llmRun);
    api.fireDomReady();
    await api.settleExceptStream((url) => {
      if (url.indexOf('/api/tuning/status') >= 0) return { status: 200, body: state };
      return pageHandler(url);
    });
    const streamUrl = api.requestLog.filter((u) => u.indexOf('/api/runs/') >= 0)[0] || null;
    const rec = api.respondStreamHold((url) => url.indexOf('/api/runs/') >= 0);
    await api.drain();
    await rec.push(sse({ status: 'running', run_id: llmRun, event_seq: 6,
                         message: '恢复后的日志', step: 'execute' }));
    await rec.push(sse({ status: 'completed', run_id: llmRun, event_seq: 7,
                         message: '调优完成',
                         result: { best_iteration: 1, best_train_name: 'train77',
                                   best_metrics: { mAP50: 0.8, mAP50_95: 0.6,
                                                   precision: 0.7, recall: 0.9 },
                                   eval_mode: 'quick', final_summary_status: 'generated',
                                   llm_summary_status: 'ok' } }));
    const ptAsk = api.pending().find((u) => u.indexOf('/best-pt-status') >= 0) || null;
    if (ptAsk) {
      await api.respond('/best-pt-status', 200, {
        run_id: llmRun, run_name: 'train77', available: true,
        reason_code: null,
        download_url: '/api/experiments/' + encodeURIComponent(llmRun) +
          '/best-pt?run_name=train77',
      });
    }
    const ptBtn = api.$('llmBestPtBtn');
    const ptEnabled = !!(ptBtn && !ptBtn.disabled);
    if (ptBtn) ptBtn.dispatch('click');
    await api.flushTimeouts();
    await rec.end();
    return {
      streamUrl: streamUrl,
      statusText: api.text('tuningStatus'),
      logText: api.text('tuningLog'),
      bestVisible: api.visible('bestResult'),
      bestText: api.text('bestResultContent'),
      saveTarget: api.$('saveReportBtn') ? api.$('saveReportBtn').dataset.trainName : null,
      noteHidden: api.$('tuningRecoveryNote').classList.contains('hidden'),
      startRequests: api.requestLog.filter((u) => u.indexOf('/tuning/start') >= 0).length,
      analysisRequests: api.requestLog.filter((u) =>
        u.indexOf('/api/training/analyze') >= 0 || u.indexOf('/api/dataset/analyze') >= 0),
      storedRun: api.window.localStorage.getItem('autoTune.lastTuningRunId'),
      ptAsk: ptAsk,
      ptEnabled: ptEnabled,
      ptNote: api.text('llmBestPtNote'),
      downloads: api.downloads.slice(),
    };
  },

  /* The best iteration card disables PT when the file is not there, with a reason. */
  async llm_best_pt_missing(api) {
    const llmRun = 'tuning:bbbbbbbb-2222-4222-8222-222222222222';
    const state = { running: false, run_id: llmRun, run_kind: 'tuning',
                    status: 'completed', phase: 'terminal',
                    last_event: { seq: 9, type: 'tuning_terminal',
                                  at: '2026-11-19T00:00:00Z', message: '调优完成' },
                    terminal_reason: '调优完成', run_name: null,
                    updated_at: '2026-11-19T00:00:00Z' };
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.window.localStorage.setItem('autoTune.lastTuningRunId', llmRun);
    api.fireDomReady();
    await api.settleExceptStream((url) => {
      if (url.indexOf('/api/tuning/status') >= 0) return { status: 200, body: state };
      return pageHandler(url);
    });
    const rec = api.respondStream((url) => url.indexOf('/api/runs/') >= 0, [
      sse({ status: 'completed', run_id: llmRun, event_seq: 10,
            message: '调优完成',
            result: { best_iteration: 1, best_train_name: 'train9',
                      best_metrics: { mAP50: 0.4 }, eval_mode: 'quick',
                      final_summary_status: 'generated', llm_summary_status: 'ok' } }),
    ]);
    await rec;
    await api.respond('/best-pt-status', 200, {
      run_id: llmRun, run_name: 'train9', available: false,
      reason_code: 'BEST_PT_MISSING', download_url: null,
    });
    await api.flushTimeouts();
    const btn = api.$('llmBestPtBtn');
    return {
      bestVisible: api.visible('bestResult'),
      ptDisabled: !!(btn && btn.disabled),
      ptNote: api.text('llmBestPtNote'),
    };
  },

  /* A4: a terminal run whose controller is gone still restores a terminal
     status and says honestly that no report is available. */
  async llm_recovery_terminal_without_report(api) {
    const llmRun = 'tuning:cccccccc-3333-4333-8333-333333333333';
    const state = { running: false, run_id: llmRun, run_kind: 'tuning',
                    status: 'completed', phase: 'terminal',
                    last_event: { seq: 9, type: 'tuning_terminal',
                                  at: '2026-11-19T00:00:00Z', message: '调优完成' },
                    terminal_reason: '调优完成', run_name: null,
                    updated_at: '2026-11-19T00:00:00Z' };
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.window.localStorage.setItem('autoTune.lastTuningRunId', llmRun);
    api.fireDomReady();
    await api.settleExceptStream((url) => {
      if (url.indexOf('/api/tuning/status') >= 0) return { status: 200, body: state };
      return pageHandler(url);
    });
    const rec = api.respondStream((url) => url.indexOf('/api/runs/') >= 0, [
      sse({ status: 'completed', run_id: llmRun, event_seq: 10,
            message: '调优完成', replay_truncated: true }),
    ]);
    await rec;
    await api.flushTimeouts();
    return {
      statusText: api.text('tuningStatus'),
      noteVisible: !api.$('tuningRecoveryNote').classList.contains('hidden'),
      noteText: api.text('tuningRecoveryNote'),
      bestVisible: api.visible('bestResult'),
      startRequests: api.requestLog.filter((u) => u.indexOf('/tuning/start') >= 0).length,
    };
  },

  /* A5: invalid stored identifiers are cleared without touching a run stream. */
  async llm_recovery_invalid(api) {
    api.window.localStorage.setItem('autoTune.selectedMode', 'not-a-mode');
    api.window.localStorage.setItem('autoTune.lastTuningRunId', 'manual:not-a-tuning-run');
    api.fireDomReady();
    await api.settle(pageHandler);
    return {
      mode: api.$('tuningModeSelect').value,
      storedMode: api.window.localStorage.getItem('autoTune.selectedMode'),
      storedRun: api.window.localStorage.getItem('autoTune.lastTuningRunId'),
      runStreamRequests: api.requestLog.filter((u) => u.indexOf('/api/runs/') >= 0).length,
    };
  },

  /* A6: a running server task wins over a stale stored identifier. */
  async llm_recovery_server_wins(api) {
    const liveRun = 'tuning:dddddddd-4444-4444-8444-444444444444';
    const state = { running: true, run_id: liveRun, run_kind: 'tuning',
                    status: 'running', phase: 'executing',
                    last_event: { seq: 2, type: 'run_event', at: '2026-11-19T00:00:00Z',
                                  message: '运行中' },
                    terminal_reason: null, run_name: null,
                    updated_at: '2026-11-19T00:00:00Z' };
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.window.localStorage.setItem('autoTune.lastTuningRunId',
      'tuning:eeeeeeee-5555-4555-8555-555555555555');
    api.fireDomReady();
    await api.settleExceptStream((url) => {
      if (url.indexOf('/api/tuning/status') >= 0) return { status: 200, body: state };
      return pageHandler(url);
    });
    const streamUrl = api.requestLog.filter((u) => u.indexOf('/api/runs/') >= 0)[0] || null;
    const rec = api.respondStreamHold((url) => url.indexOf('/api/runs/') >= 0);
    await api.drain();
    await rec.push(sse({ status: 'running', run_id: liveRun, event_seq: 3,
                         message: '服务器任务日志' }));
    await api.flushTimeouts();
    return {
      streamUrl: streamUrl,
      logText: api.text('tuningLog'),
      storedRun: api.window.localStorage.getItem('autoTune.lastTuningRunId'),
      startRequests: api.requestLog.filter((u) => u.indexOf('/tuning/start') >= 0).length,
    };
  },

  /* A17: a fresh browser with no local storage adopts the server's completed
     tuning run and restores its persisted best result, read-only. */
  async llm_recovery_completed_without_storage(api) {
    const llmRun = 'tuning:aaaaaaaa-2222-4222-8222-222222222222';
    const result = {
      best_iteration: 2, best_train_name: 'train_new',
      best_metrics: { mAP50: 0.75, mAP50_95: 0.5, precision: 0.6, recall: 0.7 },
      eval_mode: 'quick', final_summary_status: 'generated', llm_summary_status: 'ok',
    };
    const state = { running: false, run_id: llmRun, run_kind: 'tuning',
                    status: 'completed', phase: 'terminal',
                    last_event: { seq: 9, type: 'tuning_terminal',
                                  at: '2026-11-24T00:00:00Z', message: '调优完成' },
                    terminal_reason: '调优完成', run_name: null,
                    updated_at: '2026-11-24T00:00:00Z', result: result };
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.fireDomReady();
    await api.settleExceptStream((url) => {
      if (url.indexOf('/api/tuning/status') >= 0) return { status: 200, body: state };
      return pageHandler(url);
    });
    const streamUrl = api.requestLog.filter((u) => u.indexOf('/api/runs/') >= 0)[0] || null;
    await api.respondStream((url) => url.indexOf('/api/runs/') >= 0, [
      sse({ status: 'completed', run_id: llmRun, event_seq: 10,
            message: '调优完成', replay_truncated: true, result: result }),
    ]);
    const ptAsk = api.pending().find((u) => u.indexOf('/best-pt-status') >= 0) || null;
    if (ptAsk) {
      await api.respond('/best-pt-status', 200, {
        run_id: llmRun, run_name: 'train_new', available: true, reason_code: null,
        download_url: '/api/experiments/' + encodeURIComponent(llmRun) +
          '/best-pt?run_name=train_new',
      });
    }
    const ptBtn = api.$('llmBestPtBtn');
    const browseBtn = api.$('llmBestBrowseBtn');
    if (ptBtn) ptBtn.dispatch('click', {});
    if (browseBtn) browseBtn.dispatch('click', {});
    await api.drain();
    const browseAsk = api.queued('/run-files');
    return {
      streamUrl: streamUrl,
      statusText: api.text('tuningStatus'),
      bestVisible: api.visible('bestResult'),
      bestText: api.text('bestResultContent'),
      saveTarget: api.$('saveReportBtn').dataset.trainName || null,
      storedRun: api.window.localStorage.getItem('autoTune.lastTuningRunId'),
      ptEnabled: !!(ptBtn && !ptBtn.disabled),
      browseEnabled: !!(browseBtn && !browseBtn.disabled),
      downloads: api.downloads.slice(),
      browseUrl: browseAsk ? browseAsk.url : null,
      startRequests: api.requestLog.filter((u) => u.indexOf('/tuning/start') >= 0).length,
      analysisRequests: api.requestLog.filter((u) =>
        u.indexOf('/api/training/analyze') >= 0 || u.indexOf('/api/dataset/analyze') >= 0),
    };
  },

  /* A18: a stale stored identifier must not hide the server's completed run. */
  async llm_recovery_stale_storage_adopts_server_result(api) {
    const staleRun = 'tuning:bbbbbbbb-3333-4333-8333-333333333333';
    const serverRun = 'tuning:bbbbbbbb-4444-4444-8444-444444444444';
    const result = {
      best_iteration: 1, best_train_name: 'train_server',
      best_metrics: { mAP50: 0.66 }, eval_mode: 'quick',
    };
    const state = { running: false, run_id: serverRun, run_kind: 'tuning',
                    status: 'completed', phase: 'terminal',
                    last_event: { seq: 4, type: 'tuning_terminal',
                                  at: '2026-11-24T00:00:00Z', message: '调优完成' },
                    terminal_reason: '调优完成', run_name: null,
                    updated_at: '2026-11-24T00:00:00Z', result: result };
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.window.localStorage.setItem('autoTune.lastTuningRunId', staleRun);
    api.fireDomReady();
    await api.settleExceptStream((url) => {
      if (url.indexOf('/api/tuning/status') >= 0) return { status: 200, body: state };
      return pageHandler(url);
    });
    const streamUrl = api.requestLog.filter((u) => u.indexOf('/api/runs/') >= 0)[0] || null;
    await api.respondStream((url) => url.indexOf('/api/runs/') >= 0, [
      sse({ status: 'completed', run_id: serverRun, event_seq: 5,
            message: '调优完成', replay_truncated: true, result: result }),
    ]);
    const ptAsk = api.pending().find((u) => u.indexOf('/best-pt-status') >= 0) || null;
    if (ptAsk) {
      await api.respond('/best-pt-status', 200, {
        run_id: serverRun, run_name: 'train_server', available: false,
        reason_code: 'BEST_PT_MISSING', download_url: null,
      });
    }
    await api.flushTimeouts();
    return {
      streamUrl: streamUrl,
      bestVisible: api.visible('bestResult'),
      bestText: api.text('bestResultContent'),
      saveTarget: api.$('saveReportBtn').dataset.trainName || null,
      storedRun: api.window.localStorage.getItem('autoTune.lastTuningRunId'),
      startRequests: api.requestLog.filter((u) => u.indexOf('/tuning/start') >= 0).length,
    };
  },

  /* A19: page opened while a task runs; the background completion arrives on
     the attached stream even though this browser never stored any run id. */
  async llm_recovery_background_completes_without_storage(api) {
    const llmRun = 'tuning:cccccccc-5555-4555-8555-555555555555';
    const running = { running: true, run_id: llmRun, run_kind: 'tuning',
                      status: 'running', phase: 'executing',
                      last_event: { seq: 2, type: 'run_event',
                                    at: '2026-11-24T00:00:00Z', message: '后台任务运行' },
                      terminal_reason: null, run_name: null,
                      updated_at: '2026-11-24T00:00:00Z', result: null };
    const result = {
      best_iteration: 1, best_train_name: 'train_bg',
      best_metrics: { mAP50: 0.41 }, eval_mode: 'quick',
    };
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.fireDomReady();
    await api.settleExceptStream((url) => {
      if (url.indexOf('/api/tuning/status') >= 0) return { status: 200, body: running };
      return pageHandler(url);
    });
    const rec = api.respondStreamHold((url) => url.indexOf('/api/runs/') >= 0);
    await api.drain();
    await rec.push(sse({ status: 'running', run_id: llmRun, event_seq: 3,
                         message: '后台任务运行中' }));
    await rec.push(sse({ status: 'completed', run_id: llmRun, event_seq: 4,
                         message: '调优完成', result: result }));
    const ptAsk = api.pending().find((u) => u.indexOf('/best-pt-status') >= 0) || null;
    if (ptAsk) {
      await api.respond('/best-pt-status', 200, {
        run_id: llmRun, run_name: 'train_bg', available: true, reason_code: null,
        download_url: '/api/experiments/' + encodeURIComponent(llmRun) +
          '/best-pt?run_name=train_bg',
      });
    }
    await api.flushTimeouts();
    return {
      statusText: api.text('tuningStatus'),
      bestVisible: api.visible('bestResult'),
      bestText: api.text('bestResultContent'),
      saveTarget: api.$('saveReportBtn').dataset.trainName || null,
      storedRun: api.window.localStorage.getItem('autoTune.lastTuningRunId'),
      startRequests: api.requestLog.filter((u) => u.indexOf('/tuning/start') >= 0).length,
    };
  },

  /* A20: a late initialization status reply must never override a task that was
     accepted while the query was in flight. */
  async llm_recovery_late_status_cannot_override_new_task(api) {
    const oldRun = 'tuning:dddddddd-6666-4666-8666-666666666666';
    const newRun = 'tuning:dddddddd-7777-4777-8777-777777777777';
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.fireDomReady();
    await api.drain();
    const initStatusPending = api.pending().some(
      (u) => u.indexOf('/api/tuning/status') >= 0);
    api.$('tuningForm').dispatch('submit', { preventDefault() {} });
    await api.drain();
    const hold = api.respondStreamHold('/tuning/start');
    await api.drain();
    await hold.push(sse({ status: 'running', run_id: newRun, event_seq: 1,
                          message: '任务 B' }));
    await api.flushTimeouts();
    await api.respond('/api/tuning/status', 200, {
      running: false, run_id: oldRun, run_kind: 'tuning', status: 'completed',
      phase: 'terminal',
      last_event: { seq: 9, type: 'tuning_terminal',
                    at: '2026-11-24T00:00:00Z', message: '旧任务完成' },
      terminal_reason: '调优完成', run_name: null,
      updated_at: '2026-11-24T00:00:00Z',
      result: { best_iteration: 1, best_train_name: 'train_old',
                best_metrics: { mAP50: 0.9 }, eval_mode: 'quick' },
    });
    await api.drain();
    return {
      initStatusPending: initStatusPending,
      statusText: api.text('tuningStatus'),
      logText: api.text('tuningLog'),
      bestVisible: api.visible('bestResult'),
      storedRun: api.window.localStorage.getItem('autoTune.lastTuningRunId'),
      startRequests: api.requestLog.filter((u) => u.indexOf('/tuning/start') >= 0).length,
    };
  },

  /* A7: stopping asks the server, then renders the authoritative terminal. */
  async llm_stop_uses_server_terminal(api) {
    const llmRun = 'tuning:ffffffff-6666-4666-8666-666666666666';
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.fireDomReady();
    await api.settle(pageHandler);
    api.$('tuningForm').dispatch('submit', { preventDefault() {} });
    await api.drain();
    const hold = api.respondStreamHold('/tuning/start');
    await api.drain();
    await hold.push(sse({ status: 'running', run_id: llmRun, event_seq: 1,
                          message: '训练中' }));
    await api.flushTimeouts();
    api.window.stopTuning();
    await api.drain();
    await api.respond('/tuning/stop', 200,
      { status: 'stopped', running: false, status_message: 'cancelled' });
    await api.drain();
    await api.respond('/api/tuning/status', 200, {
      running: false, run_id: llmRun, run_kind: 'tuning', status: 'cancelled',
      phase: 'terminal', terminal_reason: '训练已取消',
      last_event: { seq: 2, type: 'tuning_terminal', at: '2026-11-19T00:00:00Z',
                    message: '训练已取消' },
      run_name: null, updated_at: '2026-11-19T00:00:00Z' });
    await api.drain();
    await api.flushTimeouts();
    return {
      statusText: api.text('tuningStatus'),
      stopVisible: api.visible('stopTuningBtn'),
      startVisible: api.visible('startTuningBtn'),
      stopRequests: api.requestLog.filter((u) => u.indexOf('/tuning/stop') >= 0).length,
    };
  },

  /* A8: a failed stop POST must keep the running task monitored and stoppable. */
  async llm_stop_post_500_keeps_monitoring(api) {
    const llmRun = 'tuning:11111111-7777-4777-8777-777777777777';
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.fireDomReady();
    await api.settle(pageHandler);
    api.$('tuningForm').dispatch('submit', { preventDefault() {} });
    await api.drain();
    const hold = api.respondStreamHold('/tuning/start');
    await api.drain();
    await hold.push(sse({ status: 'running', run_id: llmRun, event_seq: 1, message: '运行中' }));
    await api.flushTimeouts();
    api.window.stopTuning();
    await api.drain();
    await api.respond('/tuning/stop', 500, { error_code: 'STOP_FAILED', error: 'boom' });
    await api.drain();
    await api.respond('/api/tuning/status', 200, {
      running: true, run_id: llmRun, run_kind: 'tuning', status: 'running',
      phase: 'executing', terminal_reason: null, run_name: null,
      last_event: { seq: 1, type: 'run_event', at: '2026-11-19T00:00:00Z' },
      updated_at: '2026-11-19T00:00:00Z' });
    await api.drain();
    const statusAfterFailure = api.text('tuningStatus');
    await hold.push(sse({ status: 'running', run_id: llmRun, event_seq: 2,
                          message: '失败后仍在监控' }));
    await api.flushTimeouts();
    return {
      statusAfterFailure: statusAfterFailure,
      logAfterFailure: api.text('tuningLog'),
      noteVisible: !api.$('tuningRecoveryNote').classList.contains('hidden'),
      noteText: api.text('tuningRecoveryNote'),
      refreshVisible: api.visible('tuningStateRefreshBtn'),
      stopVisible: api.visible('stopTuningBtn'),
      stopDisabled: !!api.$('stopTuningBtn').disabled,
      startVisible: api.visible('startTuningBtn'),
      startRequests: api.requestLog.filter((u) => u.indexOf('/tuning/start') >= 0).length,
    };
  },

  /* A9: a status query failure also keeps monitoring and the stop entry. */
  async llm_stop_status_500_keeps_monitoring(api) {
    const llmRun = 'tuning:22222222-8888-4888-8888-888888888888';
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.fireDomReady();
    await api.settle(pageHandler);
    api.$('tuningForm').dispatch('submit', { preventDefault() {} });
    await api.drain();
    const hold = api.respondStreamHold('/tuning/start');
    await api.drain();
    await hold.push(sse({ status: 'running', run_id: llmRun, event_seq: 1, message: '运行中' }));
    await api.flushTimeouts();
    api.window.stopTuning();
    await api.drain();
    await api.respond('/tuning/stop', 200,
      { status: 'stopped', running: false, status_message: 'cancelled' });
    await api.drain();
    await api.respond('/api/tuning/status', 500, { error: 'boom' });
    await api.drain();
    await hold.push(sse({ status: 'running', run_id: llmRun, event_seq: 2,
                          message: '状态失败后仍在监控' }));
    await api.flushTimeouts();
    return {
      statusText: api.text('tuningStatus'),
      logText: api.text('tuningLog'),
      noteVisible: !api.$('tuningRecoveryNote').classList.contains('hidden'),
      noteText: api.text('tuningRecoveryNote'),
      refreshVisible: api.visible('tuningStateRefreshBtn'),
      stopVisible: api.visible('stopTuningBtn'),
      stopDisabled: !!api.$('stopTuningBtn').disabled,
      startVisible: api.visible('startTuningBtn'),
    };
  },

  /* A10: a network failure of both the stop request and the status query. */
  async llm_stop_network_failure_keeps_monitoring(api) {
    const llmRun = 'tuning:33333333-9999-4999-8999-999999999999';
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.fireDomReady();
    await api.settle(pageHandler);
    api.$('tuningForm').dispatch('submit', { preventDefault() {} });
    await api.drain();
    const hold = api.respondStreamHold('/tuning/start');
    await api.drain();
    await hold.push(sse({ status: 'running', run_id: llmRun, event_seq: 1, message: '运行中' }));
    await api.flushTimeouts();
    api.window.stopTuning();
    await api.drain();
    await api.reject('/tuning/stop');
    await api.drain();
    await api.reject('/api/tuning/status');
    await api.drain();
    await hold.push(sse({ status: 'running', run_id: llmRun, event_seq: 2,
                          message: '网络失败后仍在监控' }));
    await api.flushTimeouts();
    return {
      statusText: api.text('tuningStatus'),
      logText: api.text('tuningLog'),
      noteVisible: !api.$('tuningRecoveryNote').classList.contains('hidden'),
      noteText: api.text('tuningRecoveryNote'),
      refreshVisible: api.visible('tuningStateRefreshBtn'),
      stopVisible: api.visible('stopTuningBtn'),
      stopDisabled: !!api.$('stopTuningBtn').disabled,
      startVisible: api.visible('startTuningBtn'),
    };
  },

  /* A11: server still running after stop -> restore a status button *and* a
     live read-only stream, then render the later terminal. */
  async llm_stop_running_reattaches_when_needed(api) {
    const llmRun = 'tuning:44444444-aaaa-4aaa-8aaa-aaaaaaaaaaaa';
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.fireDomReady();
    await api.settle(pageHandler);
    api.$('tuningForm').dispatch('submit', { preventDefault() {} });
    await api.drain();
    const hold = api.respondStreamHold('/tuning/start');
    await api.drain();
    await hold.push(sse({ status: 'running', run_id: llmRun, event_seq: 1, message: '原流' }));
    await api.flushTimeouts();
    await hold.end();
    api.window.stopTuning();
    await api.drain();
    await api.respond('/tuning/stop', 200,
      { status: 'stopped', running: false, status_message: 'cancelled' });
    await api.drain();
    await api.respond('/api/tuning/status', 200, {
      running: true, run_id: llmRun, run_kind: 'tuning', status: 'running',
      phase: 'executing', terminal_reason: null, run_name: null,
      last_event: { seq: 1, type: 'run_event', at: '2026-11-19T00:00:00Z' },
      updated_at: '2026-11-19T00:00:00Z' });
    await api.drain();
    const reattached = api.pending().some((u) => u.indexOf('/api/runs/') >= 0);
    const rec = api.respondStreamHold((url) => url.indexOf('/api/runs/') >= 0);
    await api.drain();
    await rec.push(sse({ status: 'cancelled', run_id: llmRun, event_seq: 2,
                         message: '训练已取消' }));
    await api.flushTimeouts();
    await rec.end();
    return {
      reattached: reattached,
      statusText: api.text('tuningStatus'),
      logText: api.text('tuningLog'),
      stopVisible: api.visible('stopTuningBtn'),
      startVisible: api.visible('startTuningBtn'),
    };
  },

  /* A12: a late stop reply from task A must not overwrite the accepted task B. */
  async llm_late_stop_response_does_not_override_new_task(api) {
    const runA = 'tuning:55555555-bbbb-4bbb-8bbb-bbbbbbbbbbbb';
    const runB = 'tuning:66666666-cccc-4ccc-8ccc-cccccccccccc';
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.fireDomReady();
    await api.settle(pageHandler);
    api.$('tuningForm').dispatch('submit', { preventDefault() {} });
    await api.drain();
    const holdA = api.respondStreamHold('/tuning/start');
    await api.drain();
    await holdA.push(sse({ status: 'running', run_id: runA, event_seq: 1, message: '任务 A' }));
    await api.flushTimeouts();
    api.window.stopTuning();
    await api.drain();
    // Before A's stop answers, a new task B is accepted (test drives the
    // server acceptance; the UI must switch scene identity).
    api.$('tuningForm').dispatch('submit', { preventDefault() {} });
    await api.drain();
    const holdB = api.respondStreamHold('/tuning/start');
    await api.drain();
    await holdB.push(sse({ status: 'running', run_id: runB, event_seq: 1, message: '任务 B' }));
    await api.flushTimeouts();
    const afterB = api.text('tuningLog');
    // A's late stop reply and its terminal state must be ignored.
    await api.respond('/tuning/stop', 200,
      { status: 'stopped', running: false, status_message: 'cancelled' });
    await api.drain();
    const lateStatusAsked = api.pending().some((u) => u.indexOf('/api/tuning/status') >= 0);
    // A's delayed EOF arrives after B owns the card: its finally must be inert.
    await holdA.end();
    await api.drain();
    return {
      afterB: afterB,
      statusText: api.text('tuningStatus'),
      logText: api.text('tuningLog'),
      stopVisible: api.visible('stopTuningBtn'),
      startVisible: api.visible('startTuningBtn'),
      storedRun: api.window.localStorage.getItem('autoTune.lastTuningRunId'),
      startRequests: api.requestLog.filter((u) => u.indexOf('/tuning/start') >= 0).length,
      lateStatusAsked: lateStatusAsked,
    };
  },

  /* A13: an old result card is not reused by a newly accepted task. */
  async llm_new_task_clears_old_result(api) {
    const oldRun = 'tuning:77777777-dddd-4ddd-8ddd-dddddddddddd';
    const newRun = 'tuning:88888888-eeee-4eee-8eee-eeeeeeeeeeee';
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.fireDomReady();
    await api.settle(pageHandler);
    api.$('tuningForm').dispatch('submit', { preventDefault() {} });
    await api.drain();
    const holdOld = api.respondStreamHold('/tuning/start');
    await api.drain();
    await holdOld.push(sse({ status: 'completed', run_id: oldRun, event_seq: 1,
                             message: '旧任务完成',
                             result: { best_iteration: 1, best_train_name: 'train_old',
                                       best_metrics: { mAP50: 0.9 }, eval_mode: 'quick' } }));
    await api.flushTimeouts();
    const oldVisible = api.visible('bestResult');
    const oldTarget = api.$('saveReportBtn').dataset.trainName;

    api.$('tuningForm').dispatch('submit', { preventDefault() {} });
    await api.drain();
    const holdNew = api.respondStreamHold('/tuning/start');
    await api.drain();
    const clearedOnAccept = !api.visible('bestResult');
    const clearedTarget = api.$('saveReportBtn').dataset.trainName;
    await holdNew.push(sse({ status: 'running', run_id: newRun, event_seq: 1,
                             message: '新任务运行' }));
    await api.flushTimeouts();
    const whileRunning = { visible: api.visible('bestResult'),
                           target: api.$('saveReportBtn').dataset.trainName || null };
    await holdNew.push(sse({ status: 'failed', run_id: newRun, event_seq: 2,
                             message: '新任务失败' }));
    await api.flushTimeouts();
    return {
      oldVisible: oldVisible,
      oldTarget: oldTarget,
      clearedOnAccept: clearedOnAccept,
      clearedTarget: clearedTarget || null,
      whileRunning: whileRunning,
      afterFailure: { visible: api.visible('bestResult'),
                      target: api.$('saveReportBtn').dataset.trainName || null,
                      statusText: api.text('tuningStatus'),
                      noteVisible: !api.$('tuningRecoveryNote').classList.contains('hidden') },
    };
  },

  /* A14: a rejected new start keeps the previous legal task context. */
  async llm_rejected_start_keeps_old_result(api) {
    const oldRun = 'tuning:99999999-ffff-4fff-8fff-ffffffffffff';
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.fireDomReady();
    await api.settle(pageHandler);
    api.$('tuningForm').dispatch('submit', { preventDefault() {} });
    await api.drain();
    const holdOld = api.respondStreamHold('/tuning/start');
    await api.drain();
    await holdOld.push(sse({ status: 'completed', run_id: oldRun, event_seq: 1,
                             message: '旧任务完成',
                             result: { best_iteration: 1, best_train_name: 'train_keep',
                                       best_metrics: { mAP50: 0.9 }, eval_mode: 'quick' } }));
    await api.flushTimeouts();
    api.$('tuningForm').dispatch('submit', { preventDefault() {} });
    await api.drain();
    await api.respond('/tuning/start', 422,
      { error_code: 'INVALID_MODE', error: 'rejected' });
    await api.drain();
    return {
      bestVisible: api.visible('bestResult'),
      saveTarget: api.$('saveReportBtn').dataset.trainName || null,
      statusText: api.text('tuningStatus'),
    };
  },

  /* A14b: a rejected second start keeps the running task's stop entry and
     monitoring; it must not hide the only way to stop the live task. */
  async llm_rejected_start_keeps_running_monitor(api) {
    const runA = 'tuning:12121212-3434-4434-8434-343434343434';
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.fireDomReady();
    await api.settle(pageHandler);
    api.$('tuningForm').dispatch('submit', { preventDefault() {} });
    await api.drain();
    const hold = api.respondStreamHold('/tuning/start');
    await api.drain();
    await hold.push(sse({ status: 'running', run_id: runA, event_seq: 1, message: '任务 A 运行中' }));
    await api.flushTimeouts();
    api.$('tuningForm').dispatch('submit', { preventDefault() {} });
    await api.drain();
    await api.respond('/tuning/start', 409,
      { error_code: 'RUN_ALREADY_ACTIVE', error: '已有活动调优运行' });
    await api.drain();
    const afterReject = {
      stopVisible: api.visible('stopTuningBtn'),
      startVisible: api.visible('startTuningBtn'),
      statusText: api.text('tuningStatus'),
    };
    await hold.push(sse({ status: 'running', run_id: runA, event_seq: 2,
                          message: '拒绝后仍在监控' }));
    await api.flushTimeouts();
    return {
      afterReject: afterReject,
      logText: api.text('tuningLog'),
      startRequests: api.requestLog.filter((u) => u.indexOf('/tuning/start') >= 0).length,
    };
  },

  /* A15: adopting a different run also switches result ownership. */
  async llm_recovery_switches_result_ownership(api) {
    const oldRun = 'tuning:aaaaaaaa-1111-4111-8111-111111111111';
    const newRun = 'tuning:bbbbbbbb-2222-4222-8222-222222222222';
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.fireDomReady();
    await api.settle(pageHandler);
    api.$('tuningForm').dispatch('submit', { preventDefault() {} });
    await api.drain();
    const holdOld = api.respondStreamHold('/tuning/start');
    await api.drain();
    await holdOld.push(sse({ status: 'completed', run_id: oldRun, event_seq: 1,
                             message: '旧任务完成',
                             result: { best_iteration: 1, best_train_name: 'train_old',
                                       best_metrics: { mAP50: 0.9 }, eval_mode: 'quick' } }));
    await api.flushTimeouts();
    await api.settle(pageHandler);
    api.window.localStorage.setItem('autoTune.lastTuningRunId', newRun);
    const recovered = api.window.initTuningRecovery();
    await api.drain();
    await api.respond('/api/tuning/status', 200, {
      running: true, run_id: newRun, run_kind: 'tuning', status: 'running',
      phase: 'executing', terminal_reason: null, run_name: null,
      last_event: { seq: 0, type: 'run_event', at: '2026-11-19T00:00:00Z' },
      updated_at: '2026-11-19T00:00:00Z' });
    await recovered;
    await api.drain();
    const rec = api.respondStreamHold((url) => url.indexOf('/api/runs/') >= 0);
    await api.drain();
    await api.flushTimeouts();
    return {
      bestVisible: api.visible('bestResult'),
      saveTarget: api.$('saveReportBtn').dataset.trainName || null,
      logText: api.text('tuningLog'),
      statusText: api.text('tuningStatus'),
    };
  },

  /* A16: a late EOF of the original start stream must not override an
     unconfirmed stop; the server is queried and the read-only stream restored. */
  async llm_stop_failure_then_delayed_eof(api) {
    const llmRun = 'tuning:13131313-1414-4414-8414-141414141414';
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.fireDomReady();
    await api.settle(pageHandler);
    api.$('tuningForm').dispatch('submit', { preventDefault() {} });
    await api.drain();
    const hold = api.respondStreamHold('/tuning/start');
    await api.drain();
    await hold.push(sse({ status: 'running', run_id: llmRun, event_seq: 1, message: '运行中' }));
    await api.flushTimeouts();
    api.window.stopTuning();
    await api.drain();
    await api.respond('/tuning/stop', 500, { error: 'stop failed' });
    await api.drain();
    await api.respond('/api/tuning/status', 500, { error: 'status failed' });
    await api.drain();
    await hold.end();
    await api.drain();
    const afterEof = {
      stopVisible: api.visible('stopTuningBtn'),
      startVisible: api.visible('startTuningBtn'),
      refreshVisible: api.visible('tuningStateRefreshBtn'),
      statusText: api.text('tuningStatus'),
      noteText: api.text('tuningRecoveryNote'),
    };
    await api.respond('/api/tuning/status', 200, {
      running: true, run_id: llmRun, run_kind: 'tuning', status: 'running',
      phase: 'executing', terminal_reason: null, run_name: null,
      last_event: { seq: 1, type: 'run_event', at: '2026-11-19T00:00:00Z' },
      updated_at: '2026-11-19T00:00:00Z' });
    await api.drain();
    const reattached = api.pending().some((u) => u.indexOf('/api/runs/') >= 0);
    const rec = api.respondStreamHold((url) => url.indexOf('/api/runs/') >= 0);
    await api.drain();
    await rec.push(sse({ status: 'cancelled', run_id: llmRun, event_seq: 2,
                         message: '训练已取消' }));
    await api.flushTimeouts();
    await rec.end();
    return {
      afterEof: afterEof,
      reattached: reattached,
      finalStatus: api.text('tuningStatus'),
      stopVisible: api.visible('stopTuningBtn'),
      startVisible: api.visible('startTuningBtn'),
      startRequests: api.requestLog.filter((u) => u.indexOf('/tuning/start') >= 0).length,
    };
  },

  /* A17: a delayed transport failure on the start stream behaves like EOF. */
  async llm_stop_failure_then_delayed_network_error(api) {
    const llmRun = 'tuning:15151515-1616-4616-8616-161616161616';
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.fireDomReady();
    await api.settle(pageHandler);
    api.$('tuningForm').dispatch('submit', { preventDefault() {} });
    await api.drain();
    const hold = api.respondStreamHold('/tuning/start');
    await api.drain();
    await hold.push(sse({ status: 'running', run_id: llmRun, event_seq: 1, message: '运行中' }));
    await api.flushTimeouts();
    api.window.stopTuning();
    await api.drain();
    await api.respond('/tuning/stop', 500, { error: 'stop failed' });
    await api.drain();
    await api.respond('/api/tuning/status', 500, { error: 'status failed' });
    await api.drain();
    await hold.fail('socket reset');
    await api.drain();
    const afterError = {
      stopVisible: api.visible('stopTuningBtn'),
      startVisible: api.visible('startTuningBtn'),
      refreshVisible: api.visible('tuningStateRefreshBtn'),
      logText: api.text('tuningLog'),
    };
    await api.respond('/api/tuning/status', 200, {
      running: false, run_id: llmRun, run_kind: 'tuning', status: 'cancelled',
      phase: 'terminal', terminal_reason: '训练已取消', run_name: null,
      last_event: { seq: 1, type: 'run_event', at: '2026-11-19T00:00:00Z' },
      updated_at: '2026-11-19T00:00:00Z' });
    await api.drain();
    return {
      afterError: afterError,
      finalStatus: api.text('tuningStatus'),
      stopVisible: api.visible('stopTuningBtn'),
      startVisible: api.visible('startTuningBtn'),
      startRequests: api.requestLog.filter((u) => u.indexOf('/tuning/start') >= 0).length,
    };
  },

  /* A18: stop accepted but still running, then the start stream EOFs. */
  async llm_stop_success_running_then_stream_eof(api) {
    const llmRun = 'tuning:17171717-1818-4818-8818-181818181818';
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.fireDomReady();
    await api.settle(pageHandler);
    api.$('tuningForm').dispatch('submit', { preventDefault() {} });
    await api.drain();
    const hold = api.respondStreamHold('/tuning/start');
    await api.drain();
    await hold.push(sse({ status: 'running', run_id: llmRun, event_seq: 1, message: '运行中' }));
    await api.flushTimeouts();
    api.window.stopTuning();
    await api.drain();
    await api.respond('/tuning/stop', 200,
      { status: 'stopped', running: false, status_message: 'cancelled' });
    await api.drain();
    await api.respond('/api/tuning/status', 200, {
      running: true, run_id: llmRun, run_kind: 'tuning', status: 'running',
      phase: 'executing', terminal_reason: null, run_name: null,
      last_event: { seq: 1, type: 'run_event', at: '2026-11-19T00:00:00Z' },
      updated_at: '2026-11-19T00:00:00Z' });
    await api.drain();
    await hold.end();
    await api.drain();
    const afterEof = {
      stopVisible: api.visible('stopTuningBtn'),
      startVisible: api.visible('startTuningBtn'),
    };
    await api.respond('/api/tuning/status', 200, {
      running: true, run_id: llmRun, run_kind: 'tuning', status: 'running',
      phase: 'executing', terminal_reason: null, run_name: null,
      last_event: { seq: 1, type: 'run_event', at: '2026-11-19T00:00:00Z' },
      updated_at: '2026-11-19T00:00:00Z' });
    await api.drain();
    const reattached = api.pending().some((u) => u.indexOf('/api/runs/') >= 0);
    const rec = api.respondStreamHold((url) => url.indexOf('/api/runs/') >= 0);
    await api.drain();
    await rec.push(sse({ status: 'completed', run_id: llmRun, event_seq: 2,
                         message: '调优完成',
                         result: { best_iteration: 1, best_train_name: 'train_eof',
                                   best_metrics: { mAP50: 0.7 }, eval_mode: 'quick' } }));
    await api.flushTimeouts();
    await rec.end();
    return {
      afterEof: afterEof,
      reattached: reattached,
      finalStatus: api.text('tuningStatus'),
      stopVisible: api.visible('stopTuningBtn'),
      startVisible: api.visible('startTuningBtn'),
      saveTarget: api.$('saveReportBtn').dataset.trainName || null,
    };
  },

  /* A19: late network rejection of a superseded stream-loss status query. */
  async llm_stale_loss_query_network_failure(api) {
    return staleLossQuery(api, () => api.reject('/api/tuning/status'));
  },

  /* A20: same stale query, HTTP 500. */
  async llm_stale_loss_query_http_500(api) {
    return staleLossQuery(api, () => api.respond('/api/tuning/status', 500, { error: 'late' }));
  },

  /* A21: same stale query, unparseable JSON body. */
  async llm_stale_loss_query_invalid_json(api) {
    return staleLossQuery(api, () => api.respondInvalidJson('/api/tuning/status', 200));
  },

  /* Folder picker lists folders only. A directory that has files but no
     subfolder is still selectable; its hint must not claim it is empty. */
  async dataset_home_contract(api) {
    api.fireDomReady();
    await api.settle(pageHandler);
    const home = api.window._DATASET_BROWSE_START;
    const old = api.$('datasetPathInput').value;
    api.window.browseFolder('datasetPathInput');
    await api.drain();
    const first = api.queued('/api/browse-folder');
    const firstPath = first.body.path;
    await api.respond('/api/browse-folder', 200, {path: home, parent: null, entries: []});
    const homeVisible = api.visible('browseHomeBtn');
    api.window.closeBrowseModal();
    const afterCancel = api.$('datasetPathInput').value;
    api.window.browseFolder('datasetPathInput');
    await api.drain();
    await api.respond('/api/browse-folder', 200, {path: home, parent: null, entries: []});
    api.window._loadBrowsePath(home + '/ds_home');
    await api.drain();
    await api.respond('/api/browse-folder', 200, {path: home + '/ds_home', parent: home, entries: []});
    const homeButton = api.$('browseHomeBtn');
    let homeRequest = null;
    if (homeButton) {
      homeButton.dispatch('click');
      await api.drain();
      homeRequest = api.queued('/api/browse-folder').body.path;
      await api.respond('/api/browse-folder', 200, {path: home, parent: null, entries: []});
    }
    api.window._loadBrowsePath(home + '/ds_home');
    await api.drain();
    await api.respond('/api/browse-folder', 200, {path: home + '/ds_home', parent: home, entries: []});
    api.$('browseSelectBtn').dispatch('click');
    const afterSelect = api.$('datasetPathInput').value;
    api.window.openDatasetRoot();
    await api.drain();
    const explicitRoot = api.queued('/api/browse-folder').body.path;
    api.window.closeBrowseModal();
    const afterRootCancel = api.$('datasetPathInput').value;
    await api.respond('/api/browse-folder', 200, {path: explicitRoot, parent: null, entries: []});
    api.setInput('trainingPathInput', '/old/training/result');
    api.window.browseFolder('trainingPathInput');
    await api.drain();
    const trainingRequest = api.queued('/api/browse-folder').body.path;
    return {home, old, firstPath, homeVisible, afterCancel, homeRequest,
            afterSelect, explicitRoot, afterRootCancel, trainingRequest,
            homeVisibleInTraining: api.visible('browseHomeBtn')};
  },

  async dataset_home_stale_response(api) {
    api.fireDomReady(); await api.settle(pageHandler);
    const home = api.window._DATASET_BROWSE_START;
    api.window.browseFolder('datasetPathInput');await api.drain();
    await api.respond('/api/browse-folder', 200, {path: home, parent: null, entries: []});
    const button = api.$('browseHomeBtn');
    if (!button) return {homeAvailable: false};
    let resolveOld = null;
    const realFetch = api.window.fetch;
    api.window.fetch = function(url, opts) {
      const body = JSON.parse(opts.body || '{}');
      if (String(url) === '/api/browse-folder' && body.path === home + '/older') {
        return new Promise((resolve) => { resolveOld = resolve; });
      }
      return realFetch(url, opts);
    };
    api.window._loadBrowsePath(home + '/older');await api.drain();
    button.dispatch('click');await api.drain();
    await api.respond('/api/browse-folder', 200, {path: home, parent: null, entries: []});
    resolveOld({ok: true, status: 200, json: () => Promise.resolve(
      {path: home + '/older', parent: home, entries: []})});
    await api.drain();
    return {homeAvailable: true, home, selected: api.$('browseModal').dataset.selectedPath,
            displayed: api.text('browseModalPath')};
  },

  async dataset_home_fallback(api) {
    api.fireDomReady(); await api.settle(pageHandler);
    const old = api.$('datasetPathInput').value;
    api.window.browseFolder('datasetPathInput');await api.drain();
    return {old, requested: api.queued('/api/browse-folder').body.path,
            homeVisible: api.visible('browseHomeBtn')};
  },

  async folder_browse_no_subfolders(api) {
    api.fireDomReady();
    await api.settle(pageHandler);
    api.setInput('datasetPathInput', 'E:/data/123');
    api.window.browseFolder('datasetPathInput');
    await api.drain();
    const ask = api.queued('/api/browse-folder');
    await api.respond('/api/browse-folder', 200, {
      path: 'E:/data/123', parent: 'E:/data',
      entries: [
        { name: 'a.jpg', is_dir: false, path: 'E:/data/123/a.jpg' },
        { name: 'labels.txt', is_dir: false, path: 'E:/data/123/labels.txt' },
      ],
      server_path: 'E:/data/123', truncated: false,
    });
    const fileRows = api.all.filter(
      (el) => el.className === 'browse-item' &&
        (String(el.textContent).indexOf('a.jpg') >= 0 ||
         String(el.textContent).indexOf('labels.txt') >= 0)).length;
    return {
      browsePath: ask ? (ask.body && ask.body.path) : null,
      bodyText: api.text('browseModalBody'),
      selectDisabled: api.$('browseSelectBtn').disabled,
      selectedPath: api.$('browseModal').dataset.selectedPath || null,
      fileRows: fileRows,
    };
  },

  /* B: the dataset page starts at the declared dataset root, offers the
     registered datasets, and only fills a path that is really selectable. */
  async dataset_quick_entry(api) {
    const root = api.window._DATASET_BROWSE_ROOT;
    api.fireDomReady();
    await api.settle(pageHandler);
    const initialInput = api.$('datasetPathInput').value;
    const options = Array.prototype.map.call(api.$('datasetQuickSelect').options,
      (o) => ({ value: o.value, text: String(o.textContent).trim(),
                disabled: !!o.disabled,
                available: o.getAttribute('data-available') }));
    api.setInput('datasetPathInput', '');
    api.window.browseFolder('datasetPathInput');
    await api.drain();
    const browseRequest = api.queued('/api/browse-folder');
    await api.respond('/api/browse-folder', 200,
      { path: root, parent: null, entries: [] });
    const available = options.find((o) => !o.disabled && o.value);
    const unavailable = options.find((o) => o.disabled);
    const select = api.$('datasetQuickSelect');
    select.value = available ? available.value : '';
    api.window.selectDatasetQuick(select);
    await api.drain();
    const afterSelect = api.$('datasetPathInput').value;
    const message = api.text('datasetQuickMessage');
    const requestsAfterSelect = api.requestLog.filter((u) => u.indexOf('/api/dataset/') >= 0);
    return {
      root: root,
      initialInput: initialInput,
      browsePath: browseRequest ? (browseRequest.body && browseRequest.body.path) : null,
      options: options,
      available: available || null,
      unavailable: unavailable || null,
      afterSelect: afterSelect,
      message: message,
      requestsAfterSelect: requestsAfterSelect,
      currentText: api.text('datasetQuickCurrent'),
    };
  },

  /* History: a visible PT entry and the same actions in the row context menu.
     The menu closes on an outside click / Escape; keyboard Enter activates the
     first item. Every action uses the indexed run identity, never a path. */
  async history_result_actions(api) {
    const runId = 'manual:00000000-0000-4000-8000-0000000000aa';
    const item = {
      run_id: runId, run_name: 'train5', source: 'manual',
      status: 'completed', analysis_status: 'completed',
      model_name: 'yolov8m.pt', task_type: 'detect',
      metrics: { mAP50: 0.8, mAP50_95: 0.5, precision: 0.7, recall: 0.6 },
      params: { model: 'yolov8m.pt', epochs: 100, batch: 16, imgsz: 640 },
      finished_at: '2026-11-20T00:00:00Z',
      artifact_availability: {
        run_dir: { available: true, reason_code: null },
        best_pt: { available: true, reason_code: null },
      },
    };
    api.fireDomReady();
    await api.settle((url) => {
      if (url.indexOf('/api/experiments?') >= 0) {
        return { status: 200, body: { items: [item], total: 1, limit: 25, offset: 0 } };
      }
      return pageHandler(url);
    });
    const body = api.$('historyBody');
    const row = body.children.find((c) =>
      c.className && c.className.indexOf('history-row') >= 0) || body.children[0];
    function findMenu() {
      const host = api.document.body;
      return (host && host.children.find((c) => c.id === 'historyContextMenu')) || null;
    }
    function openMenu() {
      row.dispatch('contextmenu', {
        preventDefault() {}, stopPropagation() {}, clientX: 120, clientY: 60,
        target: row,
      });
      return findMenu();
    }
    function openMenuByDelegation() {
      api.$('historyBody').dispatch('contextmenu', {
        preventDefault() {}, stopPropagation() {}, clientX: 10, clientY: 10,
        target: row,
      });
      return findMenu();
    }
    const menu = openMenuByDelegation();
    const labels = menu ? menu.children.map((c) => String(c.textContent)) : [];
    api.document.dispatch('click', {
      target: { closest: () => null }, preventDefault() {}, stopPropagation() {},
    });
    const closedByOutsideClick = findMenu() === null;

    const menuEsc = openMenuByDelegation();
    if (menuEsc) menuEsc.dispatch('keydown', { key: 'Escape', preventDefault() {} });
    const closedByEscape = findMenu() === null;

    const menuKeys = openMenuByDelegation();
    if (menuKeys) {
      menuKeys.dispatch('keydown', { key: 'Enter', preventDefault() {} });
    }
    await api.drain();
    const ptStatusAfterEnter = api.queued('/best-pt-status');
    await api.respond('/best-pt-status', 200, {
      run_id: runId, run_name: 'train5', available: true, reason_code: null,
      download_url: '/api/experiments/' + encodeURIComponent(runId) +
        '/best-pt?run_name=train5',
    });
    const downloadAfterEnter = api.downloads.slice();

    const ptButton = api.all.find((el) =>
      el.tagName === 'BUTTON' && el.textContent === 'PT' &&
      el.getAttribute('data-download-pt') !== null);
    if (ptButton) {
      api.$('historyBody').dispatch('click', {
        target: ptButton, stopPropagation() {},
      });
    }
    await api.respond('/best-pt-status', 200, {
      run_id: runId, run_name: 'train5', available: false,
      reason_code: 'BEST_PT_MISSING', download_url: null,
    });
    const alertsAfterMissingPt = api.alerts.slice();

    const menuCopy = openMenuByDelegation();
    if (menuCopy && menuCopy.children[2]) {
      menuCopy.children[2].dispatch('click', { stopPropagation() {} });
    }
    await api.drain();
    const locationAsk = api.queued('/run-location');
    await api.respond('/run-location', 200, {
      run_id: runId, run_name: 'train5',
      container_path: '/opt/auto-tune/detect/train5',
      server_path: '/srv/auto-tune/detect/train5',
    });
    return {
      runIdInRow: row.getAttribute('data-run-id'),
      labels: labels,
      closedByOutsideClick: closedByOutsideClick,
      closedByEscape: closedByEscape,
      ptStatusAsked: !!ptStatusAfterEnter,
      downloadAfterEnter: downloadAfterEnter,
      ptButtonVisible: !!ptButton,
      alertsAfterMissingPt: alertsAfterMissingPt,
      locationAsked: !!locationAsk,
      clipboard: api.clipboardWrites.slice(),
    };
  },

  /* Dataset page: snapshot location is shown with both spellings, copy works,
     and browsing is a read-only web listing (never a shell call). */
  async snapshot_location_entry(api) {
    api.fireDomReady();
    await api.settle(pageHandler);
    const copyButtons = api.all.filter((el) =>
      el.getAttribute && el.getAttribute('data-copy-text'));
    const serverCopy = copyButtons.find((el) =>
      String(el.getAttribute('data-copy-text')).indexOf('/srv/') === 0);
    if (serverCopy) serverCopy.dispatch('click', {});
    const browseButton = api.$('snapshotBrowseBtn');
    if (browseButton) browseButton.dispatch('click', {});
    await api.drain();
    const filesAsk = api.queued('/files');
    const snapshotId = 'a'.repeat(64);
    await api.respond('/files', 200, {
      snapshot_id: snapshotId, path: '',
      entries: [
        { name: 'data.yaml', type: 'file', size: 42, path: 'data.yaml' },
        { name: 'images', type: 'dir', size: null, path: 'images' },
      ],
      truncated: false,
      location: { container_path: '/opt/auto-tune/log/dataset_snapshots/' + snapshotId,
                  server_path: '/srv/auto-tune/log/dataset_snapshots/' + snapshotId },
    });
    return {
      copyButtons: copyButtons.length,
      clipboard: api.clipboardWrites.slice(),
      filesAsked: !!filesAsk,
      modalVisible: api.visible('artifactBrowserModal'),
      browserText: api.text('artifactBrowserBody'),
      locationText: api.text('snapshotLocation'),
      browserServerText: api.text('artifactBrowserServer'),
      browserPathText: api.text('artifactBrowserPath'),
    };
  },

  /* Ordinary training: the configured model_id is bound after the async
     controlled-library list, an explicit user choice survives refresh/reopen,
     a late response never overwrites a newer choice, and a missing configured
     weight stays visibly unavailable. */
  async training_default_model(api) {
    const models = modelLibraryPayload();
    async function openModalAndDefaults(defaultsBody) {
      api.window.showTrainModal();
      await api.drain();
      await api.respond('/api/models', 200, models);
      await api.drain();
      const asked = api.queued('/api/training/defaults');
      if (asked) {
        await api.respond('/api/training/defaults', 200,
                           defaultsBody || trainingDefaultsPayload());
      }
      return asked;
    }

    api.fireDomReady();
    await api.settle(pageHandler);

    await openModalAndDefaults();
    const boundValue = String(api.$('trainModelSelect').value || '');
    const boundHint = api.text('trainModelHint');
    const epochs = String(api.$('trainEpochs').value || '');
    const imgsz = String(api.$('trainImgsz').value || '');
    const batch = String(api.$('trainBatch').value || '');

    // the operator chooses another weight; a list refresh must keep it
    api.setInput('trainModelSelect', MODEL_ID_LEGACY);
    api.window.showTrainModal();
    await api.drain();
    await api.respond('/api/models', 200, models);
    await api.drain();
    if (api.queued('/api/training/defaults')) {
      await api.respond('/api/training/defaults', 200, trainingDefaultsPayload());
    }
    const afterRefresh = String(api.$('trainModelSelect').value || '');

    // reopening must not silently rewrite an explicit choice either
    api.window.hideTrainModal();
    api.window.showTrainModal();
    await api.drain();
    await api.respond('/api/models', 200, models);
    await api.drain();
    if (api.queued('/api/training/defaults')) {
      await api.respond('/api/training/defaults', 200, trainingDefaultsPayload());
    }
    const afterReopen = String(api.$('trainModelSelect').value || '');

    // a late default response arrives after the operator picked a weight
    api.setInput('trainModelSelect', '');
    api.window.hideTrainModal();
    api.window.showTrainModal();
    await api.drain();
    await api.respond('/api/models', 200, models);
    await api.drain();
    const lateAsk = api.queued('/api/training/defaults');
    api.setInput('trainModelSelect', MODEL_ID_LEGACY);
    await api.respond('/api/training/defaults', 200, trainingDefaultsPayload());
    const afterLate = String(api.$('trainModelSelect').value || '');

    // configured weight missing: explicit unavailable, never an n substitute
    api.setInput('trainModelSelect', '');
    api.window.hideTrainModal();
    api.window.showTrainModal();
    await api.drain();
    await api.respond('/api/models', 200, models);
    await api.drain();
    await api.respond('/api/training/defaults', 200, {
      model: { model_id: null, name: null, available: false,
               reason_code: 'MODEL_MISSING', source: null },
    });
    const missingValue = String(api.$('trainModelSelect').value || '');
    const missingHint = api.text('trainModelHint');

    // submit the bound identity: body.model_id === the displayed selection
    api.setInput('trainModelSelect', '');
    api.window.hideTrainModal();
    await openModalAndDefaults();
    api.setInput('trainDataYaml', '/data/datasets/demo/data.yaml');
    api.window.startTraining();
    await api.drain();
    const startAsk = api.queued('/api/training/start');
    const submitDisplayed = String(api.$('trainModelSelect').value || '');
    return {
      boundValue: boundValue,
      boundHint: boundHint,
      epochs: epochs,
      imgsz: imgsz,
      batch: batch,
      afterRefresh: afterRefresh,
      afterReopen: afterReopen,
      lateAsked: !!lateAsk,
      afterLate: afterLate,
      missingValue: missingValue,
      missingHint: missingHint,
      submitModelId: startAsk && startAsk.body ? startAsk.body.model_id : null,
      submitDisplayed: submitDisplayed,
    };
  },

  /* Dataset analysis success always lands on the dataset report scene, no
     matter which URL the operator entered from. */
  /* LLM 调优必须显式确认继承条件；未勾选不发起 /tuning/start。 */
  async llm_condition_required(api) {
    api.fireDomReady();
    await api.settle(pageHandler);
    const select = api.$('tuningModeSelect');
    select.value = 'keep_params';
    api.window.onTuningModeChange('keep_params');
    await api.drain();
    const confirm = api.$('llmConditionConfirm');
    if (confirm) confirm.checked = false;
    api.$('startTuningBtn').dispatch('click');
    await api.drain();
    return {
      queued: api.pending().some((u) => u.indexOf('/tuning/start') >= 0),
      status: api.text('tuningStatus'),
    };
  },

  async dataset_analyze_navigation(api) {
    api.fireDomReady();
    await api.settle(pageHandler);
    api.setInput('datasetPathInput', '/data/datasets/demo');
    api.window.analyzeDatasetFolder();
    await api.drain();
    const asked = api.queued('/api/dataset/analyze-folder');
    await api.respond('/api/dataset/analyze-folder', 200, { status: 'success' });
    await api.flushTimeouts();
    return {
      asked: !!asked,
      href: api.window.location.href,
      status: api.text('uploadStatus'),
    };
  },

  async dataset_analyze_failure(api) {
    api.fireDomReady();
    await api.settle(pageHandler);
    api.setInput('datasetPathInput', '/data/datasets/missing');
    api.window.analyzeDatasetFolder();
    await api.drain();
    await api.respond('/api/dataset/analyze-folder', 200,
                      { status: 'error', error: 'bad folder', error_code: 'X' });
    await api.flushTimeouts();
    return {
      href: api.window.location.href,
      status: api.text('uploadStatus'),
      buttonDisabled: !!api.$('datasetAnalyzeBtn').disabled,
    };
  },

  async snapshot_navigation(api) {
    api.fireDomReady();
    await api.settle(pageHandler);
    api.setInput('splitRatio', '0.2');
    api.setInput('splitSeed', '42');
    api.window.splitDataset();
    await api.drain();
    await api.respond('/api/dataset/split', 200,
                      { status: 'success', train_count: 3, val_count: 1,
                        reused: false });
    await api.flushTimeouts();
    return {
      href: api.window.location.href,
      status: api.text('splitStatus'),
    };
  },

  async snapshot_navigation_failure(api) {
    api.fireDomReady();
    await api.settle(pageHandler);
    api.setInput('splitRatio', '0.2');
    api.setInput('splitSeed', '42');
    api.window.splitDataset();
    await api.drain();
    await api.respond('/api/dataset/split', 400,
                      { status: 'error', error: 'conflict' });
    await api.flushTimeouts();
    return {
      href: api.window.location.href,
      status: api.text('splitStatus'),
      buttonDisabled: !!api.$('splitBtn').disabled,
    };
  },

  /* Training-result analysis keeps its in-place summary instead of reloading
     away from it. */
  async training_analysis_stays(api) {
    api.fireDomReady();
    await api.settle(pageHandler);
    api.setInput('trainingPathInput', '/opt/auto-tune/detect/train1');
    api.window.analyzeTrainingFolder();
    await api.drain();
    await api.respond('/api/training/analyze-folder', 200, {
      status: 'success',
      summary: { total_runs: 1, run_name: 'train1', best_mAP50: 0.5,
                 avg_mAP50: 0.5, runs_with_issues: 0, common_issues: [] },
    });
    await api.flushTimeouts();
    return {
      href: api.window.location.href,
      resultVisible: api.visible('trainingAnalysisResult'),
      status: api.text('trainingUploadStatus'),
    };
  },

  /* 分析结果里的合法零指标必须显示 0，不能因 `|| '-'` 变成缺失；真正的缺值
     才显示“—”。 */
  async training_analysis_zero_metric(api) {
    api.fireDomReady();
    await api.settle(pageHandler);
    const readRows = () => {
      const content = api.$('trainingAnalysisContent');
      const table = content && content.children.find((c) => c.tagName === 'TABLE');
      if (!table) return [];
      return table.children
        .filter((r) => r.tagName === 'TR')
        .map((r) => r.children.map((td) => String(td.textContent)));
    };
    api.setInput('trainingPathInput', '/opt/auto-tune/detect/train1');
    api.window.analyzeTrainingFolder();
    await api.drain();
    await api.respond('/api/training/analyze-folder', 200, {
      status: 'success',
      summary: { total_runs: 1, run_name: 'train1', best_mAP50: 0, avg_mAP50: 0,
                 runs_with_issues: 0, epochs: 10, best_epoch: 5, common_issues: [] },
    });
    await api.flushTimeouts();
    const zero = readRows();
    // 缺值响应：best/avg 明确缺失时必须显示“—”
    api.window.analyzeTrainingFolder();
    await api.drain();
    await api.respond('/api/training/analyze-folder', 200, {
      status: 'success',
      summary: { total_runs: 1, run_name: 'train1', best_mAP50: null,
                 avg_mAP50: null, runs_with_issues: null, epochs: 10,
                 best_epoch: 5, common_issues: [] },
    });
    await api.flushTimeouts();
    return { zero: zero, missing: readRows() };
  },

  /* Without AUTO_TUNE_PATH_MAPPINGS the copy action is disabled with a stable
     reason; the controlled read-only browser still works and shows the
     container path only as auxiliary information. */
  async history_actions_without_server_mapping(api) {
    const runId = 'manual:00000000-0000-4000-8000-0000000000cc';
    const item = {
      run_id: runId, run_name: 'train7', source: 'manual',
      status: 'completed', analysis_status: 'completed',
      model_name: 'yolov8m.pt', task_type: 'detect',
      metrics: { mAP50: 0.7 },
      params: { model: 'yolov8m.pt', epochs: 100 },
      finished_at: '2026-11-20T00:00:00Z',
      artifact_availability: {
        run_dir: { available: true, reason_code: null },
        best_pt: { available: false, reason_code: 'BEST_PT_MISSING' },
      },
    };
    api.fireDomReady();
    // The harness's minimal DOM has no id selector, so the page's own
    // DOMContentLoaded hook cannot see #page4; the filter entry is the same
    // production function the history page uses for its rows.
    api.window.filterHistory();
    await api.settle((url) => {
      if (url.indexOf('/api/experiments?') >= 0) {
        return { status: 200, body: { items: [item], total: 1, limit: 25, offset: 0 } };
      }
      return pageHandler(url);
    });
    function findMenu() {
      const host = api.document.body;
      return (host && host.children.find((c) => c.id === 'historyContextMenu')) || null;
    }
    function openMenu() {
      api.$('historyBody').dispatch('contextmenu', {
        preventDefault() {}, stopPropagation() {}, clientX: 10, clientY: 10,
        target: api.$('historyBody').children[0],
      });
      return findMenu();
    }

    // Copy from the context menu: no server path -> explanation, no clipboard
    const menuCopy = openMenu();
    if (menuCopy && menuCopy.children[2]) {
      menuCopy.children[2].dispatch('click', { stopPropagation() {} });
    }
    await api.drain();
    await api.respond('/run-location', 200, {
      run_id: runId, run_name: 'train7',
      container_path: '/opt/auto-tune/detect/train7', server_path: null,
    });
    const clipboardAfterCopy = api.clipboardWrites.slice();
    const alertsAfterCopy = api.alerts.slice();

    // Browse from the same menu still opens the controlled listing
    const menuBrowse = openMenu();
    if (menuBrowse && menuBrowse.children[1]) {
      menuBrowse.children[1].dispatch('click', { stopPropagation() {} });
    }
    await api.drain();
    const browseAsk = api.queued('/run-files');
    await api.respond('/run-files', 200, {
      run_id: runId, run_name: 'train7', path: '',
      entries: [{ name: 'weights', type: 'dir', size: null, path: 'weights' },
                { name: 'results.csv', type: 'file', size: 10, path: 'results.csv' }],
      truncated: false,
      location: { container_path: '/opt/auto-tune/detect/train7', server_path: null },
    });

    // The visible button and the context menu open the same target
    const visibleBrowse = api.all.find((el) =>
      el.tagName === 'BUTTON' &&
      el.getAttribute('data-browse-results') !== null &&
      el.getAttribute('data-run-id') === runId);
    const browserServerText = api.text('artifactBrowserServer');
    const browserPathText = api.text('artifactBrowserPath');
    const browserCopy = api.$('artifactBrowserCopy');
    const browserCopyDisabled = !!(browserCopy && browserCopy.disabled);
    api.window.closeArtifactBrowser();
    if (visibleBrowse) visibleBrowse.dispatch('click', { stopPropagation() {} });
    else api.window.openRunBrowser(runId, 'train7');
    await api.drain();
    const secondBrowseAsk = api.queued('/run-files');
    await api.respond('/run-files', 200, {
      run_id: runId, run_name: 'train7', path: '',
      entries: [{ name: 'weights', type: 'dir', size: null, path: 'weights' }],
      truncated: false,
      location: { container_path: '/opt/auto-tune/detect/train7', server_path: null },
    });

    // A different task must not reuse the previous browser target
    api.window.closeArtifactBrowser();
    api.window.openRunBrowser('manual:00000000-0000-4000-8000-0000000000dd', 'train8');
    await api.drain();
    const thirdBrowseAsk = api.queued('/run-files');

    return {
      clipboardAfterCopy: clipboardAfterCopy,
      alertsAfterCopy: alertsAfterCopy,
      browseUrl: browseAsk ? browseAsk.url : null,
      secondBrowseUrl: secondBrowseAsk ? secondBrowseAsk.url : null,
      thirdBrowseUrl: thirdBrowseAsk ? thirdBrowseAsk.url : null,
      visibleBrowsePresent: !!visibleBrowse,
      browserServerText: browserServerText,
      browserPathText: browserPathText,
      browserCopyDisabled: browserCopyDisabled,
    };
  },

  /* History detail modal exposes the same identity-bound result actions as the
     row and its context menu. */
  async history_detail_result_actions(api) {
    const runId = 'manual:00000000-0000-4000-8000-0000000000ee';
    api.fireDomReady();
    await api.settle(pageHandler);
    api.window.showExperimentDetail(runId);
    await api.drain();
    await api.respond('/api/experiments/' + encodeURIComponent(runId), 200, {
      run_id: runId, run_name: 'trainA', source: 'manual', status: 'completed',
      params: {}, metrics: {}, artifacts: [], dataset: null,
    });
    const browseBtn = api.all.find((el) =>
      el.tagName === 'BUTTON' &&
      el.getAttribute('data-browse-results') !== null &&
      el.getAttribute('data-run-id') === runId);
    if (browseBtn) browseBtn.dispatch('click', {});
    await api.drain();
    const browseAsk = api.queued('/run-files');
    return {
      browsePresent: !!browseBtn,
      browseUrl: browseAsk ? browseAsk.url : null,
      modalVisible: api.visible('expDetailModal'),
    };
  },

  /* LLM best-iteration card: the download URL and the result-directory entry
     both carry the current run identity (run_id + best_train_name). */
  async llm_best_pt_identity(api) {
    const llmRun = 'tuning:dddddddd-4444-4444-8444-444444444444';
    const state = { running: false, run_id: llmRun, run_kind: 'tuning',
                    status: 'completed', phase: 'terminal',
                    last_event: { seq: 9, type: 'tuning_terminal',
                                  at: '2026-11-20T00:00:00Z', message: '调优完成' },
                    terminal_reason: '调优完成', run_name: null,
                    updated_at: '2026-11-20T00:00:00Z' };
    api.window.localStorage.setItem('autoTune.selectedMode', 'full');
    api.window.localStorage.setItem('autoTune.lastTuningRunId', llmRun);
    api.fireDomReady();
    await api.settleExceptStream((url) => {
      if (url.indexOf('/api/tuning/status') >= 0) return { status: 200, body: state };
      return pageHandler(url);
    });
    const rec = api.respondStream((url) => url.indexOf('/api/runs/') >= 0, [
      sse({ status: 'completed', run_id: llmRun, event_seq: 10,
            message: '调优完成',
            result: { best_iteration: 1, best_train_name: 'train9',
                      best_metrics: { mAP50: 0.4 }, eval_mode: 'quick',
                      final_summary_status: 'generated', llm_summary_status: 'ok' } }),
    ]);
    await rec;
    await api.respond('/best-pt-status', 200, {
      run_id: llmRun, run_name: 'train9', available: true, reason_code: null,
      download_url: '/api/experiments/' + encodeURIComponent(llmRun) +
        '/best-pt?run_name=train9',
    });
    await api.flushTimeouts();
    const ptBtn = api.$('llmBestPtBtn');
    const browseBtn = api.$('llmBestBrowseBtn');
    if (ptBtn) ptBtn.dispatch('click', {});
    const downloads = api.downloads.slice();
    if (browseBtn) browseBtn.dispatch('click', {});
    await api.drain();
    const browseAsk = api.queued('/run-files');
    return {
      ptEnabled: !!(ptBtn && !ptBtn.disabled),
      browseEnabled: !!(browseBtn && !browseBtn.disabled),
      downloads: downloads,
      browseUrl: browseAsk ? browseAsk.url : null,
    };
  },
};

// Scenarios that drive the whole page must be given a *rendered* single_page.html
// (the training-monitor projections depend on the Jinja context).
for (const name of ['mode_submission', 'weight_library_ui', 'weight_upload',
                    'onnx_export_ui', 'model_library_nav', 'upload_autoname',
                    'llm_regions_hidden_in_hpo_mode',
                    'monitor_first_paint', 'monitor_terminal_metrics',
                    'monitor_result_projection', 'monitor_stream_parity',
                    'monitor_epochs_contract', 'formal_monitor_reuse',
                    'hpo_monitor_ownership', 'hpo_monitor_full_state',
                    'hpo_formal_monitor_convergence', 'hpo_formal_monitor_failure',
                    'hpo_formal_polling_after_accept',
                    'hpo_formal_polling_coalesces_inflight_tick',
                    'hpo_formal_polling_switch_study',
                    'llm_scene_tab_roundtrip', 'llm_scene_hpo_roundtrip',
                    'llm_refresh_recovery', 'llm_best_pt_missing',
                    'llm_recovery_terminal_without_report',
                    'llm_recovery_invalid', 'llm_recovery_server_wins',
                    'llm_recovery_completed_without_storage',
                    'llm_recovery_stale_storage_adopts_server_result',
                    'llm_recovery_background_completes_without_storage',
                    'llm_recovery_late_status_cannot_override_new_task',
                    'llm_stop_uses_server_terminal',
                    'llm_stop_post_500_keeps_monitoring',
                    'llm_stop_status_500_keeps_monitoring',
                    'llm_stop_network_failure_keeps_monitoring',
                    'llm_stop_running_reattaches_when_needed',
                    'llm_late_stop_response_does_not_override_new_task',
                    'llm_new_task_clears_old_result',
                    'llm_rejected_start_keeps_old_result',
                    'llm_rejected_start_keeps_running_monitor',
                    'llm_recovery_switches_result_ownership',
                    'llm_stop_failure_then_delayed_eof',
                    'llm_stop_failure_then_delayed_network_error',
                    'llm_stop_success_running_then_stream_eof',
                    'llm_stale_loss_query_network_failure',
                    'llm_stale_loss_query_http_500',
                    'llm_stale_loss_query_invalid_json',
                    'folder_browse_no_subfolders',
                    'dataset_quick_entry', 'history_result_actions',
                    'snapshot_location_entry', 'training_default_model',
                    'llm_condition_required',
                    'dataset_analyze_navigation', 'dataset_analyze_failure',
                    'snapshot_navigation', 'snapshot_navigation_failure',
                    'training_analysis_stays', 'training_analysis_zero_metric',
                    'history_actions_without_server_mapping',
                    'history_detail_result_actions',
                    'llm_best_pt_identity',
                    'verification_takeover', 'verification_cancel',
                    'verification_start_failure', 'verification_refresh_reconnect',
                    'verification_stop_targets_run',
                    'verification_late_success_study_switch',
                    'verification_late_http_error_study_switch',
                    'verification_late_network_error_study_switch',
                    'verification_late_eof_study_switch',
                    'verification_late_invalid_json_study_switch',
                    'verification_late_after_roundtrip',
                    'verification_late_after_mode_leave',
                    'verification_late_after_formal_view',
                    'verification_new_request_replaces_old',
                    'verification_cancel_rejection_is_handled']) {
  SCENARIOS[name].needsPage = true;
}

async function captureSubmittedRatio(api, kind, ratio) {
  if (kind === 'hpo') {
    await bootstrap(api);
    api.setInput('hpoBudget', '5');
    api.setInput('hpoEpochs', '20');
    api.setInput('hpoTrainRatio', String(ratio));
    api.setInput('llmTrainRatio', '80');
    api.window.hpoCreateAndStart();
    await api.drain();
    const asked = api.queued((url) => url === '/api/hpo/studies');
    return { displayed: api.$('hpoTrainRatio').value,
             request: asked ? asked.body : null };
  }
  api.fireDomReady();
  await api.settle(pageHandler);
  api.setInput('tuningModeSelect', 'full');
  api.window.onTuningModeChange('full');
  await api.settle(pageHandler);
  api.setInput('hpoTrainRatio', '80');
  api.setInput('llmTrainRatio', String(ratio));
  api.$('llmTrainRatio').dispatch('input');
  await api.drain();
  api.$('llmConditionConfirm').checked = true;
  api.$('startTuningBtn').dispatch('click');
  await api.drain();
  const asked = api.queued((url) => url === '/tuning/start');
  return { displayed: api.$('llmTrainRatio').value,
           request: asked ? asked.body : null };
}

for (const ratio of [20, 37, 100]) SCENARIOS['ratio_llm_' + ratio].needsPage = true;
for (const name of ['dataset_home_contract', 'dataset_home_stale_response',
                    'dataset_home_fallback']) SCENARIOS[name].needsPage = true;

async function main() {
  const scenario = process.argv[2];
  const uiDir = process.argv[3] || path.resolve(__dirname, '..', '..', 'ui');
  const pageHtml = process.argv[4] || null;
  if (!SCENARIOS[scenario]) {
    process.stderr.write('unknown scenario: ' + scenario + '\n');
    process.exit(2);
  }
  if (SCENARIOS[scenario].needsPage && !pageHtml) {
    process.stderr.write('scenario needs a rendered page: ' + scenario + '\n');
    process.exit(2);
  }
  const api = createHarness({ uiDir, pageHtml });
  let result;
  try {
    result = await SCENARIOS[scenario](api);
  } catch (err) {
    process.stdout.write(JSON.stringify({ error: String(err && err.stack || err) }) + '\n');
    process.exit(1);
  }
  process.stdout.write(JSON.stringify(result, null, 2) + '\n');
}

if (require.main === module) main();
