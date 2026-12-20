/* Re:Solution's landing area and progress stepper (DESIGN "v1.3 UI refresh").
   - The before/after demo: drag, click or use the arrow keys; while nobody touches it, it sweeps across
     once every few seconds (never with "reduce motion", never once someone has used it).
   - The hero folds to a short title once pictures are in, so the page stays short.
   - The stepper (Add, Size, Quality, Save, Upscale) follows the steps below: it shows each step's choice,
     ticks the finished ones, marks the one to do now, and takes you to a step when clicked.
   It only reads the page that app.js keeps up to date (the steps' data-state and summaries, the tray, the
   action bar), so app.js needs nothing from it. A plain script, like the rest: no modules, no build. */
(function () {
  'use strict';

  const motionOK = () => !(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const $ = (selector, root) => (root || document).querySelector(selector);

  /* ---------- The before/after demo ---------- */

  function clamp(value) {
    return Math.min(100, Math.max(0, value));
  }

  /** The words a screen reader hears for a divider position (0 = all after, 100 = all before). */
  function demoValueText(pos) {
    const before = Math.round(clamp(pos));
    if (before <= 0) return 'All after';
    if (before >= 100) return 'All before';
    if (before === 50) return 'Half before, half after';
    return `${before}% before, ${100 - before}% after`;
  }

  /** The new position after a key press, or null for keys the slider doesn't use. */
  function demoKeyStep(key, pos, shift) {
    const step = shift ? 10 : 5;
    switch (key) {
      case 'ArrowLeft': case 'ArrowDown': return clamp(pos - step);
      case 'ArrowRight': case 'ArrowUp': return clamp(pos + step);
      case 'PageDown': return clamp(pos - 20);
      case 'PageUp': return clamp(pos + 20);
      case 'Home': return 0;
      case 'End': return 100;
      default: return null;
    }
  }

  function setupDemo() {
    const frame = $('#demo-frame');
    if (!frame) return;
    let pos = 50;
    let touched = false;
    let dragging = false;
    let sweep = 0; // the running sweep's animation frame, 0 when none
    let timer = 0;
    let visible = true;

    function show(value) {
      pos = clamp(value);
      frame.style.setProperty('--pos', `${pos}%`);
      frame.setAttribute('aria-valuenow', String(Math.round(pos)));
      frame.setAttribute('aria-valuetext', demoValueText(pos));
    }

    function stopSweep() {
      if (sweep) cancelAnimationFrame(sweep);
      sweep = 0;
      clearTimeout(timer);
    }

    function interact() {
      touched = true;
      stopSweep();
    }

    function fromPointer(event) {
      const box = frame.getBoundingClientRect();
      if (box.width > 0) show(((event.clientX - box.left) / box.width) * 100);
    }

    frame.addEventListener('pointerdown', (event) => {
      if (event.button !== undefined && event.button !== 0) return;
      interact();
      dragging = true;
      frame.classList.add('is-dragging');
      try { frame.setPointerCapture(event.pointerId); } catch (e) { /* an old browser: dragging still works inside */ }
      fromPointer(event);
    });
    frame.addEventListener('pointermove', (event) => { if (dragging) fromPointer(event); });
    const end = () => { dragging = false; frame.classList.remove('is-dragging'); };
    frame.addEventListener('pointerup', end);
    frame.addEventListener('pointercancel', end);
    frame.addEventListener('lostpointercapture', end);
    frame.addEventListener('keydown', (event) => {
      const next = demoKeyStep(event.key, pos, event.shiftKey);
      if (next === null) return;
      event.preventDefault();
      interact();
      show(next);
    });
    frame.addEventListener('focus', interact);

    // A one-off sweep, 50 -> 22 -> 78 -> 50, then a pause; only while idle and on screen.
    const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
    const legs = [[50, 22], [22, 78], [78, 50]];
    const legMs = 1100;
    function runSweep() {
      if (touched || !visible || document.hidden || !motionOK()) { schedule(); return; }
      const start = performance.now();
      const frameStep = (now) => {
        if (touched) return;
        const t = (now - start) / legMs;
        const leg = Math.floor(t);
        if (leg >= legs.length) { show(50); sweep = 0; schedule(); return; }
        const [from, to] = legs[leg];
        show(from + (to - from) * ease(t - leg));
        sweep = requestAnimationFrame(frameStep);
      };
      sweep = requestAnimationFrame(frameStep);
    }
    function schedule(delay) {
      clearTimeout(timer);
      if (touched || !motionOK()) return;
      timer = setTimeout(runSweep, delay === undefined ? 7000 : delay);
    }

    if ('IntersectionObserver' in window) {
      new IntersectionObserver((entries) => { visible = entries.some((entry) => entry.isIntersecting); }).observe(frame);
    }
    show(50);
    schedule(1200);
  }

  /* ---------- The hero folds away once pictures are in ---------- */

  function setupHero() {
    const intro = $('#photos-intro');
    const tray = $('#photo-tray');
    const samples = $('#sample-row');
    const sampleButton = $('#hero-sample');
    if (!intro || !tray) return;
    const update = () => {
      intro.classList.toggle('is-compact', !tray.hidden);
      if (sampleButton && samples) sampleButton.hidden = samples.hidden;
    };
    const watch = new MutationObserver(update);
    watch.observe(tray, { attributes: true, attributeFilter: ['hidden'] });
    if (samples) watch.observe(samples, { attributes: true, attributeFilter: ['hidden'] });
    update();
    if (sampleButton && samples) {
      sampleButton.addEventListener('click', () => {
        samples.scrollIntoView({ behavior: motionOK() ? 'smooth' : 'auto', block: 'center' });
        const first = $('.sample', samples) || $('button', samples);
        if (first) first.focus({ preventScroll: true });
      });
    }
  }

  /* ---------- The progress stepper ---------- */

  /** What each stepper item shows, from the steps' own states and summaries (pure, for tests).
      steps: [{state: 'todo'|'ready'|'done', summary}] for Add, Size, Quality, Save; count: the action bar's
      words ("3 pictures"), empty when there are none. Returns [{state, current, detail}] for all five. */
  function flowModel(steps, count, defaults) {
    const items = steps.map((step, n) => ({
      state: step.state === 'done' ? 'done' : 'ready',
      current: step.state === 'todo',
      detail: (step.summary || '').trim() || defaults[n],
    }));
    const havePictures = steps[0] && steps[0].state === 'done';
    items.push({
      state: 'ready',
      current: Boolean(havePictures) && !items.some((item) => item.current),
      detail: havePictures ? (count || defaults[4]) : defaults[5],
    });
    return items;
  }

  function setupFlow() {
    const nav = $('#photo-flow');
    const form = $('#photo-form');
    if (!nav || !form) return;
    const buttons = Array.from(nav.querySelectorAll('.flow-step'));
    const defaults = buttons.map((button) => $('[data-detail]', button).textContent);
    defaults.push(defaults[4]); // shown before any picture is in
    defaults[4] = 'Ready when you are';
    let queued = false;

    function render() {
      queued = false;
      const steps = buttons.slice(0, 4).map((button) => {
        const step = document.getElementById(button.dataset.target);
        return { state: step ? step.dataset.state : 'ready', summary: step ? ($('.step-summary', step) || {}).textContent : '' };
      });
      const count = (($('#photo-count') || {}).textContent || '').trim();
      const model = flowModel(steps, count, defaults);
      buttons.forEach((button, n) => {
        const item = model[n];
        button.dataset.state = item.state;
        if (item.current) button.setAttribute('aria-current', 'step');
        else button.removeAttribute('aria-current');
        const detail = $('[data-detail]', button);
        if (detail.textContent !== item.detail) detail.textContent = item.detail;
        button.title = item.detail;
        const name = $('.flow-name', button).textContent;
        const where = item.state === 'done' ? ', done' : item.current ? ', do this now' : '';
        button.setAttribute('aria-label', `${n + 1} of 5, ${name}: ${item.detail}${where}`);
      });
      // The Quality item takes the colour of the quality in use.
      const chosen = $('.mode:has(input:checked)', form);
      const quality = buttons[2];
      if (chosen && chosen.dataset.theme) quality.setAttribute('data-theme', chosen.dataset.theme);
      else quality.removeAttribute('data-theme');
    }

    function queue() {
      if (queued) return;
      queued = true;
      requestAnimationFrame(render);
    }

    new MutationObserver(queue).observe(form, {
      subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ['data-state', 'hidden', 'class'],
    });
    form.addEventListener('change', queue);

    nav.addEventListener('click', (event) => {
      const button = event.target.closest('.flow-step');
      if (!button) return;
      const target = document.getElementById(button.dataset.target);
      if (!target) return;
      if (target.classList.contains('is-collapsed')) {
        const toggle = $('[data-step-toggle]', target);
        if (toggle && !toggle.hidden) toggle.click();
      }
      target.scrollIntoView({ behavior: motionOK() ? 'smooth' : 'auto', block: target.tagName === 'BUTTON' ? 'center' : 'start' });
      const focusable = target.matches('button, input, [tabindex]') ? target
        : $('.step-body input:not([hidden]):not([type="file"]), .step-body button:not([hidden])', target);
      if (focusable) focusable.focus({ preventScroll: true });
    });
    render();
  }

  function start() {
    setupDemo();
    setupHero();
    setupFlow();
  }

  if (typeof document !== 'undefined' && document.addEventListener) {
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
  }
  if (typeof module !== 'undefined' && module.exports) module.exports = { demoValueText, demoKeyStep, flowModel };
}());
