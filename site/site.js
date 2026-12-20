/* Re:Solution's website: before/after sliders, sample tabs, install tabs, copy buttons and the theme. */
(function () {
  'use strict';
  var reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function setPos(compare, value) {
    compare.style.setProperty('--pos', value + '%');
    var range = compare.querySelector('.compare-range');
    if (range && Number(range.value) !== Math.round(value)) range.value = Math.round(value);
  }

  document.querySelectorAll('[data-compare]').forEach(function (compare) {
    var range = compare.querySelector('.compare-range');
    var playing = compare.hasAttribute('data-autoplay') && !reduced;
    range.addEventListener('input', function () { playing = false; setPos(compare, Number(range.value)); });
    ['pointerdown', 'keydown', 'touchstart'].forEach(function (type) {
      compare.addEventListener(type, function () { playing = false; }, { passive: true });
    });
    if (playing) {
      var start = performance.now();
      (function sweep(now) {
        if (!playing) return;
        setPos(compare, 50 + 30 * Math.sin((now - start) / 1400));
        requestAnimationFrame(sweep);
      })(start);
    }
  });

  function tabs(list, onSelect) {
    var buttons = Array.prototype.slice.call(list.querySelectorAll('[role="tab"]'));
    buttons.forEach(function (button, i) {
      button.tabIndex = button.getAttribute('aria-selected') === 'true' ? 0 : -1;
      button.addEventListener('click', function () { select(i); });
      button.addEventListener('keydown', function (event) {
        var step = event.key === 'ArrowRight' ? 1 : event.key === 'ArrowLeft' ? -1 : 0;
        if (step) { event.preventDefault(); select((i + step + buttons.length) % buttons.length, true); }
      });
    });
    function select(i, focus) {
      buttons.forEach(function (b, j) { b.setAttribute('aria-selected', String(i === j)); b.tabIndex = i === j ? 0 : -1; });
      if (focus) buttons[i].focus();
      onSelect(buttons[i]);
    }
  }

  var gallery = document.getElementById('gallery');
  var sampleTabs = document.querySelector('#showcase .tabs');
  if (gallery && sampleTabs) {
    tabs(sampleTabs, function (button) {
      var name = button.dataset.sample;
      var label = button.dataset.label || 'the ' + button.textContent.toLowerCase() + ' sample';
      var after = gallery.querySelector('[data-role="after"]');
      var before = gallery.querySelector('[data-role="before"]');
      after.src = 'assets/showcase/' + name + '-after.jpg';
      after.alt = 'After: ' + label + ', enlarged four times by Natural';
      before.src = 'assets/showcase/' + name + '-before.jpg';
      before.alt = 'Before: the same 256-pixel copy, enlarged plainly';
      setPos(gallery, 50);
    });
  }

  var osTabs = document.querySelector('#install .tabs');
  if (osTabs) {
    tabs(osTabs, function (button) {
      document.querySelectorAll('.os-panel').forEach(function (panel) { panel.hidden = panel.dataset.panel !== button.dataset.os; });
    });
    if (/Windows/i.test(navigator.userAgent)) osTabs.querySelector('[data-os="windows"]').click();
  }

  document.querySelectorAll('[data-copy]').forEach(function (button) {
    button.addEventListener('click', function () {
      var text = button.parentElement.querySelector('code').textContent;
      (navigator.clipboard ? navigator.clipboard.writeText(text) : Promise.reject()).then(function () {
        button.textContent = 'Copied';
        setTimeout(function () { button.textContent = 'Copy'; }, 1800);
      }, function () { button.textContent = 'Select and copy'; });
    });
  });

  // Charts come in light and dark; when the visitor picks a theme by hand, show the matching ones.
  function isDark() {
    var forced = document.documentElement.dataset.theme;
    return forced ? forced === 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches;
  }
  function applyArtTheme() {
    if (!document.documentElement.dataset.theme) return; // the <picture> media queries handle it
    var narrow = window.matchMedia('(max-width: 700px)').matches;
    document.querySelectorAll('picture').forEach(function (picture) {
      var img = picture.querySelector('img.art');
      if (!img) return;
      picture.querySelectorAll('source').forEach(function (source) { source.media = 'not all'; });
      var base = img.getAttribute('src').replace(/(-dark)?(-narrow)?\.svg$/, '');
      img.src = base + (isDark() ? '-dark' : '') + (narrow ? '-narrow' : '') + '.svg';
    });
  }
  applyArtTheme();
  window.matchMedia('(max-width: 700px)').addEventListener('change', applyArtTheme);

  var theme = document.getElementById('theme');
  if (theme) {
    theme.addEventListener('click', function () {
      var root = document.documentElement;
      root.dataset.theme = isDark() ? 'light' : 'dark';
      try { localStorage.setItem('resolution.site.theme', root.dataset.theme); } catch (e) {}
      applyArtTheme();
    });
  }
})();
