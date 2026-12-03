(() => {
  'use strict';

  const STORAGE_KEY = 'color-scheme';
  const darkMedia = window.matchMedia('(prefers-color-scheme: dark)');

  function getSystemTheme() {
    return darkMedia.matches ? 'dark' : 'light';
  }

  function getStoredTheme() {
    try {
      const value = window.localStorage.getItem(STORAGE_KEY);
      if (value === 'light' || value === 'dark') {
        return value;
      }
      return null;
    } catch (_) {
      return null;
    }
  }

  function getEffectiveTheme() {
    return getStoredTheme() || getSystemTheme();
  }

  function getMetaElement() {
    let meta = document.querySelector('meta[name="color-scheme"]');
    if (!meta) {
      meta = document.createElement('meta');
      meta.name = 'color-scheme';
      meta.content = 'light dark';
      document.head.appendChild(meta);
    }
    return meta;
  }

  function getRenderedTheme() {
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (meta && (meta.content === 'light' || meta.content === 'dark')) {
      return meta.content;
    }
    return getEffectiveTheme();
  }

  function emitThemeChange(theme, stored) {
    window.dispatchEvent(
      new CustomEvent('tensorlab:themechange', {
        detail: {
          theme,
          stored: stored || null,
        },
      })
    );
  }

  function applyMeta(value) {
    const normalized =
      value === 'light' || value === 'dark' ? value : 'light dark';
    const meta = getMetaElement();
    if (meta.content !== normalized) {
      meta.content = normalized;
    }
    const effective =
      normalized === 'light' || normalized === 'dark'
        ? normalized
        : getSystemTheme();
    emitThemeChange(effective, normalized === 'light dark' ? null : normalized);
  }

  function toggleTheme() {
    const target = getRenderedTheme() === 'dark' ? 'light' : 'dark';
    const system = getSystemTheme();

    if (target !== system) {
      try {
        window.localStorage.setItem(STORAGE_KEY, target);
      } catch (_) {
        // Storage unavailable (e.g. private mode); still apply in-session via meta.
      }
      applyMeta(target);
    } else {
      try {
        window.localStorage.removeItem(STORAGE_KEY);
      } catch (_) {
        // Ignore storage errors.
      }
      applyMeta('light dark');
    }
  }

  function init() {
    const stored = getStoredTheme();
    const meta = getMetaElement();
    if (stored && meta.content !== stored) {
      meta.content = stored;
    } else if (!stored && meta.content !== 'light dark') {
      meta.content = 'light dark';
    }

    const toggleButtons = new Set();
    const primaryToggle = document.getElementById('theme-toggle');
    if (primaryToggle) {
      toggleButtons.add(primaryToggle);
    }
    document.querySelectorAll('[data-theme-toggle]').forEach((btn) => {
      toggleButtons.add(btn);
    });

    toggleButtons.forEach((btn) => {
      btn.addEventListener('click', toggleTheme);
    });

    window.addEventListener('tensorlab:toggletheme', toggleTheme);

    window.addEventListener('storage', (event) => {
      if (event.key !== STORAGE_KEY && event.key !== null) {
        return;
      }
      const next =
        event.newValue === 'light' || event.newValue === 'dark'
          ? event.newValue
          : 'light dark';
      applyMeta(next);
    });

    // Only notify listeners when following OS preference; never erase stored overrides.
    const handleSystemChange = () => {
      if (!getStoredTheme()) {
        const metaEl = getMetaElement();
        if (metaEl.content === 'light dark') {
          emitThemeChange(getSystemTheme(), null);
        }
      }
    };

    if (typeof darkMedia.addEventListener === 'function') {
      darkMedia.addEventListener('change', handleSystemChange);
    } else if (typeof darkMedia.addListener === 'function') {
      darkMedia.addListener(handleSystemChange);
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init, { once: true });
  } else {
    init();
  }
})();
