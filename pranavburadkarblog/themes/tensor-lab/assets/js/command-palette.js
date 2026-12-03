(() => {
  'use strict';

  const INDEX_URL = '/index.json';
  const supportsClosedBy =
    typeof HTMLDialogElement !== 'undefined' &&
    'closedBy' in HTMLDialogElement.prototype;

  function canTransitionDisplay() {
    const el = document.createElement('div');
    el.style.transitionBehavior = 'allow-discrete';
    return el.style.transitionBehavior === 'allow-discrete';
  }

  const supportsNativeTopLayerExit =
    canTransitionDisplay() &&
    typeof CSS !== 'undefined' &&
    typeof CSS.supports === 'function' &&
    CSS.supports('overlay', 'auto');

  function prefersReducedMotion() {
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  }

  function closeTopLayer(dialog) {
    if (!dialog || !dialog.open || dialog.hasAttribute('data-closing')) {
      return;
    }

    if (supportsNativeTopLayerExit || prefersReducedMotion()) {
      dialog.close();
      return;
    }

    dialog.setAttribute('data-closing', '');
    void dialog.offsetWidth;

    const finish = () => {
      if (dialog.hasAttribute('data-closing')) {
        dialog.removeAttribute('data-closing');
        if (dialog.open) {
          dialog.close();
        }
      }
    };

    const animations =
      typeof dialog.getAnimations === 'function' ? dialog.getAnimations() : [];

    if (animations.length === 0) {
      finish();
      return;
    }

    Promise.allSettled(animations.map((anim) => anim.finished)).then(finish);
  }

  function attachBackdropFallback(dialog) {
    if (!dialog || supportsClosedBy) {
      return;
    }

    let pointerDownOutside = false;

    const isOutsideRect = (event) => {
      const rect = dialog.getBoundingClientRect();
      if (rect.width === 0 && rect.height === 0) {
        return false;
      }
      return (
        event.clientX < rect.left ||
        event.clientX > rect.right ||
        event.clientY < rect.top ||
        event.clientY > rect.bottom
      );
    };

    dialog.addEventListener('pointerdown', (event) => {
      pointerDownOutside = event.target === dialog && isOutsideRect(event);
    });

    dialog.addEventListener('pointerup', (event) => {
      if (pointerDownOutside && event.target === dialog && isOutsideRect(event)) {
        closeTopLayer(dialog);
      }
      pointerDownOutside = false;
    });

    dialog.addEventListener('pointercancel', () => {
      pointerDownOutside = false;
    });
  }

  function isEditableTarget(target) {
    if (!target || !(target instanceof Element)) {
      return false;
    }
    if (target.isContentEditable) {
      return true;
    }
    const tag = target.tagName;
    return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';
  }

  function safeHref(url) {
    if (typeof url !== 'string') return '/';
    const trimmed = url.trim();
    if (
      trimmed.startsWith('/') ||
      trimmed.startsWith('#') ||
      trimmed.startsWith('https://') ||
      trimmed.startsWith('http://')
    ) {
      return trimmed;
    }
    return '/';
  }

  async function copyToClipboard(text) {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch (_) {
        // Fallback below
      }
    }

    try {
      const textarea = document.createElement('textarea');
      textarea.value = text;
      textarea.setAttribute('readonly', '');
      textarea.style.position = 'fixed';
      textarea.style.top = '-9999px';
      textarea.style.opacity = '0';
      document.body.appendChild(textarea);
      textarea.select();
      const copied = document.execCommand('copy');
      textarea.remove();
      return Boolean(copied);
    } catch (_) {
      return false;
    }
  }

  let toastTimer = null;
  function showToast(message) {
    let toast = document.getElementById('tensorlab-toast');
    if (!toast) {
      toast = document.createElement('div');
      toast.id = 'tensorlab-toast';
      toast.className = 'toast-notice';
      toast.setAttribute('role', 'status');
      toast.setAttribute('aria-live', 'polite');
      toast.style.position = 'fixed';
      toast.style.right = '1.25rem';
      toast.style.bottom = '1.25rem';
      toast.style.zIndex = '9999';
      toast.style.padding = '0.625rem 0.95rem';
      toast.style.borderRadius = '0.5rem';
      toast.style.fontFamily = 'var(--font-mono, ui-monospace, monospace)';
      toast.style.fontSize = '0.8125rem';
      toast.style.background = 'var(--surface-2, #171c26)';
      toast.style.color = 'var(--ink-primary, #edf2f7)';
      toast.style.border = '1px solid var(--border-strong, rgba(255,255,255,0.16))';
      toast.style.boxShadow = '0 10px 30px rgba(0, 0, 0, 0.25)';
      toast.style.pointerEvents = 'none';
      toast.style.transition = prefersReducedMotion()
        ? 'none'
        : 'opacity 160ms ease, transform 160ms ease';
      toast.style.opacity = '0';
      toast.style.transform = 'translateY(6px)';
      document.body.appendChild(toast);
    }

    toast.textContent = message;
    toast.hidden = false;
    void toast.offsetWidth;
    toast.style.opacity = '1';
    toast.style.transform = 'translateY(0)';

    if (toastTimer) {
      window.clearTimeout(toastTimer);
    }
    toastTimer = window.setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transform = 'translateY(6px)';
      window.setTimeout(() => {
        if (toast && toast.style.opacity === '0') {
          toast.hidden = true;
        }
      }, 180);
    }, 2200);
  }

  // Lazy shared index cache
  let cachedIndex = null;
  let indexPromise = null;
  let indexError = false;

  function loadIndex() {
    if (cachedIndex) {
      return Promise.resolve(cachedIndex);
    }
    if (indexPromise) {
      return indexPromise;
    }

    indexError = false;
    indexPromise = fetch(INDEX_URL, {
      headers: { Accept: 'application/json' },
    })
      .then((res) => {
        if (!res.ok) {
          throw new Error(`HTTP ${res.status}`);
        }
        return res.json();
      })
      .then((data) => {
        const list = Array.isArray(data) ? data : [];
        cachedIndex = list.map((item) => ({
          title: String(item.title || 'Untitled'),
          permalink: safeHref(item.permalink || '/'),
          summary: String(item.summary || ''),
          section: String(item.section || 'page'),
          date: String(item.date || ''),
          readingTime: Number(item.readingTime) || 0,
          tags: Array.isArray(item.tags) ? item.tags.map(String) : [],
          series: Array.isArray(item.series) ? item.series.map(String) : [],
          content: String(item.content || ''),
        }));
        cachedIndex.sort((a, b) => b.date.localeCompare(a.date));
        return cachedIndex;
      })
      .catch(() => {
        indexError = true;
        indexPromise = null;
        return [];
      });

    return indexPromise;
  }

  function tokenize(query) {
    return query
      .trim()
      .toLowerCase()
      .split(/\s+/)
      .filter(Boolean);
  }

  function appendHighlightedText(parent, text, tokens) {
    if (!text) return;
    if (!tokens || tokens.length === 0) {
      parent.appendChild(document.createTextNode(text));
      return;
    }

    const lower = text.toLowerCase();
    const ranges = [];

    for (let i = 0; i < tokens.length; i += 1) {
      const token = tokens[i];
      if (!token) continue;
      let start = 0;
      let idx = lower.indexOf(token, start);
      while (idx !== -1) {
        ranges.push([idx, idx + token.length]);
        start = idx + token.length;
        idx = lower.indexOf(token, start);
      }
    }

    if (ranges.length === 0) {
      parent.appendChild(document.createTextNode(text));
      return;
    }

    ranges.sort((a, b) => a[0] - b[0] || b[1] - a[1]);
    const merged = [ranges[0]];
    for (let i = 1; i < ranges.length; i += 1) {
      const prev = merged[merged.length - 1];
      const curr = ranges[i];
      if (curr[0] <= prev[1]) {
        prev[1] = Math.max(prev[1], curr[1]);
      } else {
        merged.push(curr);
      }
    }

    let cursor = 0;
    for (let i = 0; i < merged.length; i += 1) {
      const [from, to] = merged[i];
      if (from > cursor) {
        parent.appendChild(document.createTextNode(text.slice(cursor, from)));
      }
      const mark = document.createElement('mark');
      mark.className = 'cmd-highlight';
      mark.textContent = text.slice(from, to);
      parent.appendChild(mark);
      cursor = to;
    }

    if (cursor < text.length) {
      parent.appendChild(document.createTextNode(text.slice(cursor)));
    }
  }

  function extractSnippet(item, tokens) {
    const summary = item.summary || '';
    const content = item.content || '';
    if (!tokens || tokens.length === 0) {
      const base = summary || content;
      return base.length > 150 ? `${base.slice(0, 147).trimEnd()}...` : base;
    }

    const summaryLower = summary.toLowerCase();
    if (summary && tokens.some((t) => summaryLower.includes(t))) {
      return summary.length > 170 ? `${summary.slice(0, 167).trimEnd()}...` : summary;
    }

    const contentLower = content.toLowerCase();
    let bestPos = -1;
    for (let i = 0; i < tokens.length; i += 1) {
      const pos = contentLower.indexOf(tokens[i]);
      if (pos !== -1 && (bestPos === -1 || pos < bestPos)) {
        bestPos = pos;
      }
    }

    if (bestPos !== -1) {
      const start = Math.max(0, bestPos - 48);
      const end = Math.min(content.length, start + 165);
      const prefix = start > 0 ? '...' : '';
      const suffix = end < content.length ? '...' : '';
      return `${prefix}${content.slice(start, end).trim()}${suffix}`;
    }

    const fallback = summary || content;
    return fallback.length > 150
      ? `${fallback.slice(0, 147).trimEnd()}...`
      : fallback;
  }

  function scoreDocument(item, queryLower, tokens) {
    const titleLower = item.title.toLowerCase();
    const summaryLower = item.summary.toLowerCase();
    const tagsLower = item.tags.join(' ').toLowerCase();
    const seriesLower = item.series.join(' ').toLowerCase();
    const contentLower = item.content.toLowerCase();
    const sectionLower = item.section.toLowerCase();

    let score = 0;
    let matchedTokens = 0;

    if (titleLower === queryLower) {
      score += 140;
    } else if (titleLower.startsWith(queryLower)) {
      score += 105;
    } else if (titleLower.includes(queryLower)) {
      score += 80;
    }

    if (tagsLower.includes(queryLower)) {
      score += 48;
    }
    if (seriesLower.includes(queryLower)) {
      score += 44;
    }
    if (summaryLower.includes(queryLower)) {
      score += 30;
    }

    for (let i = 0; i < tokens.length; i += 1) {
      const token = tokens[i];
      let tokenHit = false;

      const titleIdx = titleLower.indexOf(token);
      if (titleIdx !== -1) {
        score += 32;
        if (titleIdx === 0 || /[\s\-_/:]/.test(titleLower[titleIdx - 1])) {
          score += 12;
        }
        tokenHit = true;
      }

      if (tagsLower.includes(token)) {
        score += 28;
        tokenHit = true;
      }

      if (seriesLower.includes(token)) {
        score += 24;
        tokenHit = true;
      }

      if (summaryLower.includes(token)) {
        score += 16;
        tokenHit = true;
      }

      if (sectionLower.includes(token)) {
        score += 10;
        tokenHit = true;
      }

      if (contentLower.includes(token)) {
        score += 6;
        tokenHit = true;
      }

      if (tokenHit) {
        matchedTokens += 1;
      }
    }

    // Require all tokens to match for multi-word queries so results stay crisp
    if (tokens.length > 1 && matchedTokens < tokens.length) {
      return 0;
    }

    if (score > 0 && item.section === 'posts') {
      score += 4;
    }

    return score;
  }

  function scoreCommand(cmd, queryLower, tokens) {
    const titleLower = cmd.title.toLowerCase();
    const subLower = cmd.subtitle.toLowerCase();
    const kwLower = cmd.keywords.join(' ').toLowerCase();

    let score = 0;
    let matchedTokens = 0;

    if (titleLower.includes(queryLower)) {
      score += 75;
    }

    for (let i = 0; i < tokens.length; i += 1) {
      const token = tokens[i];
      let hit = false;
      if (titleLower.includes(token)) {
        score += 36;
        hit = true;
      }
      if (kwLower.includes(token)) {
        score += 24;
        hit = true;
      }
      if (subLower.includes(token)) {
        score += 14;
        hit = true;
      }
      if (hit) {
        matchedTokens += 1;
      }
    }

    if (tokens.length > 1 && matchedTokens < tokens.length) {
      return 0;
    }

    return score;
  }

  function formatSectionLabel(section) {
    switch (section) {
      case 'posts':
        return 'POST';
      case 'projects':
        return 'PROJECT';
      case 'series':
        return 'TRACK';
      default:
        return section ? section.toUpperCase() : 'PAGE';
    }
  }

  function createQuickCommands(closeFn) {
    return [
      {
        kind: 'command',
        id: 'cmd-toggle-theme',
        title: 'Toggle Dark / Light Theme',
        subtitle: 'Switch between Obsidian Lab and Blueprint Paper',
        badge: 'T',
        keywords: ['dark', 'light', 'theme', 'mode', 'color', 'scheme', 'appearance'],
        run() {
          window.dispatchEvent(new CustomEvent('tensorlab:toggletheme'));
          closeFn();
          showToast('Theme switched');
        },
      },
      {
        kind: 'command',
        id: 'cmd-copy-url',
        title: 'Copy Current Page URL',
        subtitle: window.location.pathname,
        badge: 'COPY',
        keywords: ['copy', 'url', 'link', 'share', 'clipboard'],
        async run() {
          const ok = await copyToClipboard(window.location.href);
          closeFn();
          showToast(ok ? 'Page URL copied to clipboard' : 'Unable to copy URL');
        },
      },
      {
        kind: 'command',
        id: 'cmd-random-post',
        title: 'Jump to Random Article',
        subtitle: 'Open a random research note or guide from /posts/',
        badge: 'RAND',
        keywords: ['random', 'article', 'post', 'lucky', 'surprise', 'explore'],
        async run() {
          const items = await loadIndex();
          const posts = items.filter(
            (item) =>
              item.section === 'posts' || item.permalink.startsWith('/posts/')
          );
          if (posts.length === 0) {
            closeFn();
            window.location.assign('/posts/');
            return;
          }
          const currentPath = window.location.pathname;
          const candidates =
            posts.length > 1
              ? posts.filter((p) => p.permalink !== currentPath)
              : posts;
          const pick =
            candidates[Math.floor(Math.random() * candidates.length)] || posts[0];
          closeFn();
          window.location.assign(pick.permalink);
        },
      },
      {
        kind: 'command',
        id: 'cmd-series',
        title: 'Explore Learning Tracks (/series/)',
        subtitle: 'Structured AI/ML, NLP & LLM optimization series',
        badge: 'GO',
        url: '/series/',
        keywords: ['series', 'tracks', 'learning', 'roadmap', 'guides'],
      },
      {
        kind: 'command',
        id: 'cmd-projects',
        title: 'View Shipped Projects (/projects/)',
        subtitle: 'Production AI systems, pipelines & open-source builds',
        badge: 'GO',
        url: '/projects/',
        keywords: ['projects', 'systems', 'shipped', 'work', 'portfolio', 'builds'],
      },
      {
        kind: 'command',
        id: 'cmd-uses',
        title: 'Inspect Lab Rig & Stack (/uses/)',
        subtitle: 'RTX 5090 Ubuntu AI server, Ollama, PyTorch & dev tooling',
        badge: 'GO',
        url: '/uses/',
        keywords: ['uses', 'rig', 'hardware', 'stack', 'rtx', '5090', 'setup', 'tools'],
      },
      {
        kind: 'command',
        id: 'cmd-now',
        title: "Read What I'm Building Now (/now/)",
        subtitle: 'Current engineering focus, experiments & reading list',
        badge: 'GO',
        url: '/now/',
        keywords: ['now', 'building', 'current', 'status', 'focus'],
      },
    ];
  }

  function initCommandPalette() {
    const dialog = document.getElementById('command-palette');
    if (!dialog) {
      return;
    }

    const input = document.getElementById('cmd-input');
    const resultsList = document.getElementById('cmd-results');
    const closeBtn = dialog.querySelector('[data-cmd-close]');

    attachBackdropFallback(dialog);

    dialog.addEventListener('cancel', (event) => {
      if (!supportsNativeTopLayerExit && !prefersReducedMotion()) {
        event.preventDefault();
        closeTopLayer(dialog);
      }
    });

    const closePalette = () => closeTopLayer(dialog);
    const quickCommands = createQuickCommands(closePalette);

    let flatEntries = [];
    let activeIndex = -1;
    let lastPointerX = -1;
    let lastPointerY = -1;
    let isLoading = false;

    function executeEntry(entry, openInNewTab) {
      if (!entry) return;
      if (entry.kind === 'command') {
        if (typeof entry.run === 'function') {
          entry.run();
          return;
        }
        if (entry.url) {
          closePalette();
          if (openInNewTab) {
            window.open(entry.url, '_blank', 'noopener');
          } else {
            window.location.assign(entry.url);
          }
        }
        return;
      }

      if (entry.permalink) {
        closePalette();
        if (openInNewTab) {
          window.open(entry.permalink, '_blank', 'noopener');
        } else {
          window.location.assign(entry.permalink);
        }
      }
    }

    function updateSelection(newIndex, shouldScroll) {
      if (!resultsList) return;
      const optionEls = resultsList.querySelectorAll('.cmd-item[role="option"]');
      if (optionEls.length === 0) {
        activeIndex = -1;
        if (input) input.removeAttribute('aria-activedescendant');
        return;
      }

      const bounded =
        ((newIndex % optionEls.length) + optionEls.length) % optionEls.length;
      activeIndex = bounded;

      optionEls.forEach((el, idx) => {
        const selected = idx === activeIndex;
        el.setAttribute('aria-selected', selected ? 'true' : 'false');
        el.classList.toggle('is-selected', selected);
        if (selected) {
          if (input) {
            input.setAttribute('aria-activedescendant', el.id);
          }
          if (shouldScroll) {
            el.scrollIntoView({ block: 'nearest' });
          }
        }
      });
    }

    function createGroupHeader(label) {
      const li = document.createElement('li');
      li.className = 'cmd-group-label';
      li.setAttribute('role', 'presentation');
      li.textContent = label;
      return li;
    }

    function createOptionElement(entry, index, tokens) {
      const li = document.createElement('li');
      li.className = 'cmd-item';
      li.id = `cmd-opt-${index}`;
      li.setAttribute('role', 'option');
      li.setAttribute('aria-selected', 'false');
      li.dataset.index = String(index);

      const main = document.createElement('div');
      main.className = 'cmd-item-main';

      const titleEl = document.createElement('div');
      titleEl.className = 'cmd-item-title';
      appendHighlightedText(titleEl, entry.title, tokens);
      main.appendChild(titleEl);

      const metaEl = document.createElement('div');
      metaEl.className = 'cmd-item-meta';

      if (entry.kind === 'command') {
        appendHighlightedText(metaEl, entry.subtitle, tokens);
      } else {
        const snippet = extractSnippet(entry, tokens);
        if (snippet) {
          appendHighlightedText(metaEl, snippet, tokens);
        } else {
          const fallbackMeta = [
            entry.date,
            entry.readingTime ? `${entry.readingTime} min read` : '',
            entry.series && entry.series.length ? entry.series[0] : '',
          ]
            .filter(Boolean)
            .join(' · ');
          metaEl.textContent = fallbackMeta || entry.permalink;
        }
      }
      main.appendChild(metaEl);

      const badge = document.createElement('span');
      badge.className = 'cmd-item-badge';
      if (entry.kind === 'command') {
        badge.textContent = entry.badge || 'CMD';
      } else {
        badge.textContent = entry.readingTime
          ? `${formatSectionLabel(entry.section)} · ${entry.readingTime}m`
          : formatSectionLabel(entry.section);
      }

      li.appendChild(main);
      li.appendChild(badge);

      li.addEventListener('pointermove', (event) => {
        if (
          event.clientX === lastPointerX &&
          event.clientY === lastPointerY
        ) {
          return;
        }
        lastPointerX = event.clientX;
        lastPointerY = event.clientY;
        if (activeIndex !== index) {
          updateSelection(index, false);
        }
      });

      li.addEventListener('click', (event) => {
        event.preventDefault();
        executeEntry(entry, event.metaKey || event.ctrlKey);
      });

      return li;
    }

    function renderResults(rawQuery) {
      if (!resultsList) return;
      const query = (rawQuery || '').trim();
      const queryLower = query.toLowerCase();
      const tokens = tokenize(query);

      const fragment = document.createDocumentFragment();
      flatEntries = [];

      if (!query) {
        fragment.appendChild(createGroupHeader('Quick Commands'));
        quickCommands.forEach((cmd) => {
          const idx = flatEntries.length;
          flatEntries.push(cmd);
          fragment.appendChild(createOptionElement(cmd, idx, []));
        });

        fragment.appendChild(createGroupHeader('Recent Articles'));
        if (cachedIndex && cachedIndex.length > 0) {
          const recentPosts = cachedIndex
            .filter((item) => item.section === 'posts')
            .slice(0, 6);
          const listToShow =
            recentPosts.length > 0 ? recentPosts : cachedIndex.slice(0, 6);

          listToShow.forEach((item) => {
            const idx = flatEntries.length;
            flatEntries.push(item);
            fragment.appendChild(createOptionElement(item, idx, []));
          });
        } else if (isLoading) {
          const li = document.createElement('li');
          li.className = 'cmd-empty';
          li.setAttribute('role', 'presentation');
          li.textContent = 'Indexing lab archive...';
          fragment.appendChild(li);
        } else if (indexError) {
          const li = document.createElement('li');
          li.className = 'cmd-empty';
          li.setAttribute('role', 'presentation');
          li.textContent = 'Search index unavailable right now.';
          fragment.appendChild(li);
        }
      } else {
        const matchedCommands = quickCommands
          .map((cmd) => ({
            entry: cmd,
            score: scoreCommand(cmd, queryLower, tokens),
          }))
          .filter((r) => r.score > 0)
          .sort((a, b) => b.score - a.score);

        const matchedDocs = (cachedIndex || [])
          .map((doc) => ({
            entry: doc,
            score: scoreDocument(doc, queryLower, tokens),
          }))
          .filter((r) => r.score > 0)
          .sort((a, b) => b.score - a.score || b.entry.date.localeCompare(a.entry.date))
          .slice(0, 12);

        if (matchedDocs.length > 0) {
          fragment.appendChild(createGroupHeader(`Articles & Pages (${matchedDocs.length})`));
          matchedDocs.forEach(({ entry }) => {
            const idx = flatEntries.length;
            flatEntries.push(entry);
            fragment.appendChild(createOptionElement(entry, idx, tokens));
          });
        }

        if (matchedCommands.length > 0) {
          fragment.appendChild(createGroupHeader('Commands'));
          matchedCommands.forEach(({ entry }) => {
            const idx = flatEntries.length;
            flatEntries.push(entry);
            fragment.appendChild(createOptionElement(entry, idx, tokens));
          });
        }

        if (flatEntries.length === 0) {
          const li = document.createElement('li');
          li.className = 'cmd-empty';
          li.setAttribute('role', 'presentation');
          li.textContent = isLoading
            ? 'Loading search index...'
            : `No matches found for "${query}". Try keywords like "LoRA", "RAG", "Omniverse", or "theme".`;
          fragment.appendChild(li);
        }
      }

      resultsList.textContent = '';
      resultsList.appendChild(fragment);

      if (flatEntries.length > 0) {
        updateSelection(0, false);
      } else {
        activeIndex = -1;
        if (input) input.removeAttribute('aria-activedescendant');
      }
    }

    function openPalette() {
      if (dialog.open && !dialog.hasAttribute('data-closing')) {
        if (input) input.focus();
        return;
      }

      dialog.removeAttribute('data-closing');
      dialog.showModal();

      if (input) {
        input.value = '';
        input.focus();
      }

      if (!cachedIndex) {
        isLoading = true;
        renderResults('');
        loadIndex().then(() => {
          isLoading = false;
          if (dialog.open) {
            renderResults(input ? input.value : '');
          }
        });
      } else {
        renderResults('');
      }
    }

    if (closeBtn) {
      closeBtn.addEventListener('click', closePalette);
    }

    if (input) {
      input.addEventListener('input', () => {
        renderResults(input.value);
      });
    }

    dialog.addEventListener('keydown', (event) => {
      if (event.key === 'ArrowDown') {
        event.preventDefault();
        if (flatEntries.length > 0) {
          updateSelection(activeIndex + 1, true);
        }
      } else if (event.key === 'ArrowUp') {
        event.preventDefault();
        if (flatEntries.length > 0) {
          updateSelection(activeIndex - 1, true);
        }
      } else if (event.key === 'Enter') {
        if (activeIndex >= 0 && flatEntries[activeIndex]) {
          event.preventDefault();
          executeEntry(flatEntries[activeIndex], event.metaKey || event.ctrlKey);
        }
      }
    });

    // Open triggers: #cmd-open-btn and any [data-open-cmd]
    document.addEventListener('click', (event) => {
      const target = event.target;
      if (!(target instanceof Element)) return;
      const trigger = target.closest('#cmd-open-btn, [data-open-cmd]');
      if (trigger) {
        event.preventDefault();
        openPalette();
      }
    });

    // Global keyboard triggers: Cmd+K / Ctrl+K and '/'
    document.addEventListener('keydown', (event) => {
      const keyLower = event.key.toLowerCase();

      if ((event.metaKey || event.ctrlKey) && !event.altKey && keyLower === 'k') {
        event.preventDefault();
        if (dialog.open && !dialog.hasAttribute('data-closing')) {
          closePalette();
        } else {
          openPalette();
        }
        return;
      }

      if (
        event.key === '/' &&
        !event.metaKey &&
        !event.ctrlKey &&
        !event.altKey &&
        !isEditableTarget(event.target) &&
        !document.querySelector('dialog[open]')
      ) {
        event.preventDefault();
        openPalette();
      }
    });
  }

  function initSearchPage() {
    const input = document.getElementById('page-search-input');
    const resultsContainer = document.getElementById('page-search-results');
    const countEl = document.getElementById('page-search-count');

    if (!input || !resultsContainer) {
      return;
    }

    let urlTimer = null;

    function syncUrlParam(query, immediate) {
      if (urlTimer) window.clearTimeout(urlTimer);
      const apply = () => {
        try {
          const url = new URL(window.location.href);
          if (query) {
            url.searchParams.set('q', query);
          } else {
            url.searchParams.delete('q');
          }
          window.history.replaceState(null, '', url.toString());
        } catch (_) {
          // Ignore history errors
        }
      };
      if (immediate) {
        apply();
      } else {
        urlTimer = window.setTimeout(apply, 250);
      }
    }

    function createResultCard(item, tokens) {
      const article = document.createElement('article');
      article.className = 'article-card search-result-card search-result-item';

      const metaRow = document.createElement('div');
      metaRow.className = 'search-card-meta';

      const sectionSpan = document.createElement('span');
      sectionSpan.className = 'badge search-result-section';
      sectionSpan.textContent = formatSectionLabel(item.section);
      metaRow.appendChild(sectionSpan);

      if (item.date) {
        const timeEl = document.createElement('time');
        timeEl.dateTime = item.date;
        timeEl.textContent = item.date;
        metaRow.appendChild(timeEl);
      }

      if (item.readingTime > 0) {
        const readSpan = document.createElement('span');
        readSpan.textContent = `${item.readingTime} min read`;
        metaRow.appendChild(readSpan);
      }

      article.appendChild(metaRow);

      const titleHeading = document.createElement('h2');
      titleHeading.className = 'article-card-title';
      const link = document.createElement('a');
      link.className = 'search-result-link';
      link.href = item.permalink;
      appendHighlightedText(link, item.title, tokens);
      titleHeading.appendChild(link);
      article.appendChild(titleHeading);

      const snippetText = extractSnippet(item, tokens);
      if (snippetText) {
        const excerpt = document.createElement('p');
        excerpt.className = 'article-card-summary';
        appendHighlightedText(excerpt, snippetText, tokens);
        article.appendChild(excerpt);
      }

      const footer = document.createElement('div');
      footer.className = 'article-card-footer';

      const tagWrap = document.createElement('div');
      tagWrap.className = 'article-card-tags';
      item.tags.slice(0, 4).forEach((tag) => {
        const pill = document.createElement('span');
        pill.className = 'tag-pill';
        appendHighlightedText(pill, `#${tag}`, tokens);
        tagWrap.appendChild(pill);
      });
      footer.appendChild(tagWrap);

      const arrow = document.createElement('span');
      arrow.className = 'card-arrow';
      arrow.setAttribute('aria-hidden', 'true');
      arrow.textContent = '→';
      footer.appendChild(arrow);

      article.appendChild(footer);

      return article;
    }

    function renderPageResults(rawQuery) {
      const query = (rawQuery || '').trim();
      const queryLower = query.toLowerCase();
      const tokens = tokenize(query);
      const items = cachedIndex || [];

      const fragment = document.createDocumentFragment();

      if (!query) {
        const posts = items.filter((item) => item.section === 'posts');
        const list = posts.length > 0 ? posts : items;

        if (countEl) {
          countEl.textContent = `${items.length} ${
            items.length === 1 ? 'document' : 'documents'
          } indexed — showing latest ${list.length}`;
        }

        list.forEach((item) => {
          fragment.appendChild(createResultCard(item, []));
        });
      } else {
        const scored = items
          .map((item) => ({
            item,
            score: scoreDocument(item, queryLower, tokens),
          }))
          .filter((r) => r.score > 0)
          .sort((a, b) => b.score - a.score || b.item.date.localeCompare(a.item.date));

        if (countEl) {
          countEl.textContent = `${scored.length} ${
            scored.length === 1 ? 'result' : 'results'
          } for "${query}"`;
        }

        if (scored.length === 0) {
          const empty = document.createElement('p');
          empty.className = 'search-empty';
          empty.textContent = `No articles matched "${query}". Try searching for "LoRA", "Quantization", "Transformers", "VAE", or "Omniverse".`;
          fragment.appendChild(empty);
        } else {
          scored.forEach(({ item }) => {
            fragment.appendChild(createResultCard(item, tokens));
          });
        }
      }

      resultsContainer.textContent = '';
      resultsContainer.appendChild(fragment);
    }

    const params = new URLSearchParams(window.location.search);
    const initialQuery = params.get('q') || '';
    if (initialQuery) {
      input.value = initialQuery;
    }

    if (countEl) {
      countEl.textContent = 'Loading search index...';
    }

    loadIndex().then(() => {
      if (indexError && countEl) {
        countEl.textContent = 'Unable to load search index.';
        return;
      }
      renderPageResults(input.value);
    });

    input.addEventListener('input', () => {
      renderPageResults(input.value);
      syncUrlParam(input.value.trim());
    });

    document.querySelectorAll('[data-search-tag]').forEach((chip) => {
      chip.addEventListener('click', () => {
        const tag = (chip.getAttribute('data-search-tag') || '').trim();
        if (!tag) return;
        input.value = tag;
        syncUrlParam(tag, true);
        if (cachedIndex) {
          renderPageResults(tag);
        } else {
          loadIndex().then(() => {
            if (indexError && countEl) {
              countEl.textContent = 'Unable to load search index.';
              return;
            }
            renderPageResults(input.value);
          });
        }
        input.focus();
      });
    });
  }

  function init() {
    initCommandPalette();
    initSearchPage();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init, { once: true });
  } else {
    init();
  }
})();
