(() => {
  'use strict';

  const LANG_DISPLAY_NAMES = {
    py: 'Python',
    python: 'Python',
    js: 'JavaScript',
    javascript: 'JavaScript',
    ts: 'TypeScript',
    typescript: 'TypeScript',
    jsx: 'JSX',
    tsx: 'TSX',
    sh: 'Shell',
    bash: 'Bash',
    zsh: 'Zsh',
    shell: 'Shell',
    sql: 'SQL',
    json: 'JSON',
    yaml: 'YAML',
    yml: 'YAML',
    toml: 'TOML',
    html: 'HTML',
    css: 'CSS',
    scss: 'SCSS',
    cpp: 'C++',
    'c++': 'C++',
    c: 'C',
    cuda: 'CUDA',
    go: 'Go',
    rust: 'Rust',
    rs: 'Rust',
    md: 'Markdown',
    markdown: 'Markdown',
    dockerfile: 'Dockerfile',
    docker: 'Docker',
    dart: 'Dart',
    xml: 'XML',
    diff: 'Diff',
    text: 'Text',
    plaintext: 'Text',
    txt: 'Text',
  };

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

  let liveRegion = null;
  function announce(message) {
    if (!liveRegion) {
      liveRegion = document.createElement('div');
      liveRegion.className = 'sr-only';
      liveRegion.setAttribute('role', 'status');
      liveRegion.setAttribute('aria-live', 'polite');
      liveRegion.setAttribute('aria-atomic', 'true');
      document.body.appendChild(liveRegion);
    }
    liveRegion.textContent = '';
    window.requestAnimationFrame(() => {
      if (liveRegion) {
        liveRegion.textContent = message;
      }
    });
  }

  async function copyText(text) {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch (_) {
        // Fall through to execCommand fallback
      }
    }

    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.top = '-9999px';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand('copy');
      ta.remove();
      return Boolean(ok);
    } catch (_) {
      return false;
    }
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

  // 1. IDE Code Block Enhancer
  function isMermaidBlock(el) {
    if (!el) return false;
    if (
      el.classList.contains('mermaid') ||
      el.classList.contains('language-mermaid') ||
      el.closest('.mermaid-wrapper')
    ) {
      return true;
    }
    return Boolean(
      el.querySelector('code.language-mermaid, code[data-lang="mermaid"], .mermaid')
    );
  }

  function detectLanguage(container) {
    const codeEl =
      container.querySelector('code[data-lang]') ||
      container.querySelector('code[class*="language-"]') ||
      container.querySelector('code');

    let rawLang = '';
    if (codeEl) {
      rawLang = codeEl.getAttribute('data-lang') || '';
      if (!rawLang) {
        const match = (codeEl.className || '').match(/language-([a-z0-9_+-]+)/i);
        if (match) rawLang = match[1];
      }
    }

    if (!rawLang) {
      rawLang = container.getAttribute('data-lang') || '';
    }

    const normalized = rawLang.trim().toLowerCase();
    if (!normalized || normalized === 'fallback') {
      return 'Code';
    }
    return LANG_DISPLAY_NAMES[normalized] || rawLang.toUpperCase();
  }

  function extractCodeText(container) {
    // Handle Chroma table-formatted line numbers cleanly
    const tableCodeCells = container.querySelectorAll('.lntable .lntd');
    const sourceNode =
      tableCodeCells.length >= 2
        ? tableCodeCells[1]
        : container.querySelector('code') || container.querySelector('pre') || container;

    const clone = sourceNode.cloneNode(true);
    clone.querySelectorAll('.ln, .lnt').forEach((node) => node.remove());
    return (clone.textContent || '').replace(/\n$/, '');
  }

  function attachCodeHeader(blockEl, preEl) {
    if (blockEl.dataset.codeEnhanced === 'true') {
      return;
    }
    blockEl.dataset.codeEnhanced = 'true';

    const langLabel = detectLanguage(blockEl);

    if (preEl) {
      preEl.setAttribute('tabindex', '0');
      preEl.setAttribute('role', 'region');
      preEl.setAttribute('aria-label', `${langLabel} code block`);
    }

    if (blockEl.querySelector(':scope > .code-header')) {
      return;
    }

    const header = document.createElement('div');
    header.className = 'code-header';

    const badge = document.createElement('span');
    badge.className = 'code-lang';
    badge.textContent = langLabel;

    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'code-copy-btn';
    copyBtn.textContent = 'Copy';
    copyBtn.setAttribute('aria-label', `Copy ${langLabel} code`);

    let resetTimer = null;
    copyBtn.addEventListener('click', async () => {
      const code = extractCodeText(blockEl);
      const ok = await copyText(code);

      if (resetTimer) window.clearTimeout(resetTimer);
      copyBtn.textContent = ok ? 'Copied ✓' : 'Copy failed';
      copyBtn.classList.toggle('is-copied', ok);
      announce(ok ? `${langLabel} code copied to clipboard` : 'Failed to copy code');

      resetTimer = window.setTimeout(() => {
        copyBtn.textContent = 'Copy';
        copyBtn.classList.remove('is-copied');
      }, 2000);
    });

    header.appendChild(badge);
    header.appendChild(copyBtn);
    blockEl.insertBefore(header, blockEl.firstChild);
  }

  function initCodeBlocks() {
    document.querySelectorAll('.prose .highlight').forEach((highlightEl) => {
      if (isMermaidBlock(highlightEl)) return;
      highlightEl.classList.add('code-block');
      const preEl = highlightEl.querySelector('pre');
      attachCodeHeader(highlightEl, preEl);
    });

    document.querySelectorAll('.prose pre:not(.mermaid)').forEach((preEl) => {
      if (preEl.closest('.highlight') || preEl.closest('.code-block')) return;
      if (isMermaidBlock(preEl)) return;

      const wrapper = document.createElement('div');
      wrapper.className = 'code-block';
      preEl.parentNode.insertBefore(wrapper, preEl);
      wrapper.appendChild(preEl);
      attachCodeHeader(wrapper, preEl);
    });
  }

  // 2. Responsive Table Wrapper
  function initResponsiveTables() {
    document.querySelectorAll('.prose table').forEach((table) => {
      if (table.classList.contains('lntable')) return;
      if (table.closest('.highlight') || table.closest('.table-wrap')) return;

      const wrap = document.createElement('div');
      wrap.className = 'table-wrap';
      wrap.setAttribute('tabindex', '0');
      wrap.setAttribute('role', 'region');

      const caption = table.querySelector('caption');
      const label =
        caption && caption.textContent.trim()
          ? caption.textContent.trim()
          : 'Scrollable table';
      wrap.setAttribute('aria-label', label);

      table.parentNode.insertBefore(wrap, table);
      wrap.appendChild(table);
    });
  }

  // 3. Scroll Progress Bar Fallback (only when CSS scroll-driven animations unsupported)
  function initReadingProgressFallback() {
    const bar = document.getElementById('reading-progress');
    if (!bar) return;

    const supportsScrollTimeline =
      typeof CSS !== 'undefined' &&
      typeof CSS.supports === 'function' &&
      CSS.supports('animation-timeline', 'scroll()');

    if (supportsScrollTimeline) {
      return;
    }

    const motionOk = window.matchMedia('(prefers-reduced-motion: no-preference)');
    if (!motionOk.matches) {
      return;
    }

    bar.style.transformOrigin = 'left center';
    let ticking = false;

    function updateBar() {
      ticking = false;
      if (!motionOk.matches) {
        bar.style.transform = 'scaleX(0)';
        return;
      }
      const doc = document.documentElement;
      const maxScroll = Math.max(0, doc.scrollHeight - window.innerHeight);
      const ratio = maxScroll > 0 ? Math.min(1, Math.max(0, window.scrollY / maxScroll)) : 0;
      bar.style.transform = `scaleX(${ratio})`;
    }

    function requestUpdate() {
      if (!ticking) {
        ticking = true;
        window.requestAnimationFrame(updateBar);
      }
    }

    updateBar();
    window.addEventListener('scroll', requestUpdate, { passive: true });
    window.addEventListener('resize', requestUpdate, { passive: true });
  }

  // 4. Sticky TOC Scroll-Spy & Reading Percentage
  function initTocScrollSpy() {
    const tocNav = document.getElementById('toc-nav');
    const percentEl = document.getElementById('toc-percent');

    if (!tocNav && !percentEl) {
      return;
    }

    if (tocNav) {
      const tocLinks = Array.from(tocNav.querySelectorAll('a[href^="#"]'));
      const headingPairs = [];

      tocLinks.forEach((link) => {
        const rawHash = link.getAttribute('href');
        if (!rawHash || rawHash.length < 2) return;
        let id;
        try {
          id = decodeURIComponent(rawHash.slice(1));
        } catch (_) {
          id = rawHash.slice(1);
        }
        const heading = document.getElementById(id);
        if (heading) {
          headingPairs.push({ heading, link });
        }
      });

      if (headingPairs.length > 0) {
        const visibleIds = new Set();
        let activeId = null;

        const setActive = (id) => {
          if (!id || id === activeId) return;
          activeId = id;
          headingPairs.forEach(({ heading, link }) => {
            const match = heading.id === id;
            link.classList.toggle('is-active', match);
            if (match) {
              link.setAttribute('aria-current', 'location');
              if (tocNav.scrollHeight > tocNav.clientHeight) {
                link.scrollIntoView({ block: 'nearest' });
              }
            } else {
              link.removeAttribute('aria-current');
            }
          });
        };

        const computeFallbackActive = () => {
          const doc = document.documentElement;
          const atBottom =
            window.innerHeight + window.scrollY >= doc.scrollHeight - 24;
          if (atBottom) {
            return headingPairs[headingPairs.length - 1].heading.id;
          }

          let candidate = headingPairs[0].heading.id;
          for (let i = 0; i < headingPairs.length; i += 1) {
            const top = headingPairs[i].heading.getBoundingClientRect().top;
            if (top <= 130) {
              candidate = headingPairs[i].heading.id;
            } else {
              break;
            }
          }
          return candidate;
        };

        if (typeof IntersectionObserver === 'function') {
          const observer = new IntersectionObserver(
            (entries) => {
              entries.forEach((entry) => {
                if (entry.isIntersecting) {
                  visibleIds.add(entry.target.id);
                } else {
                  visibleIds.delete(entry.target.id);
                }
              });

              if (visibleIds.size > 0) {
                const firstVisible = headingPairs.find(({ heading }) =>
                  visibleIds.has(heading.id)
                );
                if (firstVisible) {
                  setActive(firstVisible.heading.id);
                  return;
                }
              }
              setActive(computeFallbackActive());
            },
            {
              rootMargin: '-80px 0px -65% 0px',
              threshold: [0, 1],
            }
          );

          headingPairs.forEach(({ heading }) => observer.observe(heading));
        }

        let spyTicking = false;
        window.addEventListener(
          'scroll',
          () => {
            if (!spyTicking) {
              spyTicking = true;
              window.requestAnimationFrame(() => {
                spyTicking = false;
                if (visibleIds.size === 0) {
                  setActive(computeFallbackActive());
                }
              });
            }
          },
          { passive: true }
        );

        setActive(computeFallbackActive());
      }
    }

    if (percentEl) {
      const prose = document.querySelector('.prose') || document.querySelector('article');
      let pctTicking = false;

      const updatePercent = () => {
        pctTicking = false;
        let ratio = 0;
        if (prose) {
          const rect = prose.getBoundingClientRect();
          const startY = window.scrollY + rect.top;
          const total = Math.max(1, prose.offsetHeight - window.innerHeight * 0.65);
          ratio = (window.scrollY - startY + window.innerHeight * 0.15) / total;
        } else {
          const maxScroll = Math.max(
            1,
            document.documentElement.scrollHeight - window.innerHeight
          );
          ratio = window.scrollY / maxScroll;
        }

        const pct = Math.round(Math.min(100, Math.max(0, ratio * 100)));
        percentEl.textContent = `${pct}% read`;
      };

      const schedulePct = () => {
        if (!pctTicking) {
          pctTicking = true;
          window.requestAnimationFrame(updatePercent);
        }
      };

      updatePercent();
      window.addEventListener('scroll', schedulePct, { passive: true });
      window.addEventListener('resize', schedulePct, { passive: true });
    }
  }

  // 5. Copy Page URL Buttons
  function initCopyUrlButtons() {
    document.querySelectorAll('[data-copy-url]').forEach((btn) => {
      let resetTimer = null;
      const labelTarget =
        btn.querySelector('.copy-url-label, .copy-label, .btn-label, span:not(.sr-only)') || null;
      const originalText = labelTarget ? labelTarget.textContent : btn.textContent;

      btn.addEventListener('click', async () => {
        const customUrl = (btn.getAttribute('data-copy-url') || '').trim();
        const urlToCopy =
          customUrl && customUrl !== 'true' ? customUrl : window.location.href;
        const ok = await copyText(urlToCopy);

        if (resetTimer) window.clearTimeout(resetTimer);
        btn.classList.toggle('is-copied', ok);
        if (labelTarget) {
          labelTarget.textContent = ok ? 'Copied!' : 'Copy failed';
        } else {
          btn.textContent = ok ? 'Copied!' : 'Copy failed';
        }
        announce(ok ? 'Page link copied to clipboard' : 'Unable to copy link');

        resetTimer = window.setTimeout(() => {
          btn.classList.remove('is-copied');
          if (labelTarget) {
            labelTarget.textContent = originalText;
          } else {
            btn.textContent = originalText;
          }
        }, 2000);
      });
    });
  }

  // 6. Topic Filter Pills
  function initTopicFilters() {
    document.querySelectorAll('.filter-bar').forEach((bar) => {
      const buttons = Array.from(bar.querySelectorAll('[data-filter]'));
      if (buttons.length === 0) return;

      const scope = bar.closest('section, main') || document;
      const grid = scope.querySelector('.articles-grid');
      if (!grid) return;

      const cards = Array.from(grid.querySelectorAll('.article-card'));
      if (cards.length === 0) return;

      let emptyState = scope.querySelector('.filter-empty');

      function applyFilter(filterValue) {
        const target = (filterValue || 'all').toLowerCase();
        let visibleCount = 0;

        buttons.forEach((btn) => {
          const isMatch =
            (btn.getAttribute('data-filter') || '').toLowerCase() === target;
          btn.classList.toggle('is-active', isMatch);
          btn.setAttribute('aria-pressed', isMatch ? 'true' : 'false');
        });

        cards.forEach((card) => {
          if (target === 'all') {
            card.hidden = false;
            visibleCount += 1;
            return;
          }
          const topics = (card.getAttribute('data-topics') || '')
            .toLowerCase()
            .split(/[\s,]+/)
            .filter(Boolean);
          const matches = topics.includes(target);
          card.hidden = !matches;
          if (matches) visibleCount += 1;
        });

        if (visibleCount === 0) {
          if (!emptyState) {
            emptyState = document.createElement('div');
            emptyState.className = 'filter-empty';
            emptyState.setAttribute('role', 'status');

            const msg = document.createElement('p');
            msg.textContent = 'No articles match this topic filter yet.';

            const resetBtn = document.createElement('button');
            resetBtn.type = 'button';
            resetBtn.className = 'btn btn-secondary filter-reset-btn';
            resetBtn.textContent = 'Show all articles';
            resetBtn.addEventListener('click', () => applyFilter('all'));

            emptyState.appendChild(msg);
            emptyState.appendChild(resetBtn);
            grid.parentNode.insertBefore(emptyState, grid.nextSibling);
          }
          emptyState.hidden = false;
        } else if (emptyState) {
          emptyState.hidden = true;
        }

        announce(
          `Showing ${visibleCount} ${visibleCount === 1 ? 'article' : 'articles'}`
        );
      }

      buttons.forEach((btn) => {
        btn.addEventListener('click', () => {
          applyFilter(btn.getAttribute('data-filter'));
        });
      });
    });
  }

  // 7. Mobile Navigation Drawer
  function initMobileDrawer() {
    const trigger = document.getElementById('mobile-menu-btn');
    const drawer = document.getElementById('mobile-drawer');
    if (!trigger || !drawer) return;

    attachBackdropFallback(drawer);

    drawer.addEventListener('cancel', (event) => {
      if (!supportsNativeTopLayerExit && !prefersReducedMotion()) {
        event.preventDefault();
        closeTopLayer(drawer);
      }
    });

    drawer.addEventListener('close', () => {
      trigger.setAttribute('aria-expanded', 'false');
    });

    trigger.addEventListener('click', () => {
      if (drawer.open && !drawer.hasAttribute('data-closing')) {
        closeTopLayer(drawer);
      } else {
        drawer.removeAttribute('data-closing');
        drawer.showModal();
        trigger.setAttribute('aria-expanded', 'true');
      }
    });

    drawer
      .querySelectorAll(
        '[data-drawer-close], [data-mobile-close], .mobile-drawer-close'
      )
      .forEach((btn) => {
        btn.addEventListener('click', () => closeTopLayer(drawer));
      });

    drawer.querySelectorAll('a[href]').forEach((link) => {
      link.addEventListener('click', () => closeTopLayer(drawer));
    });
  }

  // 8. Developer Keyboard Shortcuts (t, g+h, g+p, g+s, g+r)
  function initKeyboardShortcuts() {
    let pendingG = false;
    let chordTimer = null;

    const clearChord = () => {
      pendingG = false;
      if (chordTimer) {
        window.clearTimeout(chordTimer);
        chordTimer = null;
      }
    };

    const goRoutes = {
      h: '/',
      p: '/posts/',
      s: '/series/',
      r: '/projects/',
    };

    document.addEventListener('keydown', (event) => {
      if (event.metaKey || event.ctrlKey || event.altKey) {
        return;
      }
      if (isEditableTarget(event.target)) {
        clearChord();
        return;
      }
      if (document.querySelector('dialog[open]')) {
        clearChord();
        return;
      }

      const key = event.key.toLowerCase();

      if (pendingG) {
        clearChord();
        if (Object.prototype.hasOwnProperty.call(goRoutes, key)) {
          event.preventDefault();
          window.location.assign(goRoutes[key]);
        }
        return;
      }

      if (key === 't') {
        event.preventDefault();
        window.dispatchEvent(new CustomEvent('tensorlab:toggletheme'));
        return;
      }

      if (key === 'g') {
        pendingG = true;
        chordTimer = window.setTimeout(clearChord, 900);
      }
    });
  }

  function init() {
    initCodeBlocks();
    initResponsiveTables();
    initReadingProgressFallback();
    initTocScrollSpy();
    initCopyUrlButtons();
    initTopicFilters();
    initMobileDrawer();
    initKeyboardShortcuts();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init, { once: true });
  } else {
    init();
  }
})();
