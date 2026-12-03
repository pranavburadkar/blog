(() => {
  'use strict';

  const MERMAID_CDN =
    'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
  const DARK_INK = '#0f172a';
  const LIGHT_LUMINANCE_THRESHOLD = 0.45;
  const darkMedia = window.matchMedia('(prefers-color-scheme: dark)');

  function getCurrentTheme() {
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (meta) {
      if (meta.content === 'dark') return 'dark';
      if (meta.content === 'light') return 'light';
    }
    return darkMedia.matches ? 'dark' : 'light';
  }

  function extractCleanSource(codeEl) {
    const clone = codeEl.cloneNode(true);
    clone.querySelectorAll('.ln, .lnt').forEach((el) => el.remove());
    return (clone.textContent || '').trim();
  }

  function parseCssColor(raw) {
    if (!raw || typeof raw !== 'string') return null;
    const value = raw.trim().toLowerCase();
    if (!value || value === 'none' || value === 'transparent' || value.startsWith('url(')) {
      return null;
    }

    const hexMatch = value.match(/^#([0-9a-f]{3,4}|[0-9a-f]{6}|[0-9a-f]{8})$/i);
    if (hexMatch) {
      const hex = hexMatch[1];
      if (hex.length === 3 || hex.length === 4) {
        const r = parseInt(hex[0] + hex[0], 16);
        const g = parseInt(hex[1] + hex[1], 16);
        const b = parseInt(hex[2] + hex[2], 16);
        const a = hex.length === 4 ? parseInt(hex[3] + hex[3], 16) / 255 : 1;
        return a <= 0.1 ? null : [r, g, b, a];
      }
      const r = parseInt(hex.slice(0, 2), 16);
      const g = parseInt(hex.slice(2, 4), 16);
      const b = parseInt(hex.slice(4, 6), 16);
      const a = hex.length === 8 ? parseInt(hex.slice(6, 8), 16) / 255 : 1;
      return a <= 0.1 ? null : [r, g, b, a];
    }

    const rgbMatch = value.match(
      /^rgba?\(\s*([0-9.]+)\s*[,\s]\s*([0-9.]+)\s*[,\s]\s*([0-9.]+)(?:\s*[,/]\s*([0-9.]+%?))?\s*\)$/
    );
    if (rgbMatch) {
      const r = Math.min(255, Math.max(0, parseFloat(rgbMatch[1])));
      const g = Math.min(255, Math.max(0, parseFloat(rgbMatch[2])));
      const b = Math.min(255, Math.max(0, parseFloat(rgbMatch[3])));
      let a = 1;
      if (rgbMatch[4] !== undefined) {
        a = rgbMatch[4].endsWith('%')
          ? parseFloat(rgbMatch[4]) / 100
          : parseFloat(rgbMatch[4]);
      }
      return Number.isNaN(a) || a <= 0.1 ? null : [r, g, b, a];
    }

    return null;
  }

  function srgbChannelToLinear(channel) {
    const c = channel / 255;
    return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }

  function relativeLuminance(r, g, b) {
    return (
      0.2126 * srgbChannelToLinear(r) +
      0.7152 * srgbChannelToLinear(g) +
      0.0722 * srgbChannelToLinear(b)
    );
  }

  function getShapeFillRgb(shape) {
    if (!shape) return null;
    try {
      const computed = window.getComputedStyle(shape).fill;
      const parsedComputed = parseCssColor(computed);
      if (parsedComputed) return parsedComputed;
    } catch (_) {
      // Fallback to inline style and attribute below
    }

    const inlineFill = shape.style ? shape.style.fill : '';
    const parsedInline = parseCssColor(inlineFill);
    if (parsedInline) return parsedInline;

    return parseCssColor(shape.getAttribute('fill'));
  }

  function isLightFill(shape) {
    const rgb = getShapeFillRgb(shape);
    if (!rgb) return false;
    return relativeLuminance(rgb[0], rgb[1], rgb[2]) > LIGHT_LUMINANCE_THRESHOLD;
  }

  function forceDarkTextInside(root, owningGroup) {
    if (!root) return;

    const belongsToOwner = (el) => {
      if (!owningGroup) return true;
      const nearestNode = el.closest(
        'g.node, g.statediagram-state, g.classGroup, g.actor, g.mindmap-node'
      );
      return !nearestNode || nearestNode === owningGroup;
    };

    root.querySelectorAll('text, tspan').forEach((textEl) => {
      if (!belongsToOwner(textEl)) return;
      textEl.style.setProperty('fill', DARK_INK, 'important');
      textEl.style.setProperty('color', DARK_INK, 'important');
    });

    root.querySelectorAll('foreignObject').forEach((fo) => {
      if (!belongsToOwner(fo)) return;
      fo.style.setProperty('color', DARK_INK, 'important');
      fo.querySelectorAll('*').forEach((child) => {
        child.style.setProperty('color', DARK_INK, 'important');
        child.style.setProperty('fill', DARK_INK, 'important');
      });
    });
  }

  function applyDarkModeContrast(container) {
    const svg = container.querySelector('svg');
    if (!svg) return;

    // 1. Individual nodes across flowcharts, state, class, sequence, mindmap diagrams
    const nodeGroups = svg.querySelectorAll(
      'g.node, g.statediagram-state, g.classGroup, g.actor, g.mindmap-node'
    );
    nodeGroups.forEach((group) => {
      const shapes = group.querySelectorAll('rect, polygon, circle, ellipse, path');
      let hasLightBg = false;

      for (let i = 0; i < shapes.length; i += 1) {
        const shape = shapes[i];
        if (shape.closest('foreignObject, .label, .edgeLabel')) continue;
        const nearestNode = shape.closest(
          'g.node, g.statediagram-state, g.classGroup, g.actor, g.mindmap-node'
        );
        if (nearestNode && nearestNode !== group) continue;

        if (isLightFill(shape)) {
          hasLightBg = true;
          break;
        }
      }

      if (hasLightBg) {
        forceDarkTextInside(group, group);
      }
    });

    // 2. Clusters / subgraphs: only style the cluster's own label, not nested child nodes
    const clusterGroups = svg.querySelectorAll('g.cluster, g.statediagram-cluster');
    clusterGroups.forEach((cluster) => {
      const directShapes = cluster.querySelectorAll(
        ':scope > rect, :scope > polygon, :scope > circle, :scope > ellipse, :scope > path'
      );
      let hasLightBg = false;

      for (let i = 0; i < directShapes.length; i += 1) {
        if (isLightFill(directShapes[i])) {
          hasLightBg = true;
          break;
        }
      }

      if (hasLightBg) {
        cluster.querySelectorAll('.cluster-label').forEach((labelEl) => {
          if (labelEl.closest('g.cluster, g.statediagram-cluster') === cluster) {
            forceDarkTextInside(labelEl, null);
          }
        });
      }
    });

    // 3. Edge labels with explicit light backgrounds
    svg.querySelectorAll('g.edgeLabel').forEach((edgeLabel) => {
      const shapes = edgeLabel.querySelectorAll('rect, polygon, circle, ellipse, path');
      for (let i = 0; i < shapes.length; i += 1) {
        if (shapes[i].closest('foreignObject')) continue;
        if (isLightFill(shapes[i])) {
          forceDarkTextInside(edgeLabel, null);
          break;
        }
      }
    });
  }

  function collectMermaidNodes() {
    const items = [];
    const seenContainers = new Set();

    // 1. Pre-rendered .mermaid blocks (e.g. from render-codeblock-mermaid.html)
    document.querySelectorAll('.mermaid').forEach((el) => {
      const source = (el.textContent || '').trim();
      if (!source) return;

      if (!el.closest('.mermaid-wrapper')) {
        const wrapper = document.createElement('div');
        wrapper.className = 'mermaid-wrapper';
        wrapper.setAttribute('role', 'figure');
        wrapper.setAttribute('aria-label', 'Architecture diagram');
        el.parentNode.insertBefore(wrapper, el);
        wrapper.appendChild(el);
      }

      seenContainers.add(el);
      items.push({ el, source });
    });

    // 2. Legacy fenced code blocks (<code class="language-mermaid">)
    const codeBlocks = document.querySelectorAll(
      'code.language-mermaid, code[data-lang="mermaid"]'
    );

    codeBlocks.forEach((codeEl) => {
      const container =
        codeEl.closest('.highlight') || codeEl.closest('pre') || codeEl;
      if (seenContainers.has(container)) return;
      seenContainers.add(container);

      const source = extractCleanSource(codeEl);
      if (!source) return;

      const target = document.createElement('div');
      target.className = 'mermaid';
      target.textContent = source;

      if (container.closest('.mermaid-wrapper')) {
        container.replaceWith(target);
      } else {
        const wrapper = document.createElement('div');
        wrapper.className = 'mermaid-wrapper';
        wrapper.setAttribute('role', 'figure');
        wrapper.setAttribute('aria-label', 'Architecture diagram');
        wrapper.appendChild(target);
        container.replaceWith(wrapper);
      }

      items.push({ el: target, source });
    });

    return items;
  }

  function buildConfig(mode) {
    const isDark = mode === 'dark';
    return {
      startOnLoad: false,
      securityLevel: 'strict',
      theme: isDark ? 'dark' : 'default',
      flowchart: {
        useMaxWidth: true,
        htmlLabels: true,
        curve: 'basis',
      },
      sequence: {
        useMaxWidth: true,
      },
      themeVariables: isDark
        ? {
            darkMode: true,
            background: '#11151d',
            primaryColor: '#171c26',
            primaryTextColor: '#edf2f7',
            primaryBorderColor: '#10b981',
            secondaryColor: '#1d2432',
            secondaryTextColor: '#edf2f7',
            secondaryBorderColor: '#22d3ee',
            tertiaryColor: '#11151d',
            tertiaryTextColor: '#a0aec0',
            tertiaryBorderColor: '#f59e0b',
            lineColor: '#34d399',
            textColor: '#edf2f7',
            mainBkg: '#171c26',
            nodeBorder: '#10b981',
            clusterBkg: '#11151d',
            clusterBorder: 'rgba(255, 255, 255, 0.16)',
            edgeLabelBackground: '#11151d',
            titleColor: '#edf2f7',
            fontFamily: "'Inter', system-ui, -apple-system, sans-serif",
            fontSize: '14px',
          }
        : {
            darkMode: false,
            background: '#ffffff',
            primaryColor: '#f0f3f7',
            primaryTextColor: '#0f172a',
            primaryBorderColor: '#047857',
            secondaryColor: '#e8edf4',
            secondaryTextColor: '#0f172a',
            secondaryBorderColor: '#0369a1',
            tertiaryColor: '#f7f8fa',
            tertiaryTextColor: '#475569',
            tertiaryBorderColor: '#b45309',
            lineColor: '#059669',
            textColor: '#0f172a',
            mainBkg: '#ffffff',
            nodeBorder: '#047857',
            clusterBkg: '#f7f8fa',
            clusterBorder: 'rgba(15, 23, 42, 0.22)',
            edgeLabelBackground: '#ffffff',
            titleColor: '#0f172a',
            fontFamily: "'Inter', system-ui, -apple-system, sans-serif",
            fontSize: '14px',
          },
    };
  }

  async function init() {
    const hasMermaid = document.querySelector(
      '.mermaid, code.language-mermaid, code[data-lang="mermaid"]'
    );
    if (!hasMermaid) {
      return;
    }

    const diagrams = collectMermaidNodes();
    if (diagrams.length === 0) {
      return;
    }

    let mermaid;
    try {
      const mod = await import(MERMAID_CDN);
      mermaid = mod.default || mod;
    } catch (_) {
      // Offline or CDN blocked: keep diagram source readable in monospace fallback.
      diagrams.forEach(({ el, source }) => {
        const pre = document.createElement('pre');
        pre.textContent = source;
        el.textContent = '';
        el.appendChild(pre);
      });
      return;
    }

    let renderGeneration = 0;
    let lastRenderedTheme = null;
    let isRendering = false;
    let pendingTheme = null;

    async function renderAll(theme) {
      if (isRendering) {
        pendingTheme = theme;
        return;
      }
      if (theme === lastRenderedTheme) {
        return;
      }

      isRendering = true;
      lastRenderedTheme = theme;
      renderGeneration += 1;
      const gen = renderGeneration;

      try {
        mermaid.initialize(buildConfig(theme));

        for (let i = 0; i < diagrams.length; i += 1) {
          const { el, source } = diagrams[i];
          const svgId = `tensorlab-mermaid-${gen}-${i}`;
          try {
            const result = await mermaid.render(svgId, source);
            el.removeAttribute('data-processed');
            el.innerHTML = result.svg;
            if (typeof result.bindFunctions === 'function') {
              result.bindFunctions(el);
            }
            if (theme === 'dark') {
              applyDarkModeContrast(el);
            }
          } catch (_) {
            const pre = document.createElement('pre');
            pre.textContent = source;
            el.textContent = '';
            el.appendChild(pre);
          }
        }
      } finally {
        isRendering = false;
        if (pendingTheme && pendingTheme !== lastRenderedTheme) {
          const next = pendingTheme;
          pendingTheme = null;
          renderAll(next);
        } else {
          pendingTheme = null;
        }
      }
    }

    await renderAll(getCurrentTheme());

    window.addEventListener('tensorlab:themechange', (event) => {
      const nextTheme =
        event.detail && (event.detail.theme === 'dark' || event.detail.theme === 'light')
          ? event.detail.theme
          : getCurrentTheme();
      renderAll(nextTheme);
    });

    const handleSystemChange = () => {
      renderAll(getCurrentTheme());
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
