(() => {
  'use strict';

  const DEFAULT_LINKS = [
    {
      label: 'GitHub',
      handle: 'github.com/pranavburadkar',
      url: 'https://github.com/pranavburadkar',
      external: true,
    },
    {
      label: 'YouTube',
      handle: 'youtube.com/@omniverselab',
      url: 'https://www.youtube.com/@omniverselab',
      external: true,
    },
    {
      label: 'LinkedIn',
      handle: 'linkedin.com/in/pranavburadkar',
      url: 'https://linkedin.com/in/pranavburadkar',
      external: true,
    },
    {
      label: 'RSS Feed',
      handle: '/index.xml',
      url: '/index.xml',
      external: false,
    },
  ];

  const PRIMARY_COMMANDS = [
    'help',
    'whoami',
    'stack',
    'hardware',
    'latest',
    'projects',
    'tracks',
    'series',
    'links',
    'theme',
    'clear',
  ];

  function slugify(str) {
    return String(str || '')
      .toLowerCase()
      .trim()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '');
  }

  function formatSocialLabel(name) {
    const lower = String(name || '').trim().toLowerCase();
    if (lower === 'github') return 'GitHub';
    if (lower === 'youtube') return 'YouTube';
    if (lower === 'linkedin') return 'LinkedIn';
    if (lower === 'rss') return 'RSS Feed';
    if (lower === 'x' || lower === 'twitter') return 'X / Twitter';
    return lower ? lower.charAt(0).toUpperCase() + lower.slice(1) : 'Link';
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

  function isExternalUrl(url) {
    return typeof url === 'string' && /^https?:\/\//i.test(url.trim());
  }

  function getEffectiveTheme() {
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (meta && (meta.content === 'dark' || meta.content === 'light')) {
      return meta.content;
    }
    return window.matchMedia('(prefers-color-scheme: dark)').matches
      ? 'dark'
      : 'light';
  }

  function parseTerminalData() {
    const fallback = {
      latest: [],
      projects: [],
      tracks: [],
      links: DEFAULT_LINKS,
      stats: null,
    };

    const el = document.getElementById('terminal-data');
    if (!el) return fallback;

    let raw;
    try {
      raw = JSON.parse(el.textContent || '{}');
    } catch (_) {
      return fallback;
    }

    if (!raw || typeof raw !== 'object') {
      return fallback;
    }

    const rawLatest = Array.isArray(raw.latest)
      ? raw.latest
      : Array.isArray(raw.posts)
        ? raw.posts
        : Array.isArray(raw.articles)
          ? raw.articles
          : [];

    const latest = rawLatest.map((item) => ({
      title: String(item.title || 'Untitled'),
      url: safeHref(item.url || item.permalink || item.relPermalink || '/posts/'),
      date: String(item.date || ''),
      readingTime: Number(item.readingTime || item.reading_time || 0),
      series: Array.isArray(item.series) ? item.series.map(String) : [],
    }));

    const rawProjects = Array.isArray(raw.projects)
      ? raw.projects
      : Array.isArray(raw.systems)
        ? raw.systems
        : [];

    const projects = rawProjects.map((item) => ({
      name: String(item.name || item.title || 'Project'),
      status: String(item.status || 'ACTIVE').toUpperCase(),
      tagline: String(item.tagline || item.description || ''),
      stack: Array.isArray(item.stack) ? item.stack.map(String) : [],
      article: item.article ? safeHref(item.article) : '',
      repo: item.repo ? safeHref(item.repo) : '',
      url: item.url ? safeHref(item.url) : '',
    }));

    const rawTracks = Array.isArray(raw.tracks)
      ? raw.tracks
      : Array.isArray(raw.series)
        ? raw.series
        : [];

    const tracks = rawTracks.map((item) => {
      if (typeof item === 'string') {
        const slug = slugify(item);
        return {
          name: item,
          count: 0,
          url: slug ? `/series/${slug}/` : '/series/',
        };
      }
      const title = String(item.name || item.title || 'Track');
      const slug = slugify(title);
      return {
        name: title,
        count: Number(item.count || item.pages || item.total || 0),
        url: safeHref(
          item.url || item.permalink || (slug ? `/series/${slug}/` : '/series/')
        ),
      };
    });

    let links = DEFAULT_LINKS;
    const rawLinks = Array.isArray(raw.links)
      ? raw.links
      : Array.isArray(raw.socials)
        ? raw.socials
        : null;
    if (rawLinks && rawLinks.length > 0) {
      links = rawLinks
        .filter((item) => item && (item.url || item.href))
        .map((item) => {
          const href = safeHref(item.url || item.href || '/');
          return {
            label: formatSocialLabel(item.label || item.name || 'Link'),
            handle: String(
              item.handle || href.replace(/^https?:\/\/(www\.)?/i, '')
            ),
            url: href,
            external: isExternalUrl(href),
          };
        });
      if (!links.some((l) => l.url === '/index.xml')) {
        links.push({
          label: 'RSS Feed',
          handle: '/index.xml',
          url: '/index.xml',
          external: false,
        });
      }
    }

    return {
      latest,
      projects,
      tracks,
      links,
      stats: raw.stats && typeof raw.stats === 'object' ? raw.stats : null,
    };
  }

  function createLine(text, className) {
    const div = document.createElement('div');
    div.className = className ? `term-line ${className}` : 'term-line';
    if (text !== undefined && text !== null) {
      div.textContent = text;
    }
    return div;
  }

  function createKeyValLine(label, value, valueClass) {
    const row = document.createElement('div');
    row.className = 'term-line term-kv';

    const keySpan = document.createElement('span');
    keySpan.className = 'term-key';
    keySpan.textContent = `${label.padEnd(14, ' ')} `;

    const valSpan = document.createElement('span');
    valSpan.className = valueClass ? `term-val ${valueClass}` : 'term-val';
    valSpan.textContent = value;

    row.appendChild(keySpan);
    row.appendChild(valSpan);
    return row;
  }

  function createAnchor(label, href, external) {
    const a = document.createElement('a');
    a.className = 'term-link';
    a.href = safeHref(href);
    a.textContent = label;
    if (external) {
      a.target = '_blank';
      a.rel = 'noopener noreferrer';
    }
    return a;
  }

  function scrollOutputToBottom(outputEl) {
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (typeof outputEl.scrollTo === 'function') {
      outputEl.scrollTo({
        top: outputEl.scrollHeight,
        behavior: reduced ? 'auto' : 'smooth',
      });
    } else {
      outputEl.scrollTop = outputEl.scrollHeight;
    }
  }

  function init() {
    const output = document.getElementById('terminal-output');
    const form = document.getElementById('terminal-form');
    const input = document.getElementById('terminal-input');

    if (!output || !form || !input) {
      return;
    }

    const siteData = parseTerminalData();
    const card = output.closest('.terminal-card') || document;
    const history = [];
    let historyIdx = -1;
    let draftInput = '';

    function appendCommandHeader(rawCmd) {
      const entry = document.createElement('div');
      entry.className = 'term-entry';

      const cmdLine = document.createElement('div');
      cmdLine.className = 'term-line term-cmd term-cmd-line';

      const prompt = document.createElement('span');
      prompt.className = 'term-prompt';
      prompt.textContent = '$ ';

      const text = document.createElement('span');
      text.className = 'term-cmd-text';
      text.textContent = rawCmd;

      cmdLine.appendChild(prompt);
      cmdLine.appendChild(text);
      entry.appendChild(cmdLine);

      output.appendChild(entry);
      return entry;
    }

    function renderHelp(container) {
      container.appendChild(createLine('Available Tensor-Lab commands:', 'term-accent'));
      const cmds = [
        ['whoami', 'Profile, research domains & lab status'],
        ['stack', 'AI/ML, CV/Robotics, 3D/Omniverse & systems stack'],
        ['hardware', 'Local RTX 5090 AI rig, Ollama & serverless MVP setup'],
        ['latest', 'Recent engineering guides & research dispatches'],
        ['projects', 'Shipped autonomous systems & architectures'],
        ['tracks', 'Structured learning tracks (/series/)'],
        ['links', 'GitHub, YouTube (@omniverselab), LinkedIn & RSS'],
        ['theme', 'Toggle Obsidian Lab (dark) / Blueprint Paper (light)'],
        ['clear', 'Clear terminal buffer'],
      ];
      cmds.forEach(([name, desc]) => {
        container.appendChild(createKeyValLine(name, desc, 'term-muted'));
      });
      container.appendChild(
        createLine(
          'Tip: Press Cmd/Ctrl+K or / anywhere for the Command Palette, and ↑/↓ for history.',
          'term-muted'
        )
      );
    }

    function renderWhoami(container) {
      container.appendChild(
        createLine('Pranav Buradkar — AI/ML Systems Engineer & Researcher', 'term-accent')
      );
      container.appendChild(
        createKeyValLine('DOMAINS', 'AIML | Computer Vision | Robotics | XR')
      );
      container.appendChild(
        createKeyValLine(
          'FOCUS',
          'LLM optimization, autonomous AI pipelines, generative models & Omniverse'
        )
      );
      container.appendChild(
        createKeyValLine('STATUS', 'ONLINE // Tensor-Lab — shipping systems & technical deep-dives', 'term-accent')
      );

      const more = document.createElement('div');
      more.className = 'term-line term-muted';
      more.appendChild(document.createTextNode('Read more: '));
      more.appendChild(createAnchor('/about/', '/about/', false));
      more.appendChild(document.createTextNode('  ·  '));
      more.appendChild(createAnchor('/now/', '/now/', false));
      container.appendChild(more);
    }

    function renderStack(container) {
      container.appendChild(createLine('Core Engineering Stack:', 'term-accent'));
      container.appendChild(
        createKeyValLine(
          'AI / ML',
          'PyTorch, Transformers, LoRA/PEFT, Quantization (GGUF/AWQ), Ollama, vLLM'
        )
      );
      container.appendChild(
        createKeyValLine(
          'CV / ROBOTICS',
          'OpenCV, YOLO, Isaac Sim, ROS 2, Gazebo, Path Planning'
        )
      );
      container.appendChild(
        createKeyValLine(
          '3D / OMNIVERSE',
          'NVIDIA Omniverse Kit SDK, OpenUSD, PhysX, WebXR'
        )
      );
      container.appendChild(
        createKeyValLine(
          'BACKEND / SYS',
          'Python, FastAPI, PostgreSQL + pgvector, Redis Streams, Docker, Flutter, Hugo'
        )
      );
    }

    function renderHardware(container) {
      container.appendChild(createLine('Lab Compute & Deployment Topology:', 'term-accent'));
      container.appendChild(
        createKeyValLine('LOCAL SERVER', 'Ubuntu AI Workstation · NVIDIA RTX 5090')
      );
      container.appendChild(
        createKeyValLine(
          'LOCAL MODELS',
          'Ollama runtime (phi3:mini, bge-m3 embeddings, local quant benchmarks)'
        )
      );
      container.appendChild(
        createKeyValLine(
          'MVP / PROD',
          'Zero-cost local dev -> serverless Groq / Together AI inference & pgvector'
        )
      );
      const linkLine = document.createElement('div');
      linkLine.className = 'term-line term-muted';
      linkLine.appendChild(document.createTextNode('Full rig & software manifest -> '));
      linkLine.appendChild(createAnchor('/uses/', '/uses/', false));
      container.appendChild(linkLine);
    }

    function renderLatest(container) {
      container.appendChild(createLine('Latest Dispatches & Guides:', 'term-accent'));
      if (siteData.latest.length === 0) {
        const line = document.createElement('div');
        line.className = 'term-line term-muted';
        line.appendChild(document.createTextNode('Browse all articles at '));
        line.appendChild(createAnchor('/posts/', '/posts/', false));
        container.appendChild(line);
        return;
      }

      siteData.latest.slice(0, 6).forEach((post) => {
        const row = document.createElement('div');
        row.className = 'term-line term-item-row';

        if (post.date) {
          const dateSpan = document.createElement('span');
          dateSpan.className = 'term-muted';
          dateSpan.textContent = `${post.date}  `;
          row.appendChild(dateSpan);
        }

        if (post.readingTime > 0) {
          const rtSpan = document.createElement('span');
          rtSpan.className = 'term-badge';
          rtSpan.textContent = `[${post.readingTime}m]`;
          row.appendChild(rtSpan);
          row.appendChild(document.createTextNode(' '));
        }

        row.appendChild(createAnchor(post.title, post.url, false));
        container.appendChild(row);
      });

      const footer = document.createElement('div');
      footer.className = 'term-line term-muted';
      footer.appendChild(document.createTextNode('Full archive -> '));
      footer.appendChild(createAnchor('/posts/', '/posts/', false));
      container.appendChild(footer);
    }

    function renderProjects(container) {
      container.appendChild(createLine('Shipped Systems & Lab Builds:', 'term-accent'));
      if (siteData.projects.length === 0) {
        const row = document.createElement('div');
        row.className = 'term-line';
        const badge = document.createElement('span');
        badge.className = 'term-badge';
        badge.textContent = '[PRODUCTION]';
        row.appendChild(badge);
        row.appendChild(document.createTextNode(' '));
        row.appendChild(
          createAnchor(
            'TheBulletin AI — Autonomous bias-aware news aggregator',
            '/posts/thebulletin-ai/',
            false
          )
        );
        container.appendChild(row);
      } else {
        siteData.projects.forEach((proj) => {
          const row = document.createElement('div');
          row.className = 'term-line term-item-row';

          const badge = document.createElement('span');
          badge.className = 'term-badge';
          badge.textContent = `[${proj.status}]`;
          row.appendChild(badge);
          row.appendChild(document.createTextNode(' '));

          const primaryLink = proj.article || proj.url || proj.repo || '/projects/';
          row.appendChild(
            createAnchor(proj.name, primaryLink, isExternalUrl(primaryLink))
          );

          if (proj.tagline) {
            const dash = document.createElement('span');
            dash.className = 'term-muted';
            dash.textContent = ` — ${proj.tagline}`;
            row.appendChild(dash);
          }

          if (proj.repo && proj.repo !== primaryLink) {
            row.appendChild(document.createTextNode(' ('));
            row.appendChild(createAnchor('repo', proj.repo, true));
            row.appendChild(document.createTextNode(')'));
          }

          container.appendChild(row);
        });
      }

      const footer = document.createElement('div');
      footer.className = 'term-line term-muted';
      footer.appendChild(document.createTextNode('Architecture index -> '));
      footer.appendChild(createAnchor('/projects/', '/projects/', false));
      container.appendChild(footer);
    }

    function renderTracks(container) {
      container.appendChild(createLine('Structured Learning Tracks:', 'term-accent'));
      if (siteData.tracks.length === 0) {
        const line = document.createElement('div');
        line.className = 'term-line term-muted';
        line.appendChild(document.createTextNode('Explore series roadmaps -> '));
        line.appendChild(createAnchor('/series/', '/series/', false));
        container.appendChild(line);
        return;
      }

      siteData.tracks.forEach((track) => {
        const row = document.createElement('div');
        row.className = 'term-line term-item-row';

        const countLabel =
          track.count > 0
            ? `[${track.count} ${track.count === 1 ? 'post' : 'posts'}]`
            : '[TRACK]';
        const badge = document.createElement('span');
        badge.className = 'term-badge';
        badge.textContent = countLabel;

        row.appendChild(badge);
        row.appendChild(document.createTextNode(' '));
        row.appendChild(createAnchor(track.name, track.url, false));
        container.appendChild(row);
      });

      const footer = document.createElement('div');
      footer.className = 'term-line term-muted';
      footer.appendChild(document.createTextNode('All tracks -> '));
      footer.appendChild(createAnchor('/series/', '/series/', false));
      container.appendChild(footer);
    }

    function renderLinks(container) {
      container.appendChild(createLine('Connect & Feeds:', 'term-accent'));
      siteData.links.forEach((item) => {
        const row = document.createElement('div');
        row.className = 'term-line term-kv';

        const keySpan = document.createElement('span');
        keySpan.className = 'term-key';
        keySpan.textContent = `${item.label.padEnd(12, ' ')} `;

        row.appendChild(keySpan);
        row.appendChild(createAnchor(item.handle, item.url, item.external));
        container.appendChild(row);
      });
    }

    function renderTheme(container, arg) {
      const before = getEffectiveTheme();
      const requested = (arg || '').toLowerCase();

      if (requested === 'dark' || requested === 'light') {
        if (before === requested) {
          container.appendChild(
            createLine(
              `Already running ${
                requested === 'dark' ? 'Obsidian Lab (dark)' : 'Blueprint Paper (light)'
              } theme.`,
              'term-muted'
            )
          );
          return;
        }
      }

      window.dispatchEvent(new CustomEvent('tensorlab:toggletheme'));
      const after = getEffectiveTheme();
      container.appendChild(
        createLine(
          `Color scheme switched -> ${
            after === 'dark' ? 'Obsidian Lab (dark)' : 'Blueprint Paper (light)'
          }.`,
          'term-accent'
        )
      );
    }

    function runCommand(rawInput) {
      const trimmed = (rawInput || '').trim();
      if (!trimmed) return;

      if (history.length === 0 || history[history.length - 1] !== trimmed) {
        history.push(trimmed);
      }
      historyIdx = history.length;
      draftInput = '';

      const parts = trimmed.split(/\s+/);
      const cmd = parts[0].toLowerCase();
      const arg = parts.slice(1).join(' ');

      if (cmd === 'clear' || cmd === 'cls') {
        output.textContent = '';
        output.appendChild(
          createLine("Buffer cleared. Type 'help' to see available commands.", 'term-muted')
        );
        scrollOutputToBottom(output);
        return;
      }

      const entry = appendCommandHeader(trimmed);

      switch (cmd) {
        case 'help':
        case '?':
        case 'ls':
        case 'commands':
          renderHelp(entry);
          break;
        case 'whoami':
        case 'about':
        case 'bio':
          renderWhoami(entry);
          break;
        case 'stack':
        case 'skills':
        case 'tech':
          renderStack(entry);
          break;
        case 'hardware':
        case 'rig':
        case 'uses':
        case 'gpu':
          renderHardware(entry);
          break;
        case 'latest':
        case 'posts':
        case 'articles':
        case 'blog':
          renderLatest(entry);
          break;
        case 'projects':
        case 'systems':
        case 'shipped':
          renderProjects(entry);
          break;
        case 'tracks':
        case 'series':
        case 'guides':
          renderTracks(entry);
          break;
        case 'links':
        case 'socials':
        case 'contact':
          renderLinks(entry);
          break;
        case 'theme':
        case 'mode':
          renderTheme(entry, arg);
          break;
        case 'dark':
        case 'light':
          renderTheme(entry, cmd);
          break;
        case 'pwd':
          entry.appendChild(createLine('~/pranav/tensor-lab', 'term-muted'));
          break;
        default:
          entry.appendChild(
            createLine(
              `tensor-sh: command not found: "${cmd}" — type 'help' to list lab commands.`,
              'term-warn'
            )
          );
          break;
      }

      scrollOutputToBottom(output);
    }

    // Ensure a crisp initial line if server template left output empty
    if (output.children.length === 0) {
      output.appendChild(
        createLine(
          "Tensor-Lab shell ready. Type 'help' or click a command pill below.",
          'term-muted'
        )
      );
    }

    form.addEventListener('submit', (event) => {
      event.preventDefault();
      const val = input.value;
      input.value = '';
      runCommand(val);
    });

    input.addEventListener('keydown', (event) => {
      if (event.key === 'ArrowUp') {
        if (history.length === 0) return;
        event.preventDefault();
        if (historyIdx === history.length) {
          draftInput = input.value;
        }
        if (historyIdx > 0) {
          historyIdx -= 1;
          input.value = history[historyIdx];
        }
      } else if (event.key === 'ArrowDown') {
        if (history.length === 0) return;
        event.preventDefault();
        if (historyIdx < history.length - 1) {
          historyIdx += 1;
          input.value = history[historyIdx];
        } else {
          historyIdx = history.length;
          input.value = draftInput;
        }
      } else if (event.key === 'Tab') {
        const partial = input.value.trim().toLowerCase();
        if (!partial || partial.includes(' ')) return;
        const matches = PRIMARY_COMMANDS.filter((c) => c.startsWith(partial));
        if (matches.length === 1) {
          event.preventDefault();
          input.value = matches[0];
        }
      }
    });

    card.querySelectorAll('[data-term-cmd]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const cmd = btn.getAttribute('data-term-cmd');
        if (cmd) {
          runCommand(cmd);
          input.focus({ preventScroll: true });
        }
      });
    });

    output.addEventListener('click', (event) => {
      const target = event.target;
      if (target instanceof Element && target.closest('a, button')) {
        return;
      }
      const selection = window.getSelection();
      if (selection && selection.toString().length > 0) {
        return;
      }
      input.focus({ preventScroll: true });
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init, { once: true });
  } else {
    init();
  }
})();
