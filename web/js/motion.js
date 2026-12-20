/**
 * ResearchPilot Motion Controller
 * Independently authored progressive-enhancement animation module.
 *
 * Responsibilities:
 * - Top scroll-progress bar & sticky header state
 * - Line-masked display heading reveals (.ln > span)
 * - Viewport-triggered fade/translate reveals (.rv, .tr-rv)
 * - Smooth ease-out numeric counter animations ([data-count], .stat .sv)
 * - Scroll-linked hero sphere parallax, ring scaling & pipeline progress
 * - Full prefers-reduced-motion compliance and safe viewport fallback
 */

export function easeOutCubic(progress) {
  const clamped = Math.max(0, Math.min(1, progress));
  return 1 - Math.pow(1 - clamped, 3);
}

export function splitLinesHtml(html) {
  return String(html || "")
    .split(/<br\s*\/?>/i)
    .map((segment, index) => `<span class="ln" style="--i:${index}"><span>${segment}</span></span>`)
    .join("");
}

export function computeScrollMetrics(scrollY, viewportHeight, documentHeight) {
  const maxScroll = Math.max(1, documentHeight - viewportHeight);
  const progress = Math.max(0, Math.min(1, scrollY / maxScroll));
  const sphereOffsetY = Number((scrollY * 0.24).toFixed(1));
  const ringScale = Number((1 + (scrollY / Math.max(1, viewportHeight)) * 0.3).toFixed(3));
  return {
    scrolled: scrollY > 10,
    progress,
    sphereOffsetY,
    ringScale,
    atBottom: scrollY + viewportHeight >= documentHeight - 48,
  };
}

class MotionController {
  constructor() {
    this.root = typeof document !== "undefined" ? document.documentElement : null;
    this.progressEl = null;
    this.observer = null;
    this.sectionObserver = null;
    this.cleanupCallbacks = [];
    this.rafPending = false;
    this.listenersAttached = false;
    this.reducedQuery =
      typeof window !== "undefined" && typeof window.matchMedia === "function"
        ? window.matchMedia("(prefers-reduced-motion: reduce)")
        : null;
  }

  allowsMotion() {
    if (!this.root) return false;
    const reduced = this.reducedQuery ? this.reducedQuery.matches : false;
    return this.root.classList.contains("motion") && !reduced;
  }

  animateCounter(el) {
    if (!el || el.dataset.counted === "1") return;
    const source = el.dataset.count !== undefined ? el.dataset.count : el.textContent.trim();
    const parsed = String(source).match(/^(\d+(?:\.\d+)?)(.*)$/);
    if (!parsed) return;

    el.dataset.counted = "1";
    const target = parseFloat(parsed[1]);
    const decimals = (parsed[1].split(".")[1] || "").length;
    const suffix = parsed[2] || "";

    if (target === 0 || !this.allowsMotion()) {
      el.textContent = target.toFixed(decimals) + suffix;
      return;
    }

    const durationMs = 1150;
    const startedAt = performance.now();
    el.textContent = (0).toFixed(decimals) + suffix;

    const tick = (now) => {
      const elapsed = (now - startedAt) / durationMs;
      const value = target * easeOutCubic(elapsed);
      el.textContent = value.toFixed(decimals) + suffix;
      if (elapsed < 1) {
        requestAnimationFrame(tick);
      } else {
        el.textContent = target.toFixed(decimals) + suffix;
      }
    };
    requestAnimationFrame(tick);
  }

  prepareHeadings(scope) {
    if (!scope) return;
    scope
      .querySelectorAll(
        ".display, .sec-head h2, .rp-res-intro h2, .rp-res-head h3, .row-between h2, .auth-wrap h1, .rp-footer-mark"
      )
      .forEach((heading) => {
        if (heading.dataset.splitDone === "1") return;
        heading.dataset.splitDone = "1";
        heading.innerHTML = splitLinesHtml(heading.innerHTML);
        heading.classList.add("lines");
      });
  }

  injectEditorialBackgrounds(scope) {
    if (!scope || typeof document === "undefined" || typeof document.createElement !== "function") return;
    scope.querySelectorAll(".section").forEach((sec, idx) => {
      if (sec.querySelector(".rp-orbits.side, .rp-res-bg, .rp-sec-bg")) return;
      const bg = document.createElement("div");
      bg.className = "rp-sec-bg";
      bg.setAttribute("aria-hidden", "true");
      bg.innerHTML = `
        <div class="rp-bg-circle ${idx % 2 === 0 ? "c1" : "c2"}"></div>
        <svg class="rp-orbits side ${idx % 2 === 0 ? "" : "left"}" viewBox="0 0 1000 1000">
          <circle cx="500" cy="500" r="310"/>
          <circle cx="500" cy="500" r="400"/>
          <circle cx="500" cy="500" r="490"/>
        </svg>
      `;
      sec.prepend(bg);
    });
  }

  measureHeader() {
    if (!this.root || typeof document === "undefined") return;
    const header = document.getElementById("topbar");
    if (header && header.offsetHeight) {
      this.root.style.setProperty("--header-h", `${header.offsetHeight}px`);
    }
  }

  measurePipeline(scope = document) {
    const pipe = scope.querySelector(".pipe");
    if (!pipe) return;
    const rows = [...pipe.querySelectorAll(".pipe-row")];
    if (!rows.length) return;

    const firstBadge = rows[0].querySelector(".pipe-n");
    const lastRow = rows[rows.length - 1];
    const lastBadge = lastRow.querySelector(".pipe-n");
    if (!firstBadge || !lastBadge) return;

    const startY = firstBadge.offsetTop + firstBadge.offsetHeight / 2;
    const endY = lastRow.offsetTop + lastBadge.offsetTop + lastBadge.offsetHeight / 2;
    pipe.style.setProperty("--top", `${startY}px`);
    pipe.style.setProperty("--len", `${Math.max(0, endY - startY)}px`);
  }

  syncScroll() {
    this.rafPending = false;
    if (!this.root || typeof window === "undefined") return;

    const y = window.scrollY;
    const vh = window.innerHeight;
    const docH = this.root.scrollHeight;
    const metrics = computeScrollMetrics(y, vh, docH);

    const motionEnabled = this.allowsMotion();
    const sphereWrap = document.querySelector(".rp-orb-wrap");
    const heroRings = document.querySelector(".hero .rp-orbits");
    const sideRings = motionEnabled ? [...document.querySelectorAll(".rp-orbits.side")] : [];
    const bgCircles = motionEnabled ? [...document.querySelectorAll(".rp-bg-circle")] : [];
    const pipe = document.querySelector(".pipe");
    const pipeRows = pipe ? [...pipe.querySelectorAll(".pipe-row")] : [];

    // Batch all DOM reads before writes to avoid layout thrashing
    const sideRingReads = sideRings.map((rings) => ({
      rings,
      rect: rings.parentElement ? rings.parentElement.getBoundingClientRect() : null,
    }));
    const bgCircleReads = bgCircles.map((circle, idx) => ({
      circle,
      idx,
      rect: circle.parentElement ? circle.parentElement.getBoundingClientRect() : null,
    }));
    const pipeRect = pipe ? pipe.getBoundingClientRect() : null;
    const pipeRowReads = pipeRows.map((row) => ({ row, rect: row.getBoundingClientRect() }));

    const fallbackTargets =
      !this.observer || metrics.atBottom
        ? [
            ...document.querySelectorAll(
              ".rv:not(.in), .lines:not(.in), .tr-rv:not(.in), .mbar.anim:not(.in), .rp-chart-anim:not(.in)"
            ),
          ].map((el) => ({ el, rect: el.getBoundingClientRect() }))
        : [];

    // Batch all DOM writes
    document.body.classList.toggle("scrolled", metrics.scrolled);
    if (this.progressEl) {
      this.progressEl.style.transform = `scaleX(${metrics.progress})`;
    }

    if (sphereWrap && motionEnabled && y < vh * 1.5) {
      sphereWrap.style.setProperty("--py", `${metrics.sphereOffsetY}px`);
      if (heroRings) {
        heroRings.style.setProperty("--rs", String(metrics.ringScale));
      }
    }

    sideRingReads.forEach(({ rings, rect }) => {
      if (rect && rect.bottom > 0 && rect.top < vh) {
        const driftY = (rect.top * -0.14).toFixed(1);
        const tiltDeg = (rect.top * 0.015).toFixed(2);
        rings.style.transform = `translate3d(0, ${driftY}px, 0) rotate(${tiltDeg}deg)`;
      }
    });

    bgCircleReads.forEach(({ circle, idx, rect }) => {
      if (rect && rect.bottom > 0 && rect.top < vh) {
        const factor = idx % 2 === 0 ? -0.08 : 0.06;
        const driftY = (rect.top * factor).toFixed(1);
        circle.style.transform = `translate3d(0, ${driftY}px, 0)`;
      }
    });

    if (pipe && pipeRect) {
      const fillRatio = Math.max(0, Math.min(1, (vh * 0.65 - pipeRect.top) / Math.max(1, pipeRect.height)));
      const pipeLine = pipe.querySelector(".pipe-line");
      if (pipeLine) pipeLine.style.setProperty("--p", fillRatio.toFixed(3));
      pipeRowReads.forEach(({ row, rect }) => {
        row.classList.toggle("lit", !motionEnabled || rect.top + 48 < vh * 0.68);
      });
    }

    const thresholdY = metrics.atBottom ? vh : vh * 0.92;
    fallbackTargets.forEach(({ el, rect }) => {
      if (rect.bottom > 0 && rect.top < thresholdY) {
        this.revealElement(el);
      }
    });
  }

  revealElement(el) {
    el.classList.add("in");
    if (el.matches("[data-count], .stat .sv")) {
      this.animateCounter(el);
    }
    el.querySelectorAll("[data-count], .stat .sv").forEach((child) => this.animateCounter(child));
  }

  requestSync() {
    if (this.rafPending || typeof requestAnimationFrame !== "function") return;
    this.rafPending = true;
    requestAnimationFrame(() => this.syncScroll());
  }

  boot() {
    if (typeof window === "undefined" || typeof document === "undefined") return;
    window.__motionReady = true;
    this.progressEl = document.getElementById("scrollProgress");

    if (!this.listenersAttached) {
      this.listenersAttached = true;
      window.addEventListener("scroll", () => this.requestSync(), { passive: true });
      window.addEventListener(
        "resize",
        () => {
          this.measureHeader();
          this.measurePipeline(document);
          this.requestSync();
        },
        { passive: true }
      );
    }
    this.measureHeader();

    if (this.allowsMotion() && "IntersectionObserver" in window && !this.observer) {
      this.observer = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (!entry.isIntersecting) return;
            this.revealElement(entry.target);
            this.observer.unobserve(entry.target);
          });
        },
        { rootMargin: "0px 0px -4% 0px", threshold: 0.04 }
      );
    }

    const footer = document.querySelector("footer");
    this.prepareHeadings(footer || document);
    if (footer && this.allowsMotion()) {
      const footNote = footer.querySelector(".foot-row > .small");
      if (footNote) footNote.classList.add("rv");
      footer.querySelectorAll(".foot-links a").forEach((a, idx) => {
        a.classList.add("rv");
        a.style.setProperty("--i", String(Math.min(idx, 6)));
      });
      if (this.observer) {
        footer.querySelectorAll(".rv, .lines").forEach((el) => this.observer.observe(el));
      }
    }
    this.syncScroll();
  }

  registerCleanup(fn) {
    if (typeof fn === "function") this.cleanupCallbacks.push(fn);
  }

  cleanupScope() {
    if (this.sectionObserver) {
      this.sectionObserver.disconnect();
      this.sectionObserver = null;
    }
    while (this.cleanupCallbacks.length) {
      const fn = this.cleanupCallbacks.pop();
      try {
        fn();
      } catch {
        /* ignore cleanup errors */
      }
    }
  }

  setupSectionNav(scope) {
    if (!scope || typeof document === "undefined") return;
    const nav = scope.querySelector(".rp-res-nav");
    if (!nav) return;

    const links = [...nav.querySelectorAll("button[data-target], a[data-target]")];
    const sections = links
      .map((link) => ({ link, el: document.getElementById(link.dataset.target) }))
      .filter((item) => item.el);

    if (!sections.length) return;

    const setActive = (activeId) => {
      links.forEach((link) => {
        const isMatch = link.dataset.target === activeId;
        link.classList.toggle("active", isMatch);
        if (isMatch) link.setAttribute("aria-current", "true");
        else link.removeAttribute("aria-current");
      });
    };

    setActive(sections[0].el.id);

    const onNavClick = (e) => {
      const link = e.target.closest("[data-target]");
      if (!link) return;
      e.preventDefault();
      const target = document.getElementById(link.dataset.target);
      if (!target) return;
      setActive(target.id);
      target.scrollIntoView({
        behavior: this.allowsMotion() ? "smooth" : "auto",
        block: "start",
      });
    };
    nav.addEventListener("click", onNavClick);
    this.registerCleanup(() => nav.removeEventListener("click", onNavClick));

    if ("IntersectionObserver" in window) {
      this.sectionObserver = new IntersectionObserver(
        (entries) => {
          const visible = entries
            .filter((entry) => entry.isIntersecting)
            .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
          if (visible.length) {
            setActive(visible[0].target.id);
          }
        },
        { rootMargin: "-20% 0px -65% 0px", threshold: 0.01 }
      );
      sections.forEach(({ el }) => this.sectionObserver.observe(el));
    }
  }

  observeScope(scope) {
    if (!scope) return;
    if (scope.id === "main") {
      this.cleanupScope();
      this.injectEditorialBackgrounds(scope);
    }
    scope.querySelectorAll(".mbar[data-pct]").forEach((bar) => {
      bar.style.setProperty("--w", `${bar.dataset.pct}%`);
    });
    const motionEnabled = this.allowsMotion();

    if (motionEnabled && scope.id === "main") {
      scope.classList.remove("page-in");
      void scope.offsetWidth;
      scope.classList.add("page-in");
    }

    const pipe = scope.querySelector(".pipe");
    if (pipe && !pipe.querySelector(".pipe-line")) {
      const line = document.createElement("span");
      line.className = "pipe-line";
      line.setAttribute("aria-hidden", "true");
      pipe.prepend(line);
    }
    this.measurePipeline(scope);

    if (!motionEnabled) {
      scope.querySelectorAll(".pipe-row").forEach((r) => r.classList.add("lit"));
      scope.querySelectorAll(".mbar.anim").forEach((b) => b.classList.add("in"));
      scope
        .querySelectorAll(".rp-fig-card, .rp-zone-row, .rp-hbar-row, .rp-chart-anim")
        .forEach((el) => el.classList.add("in"));
      this.setupSectionNav(scope);
      this.syncScroll();
      return;
    }

    this.prepareHeadings(scope);

    const nav = document.getElementById("mainNav");
    if (nav) {
      nav.querySelectorAll(":scope > a, :scope > .nav-acct > a").forEach((link, idx) => {
        link.style.setProperty("--i", String(Math.min(idx, 7)));
      });
    }

    const blockSelectors = [
      ".hero .label",
      ".hero .lead",
      ".hero .cta > *",
      ".hero-card",
      ".sec-head .label",
      ".sec-head > p",
      ".row-between .label",
      ".row-between .pill",
      ".tabs",
      ".toolbar",
      ".tablewrap",
      ".auth-wrap",
      ".note",
      ".rp-res-intro .label",
      ".rp-res-intro p",
      ".rp-res-intro .row",
      ".rp-res-nav",
      ".rp-res-head .label",
      ".rp-res-head .pill",
      ".rp-fig-card",
      ".rp-fig-legend",
      ".rp-fig-caption",
      ".panel",
      ".rp-dropzone",
      ".adv",
      ".more",
      ".empty-box",
    ];
    scope.querySelectorAll(blockSelectors.join(",")).forEach((el) => {
      if (!el.closest(".modal-dialog")) el.classList.add("rv");
    });

    scope.querySelectorAll(".hero .label").forEach((el) => el.style.setProperty("--i", "0"));
    scope.querySelectorAll(".hero .lead").forEach((el) => el.style.setProperty("--i", "1"));
    scope.querySelectorAll(".hero .cta > *").forEach((el, idx) => {
      el.style.setProperty("--i", String(Math.min(idx + 2, 5)));
    });
    scope.querySelectorAll(".hero-card").forEach((el) => el.style.setProperty("--i", "3"));

    scope.querySelectorAll(".two > .panel, .stack > .panel").forEach((panel, idx) => {
      panel.style.setProperty("--i", String(Math.min(idx % 4, 3)));
    });

    scope.querySelectorAll(".stats .stat").forEach((cell, idx) => {
      [...cell.children].forEach((child) => {
        child.classList.add("rv");
        child.style.setProperty("--i", String(idx % 4));
      });
    });

    scope.querySelectorAll(".hgrid .hcell, .rp-venue-list .rp-venue-card").forEach((cell, idx) => {
      cell.classList.add("rv");
      cell.style.setProperty("--i", String(Math.min(idx % 6, 5)));
    });

    scope.querySelectorAll(".rp-data-table tbody tr, .rp-evidence-table tbody tr").forEach((row, idx) => {
      row.classList.add("tr-rv");
      row.style.setProperty("--i", String(Math.min(idx, 12)));
    });

    scope.querySelectorAll(".rp-zone-row, .rp-hbar-row").forEach((row, idx) => {
      row.classList.add("rp-chart-anim");
      row.style.setProperty("--i", String(Math.min(idx % 10, 9)));
    });

    scope.querySelectorAll("details.more").forEach((det) => {
      const onToggle = () => {
        if (!det.open) return;
        det.querySelectorAll(".mbar.anim, .tr-rv").forEach((el) => this.revealElement(el));
      };
      det.addEventListener("toggle", onToggle);
      this.registerCleanup(() => det.removeEventListener("toggle", onToggle));
    });

    const targets = [
      ...scope.querySelectorAll(".rv, .lines, .tr-rv, .mbar.anim, .rp-chart-anim, [data-count], .stat .sv"),
    ];

    // Commit the initial pre-reveal styles (opacity:0, scaleX(0), etc.) before
    // attaching observers or revealing above-the-fold elements so CSS transitions play.
    void scope.offsetHeight;

    this.setupSectionNav(scope);

    const startObserving = () => {
      if (this.observer) {
        targets.forEach((el) => {
          if (!el.classList.contains("in")) this.observer.observe(el);
        });
        const footMark = document.querySelector(".rp-footer-mark");
        if (footMark && !footMark.classList.contains("in")) {
          this.observer.observe(footMark);
        }
      } else {
        targets.forEach((el) => this.revealElement(el));
      }
      this.syncScroll();
    };

    if (typeof requestAnimationFrame === "function") {
      requestAnimationFrame(() => requestAnimationFrame(startObserving));
    } else {
      startObserving();
    }
  }
}

const controller = new MotionController();

export function bootMotion() {
  controller.boot();
}

export function animateView(scope = typeof document !== "undefined" ? document.getElementById("main") : null) {
  controller.observeScope(scope);
}

export function registerMotionCleanup(fn) {
  controller.registerCleanup(fn);
}
