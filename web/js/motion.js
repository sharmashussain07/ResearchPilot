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
    scope.querySelectorAll(".display, .sec-head h2, .rp-footer-mark").forEach((heading) => {
      if (heading.dataset.splitDone === "1") return;
      heading.dataset.splitDone = "1";
      heading.innerHTML = splitLinesHtml(heading.innerHTML);
      heading.classList.add("lines");
    });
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

    document.body.classList.toggle("scrolled", metrics.scrolled);
    if (this.progressEl) {
      this.progressEl.style.transform = `scaleX(${metrics.progress})`;
    }

    const motionEnabled = this.allowsMotion();
    const sphereWrap = document.querySelector(".rp-orb-wrap");
    const heroRings = document.querySelector(".hero .rp-orbits");
    if (sphereWrap && motionEnabled && y < vh * 1.5) {
      sphereWrap.style.setProperty("--py", `${metrics.sphereOffsetY}px`);
      if (heroRings) {
        heroRings.style.setProperty("--rs", String(metrics.ringScale));
      }
    }

    if (motionEnabled) {
      document.querySelectorAll(".rp-orbits.side").forEach((rings) => {
        const container = rings.parentElement;
        if (!container) return;
        const rect = container.getBoundingClientRect();
        if (rect.bottom > 0 && rect.top < vh) {
          const driftY = (rect.top * -0.14).toFixed(1);
          const tiltDeg = (rect.top * 0.015).toFixed(2);
          rings.style.transform = `translateY(${driftY}px) rotate(${tiltDeg}deg)`;
        }
      });
    }

    const pipe = document.querySelector(".pipe");
    if (pipe) {
      const pipeRect = pipe.getBoundingClientRect();
      const fillRatio = Math.max(0, Math.min(1, (vh * 0.65 - pipeRect.top) / Math.max(1, pipeRect.height)));
      const pipeLine = pipe.querySelector(".pipe-line");
      if (pipeLine) pipeLine.style.setProperty("--p", fillRatio.toFixed(3));
      pipe.querySelectorAll(".pipe-row").forEach((row) => {
        const rowRect = row.getBoundingClientRect();
        row.classList.toggle("lit", !motionEnabled || rowRect.top + 48 < vh * 0.68);
      });
    }

    const thresholdY = metrics.atBottom ? vh : vh * 0.92;
    document.querySelectorAll(".rv:not(.in), .lines:not(.in), .tr-rv:not(.in), .mbar.anim:not(.in)").forEach((el) => {
      const rect = el.getBoundingClientRect();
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
          this.measurePipeline(document);
          this.requestSync();
        },
        { passive: true }
      );
    }

    if (this.allowsMotion() && "IntersectionObserver" in window && !this.observer) {
      this.observer = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (!entry.isIntersecting) return;
            this.revealElement(entry.target);
            this.observer.unobserve(entry.target);
          });
        },
        { rootMargin: "0px 0px -6% 0px", threshold: 0.06 }
      );
    }

    this.prepareHeadings(document.querySelector("footer") || document);
    this.syncScroll();
  }

  observeScope(scope) {
    if (!scope) return;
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
      this.syncScroll();
      return;
    }

    this.prepareHeadings(scope);

    const blockSelectors = [
      ".hero .label",
      ".hero .lead",
      ".hero .cta",
      ".hero-card",
      ".sec-head .label",
      ".sec-head > p",
      ".panel",
      ".rp-dropzone",
      ".adv",
      ".more",
      ".empty-box",
    ];
    scope.querySelectorAll(blockSelectors.join(",")).forEach((el) => {
      if (!el.closest(".modal-dialog")) el.classList.add("rv");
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

    scope.querySelectorAll(".rp-data-table tbody tr").forEach((row, idx) => {
      row.classList.add("tr-rv");
      row.style.setProperty("--i", String(Math.min(idx, 12)));
    });

    const targets = [...scope.querySelectorAll(".rv, .lines, .tr-rv, .mbar.anim, [data-count], .stat .sv")];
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

    requestAnimationFrame(() => this.syncScroll());
  }
}

const controller = new MotionController();

export function bootMotion() {
  controller.boot();
}

export function animateView(scope = typeof document !== "undefined" ? document.getElementById("main") : null) {
  controller.observeScope(scope);
}
