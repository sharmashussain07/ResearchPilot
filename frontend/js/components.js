/* ResearchPilot Reusable Editorial UI Components */
import { esc } from "./api.js";

const CHIP_TONE = {
  // Paper / Extraction
  Ready: "low",
  "Needs attention": "cau",
  Uploaded: "info",
  Extracting: "info",
  Failed: "high",
  // Readiness bands
  Strong: "low",
  Developing: "cau",
  "Needs work": "high",
  // Check statuses
  Pass: "low",
  "Needs improvement": "high",
  "Not assessed": "unk",
  // Availability
  Open: "low",
  "Continuous submission": "low",
  Upcoming: "cau",
  Closed: "high",
  Unverified: "unk",
  // Tracker statuses
  Planned: "unk",
  Preparing: "info",
  Submitted: "info",
  "Under review": "cau",
  "Revision requested": "cau",
  Accepted: "low",
  Rejected: "high",
  Published: "low",
  // Overrides
  low: "low",
  cau: "cau",
  high: "high",
  info: "info",
  unk: "unk",
};

export function chip(label, toneOverride = "") {
  const tone = toneOverride || CHIP_TONE[label] || "unk";
  return `<span class="chip ${tone}">${esc(label || "Unknown")}</span>`;
}

export function mbar(value, toneOverride = "", animate = true) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) {
    return `<span class="mbar unk" aria-label="Not assessed"><i></i></span>`;
  }
  const pct = Math.max(0, Math.min(100, Number(value)));
  const tone = toneOverride || (pct >= 75 ? "low" : pct >= 50 ? "cau" : "high");
  return `<span class="mbar ${tone} ${animate ? "anim" : ""}" data-pct="${pct}" style="--w:${pct}%" role="progressbar" aria-valuenow="${pct}" aria-valuemin="0" aria-valuemax="100"><i></i></span>`;
}

export function sphereMarkup() {
  return `
    <div class="rp-orb-wrap" aria-hidden="true">
      <svg class="rp-orbits" viewBox="0 0 1000 1000">
        <circle cx="500" cy="500" r="330"/>
        <circle cx="500" cy="500" r="410"/>
        <circle cx="500" cy="500" r="495"/>
      </svg>
      <div class="rp-orb"></div>
    </div>
  `;
}

export function sideRingsMarkup() {
  return `
    <svg class="rp-orbits side" viewBox="0 0 1000 1000" aria-hidden="true">
      <circle cx="500" cy="500" r="310"/>
      <circle cx="500" cy="500" r="400"/>
      <circle cx="500" cy="500" r="490"/>
    </svg>
  `;
}

export function pageHero({ kicker = "", titleHtml, lead = "", actions = "", compact = true }) {
  return `
    <section class="hero ${compact ? "compact" : ""}">
      ${sphereMarkup()}
      <div class="wrap hero-in">
        ${kicker ? `<p class="label">${esc(kicker)}</p>` : ""}
        <h1 class="display ${compact ? "sm" : ""}">${titleHtml}</h1>
        ${lead || actions ? `
          <div style="margin-top:24px;max-width:46em">
            ${lead ? `<p class="lead">${esc(lead)}</p>` : ""}
            ${actions ? `<div class="cta">${actions}</div>` : ""}
          </div>
        ` : ""}
      </div>
    </section>
  `;
}

export function emptyBox({ title, message, actionHtml = "" }) {
  return `
    <div class="empty-box">
      <h3>${esc(title)}</h3>
      <p>${esc(message)}</p>
      ${actionHtml}
    </div>
  `;
}

export function loadingBox(message = "Loading…") {
  return `<div class="wrap"><div class="loading"><span class="spin" aria-hidden="true"></span>${esc(message)}</div></div>`;
}

export function noticeBox(message, tone = "info", title = "") {
  return `<div class="adv ${tone}" role="status">${title ? `<strong>${esc(title)}</strong> ` : ""}${message}</div>`;
}

let toastTimer = null;
export function toast(message, type = "") {
  const el = document.getElementById("toast");
  if (!el) return;
  el.textContent = message;
  el.className = "toast show" + (type ? " " + type : "");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 3600);
}

export function confirmDialog({ title, message, confirmLabel = "Confirm", danger = false }) {
  return new Promise((resolve) => {
    const root = document.getElementById("modalRoot");
    root.innerHTML = `
      <div class="modal-dialog" role="alertdialog" aria-modal="true" aria-labelledby="mdTitle">
        <h2 class="modal-title" id="mdTitle">${esc(title)}</h2>
        <p class="small muted">${esc(message)}</p>
        <div class="modal-actions">
          <button class="pill" type="button" id="mdCancel">Cancel</button>
          <button class="pill ${danger ? "danger" : "solid"}" type="button" id="mdOk">${esc(confirmLabel)}</button>
        </div>
      </div>
    `;
    root.hidden = false;
    root.setAttribute("aria-hidden", "false");
    const close = (val) => {
      root.hidden = true;
      root.setAttribute("aria-hidden", "true");
      root.innerHTML = "";
      document.removeEventListener("keydown", onKey);
      resolve(val);
    };
    const onKey = (e) => { if (e.key === "Escape") close(false); };
    document.addEventListener("keydown", onKey);
    root.querySelector("#mdCancel").onclick = () => close(false);
    root.querySelector("#mdOk").onclick = () => close(true);
    root.onclick = (e) => { if (e.target === root) close(false); };
    root.querySelector("#mdCancel").focus();
  });
}

export function openModal({ title, bodyHtml, wide = false }) {
  const root = document.getElementById("modalRoot");
  root.innerHTML = `
    <div class="modal-dialog ${wide ? "wide" : ""}" role="dialog" aria-modal="true" aria-labelledby="mdTitle">
      <div class="row-between mb-4">
        <h2 class="modal-title mb-0" id="mdTitle">${esc(title)}</h2>
        <button class="ghost small" type="button" id="mdClose" aria-label="Close">Close &times;</button>
      </div>
      <div id="mdContent">${bodyHtml}</div>
    </div>
  `;
  root.hidden = false;
  root.setAttribute("aria-hidden", "false");
  const close = () => {
    root.hidden = true;
    root.setAttribute("aria-hidden", "true");
    root.innerHTML = "";
    document.removeEventListener("keydown", onKey);
  };
  const onKey = (e) => { if (e.key === "Escape") close(); };
  document.addEventListener("keydown", onKey);
  root.querySelector("#mdClose").onclick = close;
  root.onclick = (e) => { if (e.target === root) close(); };
  return { root, content: root.querySelector("#mdContent"), close };
}
