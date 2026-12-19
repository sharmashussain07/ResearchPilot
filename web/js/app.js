/* ResearchPilot SPA Router, Navigation & Motion Bootstrap */
import { api, state, signOut } from "./api.js";
import { noticeBox } from "./components.js";
import { bootMotion } from "./motion.js";
import { renderLanding, renderAuth, renderForgotPassword, renderResetPassword } from "./views-public.js?v=20261219b";
import { renderOverview, renderPapers, renderAnalyse } from "./views-workspace.js?v=20261219b";
import { renderPaperView, renderGapsHub } from "./views-paper.js?v=20261219b";
import { renderVenues, renderCompare, renderAvailability } from "./views-venues.js?v=20261219b";
import { renderTracker, renderProfile } from "./views-account.js?v=20261219b";

const navEl = document.getElementById("mainNav");
const mainEl = document.getElementById("main");
const menuBtn = document.getElementById("menuBtn");

const PRIVATE = new Set([
  "overview", "dashboard", "papers", "library", "analyse", "upload",
  "paper", "venues", "compare", "availability", "gaps", "tracker", "profile",
]);

function closeMenu() {
  navEl.classList.remove("open");
  menuBtn.setAttribute("aria-expanded", "false");
}

function renderNav() {
  const seg = (location.hash.replace(/^#\/?/, "").split("/")[0] || "").toLowerCase();
  const a = (href, label, active) => `<a href="${href}" class="${active ? "active" : ""}">${label}</a>`;

  if (state.token) {
    navEl.innerHTML = `
      ${a("#/overview", "Overview", seg === "overview" || seg === "dashboard")}
      ${a("#/papers", "My Papers", seg === "papers" || seg === "library" || seg === "paper")}
      ${a("#/analyse", "Analyse Paper", seg === "analyse" || seg === "upload")}
      ${a("#/venues", `Find Venues${state.compare.size ? `<span class="nav-badge">${state.compare.size}</span>` : ""}`, seg === "venues" || seg === "compare" || seg === "availability")}
      ${a("#/gaps", "Research Gaps", seg === "gaps")}
      ${a("#/tracker", "Submission Tracker", seg === "tracker")}
      <span class="nav-sep" aria-hidden="true"></span>
      <span class="nav-acct">
        ${a("#/profile", state.user?.name ? state.user.name.split(" ")[0] : "Profile", seg === "profile")}
      </span>
    `;
  } else {
    navEl.innerHTML = `
      ${a("#/how", "How it works", seg === "how")}
      ${a("#/responsible", "Responsible AI", seg === "responsible")}
      <span class="nav-sep" aria-hidden="true"></span>
      <span class="nav-acct">
        ${a("#/login", "Sign in", seg === "login")}
        <a class="pill sm solid" href="#/register">Analyse a paper</a>
      </span>
    `;
  }
}

state.navCallback = renderNav;
menuBtn.onclick = () => {
  const open = navEl.classList.toggle("open");
  menuBtn.setAttribute("aria-expanded", String(open));
};
navEl.addEventListener("click", (e) => { if (e.target.closest("a")) closeMenu(); });
document.getElementById("backToTop")?.addEventListener("click", (e) => {
  e.preventDefault();
  window.scrollTo({ top: 0, behavior: "smooth" });
});

async function handleRoute() {
  closeMenu();
  const parts = (location.hash || "#/").replace(/^#\/?/, "").split("/");
  const route = (parts[0] || "").toLowerCase();
  const arg1 = parts[1];
  const arg2 = parts[2];

  if (route === "how" || route === "responsible") {
    renderLanding(mainEl);
    renderNav();
    setTimeout(() => document.getElementById(route)?.scrollIntoView({ behavior: "smooth" }), 30);
    return;
  }

  if (state.token && !state.user) {
    try { state.user = await api("/me"); } catch { signOut(false); location.hash = "#/login"; return; }
  }
  renderNav();

  if (PRIVATE.has(route) && !state.token) {
    location.hash = "#/login";
    return;
  }

  window.scrollTo({ top: 0, behavior: "instant" });
  try {
    if (route === "" || route === "top") return renderLanding(mainEl);
    if (route === "login") return state.token ? (location.hash = "#/overview") : renderAuth(mainEl, "login");
    if (route === "register") return state.token ? (location.hash = "#/overview") : renderAuth(mainEl, "register");
    if (route === "forgot-password") return renderForgotPassword(mainEl);
    if (route === "reset-password") return renderResetPassword(mainEl);
    if (route === "overview" || route === "dashboard") return await renderOverview(mainEl);
    if (route === "papers" || route === "library") return await renderPapers(mainEl);
    if (route === "analyse" || route === "upload") return renderAnalyse(mainEl);
    if (route === "paper" && arg1) return await renderPaperView(mainEl, Number(arg1), arg2 || "report");
    if (route === "venues") return renderVenues(mainEl);
    if (route === "compare") return renderCompare(mainEl);
    if (route === "availability") return renderAvailability(mainEl);
    if (route === "gaps") return await renderGapsHub(mainEl);
    if (route === "tracker") return await renderTracker(mainEl);
    if (route === "profile") return renderProfile(mainEl);
    return renderLanding(mainEl);
  } catch (err) {
    mainEl.innerHTML = `<div class="wrap mt-8">${noticeBox(err.message, "high", "Error.")}</div>`;
  }
}

bootMotion();
window.addEventListener("hashchange", handleRoute);
handleRoute();
