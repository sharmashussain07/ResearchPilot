/* Find Publication Venues, Side-by-Side Comparison & Availability Checker */
import { api, state, esc, safeHttpUrl, fmtDateTime, fmtRelative, saveRecentCheck, withBusy } from "./api.js";
import { chip, mbar, pageHero, emptyBox, loadingBox, noticeBox, toast, openModal } from "./components.js";
import { animateView } from "./motion.js";

const COMP_KEYS = [
  ["scope", "Scope"],
  ["readiness", "Research readiness"],
  ["contribution_fit", "Contribution fit"],
  ["formatting", "Formatting"],
  ["availability", "Availability"],
];

export function renderVenueCard(v, paper = null, rank = 1) {
  state.venueCache.set(v.id, v);
  const a = v.availability;
  const s = v.suitability;
  const isConf = v.type === "conference";
  const inCmp = state.compare.has(v.id);
  const rankStr = String(rank).padStart(2, "0");
  const homepage = safeHttpUrl(v.homepage);

  return `
    <li class="rp-venue-card ${isConf ? "is-c" : ""}" data-vid="${esc(v.id)}">
      <div class="rp-venue-rank">${rankStr}</div>
      <div class="rp-venue-main">
        <div class="rp-venue-top">
          <span class="label">${esc(v.type || "venue")} · ${esc(v.publisher || "Publisher unavailable")}</span>
          ${a ? chip(a.status) : chip("Unverified", "unk")}
        </div>
        <h3>
          ${esc(v.name)}
          <span class="rp-venue-sub">ISSN ${esc(v.issn_l || "unavailable")}${v.is_oa ? " · Open Access" : ""}${v.in_doaj ? " · DOAJ listed" : ""}${v.works_count ? ` · ${Number(v.works_count).toLocaleString()} works` : ""}</span>
        </h3>

        ${s ? `
          <div class="rp-venue-fit">
            ${mbar(s.score, isConf ? "rose" : "accent")}
            <span><strong>${s.score ?? "—"} / 100</strong> match · ${s.coverage}% criteria assessed</span>
          </div>
        ` : ""}

        <dl class="rp-venue-facts">
          <div>
            <dt>Scope match</dt>
            <dd class="mono">${s?.components?.scope ?? "Not assessed"}</dd>
          </div>
          <div>
            <dt>Readiness</dt>
            <dd class="mono">${s?.components?.readiness ?? "Not assessed"}</dd>
          </div>
          <div>
            <dt>Contribution / Formatting</dt>
            <dd class="muted">Unchecked</dd>
          </div>
          <div>
            <dt>Availability checked</dt>
            <dd>${a ? `${fmtRelative(a.checked_at)}${a.observed_deadline ? ` · ${esc(a.observed_deadline)}` : ""}` : "Not checked"}</dd>
          </div>
        </dl>

        ${a?.evidence ? `<div class="ev-quote">&ldquo;${esc(a.evidence)}&rdquo;</div>` : ""}
        ${a?.note ? `<p class="xs muted mb-0">${esc(a.note)}</p>` : ""}

        <details class="more" style="border-top:1px solid var(--line-soft);border-bottom:0;margin-top:4px">
          <summary style="padding:10px 0">
            <span class="label muted">Evidence, unchecked criteria &amp; credibility checklist</span>
            <span></span>
            <span class="more-arrow">&#9656;</span>
          </summary>
          <div class="more-body" style="padding:12px 0 0">
            ${s ? `
              <div class="two mb-4">
                <div>
                  <p class="label muted mb-2">Why this venue matches</p>
                  ${s.reasons?.length ? `<ul class="small" style="margin:0;padding-left:18px">${s.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>` : `<p class="xs muted mb-0">No automated match reasons.</p>`}
                </div>
                <div>
                  <p class="label muted mb-2">Mismatches &amp; unchecked</p>
                  <ul class="xs muted" style="margin:0;padding-left:18px">
                    ${(s.mismatches || []).map((m) => `<li style="color:var(--high)">${esc(m)}</li>`).join("")}
                    ${(s.unchecked || []).map((u) => `<li>${esc(u)}</li>`).join("")}
                  </ul>
                </div>
              </div>
            ` : ""}
            <div class="tablewrap">
              <table class="rp-evidence-table">
                <thead><tr><th>Credibility Check</th><th>Status</th><th>Detail</th></tr></thead>
                <tbody>
                  ${(v.credibility || []).map((c) => `
                    <tr>
                      <td>${esc(c.label)}</td>
                      <td>${chip(c.status === "ok" ? "Verified" : c.status === "warn" ? "Check" : "Unknown", c.status === "ok" ? "low" : c.status === "warn" ? "cau" : "unk")}</td>
                      <td class="xs muted">${esc(c.detail)}</td>
                    </tr>
                  `).join("")}
                </tbody>
              </table>
            </div>
            <p class="xs muted mt-2 mb-0">OpenAlex metadata only. Confirm independently at the publisher&rsquo;s official website before submitting.</p>
          </div>
        </details>

        <div class="rp-venue-actions">
          <button class="pill sm" type="button" data-vact="check" ${homepage ? "" : "disabled"}>Check status</button>
          ${paper ? `<button class="pill sm" type="button" data-vact="scope">Scope guidance</button>` : ""}
          <button class="pill sm" type="button" data-vact="cmp">${inCmp ? "Remove compare" : "Add to compare"}</button>
          <button class="pill sm" type="button" data-vact="track">Add to tracker</button>
          ${homepage ? `<a class="ghost small" href="${esc(homepage)}" target="_blank" rel="noopener noreferrer">Official website <span>&nearr;</span></a>` : ""}
        </div>
      </div>
    </li>
  `;
}

export function wireVenueActions(root, paper, reloadFn) {
  root.onclick = async (e) => {
    const b = e.target.closest("[data-vact]");
    if (!b) return;
    const id = b.closest("[data-vid]")?.dataset.vid;
    const v = state.venueCache.get(id);
    if (!v) return;
    const act = b.dataset.vact;

    if (act === "cmp") {
      if (state.compare.has(id)) {
        state.compare.delete(id);
        b.textContent = "Add to compare";
      } else {
        state.compare.set(id, v);
        b.textContent = "Remove compare";
      }
      if (state.navCallback) state.navCallback();
      toast(state.compare.has(id) ? `Added "${v.name}" to comparison.` : `Removed from comparison.`);
    }
    if (act === "track") {
      try {
        const portalUrl = safeHttpUrl(v.homepage);
        await withBusy(b, "Adding…", () =>
          api("/submissions", {
            method: "POST",
            json: {
              paper_id: paper?.id ?? null,
              version_no: paper?.latest?.version_no ?? null,
              venue_name: v.name,
              venue_key: v.id,
              portal_url: portalUrl,
              status: "Planned",
            },
          })
        );
        toast("Added to Submission Tracker.", "success");
      } catch (err) { toast(err.message, "error"); }
    }
    if (act === "scope" && paper) {
      try {
        const report = await withBusy(b, "Assessing…", () =>
          api(`/papers/${paper.id}/scope-guidance?venue_id=${encodeURIComponent(id)}`)
        );
        const recs = (report.recommendations || []).map((r) => `
          <section class="panel mb-3" style="padding:14px">
            <strong>${esc(r.section)}</strong>
            <span class="xs muted"> · ${esc(r.priority)} priority · ${esc(r.confidence)} confidence</span>
            <p class="small mb-2">${esc(r.issue)}</p>
            ${r.manuscript_evidence ? `<p class="ev-quote">&ldquo;${esc(r.manuscript_evidence)}&rdquo;</p>` : ""}
            <p class="small mb-1"><strong>Suggested correction:</strong> ${esc(r.suggested_correction)}</p>
            <p class="xs muted mb-0">Why: ${esc(r.why)} Human verification required.</p>
          </section>
        `).join("") || `<p class="small muted">No section-specific recommendation was supported by the available evidence.</p>`;
        openModal({
          title: `Scope improvement: ${v.name}`,
          wide: true,
          bodyHtml: `
            <p class="small"><strong>${report.scope_score ?? "—"} / 100</strong> scope score · ${esc(report.confidence)} confidence</p>
            <p class="xs muted">${esc(report.assessment_limitations?.join(" "))}</p>
            <p class="label muted">Matching research areas</p>
            <p class="small">${(report.matching_research_areas || []).map(esc).join(", ") || "None identified"}</p>
            ${recs}
          `,
        });
      } catch (err) { toast(err.message, "error"); }
    }
    if (act === "check") {
      try {
        const homepage = safeHttpUrl(v.homepage);
        if (!homepage) throw new Error("The venue website URL is invalid.");
        const res = await withBusy(b, "Checking…", () =>
          api("/venues/check", { method: "POST", json: { venue_id: id, url: homepage } })
        );
        saveRecentCheck({ venue_id: id, venue_name: v.name, ...res });
        toast(`Status: ${res.status}`, "success");
        if (reloadFn) reloadFn();
      } catch (err) { toast(err.message, "error"); }
    }
  };
}

export function renderVenues(main) {
  main.innerHTML = `
    ${pageHero({
      kicker: "Find Venues",
      titleHtml: "Where should<br>this paper go?",
      lead: "Search OpenAlex journals and conferences by topic or keyword. Inspect credibility metadata, verify availability, and add venues to comparison or your tracker.",
      actions: `
        <a class="pill" href="#/compare">Compare (${state.compare.size})</a>
        <a class="pill" href="#/availability">Check URL status</a>
      `,
    })}
    <section class="section" style="padding-top:0;border-top:0">
      <div class="wrap">
        <div class="panel mb-6">
          <form class="row" id="vForm" style="align-items:flex-end">
            <label class="fld" style="flex:1;min-width:240px">
              <span>Topic, title or keywords</span>
              <input id="vq" name="q" required minlength="2" placeholder="e.g., graph neural networks, climate modeling">
            </label>
            <label class="fld" style="min-width:170px">
              <span>Venue type</span>
              <select id="vt" name="type">
                <option value="any">Both</option>
                <option value="journal">Journals</option>
                <option value="conference">Conferences</option>
              </select>
            </label>
            <button class="pill solid" type="submit" id="vsBtn" style="height:44px">Search &rarr;</button>
            <button class="pill" type="button" id="vcBtn" style="height:44px">Clear</button>
          </form>
        </div>
        <div id="vOut">${emptyBox({
          title: "Search scholarly venues",
          message: "Enter a topic above to search OpenAlex. For suitability-ranked matches tied to a manuscript, open a paper and choose Find Venues.",
        })}</div>
      </div>
    </section>
  `;
  animateView(main);

  const out = main.querySelector("#vOut");
  const search = async () => {
    const q = main.querySelector("#vq").value.trim();
    const type = main.querySelector("#vt").value;
    if (q.length < 2) { toast("Enter at least two characters.", "error"); return; }
    out.innerHTML = loadingBox(`Searching OpenAlex for “${q}”…`);
    try {
      const d = await api(`/venues/search?q=${encodeURIComponent(q)}&type=${type}`);
      const vs = d.venues || [];
      if (!vs.length) {
        out.innerHTML = emptyBox({ title: "No venues found", message: `No OpenAlex venues matched “${q}”.` });
        return;
      }
      out.innerHTML = `
        <div class="rp-col-head">
          <span class="label">OpenAlex results for “${esc(q)}”</span>
          <span class="label muted">${vs.length} venues</span>
        </div>
        <ol class="rp-venue-list">${vs.map((v, i) => renderVenueCard(v, null, i + 1)).join("")}</ol>
      `;
      animateView(out);
    } catch (err) {
      out.innerHTML = noticeBox(esc(err.message), "high", "Search failed.");
    }
  };
  main.querySelector("#vForm").onsubmit = (e) => { e.preventDefault(); search(); };
  main.querySelector("#vcBtn").onclick = () => {
    main.querySelector("#vq").value = "";
    out.innerHTML = emptyBox({ title: "Search cleared", message: "Enter a topic or keyword to search OpenAlex again." });
  };
  wireVenueActions(out, null, search);
}

export function renderCompare(main) {
  const vs = [...state.compare.values()];
  main.innerHTML = `
    ${pageHero({
      kicker: "Venue Comparison",
      titleHtml: "Side by<br>side.",
      lead: "Compare scope, readiness, contribution fit, formatting, availability and assessed coverage across selected venues.",
      actions: vs.length ? `<button class="pill" id="clrCmp" type="button">Clear comparison</button>` : `<a class="pill solid" href="#/venues">Find venues &rarr;</a>`,
    })}
    <section class="section" style="padding-top:0;border-top:0">
      <div class="wrap">
        ${vs.length < 2 ? emptyBox({
          title: vs.length === 1 ? "Add one more venue" : "No venues selected",
          message: "Use Add to compare on any venue card in Find Venues or a paper workspace.",
          actionHtml: `<a class="pill solid sm" href="#/venues">Find venues &rarr;</a>`,
        }) : `
          <div class="tablewrap">
            <table class="rp-data-table">
              <thead>
                <tr>
                  <th>Criterion</th>
                  ${vs.map((v) => `<th>${esc(v.name)} <button class="ghost small" data-rm="${esc(v.id)}" aria-label="Remove" style="padding:0 4px">&times;</button></th>`).join("")}
                </tr>
              </thead>
              <tbody>
                <tr><td><strong>Type</strong></td>${vs.map((v) => `<td class="xs" style="text-transform:uppercase">${esc(v.type)}</td>`).join("")}</tr>
                <tr><td><strong>Publisher</strong></td>${vs.map((v) => `<td class="small muted">${esc(v.publisher || "Unavailable")}</td>`).join("")}</tr>
                <tr><td><strong>Assessed coverage</strong></td>${vs.map((v) => `<td class="mono xs">${v.suitability ? `${v.suitability.coverage}%` : "Not assessed"}</td>`).join("")}</tr>
                ${COMP_KEYS.map(([k, lbl]) => `
                  <tr>
                    <td><strong>${lbl}</strong></td>
                    ${vs.map((v) => {
                      const val = v.suitability?.components?.[k];
                      return `<td>${val !== null && val !== undefined ? `<span class="mono xs">${val} / 100</span><div class="mt-2">${mbar(val)}</div>` : chip("Not assessed", "unk")}</td>`;
                    }).join("")}
                  </tr>
                `).join("")}
                <tr><td><strong>Submission status</strong></td>${vs.map((v) => `<td>${chip(v.availability?.status || "Unverified")}</td>`).join("")}</tr>
                <tr><td><strong>Observed deadline</strong></td>${vs.map((v) => `<td class="mono xs">${esc(v.availability?.observed_deadline || "—")}</td>`).join("")}</tr>
                <tr><td><strong>Official source</strong></td>${vs.map((v) => `<td>${v.homepage ? `<a href="${esc(v.homepage)}" target="_blank" rel="noopener">Official site ↗</a>` : "—"}</td>`).join("")}</tr>
              </tbody>
            </table>
          </div>
        `}
      </div>
    </section>
  `;
  animateView(main);
  main.querySelector("#clrCmp")?.addEventListener("click", () => { state.compare.clear(); state.navCallback?.(); renderCompare(main); });
  main.querySelectorAll("[data-rm]").forEach((b) => {
    b.onclick = () => { state.compare.delete(b.dataset.rm); state.navCallback?.(); renderCompare(main); };
  });
}

export function renderAvailability(main) {
  main.innerHTML = `
    ${pageHero({
      kicker: "Submission Availability",
      titleHtml: "Check open<br>calls.",
      lead: "Conservative automated check of official venue homepages. Respects robots.txt and refuses private network addresses.",
    })}
    <section class="section" style="padding-top:0;border-top:0">
      <div class="wrap">
        ${noticeBox("An Unverified result means no reliable statement was extracted from the page — not that submissions are closed. Always verify directly at the source.", "cau")}
        <div class="panel mb-6">
          <form class="two" id="avForm" style="align-items:end">
            <label class="fld"><span>Venue name <em>(optional)</em></span><input id="avName" placeholder="e.g., JMLR"></label>
            <div class="row" style="align-items:flex-end;flex-wrap:nowrap">
              <label class="fld" style="flex:1"><span>Official homepage URL</span><input id="avUrl" type="url" required placeholder="https://example.org/cfp"></label>
              <button class="pill solid" type="submit" id="avBtn" style="height:44px">Check &rarr;</button>
            </div>
          </form>
          <div id="avRes" class="mt-4"></div>
        </div>
        <div class="panel">
          <div class="panel-head"><h2>Recent Checks</h2></div>
          <div id="avRecent"></div>
        </div>
      </div>
    </section>
  `;
  animateView(main);

  const drawRecent = () => {
    const box = main.querySelector("#avRecent");
    if (!state.recentChecks.length) {
      box.innerHTML = `<p class="small muted mb-0">No checks recorded in this session yet.</p>`;
      return;
    }
    box.innerHTML = `
      <div class="tablewrap bare">
        <table class="rp-data-table">
          <thead><tr><th>Venue</th><th>Status</th><th>Deadline</th><th>Checked</th><th>Evidence</th></tr></thead>
          <tbody>
            ${state.recentChecks.map((c) => `
              <tr>
                <td><strong>${esc(c.venue_name)}</strong><div class="xs"><a href="${esc(c.source_url)}" target="_blank" rel="noopener">${esc(c.source_url)} ↗</a></div></td>
                <td>${chip(c.status)}</td>
                <td class="mono xs">${esc(c.observed_deadline || "—")}</td>
                <td class="xs muted">${fmtDateTime(c.checked_at)}</td>
                <td class="xs muted">${esc(c.evidence ? c.evidence.slice(0, 160) : c.note || "—")}</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    `;
  };
  drawRecent();

  main.querySelector("#avForm").onsubmit = async (e) => {
    e.preventDefault();
    const name = main.querySelector("#avName").value.trim() || "Venue";
    const url = main.querySelector("#avUrl").value.trim();
    try {
      const res = await withBusy(main.querySelector("#avBtn"), "Checking…", () =>
        api("/venues/check", { method: "POST", json: { venue_id: "url:" + url, url } })
      );
      saveRecentCheck({ venue_id: "url:" + url, venue_name: name, ...res });
      main.querySelector("#avRes").innerHTML = noticeBox(
        `<div><div class="row mb-2">${chip(res.status)} <strong>${esc(name)}</strong></div>${res.evidence ? `<div class="ev-quote">&ldquo;${esc(res.evidence)}&rdquo;</div>` : ""}<div class="xs muted mt-2">${esc(res.note)}</div></div>`,
        res.status === "Open" || res.status === "Continuous submission" ? "low" : res.status === "Closed" ? "high" : "cau"
      );
      drawRecent();
    } catch (err) {
      main.querySelector("#avRes").innerHTML = noticeBox(esc(err.message), "high");
    }
  };
}
