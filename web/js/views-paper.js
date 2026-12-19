/* Paper Workspace: Readiness Report, Literature, Research Gaps, Venues, Reviewer & Versions */
import { api, state, DIMENSION_NOTES, esc, fmtDate, fmtRelative, uploadWithProgress, withBusy } from "./api.js";
import { chip, mbar, sphereMarkup, emptyBox, loadingBox, noticeBox, confirmDialog, toast } from "./components.js";
import { renderVenueCard, wireVenueActions } from "./views-venues.js";
import { animateView } from "./motion.js";

function checkMeta(passed) {
  if (passed === true) return { label: "Pass", tone: "low", dot: "pass" };
  if (passed === false) return { label: "Needs improvement", tone: "high", dot: "fail" };
  return { label: "Not assessed", tone: "unk", dot: "unknown" };
}

export async function renderPaperView(main, paperId, tab = "report") {
  main.innerHTML = loadingBox("Loading manuscript…");
  try {
    const p = await api(`/papers/${paperId}`);
    state.latestPaperId = p.id;
    const L = p.latest || {};
    const tabs = [
      ["report", "Readiness Report"],
      ["literature", "Related Papers"],
      ["gaps", "Research Gaps"],
      ["venues", "Find Venues"],
      ["reviewer", "Reviewer Questions"],
      ["details", "Versions & Details"],
    ];

    main.innerHTML = `
      <section class="hero compact" style="padding-bottom:0">
        ${sphereMarkup()}
        <div class="wrap hero-in">
          <div class="row mb-4">
            <a class="label muted" href="#/papers" style="text-decoration:none">&larr; My Papers</a>
            <span class="label muted">&middot;</span>
            <span class="mono xs muted">v${L.version_no ?? 1}</span>
            ${chip(L.status || "Uploaded")}
            ${L.analyzed ? `<span class="mono xs muted">Score ${L.overall ?? "—"} / 100</span>` : ""}
          </div>
          <h1 class="display sm" style="font-size:clamp(28px,4.2vw,52px)">${esc(p.title || "(Untitled manuscript)")}</h1>
          <p class="small muted mt-4 mb-0">${esc(L.filename || "")}${L.words ? ` · ${Number(L.words).toLocaleString()} words` : ""} · ${L.n_references ?? 0} references · Uploaded ${fmtRelative(L.created_at)}</p>

          ${L.error ? noticeBox(esc(L.error), "high", "Extraction failed.") : ""}
          ${L.warnings?.length ? noticeBox(`${L.warnings.map(esc).join("; ")}. Verify under <a href="#/paper/${p.id}/details">Versions &amp; Details</a>.`, "cau", "Extraction note:") : ""}

          <nav class="tabs" role="tablist" aria-label="Manuscript sections">
            ${tabs.map(([k, lbl]) => `
              <a class="tab-link ${tab === k ? "active" : ""}" role="tab" aria-selected="${tab === k}" href="#/paper/${p.id}/${k}">${lbl}</a>
            `).join("")}
          </nav>
        </div>
      </section>
      <section class="section" style="padding-top:0;border-top:0">
        <div class="wrap" id="paperPane"></div>
      </section>
    `;
    animateView(main);

    const pane = main.querySelector("#paperPane");
    if (tab === "report") return renderReport(p, pane, () => renderPaperView(main, paperId, "report"));
    if (tab === "literature") return renderLiterature(p, pane);
    if (tab === "gaps") return renderGaps(p, pane);
    if (tab === "venues") return renderPaperVenues(p, pane);
    if (tab === "reviewer") return renderReviewer(p, pane);
    return renderDetails(p, pane, () => renderPaperView(main, paperId, "details"));
  } catch (err) {
    main.innerHTML = `<div class="wrap mt-8">${noticeBox(esc(err.message), "high", "Paper not found.")} <a class="pill sm mt-2" href="#/papers">Back to My Papers</a></div>`;
  }
}

/* ---------- 1. Evidence-First Readiness Report */
function renderReport(p, pane, reload) {
  const r = p.latest?.report;
  if (!r) {
    pane.innerHTML = emptyBox({
      title: "Not analysed yet",
      message: "Run the rule-based readiness analysis to evaluate six reporting dimensions with quoted manuscript passages and improvement notes.",
      actionHtml: `<button class="pill solid" id="runBtn" type="button">Analyse manuscript &rarr;</button>`,
    });
    pane.querySelector("#runBtn").onclick = async (e) => {
      try {
        await withBusy(e.currentTarget, "Analysing…", () => api(`/papers/${p.id}/analyze`, { method: "POST" }));
        toast("Readiness report generated.", "success");
        reload();
      } catch (err) { toast(err.message, "error"); }
    };
    return;
  }

  const allChecks = r.categories.flatMap((c) => c.checks);
  const nPass = allChecks.filter((k) => k.passed === true).length;
  const nFail = allChecks.filter((k) => k.passed === false).length;
  const nNa = allChecks.filter((k) => k.passed === null).length;

  pane.innerHTML = `
    ${noticeBox(esc(r.disclaimer), "cau", "Heuristic reporting score:")}

    <div class="stats mb-6">
      <div class="stat">
        <div class="sv" data-count="${r.overall ?? 0}">${r.overall ?? "—"}</div>
        <div class="lbl">Readiness score / 100</div>
      </div>
      <div class="stat">
        <div class="sv" data-count="${r.coverage}">${r.coverage}%</div>
        <div class="lbl">Weighted criteria assessed</div>
      </div>
      <div class="stat">
        <div class="sv" data-count="${nPass}">${nPass}</div>
        <div class="lbl">Checks passing</div>
      </div>
      <div class="stat">
        <div class="sv" data-count="${nFail}">${nFail}</div>
        <div class="lbl">Needs improvement (${nNa} unchecked)</div>
      </div>
    </div>

    <div class="two wide-left mb-6">
      <div class="panel">
        <div class="panel-head">
          <h2>Report Summary</h2>
          ${r.band ? chip(r.band) : ""}
        </div>
        <p class="small muted">Generated ${fmtDate(r.generated_at)} · Engine <span class="mono">${esc(r.engine || r.analysis_version || "rules-2.0")}</span> · Manuscript v${p.latest?.version_no}</p>
        ${r.llm_note ? `<p class="xs muted mb-4">${esc(r.llm_note)}</p>` : ""}
        <div class="mb-6">${mbar(r.overall)}</div>
        <div class="row">
          <button class="pill" id="reRunBtn" type="button">Re-run analysis</button>
          <a class="pill" href="#/paper/${p.id}/reviewer">Reviewer questions</a>
          <a class="ghost" href="#/paper/${p.id}/venues">Find suitable venues <span>&rarr;</span></a>
        </div>
      </div>

      <div class="panel">
        <div class="panel-head">
          <h2>Priority Improvements</h2>
          <span class="label muted">${r.priority_fixes?.length || 0} items</span>
        </div>
        ${r.priority_fixes?.length ? `
          <ol style="margin:0;padding-left:20px;display:grid;gap:12px" class="small">
            ${r.priority_fixes.map((f) => `
              <li>
                <strong>${esc(f.check)}</strong>
                ${f.section ? `<span class="tag mono" style="margin-left:6px">${esc(f.section)}</span>` : ""}
                <div class="xs muted mt-2">${esc(f.advice)}</div>
              </li>
            `).join("")}
          </ol>
        ` : `<p class="small muted mb-0">No failing checks detected. Review passages below manually.</p>`}
      </div>
    </div>

    <div class="row-between mb-4">
      <div>
        <p class="label muted">Evidence Breakdown</p>
        <h2 style="font-size:28px;text-transform:uppercase;margin-top:4px">By Dimension</h2>
      </div>
      <div class="row">
        <button class="pill sm" id="openAll" type="button">Expand all</button>
        <button class="pill sm" id="closeAll" type="button">Collapse all</button>
      </div>
    </div>

    <div id="dimPanels">
      ${r.categories.map((cat, idx) => `
        <details class="more" ${idx < 2 ? "open" : ""}>
          <summary>
            <div>
              <div class="more-title">${esc(cat.label)}</div>
              <div class="more-meta">Weight ${cat.weight}% · Confidence ${esc(cat.confidence)} · ${esc(cat.rationale)}</div>
            </div>
            <div class="more-score">${cat.score !== null && cat.score !== undefined ? `${cat.score}%` : "n/a"}</div>
            <span class="more-arrow" aria-hidden="true">&#9656;</span>
          </summary>
          <div class="more-body">
            <div class="mb-4">${mbar(cat.score)}</div>
            <p class="small muted mb-4"><strong>Why it matters:</strong> ${esc(DIMENSION_NOTES[cat.key] || "")}</p>
            <div class="tablewrap">
              <table class="rp-evidence-table">
                <thead>
                  <tr>
                    <th style="width:155px">Status</th>
                    <th>Check &amp; Manuscript Evidence</th>
                    <th style="width:120px">Section</th>
                  </tr>
                </thead>
                <tbody>
                  ${cat.checks.map((k) => {
                    const st = checkMeta(k.passed);
                    return `
                      <tr>
                        <td>${chip(st.label, st.tone)}</td>
                        <td>
                          <div><strong>${esc(k.label)}</strong></div>
                          ${k.evidence?.length ? k.evidence.map((q) => `<div class="ev-quote">&ldquo;${esc(q)}&rdquo;</div>`).join("") : ""}
                          ${k.passed === false ? `<div class="xs muted mt-2"><strong>Missing evidence:</strong> ${esc(k.advice)}</div>` : ""}
                          ${k.passed === null ? `<div class="xs muted mt-2"><strong>Not assessed:</strong> ${esc(k.advice)}</div>` : ""}
                        </td>
                        <td class="mono xs muted">${esc(k.section || "—")}${k.page_numbers?.length ? `<div class="mt-2">p. ${k.page_numbers.join(", ")}</div>` : ""}</td>
                      </tr>
                    `;
                  }).join("")}
                </tbody>
              </table>
            </div>
          </div>
        </details>
      `).join("")}
    </div>
    <div id="historyArea" class="mt-8"></div>
  `;
  animateView(pane);

  // Load saved analysis history & optional version comparison (uses existing .more / .rp-data-table components)
  api(`/papers/${p.id}/reports`).then((runs) => {
    const area = pane.querySelector("#historyArea");
    if (!area || !runs?.length) return;
    area.innerHTML = `
      <details class="more">
        <summary>
          <div>
            <div class="more-title">Analysis History &amp; Version Comparison</div>
            <div class="more-meta">${runs.length} saved report${runs.length === 1 ? "" : "s"}</div>
          </div>
          ${runs.length >= 2 ? `<button class="pill sm" id="cmpLatestBtn" type="button" onclick="event.preventDefault()">Compare latest 2</button>` : `<span></span>`}
          <span class="more-arrow" aria-hidden="true">&#9656;</span>
        </summary>
        <div class="more-body">
          <div id="cmpResult"></div>
          <div class="tablewrap">
            <table class="rp-data-table">
              <thead><tr><th>Run</th><th>Version</th><th>Engine</th><th class="num">Overall</th><th class="num">Coverage</th><th>Date</th></tr></thead>
              <tbody>
                ${runs.map((run) => `
                  <tr>
                    <td class="mono xs">#${run.id}</td>
                    <td class="mono xs">v${run.version_no}</td>
                    <td class="mono xs">${esc(run.engine)}</td>
                    <td class="num mono xs">${run.overall ?? "—"}</td>
                    <td class="num mono xs">${run.coverage}%</td>
                    <td class="xs muted">${fmtDate(run.created_at)}</td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
        </div>
      </details>
    `;
    const cmpBtn = area.querySelector("#cmpLatestBtn");
    if (cmpBtn) {
      cmpBtn.onclick = async (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        const details = area.querySelector("details");
        if (details) details.open = true;
        try {
          const diff = await api(`/papers/${p.id}/compare`);
          area.querySelector("#cmpResult").innerHTML = noticeBox(
            `<div><strong>${esc(diff.summary)}</strong>${diff.newly_passed?.length ? `<div class="xs mt-2">Improved: ${diff.newly_passed.map(esc).join("; ")}</div>` : ""}${diff.newly_failed?.length ? `<div class="xs mt-2">Regressed: ${diff.newly_failed.map(esc).join("; ")}</div>` : ""}</div>`,
            (diff.overall_delta ?? 0) >= 0 ? "low" : "cau"
          );
        } catch (err) { toast(err.message, "error"); }
      };
    }
  }).catch(() => {});

  pane.querySelector("#reRunBtn").onclick = async (e) => {
    try {
      await withBusy(e.currentTarget, "Analysing…", () => api(`/papers/${p.id}/analyze`, { method: "POST" }));
      toast("Report updated.", "success");
      reload();
    } catch (err) { toast(err.message, "error"); }
  };
  pane.querySelector("#openAll").onclick = () => pane.querySelectorAll("#dimPanels details").forEach((d) => { d.open = true; });
  pane.querySelector("#closeAll").onclick = () => pane.querySelectorAll("#dimPanels details").forEach((d) => { d.open = false; });
}

/* ---------- 2. Related Papers (OpenAlex) */
async function renderLiterature(p, pane) {
  pane.innerHTML = loadingBox("Searching OpenAlex…");
  try {
    const rel = await api(`/papers/${p.id}/related`);
    const works = rel.works || [];
    const years = [...new Set(works.map((w) => w.year).filter(Boolean))].sort((a, b) => b - a);

    pane.innerHTML = `
      <div class="row-between mb-4">
        <div>
          <p class="label muted">OpenAlex · ${fmtRelative(rel.fetched_at)}</p>
          <h2 style="font-size:28px;text-transform:uppercase;margin-top:4px">Related Papers (${works.length})</h2>
        </div>
        <button class="pill sm" id="refreshRel" type="button">Refresh search</button>
      </div>
      <div class="panel compact mb-4">
        <p class="label muted mb-2">Queries sent to OpenAlex</p>
        <div class="tags">${(rel.queries || []).map((q) => `<span class="tag blue mono">${esc(q)}</span>`).join("")}</div>
      </div>
      <div class="toolbar">
        <input class="search-input" id="litQ" type="search" placeholder="Filter title, author, venue or abstract…" style="max-width:420px">
        <select class="inline-select" id="litY" aria-label="Minimum year">
          <option value="">All years</option>
          ${years.slice(0, 8).map((y) => `<option value="${y}">${y}+</option>`).join("")}
        </select>
        <select class="inline-select" id="litS" aria-label="Sort">
          <option value="rel">Sort: Relevance</option>
          <option value="year">Sort: Newest</option>
          <option value="cite">Sort: Most cited</option>
        </select>
      </div>
      <div id="litBox"></div>
    `;

    const draw = () => {
      const q = pane.querySelector("#litQ").value.toLowerCase().trim();
      const minY = Number(pane.querySelector("#litY").value || 0);
      const sort = pane.querySelector("#litS").value;
      let list = works.filter((w) => {
        if (minY && (!w.year || w.year < minY)) return false;
        if (!q) return true;
        return [w.title, ...(w.authors || []), w.venue, w.abstract].join(" ").toLowerCase().includes(q);
      });
      if (sort === "year") list = [...list].sort((a, b) => (b.year || 0) - (a.year || 0));
      if (sort === "cite") list = [...list].sort((a, b) => (b.cited_by || 0) - (a.cited_by || 0));

      const box = pane.querySelector("#litBox");
      if (!list.length) {
        box.innerHTML = emptyBox({ title: "No matches", message: "Try clearing the search or year filter." });
        return;
      }
      box.innerHTML = `
        <div class="tablewrap">
          <table class="rp-data-table">
            <thead>
              <tr>
                <th>Paper</th>
                <th>Year</th>
                <th>Venue</th>
                <th class="num">Cited</th>
                <th>Relevance</th>
              </tr>
            </thead>
            <tbody>
              ${list.map((w) => `
                <tr>
                  <td>
                    <a href="${esc(w.url)}" target="_blank" rel="noopener"><strong>${esc(w.title)}</strong> ↗</a>
                    <div class="xs muted mt-2">${esc((w.authors || []).join(", ") || "Authors unavailable")}</div>
                    ${w.abstract ? `<div class="xs muted mt-2">${esc(w.abstract.slice(0, 220))}${w.abstract.length > 220 ? "…" : ""}</div>` : ""}
                  </td>
                  <td class="mono xs">${w.year ?? "n.d."}</td>
                  <td class="xs">${esc(w.venue || "Unavailable")}</td>
                  <td class="num mono xs">${w.cited_by ?? 0}</td>
                  <td class="xs muted">${esc(w.why || "Query match")}</td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>
      `;
      animateView(box);
    };

    pane.querySelector("#litQ").oninput = draw;
    pane.querySelector("#litY").onchange = draw;
    pane.querySelector("#litS").onchange = draw;
    pane.querySelector("#refreshRel").onclick = async (e) => {
      try {
        await withBusy(e.currentTarget, "Refreshing…", () => api(`/papers/${p.id}/related?refresh=true`));
        renderLiterature(p, pane);
      } catch (err) { toast(err.message, "error"); }
    };
    draw();
  } catch (err) {
    pane.innerHTML = noticeBox(esc(err.message), "high", "OpenAlex search failed.");
  }
}

/* ---------- 3. Research Gaps */
async function renderGaps(p, pane) {
  pane.innerHTML = loadingBox("Computing candidate research gaps…");
  try {
    const g = await api(`/papers/${p.id}/gaps`);
    pane.innerHTML = `
      ${noticeBox(`${esc(g.limits)} <strong>Candidate gaps are lexical heuristics, not verified research gaps.</strong>`, "cau", "Limitations:")}

      <div class="row-between mb-4">
        <div>
          <p class="label muted">${g.n_retrieved} OpenAlex papers compared</p>
          <h2 style="font-size:28px;text-transform:uppercase;margin-top:4px">Candidate Research Gaps</h2>
        </div>
      </div>

      ${g.candidate_gaps?.length ? `
        <div class="hgrid c2 mb-6">
          ${g.candidate_gaps.map((gap) => `
            <div class="hcell">
              <div class="row-between mb-2">
                <span class="label muted">Candidate gap</span>
                ${chip(`${gap.n_papers} papers`, "info")}
              </div>
              <h3 style="font-size:20px;font-weight:700;margin-bottom:8px">${esc(gap.topic)}</h3>
              <p class="small muted mb-4">${esc(gap.statement)}</p>
              <div class="xs muted label mb-2">Supporting references</div>
              ${(gap.evidence || []).map((ev) => `
                <div class="ev-quote"><a href="${esc(ev.url)}" target="_blank" rel="noopener">${esc(ev.title)}</a> <span class="mono xs muted">(${ev.year ?? "n.d."})</span></div>
              `).join("")}
            </div>
          `).join("")}
        </div>
      ` : emptyBox({ title: "No candidate gaps found", message: "No recurring topic among retrieved papers was absent from your manuscript text." })}

      <p class="label muted mt-8">Prior Work Overlap</p>
      <h2 style="font-size:28px;text-transform:uppercase;margin:4px 0 16px">Closest Papers by Wording</h2>
      ${g.overlaps?.length ? `
        <div class="tablewrap">
          <table class="rp-data-table">
            <thead>
              <tr>
                <th>Similar Paper</th>
                <th>Year</th>
                <th class="num">Overlap</th>
                <th>Shared Terms</th>
                <th>Direction</th>
              </tr>
            </thead>
            <tbody>
              ${g.overlaps.map((o) => `
                <tr>
                  <td><a href="${esc(o.url)}" target="_blank" rel="noopener"><strong>${esc(o.title)}</strong> ↗</a></td>
                  <td class="mono xs">${o.year ?? "n.d."}</td>
                  <td class="num mono">${Math.round(o.overlap * 100)}%</td>
                  <td><div class="tags">${(o.shared_terms || []).map((t) => `<span class="tag mono">${esc(t)}</span>`).join("")}</div></td>
                  <td class="xs muted">Clarify how your method or dataset differs from this study.</td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>
      ` : `<p class="small muted">No retrieved paper exceeded the 20% lexical overlap threshold.</p>`}
    `;
    animateView(pane);
  } catch (err) {
    pane.innerHTML = noticeBox(esc(err.message), "high", "Failed to load gaps.");
  }
}

/* ---------- 4. Paper-matched Venues */
function renderPaperVenues(p, pane) {
  pane.innerHTML = `
    <div class="toolbar">
      <div class="seg" id="pvSeg" role="group" aria-label="Venue type">
        <button type="button" data-t="any" aria-pressed="true">Both</button>
        <button type="button" data-t="journal" aria-pressed="false">Journals</button>
        <button type="button" data-t="conference" aria-pressed="false">Conferences</button>
      </div>
      <a class="pill sm push" href="#/compare">Compare (${state.compare.size})</a>
    </div>
    <div id="pvOut">${loadingBox("Matching journals and conferences…")}</div>
  `;

  let vtype = "any";
  const load = async () => {
    const out = pane.querySelector("#pvOut");
    out.innerHTML = loadingBox("Matching journals and conferences via OpenAlex…");
    try {
      const d = await api(`/papers/${p.id}/venues?type=${vtype}`);
      const venues = d.venues || [];
      out.innerHTML = `
        ${noticeBox(`${esc(d.note)} ${d.readiness_used === null ? `Run the <a href="#/paper/${p.id}/report">readiness analysis</a> to include readiness.` : `Readiness score (${d.readiness_used}/100) included.`} Contribution fit and formatting remain unchecked until guidelines are reviewed.`, "info")}
        ${venues.length ? `
          <div class="rp-col-head">
            <span class="label">Ranked publication matches</span>
            <span class="label muted">${venues.length} results</span>
          </div>
          <ol class="rp-venue-list">
            ${venues.map((v, i) => renderVenueCard(v, p, i + 1)).join("")}
          </ol>
        ` : emptyBox({ title: "No venues matched", message: "Add descriptive keywords under Versions & Details." })}
      `;
      animateView(out);
    } catch (err) {
      out.innerHTML = noticeBox(esc(err.message), "high", "Venue matching failed.");
    }
  };

  pane.querySelector("#pvSeg").onclick = (e) => {
    const b = e.target.closest("[data-t]");
    if (!b) return;
    vtype = b.dataset.t;
    pane.querySelectorAll("#pvSeg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    load();
  };
  wireVenueActions(pane, p, load);
  load();
}

/* ---------- 5. Reviewer Questions */
async function renderReviewer(p, pane) {
  if (!p.latest?.report) {
    pane.innerHTML = emptyBox({
      title: "Run readiness analysis first",
      message: "Reviewer questions are derived from checks your manuscript failed.",
      actionHtml: `<a class="pill solid sm" href="#/paper/${p.id}/report">Open Readiness Report &rarr;</a>`,
    });
    return;
  }
  pane.innerHTML = loadingBox("Generating self-review questions…");
  try {
    const qs = await api(`/papers/${p.id}/reviewer`);
    const key = `rp_revnotes_${p.id}`;
    const notes = JSON.parse(localStorage.getItem(key) || "{}");
    const bySec = {};
    qs.forEach((q) => { (bySec[q.section] = bySec[q.section] || []).push(q); });

    pane.innerHTML = `
      ${noticeBox("Self-review prompts generated from missing reporting signals, not predictions of a real reviewer's comments. Notes are saved locally in your browser.", "info")}
      ${qs.length ? Object.entries(bySec).map(([sec, list]) => `
        <div class="panel mb-4">
          <div class="panel-head"><h3>${esc(sec)}</h3><span class="label muted">${list.length} question${list.length === 1 ? "" : "s"}</span></div>
          ${list.map((q) => {
            const nk = `${sec}::${q.basis}`;
            return `
              <div style="padding:12px 0;border-bottom:1px solid var(--line-soft)">
                <div class="small"><strong>${esc(q.question)}</strong></div>
                <div class="xs muted mt-2">Basis: ${esc(q.basis)} · ${esc(q.category)}</div>
                <label class="fld mt-2"><textarea data-nk="${esc(nk)}" rows="2" style="min-height:60px" placeholder="Draft your response or planned revision…">${esc(notes[nk] || "")}</textarea></label>
              </div>
            `;
          }).join("")}
        </div>
      `).join("") : emptyBox({ title: "No questions generated", message: "All mapped reporting checks passed." })}
    `;
    animateView(pane);
    pane.querySelectorAll("[data-nk]").forEach((ta) => {
      ta.oninput = () => {
        notes[ta.dataset.nk] = ta.value;
        try { localStorage.setItem(key, JSON.stringify(notes)); } catch { /* ignore */ }
      };
    });
  } catch (err) {
    pane.innerHTML = noticeBox(esc(err.message), "high");
  }
}

/* ---------- 6. Versions & Metadata Details */
function renderDetails(p, pane, reload) {
  pane.innerHTML = `
    <div class="two">
      <form class="panel form-grid" id="edForm">
        <div class="panel-head"><h2>Extracted Metadata</h2></div>
        <label class="fld"><span>Title</span><input name="title" value="${esc(p.title)}" required></label>
        <label class="fld"><span>Abstract</span><textarea name="abstract" rows="7">${esc(p.abstract)}</textarea></label>
        <label class="fld"><span>Keywords <em>(comma separated)</em></span><input name="keywords" value="${esc((p.keywords || []).join(", "))}"></label>
        <div class="row mt-2">
          <button class="pill solid" type="submit" id="saveEd">Save corrections</button>
          <button class="pill" type="button" id="saveAndRun">Save &amp; re-run analysis</button>
        </div>
      </form>

      <div class="stack">
        <div class="panel">
          <div class="panel-head"><h2>Manuscript Versions</h2></div>
          <div class="tablewrap bare">
            <table class="rp-data-table">
              <thead><tr><th>Ver.</th><th>File</th><th>Status</th><th class="num">Score</th><th>Date</th></tr></thead>
              <tbody>
                ${(p.versions || []).map((v) => `
                  <tr>
                    <td class="mono xs"><strong>v${v.version_no}</strong></td>
                    <td class="xs">${esc(v.filename)}</td>
                    <td>${chip(v.status)}</td>
                    <td class="num mono xs">${v.overall ?? "—"}</td>
                    <td class="xs muted">${fmtDate(v.created_at)}</td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
          <label class="fld mt-6">
            <span>Upload a revision <em>(PDF or DOCX)</em></span>
            <input type="file" id="revInput" accept=".pdf,.docx">
          </label>
          <div id="revMsg" class="xs muted mt-2"></div>
        </div>

        <div class="panel stone">
          <p class="label mb-2" style="color:var(--high)">Delete manuscript</p>
          <p class="small muted mb-4">Permanently removes this paper, every uploaded version, and its evaluation reports.</p>
          <button class="pill danger sm" id="delPaperBtn" type="button">Delete manuscript</button>
        </div>
      </div>
    </div>
    <div id="historyArea" class="mt-8"></div>
  `;
  animateView(pane);

  // Load saved analysis history & optional version comparison (uses existing .more / .rp-data-table components)
  api(`/papers/${p.id}/reports`).then((runs) => {
    const area = pane.querySelector("#historyArea");
    if (!area || !runs?.length) return;
    area.innerHTML = `
      <details class="more">
        <summary>
          <div>
            <div class="more-title">Analysis History &amp; Version Comparison</div>
            <div class="more-meta">${runs.length} saved report${runs.length === 1 ? "" : "s"}</div>
          </div>
          ${runs.length >= 2 ? `<button class="pill sm" id="cmpLatestBtn" type="button" onclick="event.preventDefault()">Compare latest 2</button>` : `<span></span>`}
          <span class="more-arrow" aria-hidden="true">&#9656;</span>
        </summary>
        <div class="more-body">
          <div id="cmpResult"></div>
          <div class="tablewrap">
            <table class="rp-data-table">
              <thead><tr><th>Run</th><th>Version</th><th>Engine</th><th class="num">Overall</th><th class="num">Coverage</th><th>Date</th></tr></thead>
              <tbody>
                ${runs.map((run) => `
                  <tr>
                    <td class="mono xs">#${run.id}</td>
                    <td class="mono xs">v${run.version_no}</td>
                    <td class="mono xs">${esc(run.engine)}</td>
                    <td class="num mono xs">${run.overall ?? "—"}</td>
                    <td class="num mono xs">${run.coverage}%</td>
                    <td class="xs muted">${fmtDate(run.created_at)}</td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
        </div>
      </details>
    `;
    const cmpBtn = area.querySelector("#cmpLatestBtn");
    if (cmpBtn) {
      cmpBtn.onclick = async (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        const details = area.querySelector("details");
        if (details) details.open = true;
        try {
          const diff = await api(`/papers/${p.id}/compare`);
          area.querySelector("#cmpResult").innerHTML = noticeBox(
            `<div><strong>${esc(diff.summary)}</strong>${diff.newly_passed?.length ? `<div class="xs mt-2">Improved: ${diff.newly_passed.map(esc).join("; ")}</div>` : ""}${diff.newly_failed?.length ? `<div class="xs mt-2">Regressed: ${diff.newly_failed.map(esc).join("; ")}</div>` : ""}</div>`,
            (diff.overall_delta ?? 0) >= 0 ? "low" : "cau"
          );
        } catch (err) { toast(err.message, "error"); }
      };
    }
  }).catch(() => {});

  const getBody = () => {
    const fd = new FormData(pane.querySelector("#edForm"));
    return {
      title: String(fd.get("title") || "").trim(),
      abstract: String(fd.get("abstract") || "").trim(),
      keywords: String(fd.get("keywords") || "").split(",").map((x) => x.trim()).filter(Boolean),
    };
  };

  pane.querySelector("#edForm").onsubmit = async (e) => {
    e.preventDefault();
    try {
      await withBusy(pane.querySelector("#saveEd"), "Saving…", () => api(`/papers/${p.id}`, { method: "PATCH", json: getBody() }));
      toast("Metadata saved.", "success");
    } catch (err) { toast(err.message, "error"); }
  };
  pane.querySelector("#saveAndRun").onclick = async (e) => {
    try {
      await withBusy(e.currentTarget, "Updating…", async () => {
        await api(`/papers/${p.id}`, { method: "PATCH", json: getBody() });
        await api(`/papers/${p.id}/analyze`, { method: "POST" });
      });
      location.hash = `#/paper/${p.id}/report`;
    } catch (err) { toast(err.message, "error"); }
  };
  pane.querySelector("#revInput").onchange = async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    pane.querySelector("#revMsg").textContent = "Uploading revision…";
    try {
      await uploadWithProgress(`/papers/${p.id}/versions`, f, (pct) => {
        pane.querySelector("#revMsg").textContent = `Uploading… ${pct}%`;
      });
      toast("New version uploaded.", "success");
      reload();
    } catch (err) { pane.querySelector("#revMsg").textContent = err.message; }
  };
  pane.querySelector("#delPaperBtn").onclick = async () => {
    const ok = await confirmDialog({
      title: "Delete manuscript?",
      message: `Remove "${p.title || p.latest?.filename}" and all versions permanently?`,
      confirmLabel: "Delete",
      danger: true,
    });
    if (!ok) return;
    await api(`/papers/${p.id}`, { method: "DELETE" });
    toast("Manuscript deleted.", "success");
    location.hash = "#/papers";
  };
}

/* ---------- Top-level Research Gaps Hub (#/gaps) */
export async function renderGapsHub(main) {
  main.innerHTML = loadingBox("Loading your manuscripts…");
  try {
    const papers = await api("/papers");
    if (!papers.length) {
      main.innerHTML = `
        <section class="hero compact"><div class="wrap">
          <p class="label">Research Gaps &amp; Related Work</p>
          <h1 class="display sm">Literature &amp;<br>gaps.</h1>
          <div class="mt-6">${emptyBox({
            title: "No manuscripts uploaded yet",
            message: "Upload a paper first so ResearchPilot can query OpenAlex and identify candidate research gaps.",
            actionHtml: `<a class="pill solid" href="#/analyse">Analyse a paper &rarr;</a>`,
          })}</div>
        </div></section>
      `;
      animateView(main);
      return;
    }
    const targetId = state.latestPaperId && papers.some((x) => x.id === state.latestPaperId) ? state.latestPaperId : papers[0].id;
    location.hash = `#/paper/${targetId}/gaps`;
  } catch (err) {
    main.innerHTML = `<div class="wrap mt-8">${noticeBox(esc(err.message), "high")}</div>`;
  }
}
