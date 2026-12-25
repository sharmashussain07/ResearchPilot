/* Paper Workspace: Readiness Report, Literature, Research Gaps, Venues, Reviewer & Versions */
import { api, state, DIMENSION_NOTES, esc, fmtDate, fmtRelative, uploadWithProgress, withBusy, startAnalysisJob, pollAnalysisStatus } from "./api.js";
import { chip, mbar, sphereMarkup, sideRingsMarkup, emptyBox, loadingBox, noticeBox, confirmDialog, toast } from "./components.js";
import { renderVenueCard, wireVenueActions } from "./views-venues.js";
import { animateView, registerMotionCleanup } from "./motion.js";

function checkMeta(passed) {
  if (passed === true) return { label: "Pass", tone: "low", dot: "pass" };
  if (passed === false) return { label: "Needs improvement", tone: "high", dot: "fail" };
  return { label: "Not assessed", tone: "unk", dot: "unknown" };
}

export async function renderPaperView(main, paperId, tab = "report") {
  if (tab === "novelty") {
    location.hash = `#/paper/${paperId}/report`;
    return;
  }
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
      ["results", "Results"],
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
    if (tab === "results") return renderResults(p, pane);
    return renderDetails(p, pane, () => renderPaperView(main, paperId, "details"));
  } catch (err) {
    main.innerHTML = `<div class="wrap mt-8">${noticeBox(esc(err.message), "high", "Paper not found.")} <a class="pill sm mt-2" href="#/papers">Back to My Papers</a></div>`;
  }
}

function _noveltyBreakdownHtml(r) {
  const nov = r?.novelty_assessment;
  if (!nov || typeof nov !== "object") return "";
  const contribs = nov.contributions || [];
  const priors = nov.closest_prior_work || [];
  const recs = nov.recommendations || [];
  const cov = nov.coverage || {};
  const confTone = _confTone(nov.confidence);

  return `
    <div class="panel compact mt-4">
      <div class="row-between mb-2">
        <div>
          <span class="label muted">Evidence-Based Novelty Assessment</span>
          <div class="small mt-1"><strong>${esc(nov.overall_label || nov.classification || "Assessed")}</strong></div>
        </div>
        <div class="row">
          ${nov.overall_score !== null && nov.overall_score !== undefined ? chip(`Novelty ${nov.overall_score}%`, nov.overall_score >= 70 ? "low" : nov.overall_score >= 50 ? "info" : "cau") : chip("Score n/a", "unk")}
          ${chip(`Confidence: ${nov.confidence || "low"}`, confTone)}
        </div>
      </div>
      ${nov.summary ? `<p class="xs muted mb-3">${esc(nov.summary)}</p>` : ""}

      ${contribs.length ? `
        <details class="mt-2">
          <summary class="xs" style="cursor:pointer"><strong>Extracted Author Contributions (${contribs.length})</strong></summary>
          <div class="mt-2" style="display:grid;gap:10px">
            ${contribs.map((c) => `
              <div style="border-top:1px solid var(--line-soft);padding-top:8px">
                <div class="row-between">
                  <span class="xs"><strong>${esc(c.title)}</strong></span>
                  ${chip(c.classification || "Insufficient evidence", "info")}
                </div>
                ${c.quote ? `<div class="ev-quote">&ldquo;${esc(c.quote)}&rdquo; <span class="xs muted">(${esc(c.section || "manuscript")}${c.page_no ? `, p. ${c.page_no}` : ""})</span></div>` : ""}
                ${c.what_is_new ? `<div class="xs muted">${esc(c.what_is_new)}</div>` : ""}
              </div>
            `).join("")}
          </div>
        </details>
      ` : ""}

      ${priors.length ? `
        <details class="mt-2">
          <summary class="xs" style="cursor:pointer"><strong>Closest Related Papers &amp; Key Differences (${priors.length})</strong></summary>
          <div class="tablewrap mt-2">
            <table class="rp-data-table">
              <thead><tr><th>Publication</th><th>Year</th><th class="num">Sim.</th><th>Key Differences</th></tr></thead>
              <tbody>
                ${priors.map((pw) => `
                  <tr>
                    <td class="xs">
                      ${pw.url ? `<a href="${esc(pw.url)}" target="_blank" rel="noopener"><strong>${esc(pw.title)}</strong> ↗</a>` : `<strong>${esc(pw.title)}</strong>`}
                      ${pw.doi ? `<div class="mono xs muted">${esc(pw.doi)}</div>` : ""}
                    </td>
                    <td class="mono xs">${pw.year ?? "n.d."}</td>
                    <td class="num mono xs">${Math.round((pw.overall_similarity || 0) * 100)}%</td>
                    <td class="xs muted">${esc(pw.differences || "—")}</td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
          ${cov.disclosure ? `<div class="xs muted mt-2">${esc(cov.disclosure)}</div>` : ""}
        </details>
      ` : ""}

      ${(recs.length || nov.suggested_contribution_paragraph) ? `
        <details class="mt-2">
          <summary class="xs" style="cursor:pointer"><strong>Novelty Recommendations &amp; Contribution Framing (${recs.length})</strong></summary>
          <div class="mt-2">
            ${recs.length ? `
              <ul class="xs" style="margin:0;padding-left:18px;display:grid;gap:6px">
                ${recs.map((rc) => `<li><strong>${esc(rc.area || "")}:</strong> ${esc(rc.recommendation || "")}</li>`).join("")}
              </ul>
            ` : ""}
            ${nov.suggested_contribution_paragraph ? `<div class="ev-quote mt-2"><strong>Suggested framing (verified facts):</strong> ${esc(nov.suggested_contribution_paragraph)}</div>` : ""}
          </div>
        </details>
      ` : ""}
    </div>
  `;
}

/* ---------- 1. Evidence-First Readiness Report */
function renderReport(p, pane, reload) {
  const r = p.latest?.report;
  const aStatus = p.latest?.analysis_status || (r ? "completed" : "idle");

  const showLiveAnalysisProgress = (initialMsg = "Analysing manuscript…", st = null) => {
    const stageTxt = st?.stage ? `${esc(st.stage)} (${st.stage_index || 1}/${st.total_stages || 7})` : esc(initialMsg);
    pane.innerHTML = noticeBox(
      `<div class="loading" style="padding:8px 0">
        <span class="spin"></span>
        <div>
          <div class="small mb-1"><strong>Analysis is already in progress. Your manuscript has been saved. Please wait while we prepare your report.</strong></div>
          <div class="small">${stageTxt}</div>
        </div>
      </div>`,
      "cau"
    );
  };

  if (aStatus === "queued" || aStatus === "running") {
    showLiveAnalysisProgress("Resuming live analysis status…");
    pollAnalysisStatus(p.id, {
      versionNo: p.latest?.version_no || "latest",
      onStage: (st) => showLiveAnalysisProgress("Analysing manuscript…", st),
      onComplete: () => {
        toast("Readiness report ready.", "success");
        reload();
      },
      onError: (err) => {
        toast(err.message, "error");
        reload();
      },
    });
    return;
  }

  if (!r) {
    const errMsg = (aStatus === "failed" || aStatus === "timed_out") && p.latest?.analysis_error
      ? `Previous analysis did not complete: ${p.latest.analysis_error}`
      : "Run the rule-based readiness analysis to evaluate six reporting dimensions with quoted manuscript passages and improvement notes.";
    pane.innerHTML = emptyBox({
      title: (aStatus === "failed" || aStatus === "timed_out") ? "Analysis failed" : "Not analysed yet",
      message: errMsg,
      actionHtml: `<button class="pill solid" id="runBtn" type="button">${(aStatus === "failed" || aStatus === "timed_out") ? "Retry Analysis" : "Analyse manuscript"} &rarr;</button>`,
    });
    pane.querySelector("#runBtn").onclick = async (e) => {
      const btn = e.currentTarget;
      btn.disabled = true;
      btn.textContent = "Analysing…";
      showLiveAnalysisProgress("Starting analysis…");
      try {
        await startAnalysisJob(p.id, {
          versionNo: p.latest?.version_no || "latest",
          onStage: (st) => showLiveAnalysisProgress("Analysing manuscript…", st),
          onAlreadyRunning: (job) => showLiveAnalysisProgress("Analysis in progress…", job),
          onComplete: () => {
            toast("Readiness report generated.", "success");
            reload();
          },
          onError: (err) => {
            toast(err.message, "error");
            reload();
          },
        });
      } catch (err) {
        toast(err.message, "error");
        reload();
      }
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
            ${cat.key === "novelty" ? _noveltyBreakdownHtml(r) : ""}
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
          ${runs.length >= 2 ? `<button class="pill sm" id="cmpLatestBtn" type="button">Compare latest 2</button>` : `<span></span>`}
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
    const btn = e.currentTarget;
    btn.disabled = true;
    btn.textContent = "Analysing…";
    try {
      await startAnalysisJob(p.id, {
        versionNo: p.latest?.version_no || "latest",
        onAlreadyRunning: () => toast("Analysis is already in progress. Please wait while we prepare your report.", "info"),
        onComplete: () => {
          toast("Report updated.", "success");
          reload();
        },
        onError: (err) => {
          btn.disabled = false;
          btn.textContent = "Re-analyse";
          toast(err.message, "error");
        },
      });
    } catch (err) {
      btn.disabled = false;
      btn.textContent = "Re-analyse";
      toast(err.message, "error");
    }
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
          <p class="label muted">OpenAlex · ${fmtRelative(rel.fetched_at)}${rel.retrieval_diagnostics ? ` · ${rel.retrieval_diagnostics.rejected_count ?? 0} irrelevant filtered out` : ""}</p>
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
                  <td class="xs muted">
                    ${w.relevance_score != null ? `<div class="mb-2">${chip(`Score ${Number(w.relevance_score).toFixed(2)}`, w.relevance_score >= 0.35 ? "ok" : "info")}</div>` : ""}
                    <div>${esc(w.inclusion_reason || w.why || "Query match")}</div>
                  </td>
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
function _confTone(conf) {
  if (conf === "high") return "ok";
  if (conf === "medium") return "info";
  return "cau";
}

async function renderGaps(p, pane) {
  if (p.latest?.status === "Failed") {
    pane.innerHTML = noticeBox(
      `PDF/DOCX extraction failed (${esc(p.latest.error || "unreadable manuscript")}). Upload a readable manuscript or edit the title and abstract before running Research Gaps.`,
      "high",
      "PDF extraction failed:"
    );
    return;
  }

  pane.innerHTML = loadingBox("Evaluating relevant literature & candidate research gaps…");
  try {
    const g = await api(`/papers/${p.id}/gaps`);
    const diag = g.retrieval_diagnostics || g.filter_diagnostics || {};
    const rejectedCount = diag.rejected_count ?? 0;
    const manualReviewCount = diag.manual_review_count ?? 0;
    const totalRetrieved = diag.total_retrieved ?? diag.total_candidates_after_dedupe ?? ((g.n_relevant ?? 0) + rejectedCount);
    const gaps = g.structured_gaps?.length ? g.structured_gaps : [];
    const fs = g.field_status || {};
    const fsEntries = Object.entries(fs);
    const fsTone = (st) => (st === "extracted" ? "ok" : st === "inferred" ? "cau" : "high");

    const dp = g.domain_profile || {};
    const domainTags = (dp.domain_keyphrases || []).slice(0, 6);
    const fieldStatusHtml = (fsEntries.length || domainTags.length) ? `
      <div class="panel compact mb-4">
        ${fsEntries.length ? `
          <p class="label muted mb-2">Manuscript extraction status</p>
          <div class="tags mb-3">
            ${fsEntries.map(([k, v]) => `${chip(`${esc(k)}: ${esc(v)}`, fsTone(v))}`).join(" ")}
          </div>
        ` : ""}
        ${domainTags.length ? `
          <p class="label muted mb-2">Identified research domain &amp; scope</p>
          <div class="tags">
            ${domainTags.map((t) => `<span class="tag mono">${esc(t)}</span>`).join("")}
          </div>
        ` : ""}
      </div>
    ` : "";

    const extractionNotice = g.extraction_status === "failed"
      ? noticeBox("Title and abstract extraction failed for this manuscript. Update the paper metadata in Overview so literature queries reflect your actual research.", "high", "PDF Extraction Issue:")
      : g.extraction_status === "partial"
        ? noticeBox(`Partial extraction: ${(g.extraction_warnings || []).length ? esc(g.extraction_warnings.join(" ")) : "Some manuscript metadata was incomplete or inferred."}`, "cau", "Partial Extraction:")
        : "";

    const refreshBtnHtml = `<button class="pill sm" id="refreshGaps" type="button">Refresh analysis</button>`;

    const queryPanel = (g.queries || []).length ? `
      <div class="panel compact mb-4">
        <div class="row-between mb-2">
          <p class="label muted">Normalized search queries &amp; retrieval diagnostics</p>
          <span class="xs muted mono">Retrieved ${totalRetrieved} · Accepted ${g.n_relevant ?? g.n_retrieved ?? 0} · Rejected ${rejectedCount} · Manual review ${manualReviewCount}</span>
        </div>
        <div class="tags">${(g.queries || []).map((q) => `<span class="tag blue mono">${esc(q)}</span>`).join("")}</div>
        ${(diag.decisions || []).length ? `
          <details class="mt-3">
            <summary class="xs muted" style="cursor:pointer">View per-paper relevance decisions (${diag.decisions.length})</summary>
            <div class="tablewrap mt-2">
              <table class="rp-data-table">
                <thead>
                  <tr><th>Paper</th><th class="num">Score</th><th>Decision</th><th>Reason</th></tr>
                </thead>
                <tbody>
                  ${diag.decisions.slice(0, 25).map((d) => `
                    <tr>
                      <td class="xs">${d.url ? `<a href="${esc(d.url)}" target="_blank" rel="noopener">${esc(d.title)}</a>` : esc(d.title)}</td>
                      <td class="num mono xs">${Number(d.relevance_score ?? 0).toFixed(2)}</td>
                      <td>${chip(esc(d.decision), d.decision === "accepted" ? "ok" : d.decision === "manual_review" ? "cau" : "high")}</td>
                      <td class="xs muted">${esc(d.reason || "")}</td>
                    </tr>
                  `).join("")}
                </tbody>
              </table>
            </div>
          </details>
        ` : ""}
      </div>
    ` : "";

    let bodyHtml = "";
    if (g.status === "no_relevant_papers") {
      bodyHtml = `
        ${noticeBox(esc(g.status_message || "No sufficiently relevant papers were found after relevance filtering."), "cau", "No Relevant Literature:")}
        ${emptyBox({
          title: "No relevant papers found",
          message: "Irrelevant search results were filtered out so unrelated topics are not shown as research gaps. Confirm your title, abstract, and keywords, then refresh.",
        })}
      `;
    } else if (g.status === "insufficient_evidence") {
      bodyHtml = `
        ${noticeBox(esc(g.status_message || "Insufficient relevant literature to derive cross-study research gaps."), "cau", "Insufficient Evidence:")}
        ${emptyBox({
          title: "Insufficient relevant literature",
          message: "At least two domain-relevant papers are needed before candidate research gaps can be proposed.",
        })}
      `;
    } else if (gaps.length) {
      bodyHtml = `
        <div class="hgrid c2 mb-6">
          ${gaps.map((gap) => `
            <div class="hcell">
              <div class="row-between mb-2">
                <span class="label muted">${esc(gap.category_label || gap.gap_type || "Candidate Gap")}</span>
                ${chip(`${esc(gap.confidence || "low")} confidence`, _confTone(gap.confidence))}
              </div>
              <h3 style="font-size:20px;font-weight:700;margin-bottom:8px">${esc(gap.gap_title)}</h3>
              <p class="small mb-2">${esc(gap.explanation)}</p>
              ${gap.why_relevant ? `<p class="xs muted mb-2"><strong>Why it matters:</strong> ${esc(gap.why_relevant)}</p>` : ""}
              ${(gap.future_direction || gap.research_opportunity) ? `<p class="xs mb-4"><strong>Suggested direction:</strong> ${esc(gap.future_direction || gap.research_opportunity)}</p>` : ""}
              ${(gap.evidence_passages || []).length ? `
                <div class="xs muted label mb-2">Literature evidence</div>
                ${(gap.evidence_passages || []).slice(0, 3).map((pas) => `<div class="ev-quote">${esc(pas)}</div>`).join("")}
              ` : ""}
              <div class="xs muted label mt-4 mb-2">Supporting papers</div>
              ${(gap.supporting_papers || []).map((ev) => `
                <div class="ev-quote">
                  <a href="${esc(ev.url)}" target="_blank" rel="noopener">${esc(ev.title)}</a>
                  <span class="mono xs muted">(${ev.year ?? "n.d."}${ev.relevance_score != null ? ` · rel ${Number(ev.relevance_score).toFixed(2)}` : ""})</span>
                </div>
              `).join("")}
            </div>
          `).join("")}
        </div>
      `;
    } else {
      bodyHtml = emptyBox({
        title: "No candidate gaps found",
        message: "No strong underexplored theme or recurring limitation was detected across the relevant papers.",
      });
    }

    const relTable = (g.relevant_papers || []).length ? `
      <p class="label muted mt-8">Evidence Base</p>
      <h2 style="font-size:28px;text-transform:uppercase;margin:4px 0 16px">Relevant Literature Used (${g.relevant_papers.length})</h2>
      <div class="tablewrap mb-6">
        <table class="rp-data-table">
          <thead>
            <tr>
              <th>Paper</th>
              <th>Year</th>
              <th class="num">Relevance</th>
              <th>Reason for Inclusion</th>
            </tr>
          </thead>
          <tbody>
            ${g.relevant_papers.map((rp) => `
              <tr>
                <td><a href="${esc(rp.url)}" target="_blank" rel="noopener"><strong>${esc(rp.title)}</strong> ↗</a></td>
                <td class="mono xs">${rp.year ?? "n.d."}</td>
                <td class="num mono xs">${rp.relevance_score != null ? Number(rp.relevance_score).toFixed(2) : "—"}</td>
                <td class="xs muted">${esc(rp.inclusion_reason || "Domain match")}</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    ` : "";

    pane.innerHTML = `
      ${noticeBox(`${esc(g.limits)} <strong>Candidate gaps are literature-based suggestions, not proof of originality.</strong>`, "cau", "Important Notice:")}
      ${extractionNotice}
      ${fieldStatusHtml}

      <div class="row-between mb-4">
        <div>
          <p class="label muted">${g.n_relevant ?? g.n_retrieved ?? 0} relevant papers compared (${rejectedCount} unrelated filtered out)</p>
          <h2 style="font-size:28px;text-transform:uppercase;margin-top:4px">Candidate Research Gaps</h2>
        </div>
        ${refreshBtnHtml}
      </div>

      ${queryPanel}
      ${bodyHtml}
      ${relTable}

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
      ` : `<p class="small muted">No relevant paper exceeded the 20% lexical overlap threshold.</p>`}
    `;

    pane.querySelector("#refreshGaps")?.addEventListener("click", async (e) => {
      try {
        await withBusy(e.currentTarget, "Refreshing…", () => api(`/papers/${p.id}/related?refresh=true`));
        renderGaps(p, pane);
      } catch (err) { toast(err.message, "error"); }
    });
    animateView(pane);
  } catch (err) {
    pane.innerHTML = `
      ${noticeBox(esc(err.message), "high", "Failed to load research gaps.")}
      <div class="mt-4"><button class="pill sm" id="retryGaps" type="button">Retry</button></div>
    `;
    pane.querySelector("#retryGaps")?.addEventListener("click", () => renderGaps(p, pane));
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
          ${runs.length >= 2 ? `<button class="pill sm" id="cmpLatestBtn" type="button">Compare latest 2</button>` : `<span></span>`}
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
    const btn = e.currentTarget;
    btn.disabled = true;
    btn.textContent = "Updating…";
    try {
      await api(`/papers/${p.id}`, { method: "PATCH", json: getBody() });
      await startAnalysisJob(p.id, {
        versionNo: p.latest?.version_no || "latest",
        onAlreadyRunning: () => {
          toast("Analysis is already in progress. Please wait while we prepare your report.", "info");
          location.hash = `#/paper/${p.id}/report`;
        },
        onComplete: () => {
          toast("Report updated.", "success");
          location.hash = `#/paper/${p.id}/report`;
        },
        onError: (err) => {
          btn.disabled = false;
          btn.textContent = "Save & re-analyse";
          toast(err.message, "error");
        },
      });
    } catch (err) {
      btn.disabled = false;
      btn.textContent = "Save & re-analyse";
      toast(err.message, "error");
    }
  };
  pane.querySelector("#revInput").onchange = async (e) => {
    const inp = e.target;
    const f = inp.files[0];
    if (!f || inp.disabled) return;
    inp.disabled = true;
    pane.querySelector("#revMsg").textContent = "Uploading revision…";
    try {
      await uploadWithProgress(`/papers/${p.id}/versions`, f, (pct) => {
        pane.querySelector("#revMsg").textContent = pct >= 100 ? "Extracting…" : `Uploading… ${pct}%`;
      });
      toast("New version uploaded.", "success");
      reload();
    } catch (err) {
      pane.querySelector("#revMsg").textContent = err.detail?.message || err.message;
    } finally {
      inp.disabled = false;
      inp.value = "";
    }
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

/* ---------- 7. Consolidated Results Dashboard (Editorial Academic Presentation) */
function _bandTone(score) {
  if (score === null || score === undefined) return "unk";
  if (score >= 75) return "low";
  if (score >= 50) return "cau";
  return "high";
}

function _resultsComparisonTableHtml(p, relRes, gapsRes, venuesRes) {
  const r = p.latest?.report;
  const cats = r?.categories || [];
  const works = relRes.status === "fulfilled" ? (relRes.value?.works || []) : [];
  const gaps = gapsRes.status === "fulfilled" ? (gapsRes.value?.gaps || []) : [];
  const vs = venuesRes.status === "fulfilled" ? (venuesRes.value?.venues || []) : [];
  const topVenue = vs[0];

  if (!r && !works.length && !gaps.length && !vs.length) {
    return emptyBox({
      title: "No evaluation results yet",
      message: "Run the Readiness Report or open Related Papers / Find Venues to populate this evaluation table.",
      actionHtml: `<a class="pill solid sm" href="#/paper/${p.id}/report">Run Readiness Analysis &rarr;</a>`,
    });
  }

  return `
    <div class="rp-fig-card mb-6">
      <div class="tablewrap bare">
        <table class="rp-data-table rp-eval-table">
          <thead>
            <tr>
              <th>Evaluation Dimension</th>
              <th>Module</th>
              <th class="num">Passing / Evidence</th>
              <th>Score Indicator</th>
              <th class="num">Score</th>
              <th>Band / Status</th>
            </tr>
          </thead>
          <tbody>
            ${r ? `
              <tr style="background:rgba(27,28,31,0.03)">
                <td><strong>Overall Manuscript Readiness</strong></td>
                <td class="xs muted">${esc(r.engine || r.analysis_version || "rules-2.0")}</td>
                <td class="num mono xs">${r.coverage ?? 0}% assessed</td>
                <td><span class="rp-eval-bar">${mbar(r.overall, "accent")}</span></td>
                <td class="num mono"><strong>${r.overall ?? "—"} / 100</strong></td>
                <td>${r.band ? chip(r.band) : chip("Assessed", _bandTone(r.overall))}</td>
              </tr>
              ${cats.map((c) => {
                const cPass = (c.checks || []).filter((k) => k.passed === true).length;
                const cTot = (c.checks || []).length;
                return `
                  <tr>
                    <td><a href="#/paper/${p.id}/report">${esc(c.name)}</a></td>
                    <td class="xs muted">Readiness</td>
                    <td class="num mono xs">${cPass} / ${cTot} checks</td>
                    <td><span class="rp-eval-bar">${mbar(c.score, _bandTone(c.score))}</span></td>
                    <td class="num mono xs">${c.score ?? "—"}</td>
                    <td>${chip(c.score >= 75 ? "Strong" : c.score >= 50 ? "Moderate" : "Needs work", _bandTone(c.score))}</td>
                  </tr>
                `;
              }).join("")}
            ` : ""}
            ${topVenue?.suitability ? `
              <tr>
                <td><a href="#/paper/${p.id}/venues">Top Venue Match (${esc(topVenue.name)})</a></td>
                <td class="xs muted">${esc(topVenue.type || "venue")}</td>
                <td class="num mono xs">${topVenue.suitability.coverage}% assessed</td>
                <td><span class="rp-eval-bar">${mbar(topVenue.suitability.score, topVenue.type === "conference" ? "rose" : "accent")}</span></td>
                <td class="num mono xs">${topVenue.suitability.score}</td>
                <td>${topVenue.availability ? chip(topVenue.availability.status) : chip("Unverified", "unk")}</td>
              </tr>
            ` : ""}
          </tbody>
        </table>
      </div>
      <div class="rp-fig-caption">
        <strong>TABLE 1</strong> Dimension-wise manuscript readiness and top publication match using actual backend evaluation outputs (${works.length} related works retrieved, ${gaps.length} candidate gaps).
      </div>
    </div>
  `;
}

function _resultsVenueZoneChartHtml(p, venuesRes) {
  if (venuesRes.status === "rejected") {
    return noticeBox(esc(venuesRes.reason?.message || "Venue matching failed."), "high", "Venue suitability unavailable:");
  }
  const vs = (venuesRes.value?.venues || []).filter((v) => v.suitability && v.suitability.score !== null && v.suitability.score !== undefined);
  if (!vs.length) {
    return emptyBox({
      title: "No venue suitability scores available",
      message: "Open Find Venues or add descriptive keywords under Versions & Details to rank journals and conferences.",
      actionHtml: `<a class="pill sm" href="#/paper/${p.id}/venues">Open Find Venues &rarr;</a>`,
    });
  }

  const rows = vs.slice(0, 10);
  const jCount = rows.filter((v) => v.type !== "conference").length;
  const cCount = rows.filter((v) => v.type === "conference").length;

  return `
    <div class="rp-fig-card">
      <div class="rp-zone-wrap">
        <div class="rp-zone-chart">
          <div class="rp-zone-hdr">
            <span></span>
            <div class="rp-zone-bands">
              <span>LOW FIT (0–49)</span>
              <span>MODERATE (50–74)</span>
              <span>STRONG FIT (75–100)</span>
            </div>
            <span>TYPE</span>
            <span>STATUS</span>
          </div>
          <div class="rp-zone-body">
            ${rows.map((v) => {
              const s = v.suitability;
              const comp = s.components || {};
              const clamp = (n) => (typeof n === "number" && Number.isFinite(n) ? Math.max(0, Math.min(100, n)) : null);
              const scope = clamp(comp.scope);
              const ready = clamp(comp.readiness);
              const suit = clamp(s.score) ?? 0;
              const pts = [scope, ready, suit].filter((n) => n !== null);
              const minP = pts.length ? Math.min(...pts) : 0;
              const maxP = pts.length ? Math.max(...pts) : 0;
              const tone = _bandTone(suit);
              const tip = `${v.name} — scope ${scope ?? "—"}, readiness ${ready ?? "—"}, suitability ${suit} (${s.coverage}% assessed)`;
              return `
                <div class="rp-zone-row" data-tip="${esc(tip)}" tabindex="0">
                  <div class="rp-zone-name" title="${esc(v.name)}">${esc(v.name)}</div>
                  <div class="rp-zone-track">
                    ${pts.length > 1 ? `<span class="rp-zone-connector" style="--c-left:${minP}%;--c-width:${Math.max(0, maxP - minP)}%"></span>` : ""}
                    ${scope !== null ? `<span class="rp-mk sq" style="--x:${scope}%"></span>` : ""}
                    ${ready !== null ? `<span class="rp-mk tri" style="--x:${ready}%"></span>` : ""}
                    <span class="rp-mk dot ${tone}" style="--x:${suit}%"></span>
                  </div>
                  <div class="rp-zone-col">${chip(v.type === "conference" ? "Conference" : "Journal", v.type === "conference" ? "cau" : "info")}</div>
                  <div class="rp-zone-col">${v.availability ? chip(v.availability.status) : chip("Unverified", "unk")}</div>
                </div>
              `;
            }).join("")}
          </div>
          <div class="rp-zone-axis">
            <span></span>
            <div class="rp-zone-ticks"><span>0</span><span>20</span><span>40</span><span>60</span><span>80</span><span>100</span></div>
            <span></span>
            <span></span>
          </div>
        </div>
      </div>

      <div class="rp-fig-legend mt-4 mb-0">
        <span class="rp-fig-legend-item"><span class="rp-mk sq" style="position:static;transform:none"></span> Scope Score</span>
        <span class="rp-fig-legend-item"><span class="rp-mk tri" style="position:static;transform:none"></span> Readiness Score</span>
        <span class="rp-fig-legend-item"><span class="rp-mk dot low" style="position:static;transform:none"></span> Suitability Score, Coloured by Band</span>
      </div>

      <div class="rp-fig-caption">
        <strong>FIG. 1</strong> Suitability comparison across ${rows.length} ranked publication targets (${jCount} journal${jCount === 1 ? "" : "s"}, ${cCount} conference${cCount === 1 ? "" : "s"}). Hover any row for exact component scores.
      </div>
    </div>
  `;
}

function _resultsSideBySideChartsHtml(p, simRes) {
  const r = p.latest?.report;
  const cats = r?.categories || [];

  const leftPanel = !r ? `
    <div class="rp-fig-card">
      ${emptyBox({
        title: "Readiness breakdown unavailable",
        message: "Run the Readiness Report to view dimension-wise check outcomes.",
        actionHtml: `<a class="pill sm" href="#/paper/${p.id}/report">Open Readiness Report &rarr;</a>`,
      })}
    </div>
  ` : `
    <div class="rp-fig-card">
      <div class="rp-fig-legend">
        <span class="rp-fig-legend-item"><i class="rp-swatch green"></i> Checks Passing</span>
        <span class="rp-fig-legend-item"><i class="rp-swatch orange"></i> Needs Improvement</span>
      </div>
      <div class="rp-hbar-list">
        ${cats.map((c) => {
          const checks = c.checks || [];
          const tot = checks.length || 1;
          const nPass = checks.filter((k) => k.passed === true).length;
          const nFail = checks.filter((k) => k.passed === false).length;
          const pPass = Math.round((nPass / tot) * 100);
          const pFail = Math.round((nFail / tot) * 100);
          return `
            <div class="rp-hbar-row" data-tip="${esc(`${c.name} — ${nPass} of ${checks.length} passing (${pPass}%), ${nFail} failing (${pFail}%)`)}" tabindex="0">
              <div class="rp-hbar-lbl">${esc(c.name)}</div>
              <div class="rp-hbar-group">
                <div class="rp-hbar-line">
                  <div class="rp-hbar-fill green" style="--w:${pPass}%"></div>
                  <span class="rp-hbar-val">${nPass} of ${checks.length}</span>
                </div>
                <div class="rp-hbar-line">
                  <div class="rp-hbar-fill orange" style="--w:${pFail}%"></div>
                  <span class="rp-hbar-val">${nFail} of ${checks.length}</span>
                </div>
              </div>
            </div>
          `;
        }).join("")}
      </div>
      <div class="rp-hbar-axis">
        <span></span>
        <div class="rp-zone-ticks"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div>
      </div>
      <div class="rp-fig-caption">
        <strong>FIG. 2</strong> Passing versus failing reporting checks across the ${cats.length} readiness dimensions.
      </div>
    </div>
  `;

  let rightInner = "";
  if (simRes.status === "rejected") {
    rightInner = noticeBox(esc(simRes.reason?.message || "Similarity computation failed."), "high", "Similarity unavailable:");
  } else {
    const sim = simRes.value;
    const comps = (sim?.comparisons || []).slice(0, 5);
    if (!comps.length) {
      rightInner = emptyBox({
        title: "No literature similarity data",
        message: "Open Related Papers to retrieve OpenAlex works and compute similarity.",
        actionHtml: `<a class="pill sm" href="#/paper/${p.id}/literature">Open Related Papers &rarr;</a>`,
      });
    } else {
      rightInner = `
        <div class="rp-fig-legend">
          <span class="rp-fig-legend-item"><i class="rp-swatch blue"></i> Overall Similarity</span>
          <span class="rp-fig-legend-item"><i class="rp-swatch green"></i> Topic Alignment</span>
          <span class="rp-fig-legend-item"><i class="rp-swatch rose"></i> Methodology</span>
        </div>
        <div class="rp-hbar-list">
          ${comps.map((c) => {
            const ov = Math.round((c.overall_similarity || 0) * 100);
            const tp = Math.round(((c.scores?.topic) || 0) * 100);
            const md = Math.round(((c.scores?.methodology) || 0) * 100);
            const shortTitle = (c.title || "").length > 34 ? `${c.title.slice(0, 32)}…` : (c.title || "Untitled");
            return `
              <div class="rp-hbar-row" data-tip="${esc(`${c.title || "Untitled"} — Overall ${ov}%, Topic ${tp}%, Methodology ${md}%`)}" tabindex="0">
                <div class="rp-hbar-lbl">${esc(shortTitle)}</div>
                <div class="rp-hbar-group">
                  <div class="rp-hbar-line">
                    <div class="rp-hbar-fill blue" style="--w:${ov}%"></div>
                    <span class="rp-hbar-val">${ov}%</span>
                  </div>
                  <div class="rp-hbar-line">
                    <div class="rp-hbar-fill green" style="--w:${tp}%"></div>
                    <span class="rp-hbar-val">${tp}%</span>
                  </div>
                  <div class="rp-hbar-line">
                    <div class="rp-hbar-fill rose" style="--w:${md}%"></div>
                    <span class="rp-hbar-val">${md}%</span>
                  </div>
                </div>
              </div>
            `;
          }).join("")}
        </div>
        <div class="rp-hbar-axis">
          <span></span>
          <div class="rp-zone-ticks"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div>
        </div>
        <div class="rp-fig-caption">
          <strong>FIG. 3</strong> Multi-aspect similarity against the top ${comps.length} retrieved works (${esc(sim.engine || "tfidf")}). Similarity is not proof of duplication.
        </div>
      `;
    }
  }

  return `
    <div class="rp-fig-two">
      ${leftPanel}
      <div class="rp-fig-card">${rightInner}</div>
    </div>
  `;
}

function _resultsGapsFigureHtml(p, gapsRes) {
  if (gapsRes.status === "rejected") {
    return noticeBox(esc(gapsRes.reason?.message || "Failed to load research gaps."), "high", "Research gaps unavailable:");
  }
  const g = gapsRes.value;
  if (!g) return emptyBox({ title: "No research gap data", message: "Open Research Gaps to analyse literature." });
  if (g.status === "no_relevant_papers" || g.status === "insufficient_evidence") {
    return noticeBox(esc(g.status_message || "Insufficient relevant literature to derive research gaps."), "cau", "Research Gaps:");
  }
  const gaps = g.gaps || [];
  const overlaps = (g.overlaps || []).slice(0, 4);
  if (!gaps.length && !overlaps.length) {
    return emptyBox({
      title: "No candidate gaps found",
      message: "No strong underexplored theme was detected across the retrieved papers.",
      actionHtml: `<a class="pill sm" href="#/paper/${p.id}/gaps">Inspect Research Gaps &rarr;</a>`,
    });
  }

  return `
    <div class="rp-fig-card">
      <div class="hgrid c2 mb-4">
        ${gaps.slice(0, 4).map((gap) => `
          <div class="hcell">
            <div class="row-between mb-2">
              <span class="label muted">${esc(gap.category_label || gap.gap_type || "Candidate Gap")}</span>
              ${chip(`${esc(gap.confidence || "low")} confidence`, _confTone(gap.confidence))}
            </div>
            <h4 style="font-size:16px;font-weight:700;margin:0 0 6px">${esc(gap.gap_title)}</h4>
            <p class="small mb-2">${esc(gap.explanation)}</p>
            ${(gap.supporting_papers || []).length ? `<p class="xs muted mb-0">Supported by ${gap.supporting_papers.length} paper${gap.supporting_papers.length === 1 ? "" : "s"}.</p>` : ""}
          </div>
        `).join("")}
      </div>
      ${overlaps.length ? `
        <div class="rp-hbar-list mt-4">
          ${overlaps.map((o) => {
            const pct = Math.round((o.overlap || 0) * 100);
            const shortTitle = (o.title || "").length > 36 ? `${o.title.slice(0, 34)}…` : (o.title || "Related paper");
            return `
              <div class="rp-hbar-row" data-tip="${esc(`${o.title || "Related paper"} — ${pct}% lexical overlap`)}" tabindex="0">
                <div class="rp-hbar-lbl"><a href="${esc(o.url)}" target="_blank" rel="noopener">${esc(shortTitle)}</a></div>
                <div class="rp-hbar-group">
                  <div class="rp-hbar-line">
                    <div class="rp-hbar-fill blue" style="--w:${pct}%"></div>
                    <span class="rp-hbar-val">${pct}% lexical overlap</span>
                  </div>
                </div>
              </div>
            `;
          }).join("")}
        </div>
      ` : ""}
      <div class="rp-fig-caption">
        <strong>FIG. 4</strong> Candidate research gaps (${gaps.length}) and closest prior-work lexical overlaps derived from ${g.n_relevant ?? g.n_retrieved ?? 0} domain-relevant papers.
      </div>
    </div>
  `;
}

function _resultsReviewerFigureHtml(p, revRes) {
  if (!p.latest?.report) {
    return emptyBox({
      title: "Run readiness analysis first",
      message: "Reviewer concerns are derived from failing checks in the readiness report.",
      actionHtml: `<a class="pill sm" href="#/paper/${p.id}/report">Open Readiness Report &rarr;</a>`,
    });
  }
  if (revRes.status === "rejected") {
    return noticeBox(esc(revRes.reason?.message || "Failed to load reviewer questions."), "high", "Reviewer concerns unavailable:");
  }
  const qs = revRes.value || [];
  const fixes = p.latest.report.priority_fixes || [];
  if (!qs.length && !fixes.length) {
    return emptyBox({ title: "No reviewer concerns generated", message: "All mapped reporting checks passed." });
  }
  const bySec = {};
  qs.forEach((q) => { (bySec[q.section || "General"] = bySec[q.section || "General"] || []).push(q); });
  const maxCount = Math.max(1, ...Object.values(bySec).map((l) => l.length));

  return `
    <div class="rp-fig-card">
      <div class="two">
        <div>
          <p class="label muted mb-4">Reviewer Concerns by Section (${qs.length})</p>
          <div class="rp-hbar-list">
            ${Object.entries(bySec).map(([sec, list]) => {
              const pct = Math.round((list.length / maxCount) * 100);
              return `
                <div class="rp-hbar-row" data-tip="${esc(`${sec} — ${list.length} reviewer question${list.length === 1 ? "" : "s"}`)}" tabindex="0">
                  <div class="rp-hbar-lbl">${esc(sec)}</div>
                  <div class="rp-hbar-group">
                    <div class="rp-hbar-line">
                      <div class="rp-hbar-fill orange" style="--w:${pct}%"></div>
                      <span class="rp-hbar-val">${list.length} question${list.length === 1 ? "" : "s"}</span>
                    </div>
                  </div>
                </div>
              `;
            }).join("")}
          </div>
        </div>
        <div>
          <p class="label muted mb-4">Priority Improvement Areas (${fixes.length})</p>
          ${fixes.length ? `
            <ol style="margin:0;padding-left:18px;display:grid;gap:10px" class="small">
              ${fixes.slice(0, 5).map((f) => `
                <li>
                  <strong>${esc(f.check)}</strong>
                  ${f.section ? `<span class="tag mono" style="margin-left:6px">${esc(f.section)}</span>` : ""}
                  <div class="xs muted mt-2">${esc(f.advice)}</div>
                </li>
              `).join("")}
            </ol>
          ` : `<p class="small muted mb-0">No failing checks detected.</p>`}
        </div>
      </div>
      <div class="rp-fig-caption">
        <strong>FIG. 5</strong> Distribution of self-review concerns across manuscript sections alongside prioritized revision actions.
      </div>
    </div>
  `;
}

async function renderResults(p, pane) {
  pane.innerHTML = loadingBox("Consolidating manuscript results…");

  const [relRes, simRes, gapsRes, venuesRes, revRes] = await Promise.allSettled([
    api(`/papers/${p.id}/related`),
    api(`/papers/${p.id}/similarity`),
    api(`/papers/${p.id}/gaps`),
    api(`/papers/${p.id}/venues?type=any`),
    p.latest?.report ? api(`/papers/${p.id}/reviewer`) : Promise.resolve(null),
  ]);

  const r = p.latest?.report;

  pane.innerHTML = `
    <div class="rp-res-stage">
      <div class="rp-res-bg" aria-hidden="true">
        <div class="rp-bg-circle c1"></div>
        <div class="rp-bg-circle c2"></div>
        ${sideRingsMarkup()}
        <svg class="rp-orbits side left" viewBox="0 0 1000 1000">
          <circle cx="500" cy="500" r="310"/>
          <circle cx="500" cy="500" r="400"/>
          <circle cx="500" cy="500" r="490"/>
        </svg>
        <svg class="rp-orbits side bottom" viewBox="0 0 1000 1000">
          <circle cx="500" cy="500" r="310"/>
          <circle cx="500" cy="500" r="400"/>
          <circle cx="500" cy="500" r="490"/>
        </svg>
      </div>

      <div class="rp-res-intro">
        <div>
          <p class="label muted">07 / Results</p>
          <h2>Consolidated Results</h2>
          <p class="small muted mb-0">Evidence-backed summary of readiness evaluation, literature similarity, research gaps, venue suitability, and self-review priorities.</p>
        </div>
        <div class="row">
          ${r ? chip(`Readiness ${r.overall ?? "—"} / 100`, _bandTone(r.overall)) : chip("Not analysed", "unk")}
        </div>
      </div>

      <nav class="rp-res-nav" aria-label="Results sections">
        <button type="button" data-target="res-summary">01 Summary</button>
        <button type="button" data-target="res-fit">02 Publication Fit</button>
        <button type="button" data-target="res-breakdown">03 Breakdown</button>
        <button type="button" data-target="res-gaps">04 Research Gaps</button>
        <button type="button" data-target="res-review">05 Self-Review</button>
      </nav>

      <section class="rp-res-sec" id="res-summary">
        <div class="rp-res-head">
          <div>
            <p class="label muted">Evaluation Summary</p>
            <h3>Dimension &amp; Module Comparison</h3>
          </div>
          <a class="pill sm" href="#/paper/${p.id}/report">Open Readiness Report &rarr;</a>
        </div>
        ${_resultsComparisonTableHtml(p, relRes, gapsRes, venuesRes)}
      </section>

      <section class="rp-res-sec" id="res-fit">
        <div class="rp-res-head">
          <div>
            <p class="label muted">Publication Fit</p>
            <h3>Journal &amp; Conference Suitability (0–100)</h3>
          </div>
          <a class="pill sm" href="#/paper/${p.id}/venues">Open Find Venues &rarr;</a>
        </div>
        ${_resultsVenueZoneChartHtml(p, venuesRes)}
      </section>

      <section class="rp-res-sec" id="res-breakdown">
        <div class="rp-res-head">
          <div>
            <p class="label muted">Comparative Breakdown</p>
            <h3>Readiness Checks &amp; Literature Similarity</h3>
          </div>
          <a class="pill sm" href="#/paper/${p.id}/literature">Open Related Papers &rarr;</a>
        </div>
        ${_resultsSideBySideChartsHtml(p, simRes)}
      </section>

      <section class="rp-res-sec" id="res-gaps">
        <div class="rp-res-head">
          <div>
            <p class="label muted">Literature Synthesis</p>
            <h3>Research Gaps &amp; Prior-Work Overlap</h3>
          </div>
          <a class="pill sm" href="#/paper/${p.id}/gaps">Open Research Gaps &rarr;</a>
        </div>
        ${_resultsGapsFigureHtml(p, gapsRes)}
      </section>

      <section class="rp-res-sec" id="res-review">
        <div class="rp-res-head">
          <div>
            <p class="label muted">Self-Review</p>
            <h3>Reviewer Concerns &amp; Improvement Priorities</h3>
          </div>
          <a class="pill sm" href="#/paper/${p.id}/reviewer">Open Reviewer Questions &rarr;</a>
        </div>
        ${_resultsReviewerFigureHtml(p, revRes)}
      </section>
    </div>
  `;
  _wireResultsTooltips(pane);
  animateView(pane);
}

function _wireResultsTooltips(pane) {
  const targets = pane.querySelectorAll("[data-tip]");
  if (!targets.length) return;

  const tipEl = document.createElement("div");
  tipEl.className = "rp-chart-tooltip";
  tipEl.setAttribute("role", "tooltip");
  document.body.appendChild(tipEl);

  const placeAt = (x, y) => {
    const pad = 12;
    const rect = tipEl.getBoundingClientRect();
    const left = Math.max(pad, Math.min(window.innerWidth - rect.width - pad, x + 14));
    const top = Math.max(pad, y - rect.height - 10);
    tipEl.style.left = `${left}px`;
    tipEl.style.top = `${top}px`;
  };

  const show = (text, x, y) => {
    tipEl.textContent = text;
    tipEl.classList.add("show");
    placeAt(x, y);
  };
  const hide = () => tipEl.classList.remove("show");

  const onEnter = (e) => {
    const row = e.target.closest("[data-tip]");
    if (!row) return;
    show(row.dataset.tip, e.clientX, e.clientY);
  };
  const onMove = (e) => {
    if (!tipEl.classList.contains("show")) return;
    placeAt(e.clientX, e.clientY);
  };
  const onLeave = (e) => {
    if (e.target.closest("[data-tip]")) hide();
  };
  const onFocus = (e) => {
    const row = e.target.closest("[data-tip]");
    if (!row) return;
    const r = row.getBoundingClientRect();
    show(row.dataset.tip, r.left + r.width * 0.5, r.top);
  };

  pane.addEventListener("pointerover", onEnter);
  pane.addEventListener("pointermove", onMove);
  pane.addEventListener("pointerout", onLeave);
  pane.addEventListener("focusin", onFocus);
  pane.addEventListener("focusout", onLeave);

  registerMotionCleanup(() => {
    pane.removeEventListener("pointerover", onEnter);
    pane.removeEventListener("pointermove", onMove);
    pane.removeEventListener("pointerout", onLeave);
    pane.removeEventListener("focusin", onFocus);
    pane.removeEventListener("focusout", onLeave);
    tipEl.remove();
  });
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
