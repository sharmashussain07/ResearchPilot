/* Authenticated Workspace: Overview Dashboard, My Papers Library & Analyse Paper */
import { api, state, esc, fmtDate, fmtRelative, uploadWithProgress, withBusy, startAnalysisJob } from "./api.js";
import { chip, mbar, sphereMarkup, pageHero, emptyBox, loadingBox, noticeBox, toast } from "./components.js";
import { animateView } from "./motion.js";

function paperRow(p) {
  const L = p.latest || {};
  const score = L.overall !== null && L.overall !== undefined ? L.overall : null;
  return `
    <tr>
      <td>
        <a class="row-link" href="#/paper/${p.id}/${L.analyzed ? "report" : "details"}"><strong>${esc(p.title || "(Untitled manuscript)")}</strong></a>
        <div class="xs muted mono">${esc(L.filename || "")}${L.words ? ` · ${Number(L.words).toLocaleString()} words` : ""}</div>
      </td>
      <td class="mono xs">v${L.version_no ?? 1}</td>
      <td>${chip(L.status || "Uploaded")}</td>
      <td class="num">
        ${score !== null ? `<span class="mono">${score} / 100</span><div style="margin-top:5px;min-width:72px">${mbar(score)}</div>` : `<span class="muted xs">Not analysed</span>`}
      </td>
      <td class="xs muted" style="white-space:nowrap">${fmtDate(L.created_at || p.created_at)}</td>
      <td class="num" style="white-space:nowrap">
        <a class="ghost small" href="#/paper/${p.id}/${L.analyzed ? "report" : "details"}">${L.analyzed ? "Report" : "Open"} <span>&rarr;</span></a>
      </td>
    </tr>
  `;
}

/* ---------- Overview / Authenticated Dashboard */
export async function renderOverview(main) {
  main.innerHTML = loadingBox("Loading overview…");
  try {
    const [dash, papers, subs] = await Promise.all([
      api("/dashboard"),
      api("/papers"),
      api("/submissions"),
    ]);
    if (papers.length > 0) state.latestPaperId = papers[0].id;

    const analysed = papers.filter((p) => p.latest?.analyzed && p.latest?.overall !== null);
    const avgReadiness = analysed.length
      ? Math.round(analysed.reduce((sum, p) => sum + Number(p.latest.overall), 0) / analysed.length)
      : null;
    const venuesDiscovered = new Set(subs.map((s) => s.venue_key || s.venue_name)).size;
    const activeSubs = subs.filter((s) => !["Accepted", "Rejected", "Published"].includes(s.status)).length;

    main.innerHTML = `
      <section class="hero compact">
        ${sphereMarkup()}
        <div class="wrap hero-in">
          <p class="label">Overview${state.user?.name ? ` &mdash; ${esc(state.user.name)}` : ""}</p>
          <h1 class="display sm">Your research.<br>Ready for the world.</h1>
          <div style="margin-top:22px;max-width:44em">
            <p class="lead">Evaluate your manuscript, discover relevant research, identify suitable publication venues and prepare for submission with evidence-backed AI assistance.</p>
            <div class="cta">
              <a class="pill solid" href="#/analyse">Analyse a paper &rarr;</a>
              <a class="ghost" href="#/papers">Explore my research <span aria-hidden="true">&rarr;</span></a>
            </div>
          </div>
        </div>
      </section>

      <section class="band">
        <div class="wrap">
          <div class="stats">
            <div class="stat">
              <div class="sv" data-count="${analysed.length}">${analysed.length}</div>
              <div class="lbl">Papers analysed</div>
            </div>
            <div class="stat">
              <div class="sv" ${avgReadiness !== null ? `data-count="${avgReadiness}"` : ""}>${avgReadiness !== null ? `${avgReadiness}%` : "—"}</div>
              <div class="lbl">Average readiness</div>
            </div>
            <div class="stat">
              <div class="sv" data-count="${venuesDiscovered}">${venuesDiscovered}</div>
              <div class="lbl">Venues tracked</div>
            </div>
            <div class="stat">
              <div class="sv" data-count="${activeSubs}">${activeSubs}</div>
              <div class="lbl">Active submissions</div>
            </div>
          </div>
        </div>
      </section>

      <section class="section">
        <div class="wrap">
          ${dash.reminders_due?.length ? noticeBox(`Reminders due: <strong>${dash.reminders_due.map((r) => esc(r.venue_name)).join(", ")}</strong>. <a href="#/tracker">Open tracker &rarr;</a>`, "cau") : ""}

          <div class="two wide-left">
            <div class="panel">
              <div class="panel-head">
                <h2>Recent Manuscripts</h2>
                <a class="ghost small" href="#/papers">All papers <span>&rarr;</span></a>
              </div>
              ${papers.length ? `
                <div class="tablewrap bare">
                  <table class="rp-data-table">
                    <thead>
                      <tr>
                        <th>Title</th>
                        <th>Ver.</th>
                        <th>Status</th>
                        <th class="num">Readiness</th>
                        <th>Updated</th>
                        <th class="num"></th>
                      </tr>
                    </thead>
                    <tbody>${papers.slice(0, 5).map(paperRow).join("")}</tbody>
                  </table>
                </div>
              ` : emptyBox({
                title: "No manuscripts yet",
                message: "Upload a PDF or DOCX paper to extract metadata, run an evidence-backed readiness check, and search related work.",
                actionHtml: `<a class="pill solid sm" href="#/analyse">Analyse a paper &rarr;</a>`,
              })}
            </div>

            <div class="stack">
              <div class="panel">
                <div class="panel-head">
                  <h2>Upcoming Deadlines</h2>
                  <a class="ghost small" href="#/tracker">Tracker <span>&rarr;</span></a>
                </div>
                ${dash.upcoming?.length ? `
                  <div class="tablewrap bare">
                    <table class="rp-data-table">
                      <thead><tr><th>Venue</th><th>Date</th><th>Status</th></tr></thead>
                      <tbody>
                        ${dash.upcoming.map((u) => `
                          <tr>
                            <td><strong>${esc(u.venue_name)}</strong></td>
                            <td class="mono xs" style="white-space:nowrap">${esc(u.deadline || u.reminder_on)}</td>
                            <td>${chip(u.status)}</td>
                          </tr>
                        `).join("")}
                      </tbody>
                    </table>
                  </div>
                ` : `<p class="small muted mb-0">No upcoming deadlines scheduled. Add one in <a href="#/tracker">Submission Tracker</a>.</p>`}
              </div>

              <div class="panel">
                <div class="panel-head">
                  <h2>Latest Analysis Activity</h2>
                </div>
                ${analysed.length ? `
                  <div style="display:grid;gap:12px">
                    ${analysed.slice(0, 4).map((p) => `
                      <div class="row-between" style="padding-bottom:10px;border-bottom:1px solid var(--line-soft)">
                        <div style="min-width:0;flex:1">
                          <a href="#/paper/${p.id}/report" class="small" style="text-decoration:none;display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap"><strong>${esc(p.title || p.latest?.filename)}</strong></a>
                          <span class="xs muted mono">v${p.latest?.version_no} · ${fmtRelative(p.latest?.created_at)}</span>
                        </div>
                        <span class="mono small">${p.latest?.overall} / 100</span>
                      </div>
                    `).join("")}
                  </div>
                ` : `<p class="small muted mb-0">No completed analyses yet. Upload a paper to generate your first readiness report.</p>`}
              </div>
            </div>
          </div>

          <div class="hgrid c3 mt-8">
            <div class="hcell">
              <p class="label muted mb-2">Discovery</p>
              <h3 style="font-size:22px;text-transform:uppercase;margin-bottom:8px">Find Venues</h3>
              <p class="small muted mb-4">Search OpenAlex journals and conferences, inspect credibility checks and compare side by side.</p>
              <a class="ghost small" href="#/venues">Open venue finder <span>&rarr;</span></a>
            </div>
            <div class="hcell">
              <p class="label muted mb-2">Novelty Intelligence</p>
              <h3 style="font-size:22px;text-transform:uppercase;margin-bottom:8px">Research Gaps</h3>
              <p class="small muted mb-4">Review candidate gaps, similar papers and shared concepts retrieved from OpenAlex.</p>
              <a class="ghost small" href="#/gaps">Explore research gaps <span>&rarr;</span></a>
            </div>
            <div class="hcell">
              <p class="label muted mb-2">Comparison</p>
              <h3 style="font-size:22px;text-transform:uppercase;margin-bottom:8px">Compare Venues</h3>
              <p class="small muted mb-4">${state.compare.size} venue${state.compare.size === 1 ? "" : "s"} currently selected for side-by-side comparison.</p>
              <a class="ghost small" href="#/compare">Open comparison table <span>&rarr;</span></a>
            </div>
          </div>
        </div>
      </section>
    `;
    animateView(main);
  } catch (err) {
    main.innerHTML = `<div class="wrap mt-8">${noticeBox(esc(err.message), "high", "Error.")}</div>`;
  }
}

/* ---------- My Papers Library */
export async function renderPapers(main) {
  main.innerHTML = `
    ${pageHero({
      kicker: "Manuscript Library",
      titleHtml: "My papers.",
      lead: "Search, sort, filter and open your uploaded manuscripts and versioned readiness reports.",
      actions: `<a class="pill solid" href="#/analyse">Upload manuscript &rarr;</a>`,
    })}
    <section class="section" style="padding-top:0;border-top:0">
      <div class="wrap">
        <div class="toolbar">
          <div class="seg" id="libSeg" role="group" aria-label="Filter by status">
            <button type="button" data-f="all" aria-pressed="true">All</button>
            <button type="button" data-f="analyzed" aria-pressed="false">Analysed</button>
            <button type="button" data-f="pending" aria-pressed="false">Pending</button>
            <button type="button" data-f="attention" aria-pressed="false">Needs attention</button>
          </div>
          <select class="inline-select" id="libSort" aria-label="Sort manuscripts">
            <option value="newest">Newest first</option>
            <option value="score">Highest readiness</option>
            <option value="title">Title (A–Z)</option>
          </select>
          <input class="search-input push" id="libQ" type="search" placeholder="Search title, keyword or file…" aria-label="Search manuscripts">
        </div>
        <div id="libOut">${loadingBox("Loading manuscripts…")}</div>
      </div>
    </section>
  `;
  animateView(main);

  let all = [];
  let filter = "all";
  let timer = null;

  const draw = () => {
    const sortBy = main.querySelector("#libSort").value;
    let list = all.filter((p) => {
      if (filter === "analyzed") return Boolean(p.latest?.analyzed);
      if (filter === "pending") return !p.latest?.analyzed;
      if (filter === "attention") return p.latest?.status === "Needs attention";
      return true;
    });
    if (sortBy === "score") list = [...list].sort((a, b) => (b.latest?.overall ?? -1) - (a.latest?.overall ?? -1));
    if (sortBy === "title") list = [...list].sort((a, b) => (a.title || "").localeCompare(b.title || ""));

    const out = main.querySelector("#libOut");
    if (!list.length) {
      out.innerHTML = emptyBox({
        title: all.length ? "No matching manuscripts" : "No manuscripts uploaded",
        message: all.length ? "Adjust your search or status filter." : "Upload your first PDF or DOCX paper to begin.",
        actionHtml: all.length ? "" : `<a class="pill solid sm" href="#/analyse">Analyse a paper &rarr;</a>`,
      });
      return;
    }
    out.innerHTML = `
      <div class="tablewrap">
        <table class="rp-data-table">
          <thead>
            <tr>
              <th>Paper Title</th>
              <th>Ver.</th>
              <th>Extraction</th>
              <th class="num">Readiness</th>
              <th>Uploaded / Updated</th>
              <th class="num">Action</th>
            </tr>
          </thead>
          <tbody>${list.map(paperRow).join("")}</tbody>
        </table>
      </div>
      <p class="xs muted mt-2">Showing ${list.length} of ${all.length} manuscript${all.length === 1 ? "" : "s"}.</p>
    `;
    animateView(out);
  };

  const fetchPapers = async (q = "") => {
    try {
      all = await api("/papers?q=" + encodeURIComponent(q));
      if (all.length && !q) state.latestPaperId = all[0].id;
      draw();
    } catch (err) {
      main.querySelector("#libOut").innerHTML = noticeBox(esc(err.message), "high", "Failed to load papers.");
    }
  };

  main.querySelector("#libSeg").onclick = (e) => {
    const b = e.target.closest("[data-f]");
    if (!b) return;
    filter = b.dataset.f;
    main.querySelectorAll("#libSeg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    draw();
  };
  main.querySelector("#libSort").onchange = draw;
  main.querySelector("#libQ").oninput = (e) => {
    clearTimeout(timer);
    timer = setTimeout(() => fetchPapers(e.target.value.trim()), 200);
  };
  fetchPapers();
}

/* ---------- Analyse Paper (Upload + Metadata Review) */
export function renderAnalyse(main) {
  main.innerHTML = `
    ${pageHero({
      kicker: "Analyse Paper",
      titleHtml: "Upload your<br>manuscript.",
      lead: "Drop a text-based PDF or DOCX (up to 15 MB). Verify the extracted title, abstract and keywords before generating your readiness report.",
    })}
    <section class="section" style="padding-top:0;border-top:0">
      <div class="wrap">
        <div class="two wide-left">
          <div class="panel">
            <label class="rp-dropzone" id="dropZone">
              <input type="file" id="fileInput" accept=".pdf,.docx">
              <span class="rp-dropzone-title">Drop a PDF or DOCX here</span>
              <span class="rp-dropzone-sub">or click to browse &middot; text-based files up to 15 MB</span>
            </label>
            <div id="upStatus" class="mt-4" aria-live="polite"></div>
            <div id="metaBox" class="mt-4"></div>
          </div>

          <div class="stack">
            <div class="panel stone">
              <p class="label mb-2">Privacy guarantee</p>
              <p class="small mb-0">Your manuscript is stored privately on this server and is never sent to OpenAlex. Only the title and keywords you review are used as scholarly search queries.</p>
            </div>
            <div class="panel">
              <div class="panel-head"><h3>Extracted automatically</h3></div>
              <ul style="margin:0;padding-left:18px;display:grid;gap:8px" class="small muted">
                <li>Title, abstract &amp; keywords</li>
                <li>Section structure (Introduction, Method, Results, Conclusion, References)</li>
                <li>Word count &amp; parsed reference years</li>
                <li>Missing-heading extraction warnings</li>
              </ul>
            </div>
          </div>
        </div>
      </div>
    </section>
  `;
  animateView(main);

  const dz = main.querySelector("#dropZone");
  const input = main.querySelector("#fileInput");
  const statusEl = main.querySelector("#upStatus");
  const metaEl = main.querySelector("#metaBox");
  let isBusy = false;
  let targetRevisionPaperId = null;

  const runAnalysisForPaper = async (paperId, versionNo = "latest") => {
    const aBtn = metaEl.querySelector("#analyseBtn");
    const sBtn = metaEl.querySelector("#saveMetaOnly");
    if (aBtn) { aBtn.disabled = true; aBtn.textContent = "Analysing…"; }
    if (sBtn) sBtn.disabled = true;

    const showStage = (st, alreadyMsg = "") => {
      const stageTxt = st?.stage ? `${esc(st.stage)} (${st.stage_index || 1}/${st.total_stages || 7})` : "Preparing analysis…";
      statusEl.innerHTML = noticeBox(
        `<div class="loading" style="padding:4px 0">
          <span class="spin"></span>
          <div>
            ${alreadyMsg ? `<div class="small mb-1"><strong>${esc(alreadyMsg)}</strong></div>` : ""}
            <div class="small">${stageTxt}</div>
          </div>
        </div>`,
        "cau"
      );
    };

    showStage({ stage: "Extracting manuscript", stage_index: 1, total_stages: 7 });
    try {
      await startAnalysisJob(paperId, {
        versionNo,
        onStage: (st) => showStage(st),
        onAlreadyRunning: (job) => showStage(
          job || { stage: "Running", stage_index: 1, total_stages: 7 },
          "Analysis is already in progress. Your manuscript has been saved. Please wait while we prepare your report."
        ),
        onComplete: () => {
          toast("Readiness report ready.", "success");
          location.hash = `#/paper/${paperId}/report`;
        },
        onError: (err) => {
          if (aBtn) { aBtn.disabled = false; aBtn.textContent = "Retry Analysis"; }
          if (sBtn) sBtn.disabled = false;
          statusEl.innerHTML = noticeBox(
            `<div>
              <p class="small mb-2">Your manuscript is saved, but analysis could not complete: ${esc(err.message)}</p>
              <div class="row">
                <button type="button" class="pill solid sm" id="retryAnalyseBtn">Retry Analysis</button>
                <a class="pill sm" href="#/paper/${paperId}/report">Open manuscript</a>
              </div>
            </div>`,
            "high",
            "Analysis failed."
          );
          const retryBtn = statusEl.querySelector("#retryAnalyseBtn");
          if (retryBtn) {
            retryBtn.onclick = () => withBusy(retryBtn, "Retrying…", () => runAnalysisForPaper(paperId, versionNo));
          }
        },
      });
    } catch (err) {
      if (aBtn) { aBtn.disabled = false; aBtn.textContent = "Retry Analysis"; }
      if (sBtn) sBtn.disabled = false;
      statusEl.innerHTML = noticeBox(
        `<div>
          <p class="small mb-2">Your manuscript is saved, but analysis could not complete: ${esc(err.message)}</p>
          <div class="row">
            <button type="button" class="pill solid sm" id="retryAnalyseBtn">Retry Analysis</button>
            <a class="pill sm" href="#/paper/${paperId}/report">Open manuscript</a>
          </div>
        </div>`,
        "high",
        "Analysis failed."
      );
      const retryBtn = statusEl.querySelector("#retryAnalyseBtn");
      if (retryBtn) {
        retryBtn.onclick = () => withBusy(retryBtn, "Retrying…", () => runAnalysisForPaper(paperId, versionNo));
      }
    }
  };

  const renderDuplicateNotice = (detail) => {
    const ep = detail.existing_paper || {};
    const ev = detail.existing_version || {};
    const analyzed = Boolean(ev.analyzed);
    statusEl.innerHTML = noticeBox(
      `<div>
        <p class="small mb-2"><strong>This manuscript has already been uploaded.</strong> (${esc(ep.title || ev.filename)} · v${ev.version_no || 1} · ${ev.words ?? 0} words · ${analyzed ? `Analysed (${ev.overall}/100)` : "Not analysed"})</p>
        <div class="row" style="flex-wrap:wrap;gap:8px">
          <a class="pill sm" href="#/paper/${ep.id}/report">Open existing manuscript</a>
          ${analyzed ? `<a class="pill solid sm" href="#/paper/${ep.id}/report">View existing report</a>` : `<button type="button" class="pill solid sm" id="dupAnalyseBtn">Analyse existing manuscript</button>`}
          <button type="button" class="pill sm" id="dupRevisionBtn">Upload a revised version</button>
        </div>
      </div>`,
      "cau",
      "Duplicate manuscript detected."
    );
    const ab = statusEl.querySelector("#dupAnalyseBtn");
    if (ab) ab.onclick = () => withBusy(ab, "Analysing…", () => runAnalysisForPaper(ep.id));
    const rb = statusEl.querySelector("#dupRevisionBtn");
    if (rb) {
      rb.onclick = () => {
        targetRevisionPaperId = ep.id;
        toast("Select your revised file to upload as a new version of this manuscript.", "info");
        input.click();
      };
    }
  };

  const handleFile = async (file) => {
    if (!file || isBusy) return;
    metaEl.innerHTML = "";
    const ext = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
    if (![".pdf", ".docx"].includes(ext)) {
      statusEl.innerHTML = noticeBox("Only PDF and DOCX files are supported.", "high", "Invalid format.");
      return;
    }
    if (file.size > 15 * 1024 * 1024) {
      statusEl.innerHTML = noticeBox("File exceeds the 15 MB limit.", "high", "Too large.");
      return;
    }

    isBusy = true;
    input.disabled = true;
    dz.classList.add("disabled");
    const uploadEndpoint = targetRevisionPaperId ? `/papers/${targetRevisionPaperId}/versions` : "/papers";
    targetRevisionPaperId = null;

    statusEl.innerHTML = `
      <div class="small muted mb-2">Uploading <strong>${esc(file.name)}</strong> (<span id="upPct">0%</span>)</div>
      <span class="mbar accent"><i id="upBar" style="width:0%"></i></span>
    `;
    try {
      const p = await uploadWithProgress(uploadEndpoint, file, (pct) => {
        const bar = statusEl.querySelector("#upBar");
        const txt = statusEl.querySelector("#upPct");
        if (bar) bar.style.width = `${pct}%`;
        if (txt) txt.textContent = `${pct}%`;
        if (pct >= 100) {
          statusEl.innerHTML = `<div class="loading" style="padding:10px 0"><span class="spin"></span>Extracting text, sections and references…</div>`;
        }
      });
      state.latestPaperId = p.id;
      const L = p.latest;
      if (L.status === "Failed") {
        statusEl.innerHTML = noticeBox(esc(L.error || "Extraction failed."), "high", "Extraction failed.");
        return;
      }

      const diagLabel = L.extraction_diagnostic || L.status;
      statusEl.innerHTML = noticeBox(
        `<div>
          <div class="row mb-2">${chip(diagLabel)} <span class="mono xs">${L.words ?? 0} words · ${L.n_references ?? 0} references · v${L.version_no}</span></div>
          ${L.warnings?.length ? `Warnings: ${L.warnings.map(esc).join("; ")}.` : "No extraction warnings detected."}
          ${p.similar_title_match ? `<div class="xs mt-2">Note: A paper with a similar title already exists (ID #${p.similar_title_match.paper_id}). Saved separately.</div>` : ""}
          <div class="xs muted mt-2">Sections detected: <span class="mono">${esc((L.section_keys || []).join(", ") || "none")}</span></div>
        </div>`,
        diagLabel === "Ready" ? "low" : "cau"
      );

      metaEl.innerHTML = `
        <form class="form-grid" id="metaForm" style="border-top:1px solid var(--line);padding-top:20px">
          <p class="label muted mb-0">Verify extracted metadata</p>
          <label class="fld"><span>Paper title</span><input name="title" value="${esc(p.title)}" required></label>
          <label class="fld"><span>Abstract</span><textarea name="abstract" rows="6">${esc(p.abstract)}</textarea></label>
          <label class="fld"><span>Keywords <em>(comma separated)</em></span><input name="keywords" value="${esc((p.keywords || []).join(", "))}"></label>
          <div class="row mt-2">
            <button class="pill solid lg" type="submit" id="analyseBtn">Analyse manuscript &rarr;</button>
            <button class="pill" type="button" id="saveMetaOnly">Save metadata only</button>
          </div>
        </form>
      `;

      const getBody = () => {
        const fd = new FormData(metaEl.querySelector("#metaForm"));
        return {
          title: String(fd.get("title") || "").trim(),
          abstract: String(fd.get("abstract") || "").trim(),
          keywords: String(fd.get("keywords") || "").split(",").map((x) => x.trim()).filter(Boolean),
        };
      };

      metaEl.querySelector("#saveMetaOnly").onclick = async (e) => {
        try {
          await withBusy(e.currentTarget, "Saving…", () => api(`/papers/${p.id}`, { method: "PATCH", json: getBody() }));
          toast("Metadata saved.", "success");
        } catch (err) { toast(err.message, "error"); }
      };
      metaEl.querySelector("#metaForm").onsubmit = async (e) => {
        e.preventDefault();
        await withBusy(metaEl.querySelector("#analyseBtn"), "Analysing…", async () => {
          await api(`/papers/${p.id}`, { method: "PATCH", json: getBody() });
          await runAnalysisForPaper(p.id);
        });
      };

      // Automatically run complete analysis workflow after successful upload & extraction
      await runAnalysisForPaper(p.id);
    } catch (err) {
      if (err.status === 409 && err.detail?.code === "DUPLICATE_MANUSCRIPT") {
        renderDuplicateNotice(err.detail);
      } else {
        statusEl.innerHTML = noticeBox(esc(err.message), "high", "Upload failed.");
      }
    } finally {
      isBusy = false;
      input.disabled = false;
      input.value = "";
      dz.classList.remove("disabled");
    }
  };

  input.onchange = (e) => handleFile(e.target.files[0]);
  ["dragover", "dragenter"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, () => dz.classList.remove("over")));
  dz.addEventListener("drop", (e) => { e.preventDefault(); handleFile(e.dataTransfer.files[0]); });
}
