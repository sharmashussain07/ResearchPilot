/* Submission Tracker & Profile / Settings Views */
import { api, state, STATUSES, esc, fmtDateTime, signOut, withBusy } from "./api.js";
import { chip, pageHero, emptyBox, loadingBox, noticeBox, confirmDialog, openModal, toast } from "./components.js";
import { animateView } from "./motion.js";

export async function renderTracker(main) {
  main.innerHTML = loadingBox("Loading submissions…");
  try {
    const [subs, papers] = await Promise.all([api("/submissions"), api("/papers")]);
    const pMap = new Map(papers.map((p) => [p.id, p]));
    let filter = "all";

    main.innerHTML = `
      ${pageHero({
        kicker: "Submission Tracker",
        titleHtml: "Where each<br>paper stands.",
        lead: "Track every manuscript from Planned through Review to Publication. Updates are manual — ResearchPilot cannot read private publisher portals.",
        actions: `<button class="pill solid" id="addSub" type="button">+ Add submission</button>`,
      })}
      <section class="section" style="padding-top:0;border-top:0">
        <div class="wrap">
          <div class="toolbar">
            <div class="seg" id="trSeg" role="group" aria-label="Filter submissions">
              <button type="button" data-f="all" aria-pressed="true">All <span class="c">${subs.length}</span></button>
              ${STATUSES.filter((st) => subs.some((s) => s.status === st)).map((st) => `
                <button type="button" data-f="${esc(st)}" aria-pressed="false">${esc(st)} <span class="c">${subs.filter((s) => s.status === st).length}</span></button>
              `).join("")}
            </div>
          </div>
          <div id="trList"></div>
        </div>
      </section>
    `;
    animateView(main);

    const draw = () => {
      const list = filter === "all" ? subs : subs.filter((s) => s.status === filter);
      const box = main.querySelector("#trList");
      if (!list.length) {
        box.innerHTML = emptyBox({
          title: subs.length ? "No matching submissions" : "No submissions yet",
          message: "Add a venue manually above or click Add to tracker from any venue card.",
        });
        return;
      }
      box.innerHTML = list.map((s) => {
        const p = s.paper_id ? pMap.get(s.paper_id) : null;
        return `
          <article class="panel mb-4" data-sid="${s.id}">
            <div class="row-between" style="align-items:flex-start">
              <div>
                <div class="row" style="gap:10px">
                  <h3 style="font-size:22px;font-weight:700">${esc(s.venue_name)}</h3>
                  ${chip(s.status)}
                </div>
                <div class="xs muted mt-2">
                  ${p ? `Paper: <a href="#/paper/${p.id}/report">${esc(p.title || p.latest?.filename)}</a>${s.version_no ? ` (v${s.version_no})` : ""}` : "No paper linked"}
                  ${s.deadline ? ` · Deadline <span class="mono">${esc(s.deadline)}</span>` : ""}
                  ${s.submitted_on ? ` · Submitted <span class="mono">${esc(s.submitted_on)}</span>` : ""}
                  ${s.reminder_on ? ` · Reminder <span class="mono">${esc(s.reminder_on)}</span>` : ""}
                  ${s.portal_url ? ` · <a href="${esc(s.portal_url)}" target="_blank" rel="noopener">Portal ↗</a>` : ""}
                </div>
              </div>
              <div class="row">
                <button class="pill sm" type="button" data-sa="edit">Edit</button>
                <button class="pill danger sm" type="button" data-sa="del">Delete</button>
              </div>
            </div>
            ${s.notes ? `<p class="small muted mt-4 mb-0">${esc(s.notes)}</p>` : ""}
            <div class="row mt-4" style="padding-top:14px;border-top:1px solid var(--line-soft)">
              <select class="inline-select qst" aria-label="Status">${STATUSES.map((st) => `<option ${st === s.status ? "selected" : ""}>${esc(st)}</option>`).join("")}</select>
              <input class="search-input qnt" placeholder="Note (optional)" style="max-width:none">
              <button class="pill sm" type="button" data-sa="upd">Update status</button>
            </div>
            <details class="more" style="border-top:1px solid var(--line-soft);border-bottom:0;margin-top:14px">
              <summary style="padding:10px 0">
                <span class="label muted">Status timeline (${(s.history || []).length})</span>
                <span></span>
                <span class="more-arrow">&#9656;</span>
              </summary>
              <div class="more-body" style="padding:8px 0 0">
                <div class="timeline">
                  ${(s.history || []).map((h) => `
                    <div class="timeline-item">
                      ${chip(h.status)} <span class="xs muted mono" style="margin-left:8px">${fmtDateTime(h.at)}</span>
                      ${h.note ? `<div class="xs muted mt-2">${esc(h.note)}</div>` : ""}
                    </div>
                  `).join("")}
                </div>
              </div>
            </details>
          </article>
        `;
      }).join("");
      animateView(box);
    };
    draw();

    main.querySelector("#trSeg").onclick = (e) => {
      const b = e.target.closest("[data-f]");
      if (!b) return;
      filter = b.dataset.f;
      main.querySelectorAll("#trSeg button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      draw();
    };

    const openForm = (existing = null) => {
      const m = openModal({
        title: existing ? "Edit submission" : "Add submission",
        wide: true,
        bodyHtml: `
          <form class="form-grid" id="subF">
            ${!existing ? `
              <label class="fld"><span>Venue name</span><input name="venue_name" required></label>
              <label class="fld"><span>Linked paper</span><select name="paper_id"><option value="">None</option>${papers.map((p) => `<option value="${p.id}">${esc(p.title || p.latest?.filename)}</option>`).join("")}</select></label>
            ` : `<p class="small muted mb-0"><strong>${esc(existing.venue_name)}</strong></p>`}
            <div class="two">
              <label class="fld"><span>Status</span><select name="status">${STATUSES.map((st) => `<option ${(existing?.status || "Planned") === st ? "selected" : ""}>${esc(st)}</option>`).join("")}</select></label>
              <label class="fld"><span>Official portal URL</span><input name="portal_url" type="url" value="${esc(existing?.portal_url || "")}"></label>
            </div>
            <div class="hgrid c3" style="background:transparent;border:0;gap:12px">
              <label class="fld"><span>Deadline</span><input name="deadline" type="date" value="${esc(existing?.deadline || "")}"></label>
              <label class="fld"><span>Submitted on</span><input name="submitted_on" type="date" value="${esc(existing?.submitted_on || "")}"></label>
              <label class="fld"><span>Remind on</span><input name="reminder_on" type="date" value="${esc(existing?.reminder_on || "")}"></label>
            </div>
            <label class="fld"><span>Notes</span><textarea name="notes" rows="3">${esc(existing?.notes || "")}</textarea></label>
            <div class="modal-actions">
              <button class="pill" type="button" id="sfC">Cancel</button>
              <button class="pill solid" type="submit" id="sfS">${existing ? "Save changes" : "Add submission"}</button>
            </div>
          </form>
        `,
      });
      m.content.querySelector("#sfC").onclick = m.close;
      m.content.querySelector("#subF").onsubmit = async (ev) => {
        ev.preventDefault();
        const body = Object.fromEntries(new FormData(ev.target));
        if (!existing) body.paper_id = body.paper_id ? Number(body.paper_id) : null;
        try {
          await withBusy(m.content.querySelector("#sfS"), "Saving…", () =>
            existing ? api(`/submissions/${existing.id}`, { method: "PATCH", json: body }) : api("/submissions", { method: "POST", json: body })
          );
          m.close();
          toast("Saved.", "success");
          renderTracker(main);
        } catch (err) { toast(err.message, "error"); }
      };
    };

    main.querySelector("#addSub").onclick = () => openForm(null);
    main.querySelector("#trList").onclick = async (e) => {
      const b = e.target.closest("[data-sa]");
      if (!b) return;
      const card = b.closest("[data-sid]");
      const id = Number(card.dataset.sid);
      const item = subs.find((x) => x.id === id);
      if (b.dataset.sa === "edit") return openForm(item);
      if (b.dataset.sa === "del") {
        const ok = await confirmDialog({ title: "Delete submission?", message: `Remove "${item.venue_name}"?`, confirmLabel: "Delete", danger: true });
        if (!ok) return;
        await api(`/submissions/${id}`, { method: "DELETE" });
        toast("Deleted.");
        renderTracker(main);
      } else {
        await withBusy(b, "Updating…", () =>
          api(`/submissions/${id}`, { method: "PATCH", json: { status: card.querySelector(".qst").value, note: card.querySelector(".qnt").value.trim() } })
        );
        toast("Status updated.", "success");
        renderTracker(main);
      }
    };
  } catch (err) {
    main.innerHTML = `<div class="wrap mt-8">${noticeBox(esc(err.message), "high")}</div>`;
  }
}

export function renderProfile(main) {
  const u = state.user || {};
  main.innerHTML = `
    ${pageHero({
      kicker: "Profile & Settings",
      titleHtml: "Researcher<br>profile.",
      lead: "Manage your name, affiliation, research interests, preferred publication type and account.",
      actions: `<button class="pill" id="soTop" type="button">Sign out</button>`,
    })}
    <section class="section" style="padding-top:0;border-top:0">
      <div class="wrap">
        <div class="two wide-left">
          <form class="panel form-grid" id="pfForm">
            <div class="panel-head"><h2>Account Details</h2></div>
            <label class="fld"><span>Email</span><input value="${esc(u.email || "")}" disabled></label>
            <label class="fld"><span>Name</span><input name="name" value="${esc(u.name || "")}"></label>
            <label class="fld"><span>Affiliation</span><input name="affiliation" value="${esc(u.affiliation || "")}"></label>
            <label class="fld"><span>Research interests <em>(comma separated)</em></span><input name="interests" value="${esc((u.interests || []).join(", "))}"></label>
            <div class="two">
              <label class="fld"><span>Preferred venue type</span><select name="venue_type">${["any", "journal", "conference"].map((x) => `<option value="${x}" ${(u.venue_type || "any") === x ? "selected" : ""}>${x}</option>`).join("")}</select></label>
              <label class="fld"><span>Region</span><input name="region" value="${esc(u.region || "")}"></label>
            </div>
            <div><button class="pill solid" type="submit" id="pfSave">Save profile</button></div>
          </form>

          <div class="stack">
            <div class="panel">
              <p class="label mb-2">Session</p>
              <p class="small muted mb-4">Your manuscripts and reports are isolated strictly to your account.</p>
              <button class="pill sm" id="soSide" type="button">Sign out</button>
            </div>
            <div class="panel stone">
              <p class="label mb-2" style="color:var(--high)">Delete account</p>
              <p class="small muted mb-4">Permanently removes your profile, manuscripts, reports and submission history.</p>
              <button class="pill danger sm" id="delAcct" type="button">Delete my account</button>
            </div>
          </div>
        </div>
      </div>
    </section>
  `;
  animateView(main);

  main.querySelector("#soTop").onclick = () => signOut(true);
  main.querySelector("#soSide").onclick = () => signOut(true);
  main.querySelector("#pfForm").onsubmit = async (e) => {
    e.preventDefault();
    const fd = new FormData(e.target);
    const body = {
      name: String(fd.get("name") || "").trim(),
      affiliation: String(fd.get("affiliation") || "").trim(),
      interests: String(fd.get("interests") || "").split(",").map((x) => x.trim()).filter(Boolean),
      venue_type: String(fd.get("venue_type") || "any"),
      region: String(fd.get("region") || "").trim(),
    };
    try {
      state.user = await withBusy(main.querySelector("#pfSave"), "Saving…", () => api("/me", { method: "PATCH", json: body }));
      toast("Profile saved.", "success");
    } catch (err) { toast(err.message, "error"); }
  };
  main.querySelector("#delAcct").onclick = async () => {
    const ok = await confirmDialog({ title: "Delete account?", message: "This permanently deletes all your data.", confirmLabel: "Delete permanently", danger: true });
    if (!ok) return;
    await api("/me", { method: "DELETE" });
    signOut(true);
  };
}
