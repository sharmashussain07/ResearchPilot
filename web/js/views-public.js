/* Public Editorial Landing Page & Auth Views */
import { api, state, esc, withBusy } from "./api.js";
import { chip, mbar, sphereMarkup, sideRingsMarkup, toast } from "./components.js";
import { animateView } from "./motion.js";

export function renderLanding(main) {
  const startHref = state.token ? "#/analyse" : "#/register";
  main.innerHTML = `
    <section class="hero" id="top">
      ${sphereMarkup()}
      <div class="wrap hero-in">
        <p class="label">ResearchPilot &mdash; Evidence-Backed Research Assistant</p>
        <h1 class="display">Your research.<br>Ready for<br>the world.</h1>
        <div class="hero-foot">
          <div>
            <p class="lead">Evaluate your manuscript, discover relevant research, identify suitable publication venues and prepare for submission with evidence-backed AI assistance.</p>
            <div class="cta">
              <a class="pill solid" href="${startHref}">Analyse a paper &rarr;</a>
              <a class="ghost" href="#/overview">Explore my research <span aria-hidden="true">&rarr;</span></a>
            </div>
          </div>
          <aside class="hero-card" aria-label="Illustrative example evaluation report">
            <div class="hc-head">
              <span class="label">Example &middot; Illustrative only</span>
              ${chip("Developing", "cau")}
            </div>
            <p class="hc-title">Robust GNN training under noisy labels</p>
            <div class="hc-score"><span class="big" data-count="68">68</span><span class="of">/ 100 readiness</span></div>
            <div class="mb-4">${mbar(68, "cau")}</div>
            <ul class="hc-list">
              <li><span class="dot pass"></span>Problem, objective &amp; baselines stated</li>
              <li><span class="dot fail"></span>No variance or significance tests found</li>
              <li><span class="dot fail"></span>No ablation or sensitivity analysis found</li>
              <li><span class="dot unknown"></span>Venue formatting fit not yet assessed</li>
            </ul>
            <p class="xs muted mb-0">Heuristic reporting score &mdash; not an acceptance probability.</p>
          </aside>
        </div>
      </div>
    </section>

    <section class="band" id="numbers">
      <div class="wrap">
        <div class="stats">
          <div class="stat">
            <div class="sv" data-count="6">6</div>
            <div class="lbl">Evaluation dimensions with quoted manuscript evidence</div>
          </div>
          <div class="stat">
            <div class="sv" data-count="5">5</div>
            <div class="lbl">Conservative venue availability states checked from source</div>
          </div>
          <div class="stat">
            <div class="sv" data-count="0">0</div>
            <div class="lbl">Acceptance probabilities or fabricated citations shown</div>
          </div>
          <div class="stat">
            <div class="sv" data-count="1">1</div>
            <div class="lbl">Editorial workspace from manuscript upload to publication</div>
          </div>
        </div>
      </div>
    </section>

    <section class="section" id="how">
      ${sideRingsMarkup()}
      <div class="wrap">
        <div class="sec-head">
          <div>
            <p class="label">Workflow</p>
            <h2>How it<br>works.</h2>
          </div>
          <p>Every score, candidate gap, and venue match stays connected to the manuscript text or public OpenAlex metadata it came from.</p>
        </div>

        <ol class="pipe">
          <li class="pipe-row">
            <div class="pipe-step">
              <span class="pipe-n">01</span>
              <span class="label">Ingestion</span>
              <h3>Upload &amp;<br>verify</h3>
            </div>
            <div class="hgrid c2">
              <div class="hcell">
                <p class="label muted mb-2">PDF &amp; DOCX parsing</p>
                <p class="small mb-0">Extracts title, abstract, keywords, section headings, word count and reference years directly on this server.</p>
              </div>
              <div class="hcell">
                <p class="label muted mb-2">Metadata review</p>
                <p class="small mb-0">Correct any extraction warning before running evaluation. Originals are preserved as versioned drafts.</p>
              </div>
            </div>
          </li>
          <li class="pipe-row">
            <div class="pipe-step">
              <span class="pipe-n">02</span>
              <span class="label">Evaluation</span>
              <h3>Readiness<br>report</h3>
            </div>
            <div class="hgrid c2">
              <div class="hcell">
                <p class="label muted mb-2">Evidence-first checks</p>
                <p class="small mb-0">Six dimensions report Pass, Needs improvement, or Not assessed with the exact manuscript passage quoted.</p>
              </div>
              <div class="hcell">
                <p class="label muted mb-2">Honest scope</p>
                <p class="small mb-0">Rule-based reporting heuristic. It checks what a paper reports, never whether the underlying science is right.</p>
              </div>
            </div>
          </li>
          <li class="pipe-row">
            <div class="pipe-step">
              <span class="pipe-n">03</span>
              <span class="label">Discovery</span>
              <h3>Literature<br>&amp; gaps</h3>
            </div>
            <div class="hgrid c2">
              <div class="hcell">
                <p class="label muted mb-2">OpenAlex search</p>
                <p class="small mb-0">Retrieves real related papers with authors, venues, DOIs and abstracts. Queries used are shown verbatim.</p>
              </div>
              <div class="hcell">
                <p class="label muted mb-2">Candidate gaps</p>
                <p class="small mb-0">Highlights recurring topics absent from your text and papers with high lexical overlap. Never claims proof of originality.</p>
              </div>
            </div>
          </li>
          <li class="pipe-row">
            <div class="pipe-step">
              <span class="pipe-n">04</span>
              <span class="label">Publication</span>
              <h3>Match &amp;<br>track</h3>
            </div>
            <div class="hgrid c2">
              <div class="hcell">
                <p class="label muted mb-2">Ranked venues</p>
                <p class="small mb-0">Suitability scores show scope, readiness and availability alongside unchecked criteria and a credibility checklist.</p>
              </div>
              <div class="hcell">
                <p class="label muted mb-2">Submission tracker</p>
                <p class="small mb-0">Check official homepages for open calls, compare candidates side by side, and track review history over time.</p>
              </div>
            </div>
          </li>
        </ol>
      </div>
    </section>

    <section class="section stone" id="responsible">
      <div class="wrap">
        <div class="sec-head">
          <div>
            <p class="label">Responsible AI &amp; Limits</p>
            <h2>Transparent<br>boundaries.</h2>
          </div>
          <p>ResearchPilot is built for academic decision support. Known limitations of the current engine are stated plainly across every view.</p>
        </div>
        <div class="hgrid c2">
          <div class="hcell">
            <p class="label mb-2">Rule-based evaluation</p>
            <p class="small muted mb-0">Readiness checks use transparent text patterns rather than an LLM. A paper that uses expected phrasing scores well even if scientific rigor is weak.</p>
          </div>
          <div class="hcell">
            <p class="label mb-2">Lexical similarity only</p>
            <p class="small muted mb-0">Related-paper search queries OpenAlex using title and keyword terms. Absence of a match never proves no prior work exists.</p>
          </div>
          <div class="hcell">
            <p class="label mb-2">Partial suitability coverage</p>
            <p class="small muted mb-0">Formatting compatibility and contribution fit require human review of venue guidelines and are explicitly marked unchecked.</p>
          </div>
          <div class="hcell">
            <p class="label mb-2">Conservative availability</p>
            <p class="small muted mb-0">An Unverified status means no reliable deadline statement was extracted from the venue&rsquo;s homepage, not that submissions are closed.</p>
          </div>
        </div>
      </div>
    </section>
  `;
  animateView(main);
}

export function renderAuth(main, mode = "login") {
  const isReg = mode === "register";
  main.innerHTML = `
    <div class="wrap">
      <div class="auth-wrap">
        <div class="panel">
          <p class="label muted mb-2">${isReg ? "Create Account" : "Sign In"}</p>
          <h1 class="display sm" style="margin-bottom:14px">${isReg ? "Open your<br>workspace." : "Welcome<br>back."}</h1>
          <p class="small muted mb-6">${isReg ? "Manuscripts, reports and submission history remain private to your account." : "Sign in to access your manuscripts, analyses, venues and tracker."}</p>
          <div id="authErr"></div>
          <form class="form-grid" id="authForm" novalidate>
            ${isReg ? `
              <label class="fld"><span>Name</span><input name="name" type="text" autocomplete="name" placeholder="Dr. A. Researcher"></label>
              <label class="fld"><span>Research interests <em>(comma separated)</em></span><input name="interests" type="text" placeholder="graph learning, NLP, systems"></label>
            ` : ""}
            <label class="fld"><span>Email</span><input name="email" type="email" required autocomplete="email" placeholder="you@university.edu"></label>
            <label class="fld"><span>Password ${isReg ? "<em>(8+ characters)</em>" : ""}</span><input name="password" type="password" required minlength="${isReg ? 8 : 1}" autocomplete="${isReg ? "new-password" : "current-password"}"></label>
            <button class="pill solid lg" type="submit" id="authBtn" style="width:100%;margin-top:6px">${isReg ? "Create account →" : "Sign in →"}</button>
          </form>
          <p class="small muted mt-6 mb-0">
            ${isReg
              ? `Already have an account? <a href="#/login">Sign in</a>`
              : `New here? <a href="#/register">Create an account</a> &middot; <a href="#/forgot-password">Forgot password?</a>`}
          </p>
        </div>
      </div>
    </div>
  `;
  animateView(main);

  const form = main.querySelector("#authForm");
  const errBox = main.querySelector("#authErr");
  form.onsubmit = async (e) => {
    e.preventDefault();
    errBox.innerHTML = "";
    const fd = new FormData(form);
    const body = {
      email: String(fd.get("email") || "").trim(),
      password: String(fd.get("password") || ""),
    };
    if (!body.email || !body.email.includes("@")) {
      errBox.innerHTML = `<div class="adv high">Enter a valid email address.</div>`;
      return;
    }
    if (isReg && body.password.length < 8) {
      errBox.innerHTML = `<div class="adv high">Password must be at least 8 characters.</div>`;
      return;
    }
    if (isReg) {
      body.name = String(fd.get("name") || "").trim();
      body.interests = String(fd.get("interests") || "").split(",").map((x) => x.trim()).filter(Boolean);
    }
    try {
      const res = await withBusy(form.querySelector("#authBtn"), isReg ? "Creating…" : "Signing in…", () =>
        api(isReg ? "/auth/register" : "/auth/login", { method: "POST", json: body })
      );
      state.token = res.token;
      state.refreshToken = res.refresh_token || null;
      state.user = res.user;
      localStorage.setItem("rp_token", res.token);
      if (res.refresh_token) localStorage.setItem("rp_refresh_token", res.refresh_token);
      else localStorage.removeItem("rp_refresh_token");
      if (state.navCallback) state.navCallback();
      toast(isReg ? "Workspace created." : "Signed in.", "success");
      location.hash = "#/overview";
    } catch (err) {
      errBox.innerHTML = `<div class="adv high" role="alert">${esc(err.message)}</div>`;
    }
  };
}

export function renderForgotPassword(main) {
  main.innerHTML = `
    <div class="wrap"><div class="auth-wrap"><div class="panel">
      <p class="label muted mb-2">Account Recovery</p>
      <h1 class="display sm" style="margin-bottom:14px">Reset your<br>password.</h1>
      <p class="small muted mb-6">Enter your account email. We will send reset instructions when the account exists.</p>
      <div id="resetErr"></div>
      <form class="form-grid" id="forgotForm" novalidate>
        <label class="fld"><span>Email</span><input name="email" type="email" required autocomplete="email"></label>
        <button class="pill solid lg" type="submit" id="forgotBtn" style="width:100%">Send reset link</button>
      </form>
      <p class="small muted mt-6"><a href="#/login">Return to sign in</a></p>
    </div></div></div>
  `;
  animateView(main);
  const form = main.querySelector("#forgotForm");
  const err = main.querySelector("#resetErr");
  form.onsubmit = async (e) => {
    e.preventDefault();
    err.innerHTML = "";
    const email = String(new FormData(form).get("email") || "").trim();
    if (!email.includes("@")) {
      err.innerHTML = `<div class="adv high">Enter a valid email address.</div>`;
      return;
    }
    try {
      await withBusy(form.querySelector("#forgotBtn"), "Sending…", () =>
        api("/auth/password-reset/request", { method: "POST", json: { email } })
      );
      err.innerHTML = `<div class="adv pass">If the account exists, password reset instructions have been sent.</div>`;
      form.reset();
    } catch (requestError) {
      err.innerHTML = `<div class="adv high" role="alert">${esc(requestError.message)}</div>`;
    }
  };
}

export function renderResetPassword(main) {
  const token = new URLSearchParams(location.hash.split("?")[1] || "").get("token") || "";
  main.innerHTML = `
    <div class="wrap"><div class="auth-wrap"><div class="panel">
      <p class="label muted mb-2">Account Recovery</p>
      <h1 class="display sm" style="margin-bottom:14px">Choose a new<br>password.</h1>
      <div id="resetErr"></div>
      <form class="form-grid" id="resetForm" novalidate>
        <label class="fld"><span>New password <em>(8+ characters)</em></span>
          <input name="password" type="password" required minlength="8" autocomplete="new-password">
        </label>
        <button class="pill solid lg" type="submit" id="resetBtn" style="width:100%">Update password</button>
      </form>
      <p class="small muted mt-6"><a href="#/login">Return to sign in</a></p>
    </div></div></div>
  `;
  animateView(main);
  const form = main.querySelector("#resetForm");
  const err = main.querySelector("#resetErr");
  form.onsubmit = async (e) => {
    e.preventDefault();
    err.innerHTML = "";
    const password = String(new FormData(form).get("password") || "");
    if (!token) {
      err.innerHTML = `<div class="adv high">This reset link is missing or invalid.</div>`;
      return;
    }
    if (password.length < 8) {
      err.innerHTML = `<div class="adv high">Password must be at least 8 characters.</div>`;
      return;
    }
    try {
      await withBusy(form.querySelector("#resetBtn"), "Updating…", () =>
        api("/auth/password-reset/confirm", { method: "POST", json: { token, password } })
      );
      toast("Password updated.", "success");
      location.hash = "#/login";
    } catch (requestError) {
      err.innerHTML = `<div class="adv high" role="alert">${esc(requestError.message)}</div>`;
    }
  };
}
