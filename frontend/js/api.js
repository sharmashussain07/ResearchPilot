/* API Client, Shared State & Formatting Utilities */

export const state = {
  token: localStorage.getItem("rp_token"),
  refreshToken: localStorage.getItem("rp_refresh_token"),
  user: null,
  compare: new Map(),
  venueCache: new Map(),
  recentChecks: JSON.parse(localStorage.getItem("rp_recent_checks") || "[]"),
  latestPaperId: null,
  navCallback: null,
};

export const STATUSES = [
  "Planned",
  "Preparing",
  "Submitted",
  "Under review",
  "Revision requested",
  "Accepted",
  "Rejected",
  "Published",
];

export const DIMENSION_NOTES = {
  problem: "Reviewers need a clearly scoped problem and explicit objective in the opening pages to evaluate whether the contribution is meaningful.",
  novelty: "Distinguishing the manuscript from closest prior work helps reviewers identify what is genuinely new. Signal checks cannot prove originality.",
  methodology: "Sufficient data, baseline, and hyperparameter detail allows other researchers to scrutinize and reproduce your approach.",
  experiments: "Metrics, variance or statistical tests, ablations, and stated limitations establish how trustworthy and generalizable the findings are.",
  structure: "Standard section headings, consistent citations, and alignment between abstract and conclusion reduce reader friction during review.",
  literature: "Balanced, up-to-date citations position the manuscript within current scholarly conversation rather than isolated claims.",
};

export const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[c]));

export function safeHttpUrl(value) {
  try {
    const u = new URL(String(value || ""), window.location.origin);
    return u.protocol === "http:" || u.protocol === "https:" ? u.href : "";
  } catch {
    return "";
  }
}

export function fmtRelative(iso) {
  if (!iso) return "unknown";
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  const mins = Math.round((Date.now() - dt.getTime()) / 60000);
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins} min ago`;
  const hrs = Math.round(mins / 60);
  if (hrs < 24) return `${hrs} h ago`;
  const days = Math.round(hrs / 24);
  if (days < 30) return `${days} d ago`;
  return dt.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
}

export function fmtDate(iso) {
  if (!iso) return "—";
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  return dt.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
}

export function fmtDateTime(iso) {
  if (!iso) return "—";
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  return dt.toLocaleString(undefined, {
    year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
  });
}

export function saveRecentCheck(checkItem) {
  const list = [
    checkItem,
    ...state.recentChecks.filter((x) => x.venue_id !== checkItem.venue_id || x.source_url !== checkItem.source_url),
  ].slice(0, 12);
  state.recentChecks = list;
  try {
    localStorage.setItem("rp_recent_checks", JSON.stringify(list));
  } catch { /* ignore storage errors */ }
}

export async function signOut(redirect = true) {
  if (state.refreshToken) {
    try {
      await fetch("/api/auth/logout", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(state.token ? { Authorization: "Bearer " + state.token } : {}),
        },
        body: JSON.stringify({ refresh_token: state.refreshToken }),
      });
    } catch { /* local sign-out is still enforced */ }
  }
  state.token = null;
  state.refreshToken = null;
  state.user = null;
  state.latestPaperId = null;
  localStorage.removeItem("rp_token");
  localStorage.removeItem("rp_refresh_token");
  if (state.navCallback) state.navCallback();
  if (redirect) location.hash = "#/";
}

export async function api(path, opts = {}) {
  const headers = { ...(opts.headers || {}) };
  if (state.token) headers.Authorization = "Bearer " + state.token;
  let body = opts.body;
  if (opts.json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(opts.json);
  }
  const res = await fetch("/api" + path, { ...opts, headers, body });
  const data = await res.json().catch(() => ({}));
  if (res.status === 401 && state.refreshToken && !path.startsWith("/auth/")) {
    try {
      const refreshRes = await fetch("/api/auth/refresh", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refresh_token: state.refreshToken }),
      });
      const refreshed = await refreshRes.json();
      if (refreshRes.ok && refreshed.token && refreshed.refresh_token) {
        state.token = refreshed.token;
        state.refreshToken = refreshed.refresh_token;
        localStorage.setItem("rp_token", state.token);
        localStorage.setItem("rp_refresh_token", state.refreshToken);
        headers.Authorization = "Bearer " + state.token;
        const retried = await fetch("/api" + path, { ...opts, headers, body });
        const retriedData = await retried.json().catch(() => ({}));
        if (!retried.ok) {
          const msg = typeof retriedData.detail === "string"
            ? retriedData.detail
            : (retriedData.detail?.message || "Request failed.");
          const err = new Error(msg);
          err.status = retried.status;
          err.detail = retriedData.detail;
          throw err;
        }
        return retriedData;
      }
    } catch (innerErr) {
      if (innerErr?.status && innerErr.status !== 401) throw innerErr;
      /* fall through to signed-out state */
    }
  }
  if (res.status === 401 && state.token && !path.startsWith("/auth/")) {
    await signOut(false);
    location.hash = "#/login";
    throw new Error("Session expired. Please sign in again.");
  }
  if (!res.ok) {
    const msg = typeof data.detail === "string"
      ? data.detail
      : (data.detail?.message || "Request failed. Please try again.");
    const err = new Error(msg);
    err.status = res.status;
    err.detail = data.detail;
    throw err;
  }
  return data;
}

const _inFlightAnalysis = new Map();
const _activePollers = new Map();

export function analysisFlightKey(paperId, versionNo = "latest") {
  const uid = state.user?.id || "anon";
  return `${uid}:${paperId}:${versionNo}`;
}

export function isAnalysisInFlight(paperId, versionNo = "latest") {
  return _inFlightAnalysis.has(analysisFlightKey(paperId, versionNo));
}

export function stopAnalysisPolling(paperId) {
  const poller = _activePollers.get(String(paperId));
  if (poller) {
    poller.cancelled = true;
    if (poller.timer) clearTimeout(poller.timer);
    _activePollers.delete(String(paperId));
  }
}

export function pollAnalysisStatus(paperId, { versionNo = "latest", onStage, onComplete, onError } = {}) {
  stopAnalysisPolling(paperId);
  const key = String(paperId);
  const fkey = analysisFlightKey(paperId, versionNo);
  const poller = { cancelled: false, timer: null, busy: false };
  _activePollers.set(key, poller);

  const tick = async () => {
    if (poller.cancelled || poller.busy) return;
    poller.busy = true;
    try {
      const st = await api(`/papers/${paperId}/analysis-status`);
      if (poller.cancelled) return;
      if (st.status === "completed" || (st.analyzed && st.status === "idle")) {
        _inFlightAnalysis.delete(fkey);
        stopAnalysisPolling(paperId);
        if (onComplete) onComplete(st);
        return;
      }
      if (st.status === "failed" || st.status === "timed_out") {
        _inFlightAnalysis.delete(fkey);
        stopAnalysisPolling(paperId);
        if (onError) onError(new Error(st.error || "Analysis did not complete."), st);
        return;
      }
      if (onStage) onStage(st);
      poller.timer = setTimeout(tick, 3500);
    } catch (err) {
      if (poller.cancelled) return;
      _inFlightAnalysis.delete(fkey);
      stopAnalysisPolling(paperId);
      if (onError) onError(err, null);
    } finally {
      poller.busy = false;
    }
  };
  tick();
}

export async function startAnalysisJob(paperId, { versionNo = "latest", body = undefined, onStage, onComplete, onError, onAlreadyRunning } = {}) {
  const fkey = analysisFlightKey(paperId, versionNo);
  if (_inFlightAnalysis.has(fkey)) {
    if (onAlreadyRunning) onAlreadyRunning();
    return _inFlightAnalysis.get(fkey);
  }
  const promise = (async () => {
    try {
      const res = await api(`/papers/${paperId}/analyze?async_job=true`, {
        method: "POST",
        json: body,
      });
      if (onStage) onStage(res.job || { status: "queued", stage: "Extracting manuscript" });
      pollAnalysisStatus(paperId, { versionNo, onStage, onComplete, onError });
      return res;
    } catch (err) {
      if (err.status === 409 && err.detail?.code === "ANALYSIS_IN_PROGRESS") {
        if (onAlreadyRunning) onAlreadyRunning(err.detail?.job);
        pollAnalysisStatus(paperId, { versionNo, onStage, onComplete, onError });
        return err.detail?.job || { status: "running" };
      }
      _inFlightAnalysis.delete(fkey);
      throw err;
    }
  })();
  _inFlightAnalysis.set(fkey, promise);
  return promise;
}

export function uploadWithProgress(path, file, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api" + path);
    if (state.token) xhr.setRequestHeader("Authorization", "Bearer " + state.token);
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) {
        onProgress(Math.round((e.loaded / e.total) * 100));
      }
    };
    xhr.onload = () => {
      let data = {};
      try { data = JSON.parse(xhr.responseText || "{}"); } catch { /* ignore */ }
      if (xhr.status === 401 && state.token) {
        signOut(false);
        location.hash = "#/login";
        reject(new Error("Session expired. Please sign in again."));
        return;
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(data);
      } else {
        const msg = typeof data.detail === "string"
          ? data.detail
          : (data.detail?.message || "Upload failed. Please try again.");
        const err = new Error(msg);
        err.status = xhr.status;
        err.detail = data.detail;
        reject(err);
      }
    };
    xhr.onerror = () => reject(new Error("Network error during upload. Check your connection."));
    const fd = new FormData();
    fd.append("file", file);
    xhr.send(fd);
  });
}

export async function withBusy(btn, label, fn) {
  if (!btn) return fn();
  const prev = btn.innerHTML;
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner" aria-hidden="true"></span>${esc(label)}`;
  try {
    return await fn();
  } finally {
    btn.disabled = false;
    btn.innerHTML = prev;
  }
}
