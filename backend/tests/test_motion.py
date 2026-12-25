import subprocess
from pathlib import Path

WEB_JS = Path(__file__).resolve().parents[2] / "frontend" / "js"


def test_all_js_modules_syntax():
    for js_file in sorted(WEB_JS.glob("*.js")):
        res = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
        assert res.returncode == 0, f"Syntax error in {js_file.name}: {res.stderr}"


def test_motion_module_behavior():
    motion_url = (WEB_JS / "motion.js").as_uri()
    script = f"""
import assert from 'node:assert/strict';
import {{ easeOutCubic, splitLinesHtml, computeScrollMetrics, bootMotion, animateView }} from '{motion_url}';

// 1. Easing boundaries & monotonicity
assert.equal(easeOutCubic(-1), 0);
assert.equal(easeOutCubic(0), 0);
assert.equal(easeOutCubic(1), 1);
assert.equal(easeOutCubic(2), 1);
assert.ok(easeOutCubic(0.5) > 0.5);

// 2. Line-splitting mask markup
const html = splitLinesHtml('Line one<br>Line two<br/>Line three');
assert.ok(html.includes('<span class="ln" style="--i:0"><span>Line one</span></span>'));
assert.ok(html.includes('<span class="ln" style="--i:1"><span>Line two</span></span>'));
assert.ok(html.includes('<span class="ln" style="--i:2"><span>Line three</span></span>'));

// 3. Scroll metrics & parallax bounds
const m0 = computeScrollMetrics(0, 800, 2400);
assert.equal(m0.scrolled, false);
assert.equal(m0.progress, 0);
assert.equal(m0.sphereOffsetY, 0);
assert.equal(m0.ringScale, 1);

const m1 = computeScrollMetrics(800, 800, 2400);
assert.equal(m1.scrolled, true);
assert.equal(m1.progress, 0.5);
assert.equal(m1.sphereOffsetY, 192);
assert.equal(m1.ringScale, 1.3);

// 4. Reduced-motion accessibility: must reveal immediately without hiding elements
const noopEl = () => ({{
  dataset: {{}},
  classList: {{
    _set: new Set(),
    add(...a) {{ a.forEach(x => this._set.add(x)); }},
    remove(...a) {{ a.forEach(x => this._set.delete(x)); }},
    toggle(k, v) {{ v ? this._set.add(k) : this._set.delete(k); }},
    contains(k) {{ return this._set.has(k); }},
  }},
  style: {{ setProperty() {{}} }},
  matches: () => false,
  querySelector: () => null,
  querySelectorAll: () => [],
  closest: () => null,
  getBoundingClientRect: () => ({{ top: 0, bottom: 100, height: 100 }}),
  offsetTop: 0, offsetHeight: 40, offsetWidth: 100,
  children: [],
  innerHTML: '',
}});
const scope = noopEl();
const row = noopEl();
const bar = noopEl();
scope.querySelectorAll = (sel) => sel === '.pipe-row' ? [row] : sel === '.mbar.anim' ? [bar] : [];
globalThis.window = {{
  scrollY: 0, innerHeight: 800,
  matchMedia: () => ({{ matches: true }}),
  addEventListener() {{}},
}};
globalThis.document = {{
  documentElement: noopEl(),
  body: noopEl(),
  getElementById: () => null,
  querySelector: () => null,
  querySelectorAll: () => [],
}};
globalThis.requestAnimationFrame = (fn) => fn(0);
bootMotion();
animateView(scope);
assert.ok(row.classList.contains('lit'));
assert.ok(bar.classList.contains('in'));
console.log('MOTION_OK');
"""
    res = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True)
    assert res.returncode == 0, f"Motion test failed: {res.stderr}\n{res.stdout}"
    assert "MOTION_OK" in res.stdout


def test_mbar_and_csp_allow_venue_progress_bars():
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    csp = resp.headers.get("content-security-policy", "")
    assert "script-src 'self';" in csp
    assert "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com" in csp
    assert "font-src 'self' https://fonts.gstatic.com" in csp
    assert "<script>" not in resp.text
    assert "/js/motion-init.js" in resp.text

    comp_url = (WEB_JS / "components.js").as_uri()
    motion_url = (WEB_JS / "motion.js").as_uri()
    script = f"""
import assert from 'node:assert/strict';
globalThis.localStorage = {{ getItem: () => null, setItem(){{}}, removeItem(){{}} }};
const {{ mbar }} = await import('{comp_url}');
const {{ bootMotion, animateView }} = await import('{motion_url}');

const journalBar = mbar(75, 'accent');
assert.ok(journalBar.includes('class="mbar accent anim"'));
assert.ok(journalBar.includes('data-pct="75"'));
assert.ok(journalBar.includes('style="--w:75%"'));
assert.ok(journalBar.includes('role="progressbar"'));
assert.ok(journalBar.includes('aria-valuenow="75"'));
assert.ok(journalBar.includes('aria-valuemin="0"'));
assert.ok(journalBar.includes('aria-valuemax="100"'));

const confBar = mbar(62, 'rose');
assert.ok(confBar.includes('class="mbar rose anim"'));
assert.ok(confBar.includes('style="--w:62%"'));

const staticBar = mbar(40, 'accent', false);
assert.ok(!staticBar.includes('anim'));

const unkBar = mbar(null);
assert.ok(unkBar.includes('class="mbar unk"'));

const setProps = {{}};
const barEl = {{
  dataset: {{ pct: '75' }},
  classList: {{ _s: new Set(['mbar', 'accent', 'anim']), add(c){{this._s.add(c);}}, remove(c){{this._s.delete(c);}}, contains(c){{return this._s.has(c);}} }},
  style: {{ setProperty(k, v) {{ setProps[k] = v; }} }},
  matches: () => false,
  querySelectorAll: () => [],
  getBoundingClientRect: () => ({{ top: 10, bottom: 14, height: 4 }}),
}};
const noop = () => ({{
  dataset: {{}},
  classList: {{ _s: new Set(), add(){{}}, remove(){{}}, toggle(){{}}, contains: () => false }},
  style: {{ setProperty(){{}} }},
  querySelector: () => null,
  querySelectorAll: (sel) => sel === '.mbar[data-pct]' ? [barEl] : sel === '.mbar.anim' ? [barEl] : [],
  closest: () => null,
  matches: () => false,
}});
globalThis.window = {{ scrollY: 0, innerHeight: 800, matchMedia: () => ({{ matches: true }}), addEventListener(){{}} }};
globalThis.document = {{ documentElement: noop(), body: noop(), getElementById: () => null, querySelector: () => null, querySelectorAll: () => [] }};
globalThis.requestAnimationFrame = (fn) => fn(0);
bootMotion();
animateView(noop());
assert.equal(setProps['--w'], '75%');
assert.ok(barEl.classList.contains('in'));
console.log('MBAR_OK');
"""
    res = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True)
    assert res.returncode == 0, f"mbar test failed: {res.stderr}\n{res.stdout}"
    assert "MBAR_OK" in res.stdout


def test_results_tab_and_all_paper_tabs():
    src = (WEB_JS / "views-paper.js").read_text(encoding="utf-8")
    for tab_key, tab_label in [
        ("report", "Readiness Report"),
        ("literature", "Related Papers"),
        ("gaps", "Research Gaps"),
        ("venues", "Find Venues"),
        ("reviewer", "Reviewer Questions"),
        ("details", "Versions & Details"),
        ("results", "Results"),
    ]:
        assert f'["{tab_key}", "{tab_label}"]' in src
    assert 'if (tab === "results") return renderResults(p, pane);' in src
    assert "Promise.allSettled([" in src
    for marker in [
        "TABLE 1",
        "FIG. 1",
        "FIG. 2",
        "FIG. 3",
        "FIG. 4",
        "FIG. 5",
        "rp-fig-card",
        "rp-zone-chart",
        "rp-fig-two",
        "rp-res-nav",
        "rp-res-bg",
        "rp-bg-circle",
        "data-tip=",
    ]:
        assert marker in src


def test_results_motion_cleanup_and_reduced_motion():
    motion_url = (WEB_JS / "motion.js").as_uri()
    script = f"""
import assert from 'node:assert/strict';
import {{ bootMotion, animateView, registerMotionCleanup }} from '{motion_url}';

const noopEl = (id = '') => ({{
  id,
  dataset: {{}},
  classList: {{
    _set: new Set(),
    add(...a) {{ a.forEach(x => this._set.add(x)); }},
    remove(...a) {{ a.forEach(x => this._set.delete(x)); }},
    toggle(k, v) {{ v ? this._set.add(k) : this._set.delete(k); }},
    contains(k) {{ return this._set.has(k); }},
  }},
  style: {{ setProperty() {{}} }},
  matches: () => false,
  querySelector: () => null,
  querySelectorAll: () => [],
  closest: () => null,
  getBoundingClientRect: () => ({{ top: 0, bottom: 100, height: 100 }}),
  offsetTop: 0, offsetHeight: 40, offsetWidth: 100,
  children: [],
  innerHTML: '',
}});

const mainScope = noopEl('main');
const chartRow = noopEl();
mainScope.querySelectorAll = (sel) =>
  sel.includes('.rp-fig-card') ? [chartRow] : [];

globalThis.window = {{
  scrollY: 0, innerHeight: 800,
  matchMedia: () => ({{ matches: true }}),
  addEventListener() {{}},
}};
globalThis.document = {{
  documentElement: noopEl(),
  body: noopEl(),
  getElementById: () => null,
  querySelector: () => null,
  querySelectorAll: () => [],
}};
globalThis.requestAnimationFrame = (fn) => fn(0);

bootMotion();
let cleaned = false;
registerMotionCleanup(() => {{ cleaned = true; }});
animateView(mainScope);
assert.equal(cleaned, true);
assert.ok(chartRow.classList.contains('in'));
console.log('RESULTS_MOTION_OK');
"""
    res = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True)
    assert res.returncode == 0, f"Results motion test failed: {res.stderr}\n{res.stdout}"
    assert "RESULTS_MOTION_OK" in res.stdout
