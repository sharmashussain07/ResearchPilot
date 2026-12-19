import subprocess
from pathlib import Path

WEB_JS = Path(__file__).resolve().parent.parent / "web" / "js"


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
