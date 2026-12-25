/* Progressive enhancement: enable scroll motion only when allowed; fall back to static if motion.js fails */
if (
  typeof window !== "undefined" &&
  typeof window.matchMedia === "function" &&
  !window.matchMedia("(prefers-reduced-motion: reduce)").matches &&
  "IntersectionObserver" in window
) {
  document.documentElement.classList.add("motion");
  setTimeout(function () {
    if (!window.__motionReady) {
      document.documentElement.classList.remove("motion");
    }
  }, 2500);
}
