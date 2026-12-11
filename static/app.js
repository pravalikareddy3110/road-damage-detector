// Progressive enhancements. Every page is complete without JavaScript (the server validates
// everything and renders each page for the chosen threshold); this adds the motion, the 3D
// interaction and the live widgets.
(function () {
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const easeOut = (t) => 1 - Math.pow(1 - t, 3);

  // ================================================================ page chrome
  const nav = $("[data-nav]"), bar = $("[data-progress]");
  const navLinks = $$(".links a[href^='#']");
  const onScroll = () => {
    const y = scrollY, max = document.documentElement.scrollHeight - innerHeight;
    nav.classList.toggle("scrolled", y > 20);
    bar.style.transform = `scaleX(${max > 0 ? y / max : 0})`;
  };
  addEventListener("scroll", onScroll, { passive: true });
  onScroll();
  // highlight the nav link of the section in view
  const linkObs = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (e.isIntersecting) navLinks.forEach((a) => a.classList.toggle("on", a.getAttribute("href") === "#" + e.target.id));
  }), { rootMargin: "-45% 0px -50% 0px" });
  navLinks.forEach((a) => { const s = $(a.getAttribute("href")); if (s) linkObs.observe(s); });

  // count-up numbers and growing bars, started when they scroll into view
  const countUp = (el) => {
    const to = parseFloat(el.dataset.countTo), dec = +(el.dataset.dec || 0), sep = "sep" in el.dataset;
    const fmt = (v) => sep ? Math.round(v).toLocaleString("en-GB") : v.toFixed(dec);
    if (reduced) { el.textContent = fmt(to); return; }
    const t0 = performance.now(), dur = 1500;
    const tick = (now) => {
      const t = Math.min(1, (now - t0) / dur);
      el.textContent = fmt(to * easeOut(t));
      if (t < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  };
  const revealObs = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (!e.isIntersecting) return;
    const el = e.target;
    el.classList.add("in");
    $$("[data-count-to]", el).forEach(countUp);
    $$("[data-bar]", el).forEach((b) => { b.style.width = Math.min(100, b.dataset.bar) + "%"; });
    revealObs.unobserve(el);
  }), { threshold: 0.12, rootMargin: "0px 0px -6% 0px" });
  $$("[data-reveal]").forEach((el) => revealObs.observe(el));

  // hero: the 3D road leans towards the pointer
  const scene = $("[data-tilt]");
  if (scene && !reduced) {
    addEventListener("pointermove", (ev) => {
      if (scrollY > innerHeight) return;
      const x = ev.clientX / innerWidth - 0.5, y = ev.clientY / innerHeight - 0.5;
      scene.style.setProperty("--rx", (x * 14).toFixed(2) + "deg");
      scene.style.setProperty("--ry", (-y * 8).toFixed(2) + "deg");
    }, { passive: true });
  }

  // drag to rotate (used by the layer stack and the 3D view)
  const draggable = (el, onMove, onEnd) => {
    let start = null;
    el.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0 || ev.target.closest("button, a, input")) return;
      start = { x: ev.clientX, y: ev.clientY };
      el.setPointerCapture(ev.pointerId);
      el.classList.add("dragging");
    });
    el.addEventListener("pointermove", (ev) => {
      if (!start) return;
      onMove(ev.clientX - start.x, ev.clientY - start.y);
      start = { x: ev.clientX, y: ev.clientY };
    });
    const end = () => { if (start) { start = null; el.classList.remove("dragging"); if (onEnd) onEnd(); } };
    el.addEventListener("pointerup", end);
    el.addEventListener("pointercancel", end);
  };

  // ================================================================ pipeline story (both pages)
  $$("[data-story]").forEach((story) => {
    const stack = $("[data-stack]", story), layersEl = $("[data-layers]", story);
    const layers = $$(".layer", story), steps = $$(".step", story);
    const setStep = (n) => {
      stack.dataset.step = n;
      layers.forEach((l) => {
        const i = +l.dataset.layer;
        l.classList.toggle("built", i < n);
        l.classList.toggle("cur", i === n);
      });
      steps.forEach((s) => s.classList.toggle("on", +s.dataset.step === n));
    };
    setStep(1);
    const stepObs = new IntersectionObserver((entries) => entries.forEach((e) => {
      if (e.isIntersecting) setStep(+e.target.dataset.step);
    }), { rootMargin: "-40% 0px -45% 0px" });
    steps.forEach((s) => stepObs.observe(s));
    // clicking a step card jumps the stack to it too
    steps.forEach((s) => s.addEventListener("click", () => setStep(+s.dataset.step)));

    let dx = 0, dy = 0;
    draggable(stack, (mx, my) => {
      dx += mx * 0.35; dy = Math.max(-40, Math.min(30, dy - my * 0.25));
      layersEl.style.setProperty("--dx", dx.toFixed(1) + "deg");
      layersEl.style.setProperty("--dy", dy.toFixed(1) + "deg");
    });
    stack.addEventListener("dblclick", () => { dx = dy = 0; layersEl.style.setProperty("--dx", "0deg"); layersEl.style.setProperty("--dy", "0deg"); });
    const explode = $("[data-explode]", story);
    explode.addEventListener("click", () => {
      const on = !stack.classList.contains("exploded");
      stack.classList.toggle("exploded", on);
      explode.setAttribute("aria-pressed", String(on));
    });
  });

  // ================================================================ upload page
  const form = $("#upload");
  if (form) {
    const MAX_MB = 10;
    const OK_EXT = ["jpg", "jpeg", "png"];
    const drop = $("#drop"), input = $("#file"), preview = $("#preview"), thumb = $("#thumb");
    const hint = $("#hint"), btn = $("#go"), clear = $("#clear"), err = $("#client-error");
    let thumbUrl = null;

    const setError = (msg) => { err.textContent = msg || ""; err.hidden = !msg; };
    const reset = () => {
      input.value = "";
      if (thumbUrl) { URL.revokeObjectURL(thumbUrl); thumbUrl = null; }
      preview.classList.remove("show");
      drop.classList.remove("has-file");
      btn.disabled = true;
      hint.textContent = "Choose a photo to start.";
    };
    // Same rules as the server (which checks again): JPG/PNG, not empty, up to 10 MB.
    const check = (file) => {
      const ext = (file.name.split(".").pop() || "").toLowerCase();
      if (!OK_EXT.includes(ext)) return `'.${ext}' files are not supported. Please choose a JPG or PNG image.`;
      if (file.size === 0) return "That file is empty.";
      if (file.size > MAX_MB * 1024 * 1024) return `That file is larger than ${MAX_MB} MB. Please choose a smaller image.`;
      return "";
    };
    const show = (file) => {
      if (!file) { reset(); return; }
      const problem = check(file);
      if (problem) { reset(); setError(problem); return; }
      setError("");
      $("#fname").textContent = file.name;
      $("#fsize").textContent = (file.size / 1024 / 1024).toFixed(2) + " MB";
      if (thumbUrl) URL.revokeObjectURL(thumbUrl);
      thumbUrl = URL.createObjectURL(file);
      thumb.src = thumbUrl;
      preview.classList.remove("show"); void preview.offsetWidth; preview.classList.add("show");
      drop.classList.add("has-file");
      btn.disabled = false;
      hint.textContent = "Ready. Click Detect damage.";
    };
    const busy = () => {
      form.classList.add("busy");
      btn.disabled = true;
      btn.querySelector(".txt").textContent = "Analysing on CPU…";
      hint.textContent = "This usually takes 1–3 seconds.";
    };

    input.addEventListener("change", () => show(input.files[0]));
    clear.addEventListener("click", () => { reset(); setError(""); input.focus(); });
    ["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", (ev) => {
      const files = ev.dataTransfer.files;
      if (!files.length) return;
      input.files = files;
      show(files[0]);
    });
    form.addEventListener("submit", (ev) => {
      const file = input.files[0];
      const problem = file ? check(file) : "No file was selected. Please choose a JPG or PNG road photo.";
      if (problem) { ev.preventDefault(); setError(problem); return; }
      busy();
    });
    // one click on a sample photo: put it in the form and analyse it
    $$("[data-sample]").forEach((b) => b.addEventListener("click", async () => {
      b.classList.add("loading");
      try {
        const res = await fetch("/samples/" + encodeURIComponent(b.dataset.sample));
        if (!res.ok) throw new Error(res.statusText);
        const file = new File([await res.blob()], b.dataset.sample, { type: "image/jpeg" });
        const dt = new DataTransfer();
        dt.items.add(file);
        input.files = dt.files;
        show(file);
        form.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "center" });
        busy();
        form.submit();
      } catch (e) {
        setError("The sample photo could not be loaded. Please try again or upload your own.");
        b.classList.remove("loading");
      }
    }));
    // Coming back with the browser's Back button: undo the busy state, keep the chosen file.
    addEventListener("pageshow", () => {
      form.classList.remove("busy");
      btn.querySelector(".txt").textContent = "Detect damage";
      $$("[data-sample]").forEach((b) => b.classList.remove("loading"));
      if (input.files[0]) show(input.files[0]); else reset();
    });
    reset();
  }

  // ================================================================ slider (both pages)
  const slider = $("#threshold");
  const paint = () => {
    const min = +slider.min, max = +slider.max, v = +slider.value;
    slider.style.setProperty("--p", ((v - min) / (max - min)) * 100 + "%");
    $$("[data-thr]").forEach((el) => { el.textContent = v; });
  };
  if (slider) { paint(); slider.addEventListener("input", paint); }

  // ================================================================ result page
  const result = $("#result");
  if (!result || !slider) return;

  const stage = $("#stage");
  const boxes = $$(".box[data-score]");
  const rows = $$(".det li[data-score]");
  const finals = $$(".finals .fb[data-score]");
  const hidden = new Set();          // damage types switched off with the filter buttons
  let pinned = null;                 // index of a box/row the user clicked

  // ---- 3D view: each detection becomes a block standing on the photo, as tall as it is confident
  const terrain = $("[data-terrain]"), plane = $("[data-plane]");
  const prisms = [];
  if (terrain && plane) {
    const img = $("#photo");
    const build = () => {
      const W = img.naturalWidth, H = img.naturalHeight;
      boxes.slice().reverse().forEach((b, k) => {
        const [x1, y1, x2, y2] = b.dataset.box.split(",").map(Number);
        const p = document.createElement("div");
        p.className = "prism" + (b.classList.contains("weak") ? " weak" : "");
        p.dataset.score = b.dataset.score; p.dataset.class = b.dataset.class;
        p.style.cssText = `--c: var(--c${b.dataset.class}); left:${x1 / W * 100}%; top:${y1 / H * 100}%; width:${(x2 - x1) / W * 100}%; height:${(y2 - y1) / H * 100}%; --d:${0.2 + Math.min(k, 8) * 0.12}s`;
        p.innerHTML = '<i class="top"></i><i class="n"></i><i class="s"></i><i class="w"></i><i class="e"></i>';
        const label = document.createElement("b");
        label.textContent = b.dataset.label;
        p.appendChild(label);
        plane.appendChild(p);
        prisms.push(p);
      });
      size();
      apply();
    };
    const size = () => {
      const r = terrain.getBoundingClientRect();
      const ar = img.naturalWidth / img.naturalHeight || 1.5;
      const pw = Math.min(r.width * 0.62, 720, r.height * 0.95 * ar);
      plane.style.setProperty("--pw", pw + "px");
      prisms.forEach((p) => p.style.setProperty("--h", ((10 + (+p.dataset.score) * 1.2) * pw / 640).toFixed(1) + "px"));
    };
    let tx = 58, tz = -24, auto = !reduced, visible = false;
    const orbitBtn = $("[data-orbit]");
    orbitBtn.setAttribute("aria-pressed", String(auto));
    const setView = () => { plane.style.setProperty("--tx", tx + "deg"); plane.style.setProperty("--tz", tz + "deg"); };
    draggable(terrain, (mx, my) => {
      auto = false; orbitBtn.setAttribute("aria-pressed", "false");
      tz += mx * 0.4; tx = Math.max(10, Math.min(80, tx - my * 0.3)); setView();
    });
    orbitBtn.addEventListener("click", () => { auto = !auto; orbitBtn.setAttribute("aria-pressed", String(auto)); if (auto) spin(); });
    $("[data-view-reset]").addEventListener("click", () => { tx = 58; tz = -24; setView(); });
    new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible) spin(); }).observe(terrain);
    let spinning = false;
    const spin = () => {
      if (spinning) return;
      spinning = true;
      const step = () => {
        if (!auto || !visible || terrain.classList.contains("dragging")) { spinning = false; return; }
        tz += 0.12; setView();
        requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    };
    addEventListener("resize", size);
    // built after the rest of this script has run (apply() and its helpers are defined below)
    if (img.complete) queueMicrotask(build); else img.addEventListener("load", build, { once: true });
  }

  const replay = (el, on, cls) => {  // toggling display replays the entry animation
    if (el.classList.contains(cls) === on) { el.style.animationDelay = "0s"; el.classList.toggle(cls, !on); }
  };

  function apply() {
    const t = +slider.value;
    let shown = 0, visible = 0;
    const perClass = {};
    boxes.forEach((box) => {
      const passes = +box.dataset.score >= t;
      const typeOn = !hidden.has(box.dataset.class);
      if (passes) { shown += 1; perClass[box.dataset.class] = (perClass[box.dataset.class] || 0) + 1; }
      if (passes && typeOn) visible += 1;
      replay(box, passes, "off");
      box.classList.toggle("filtered", !typeOn);
    });
    rows.forEach((li) => {
      replay(li, +li.dataset.score >= t, "off");
      li.classList.toggle("filtered", hidden.has(li.dataset.class));
    });
    [...finals, ...prisms].forEach((el) => {
      el.classList.toggle("off", +el.dataset.score < t);
      el.classList.toggle("filtered", hidden.has(el.dataset.class));
    });
    // Label only the 3 strongest visible boxes and blocks (the rest on hover, or all with the switch).
    const byScore = (list) => list.filter((b) => !b.classList.contains("off") && !b.classList.contains("filtered"))
      .sort((a, b) => b.dataset.score - a.dataset.score);
    byScore(boxes).forEach((box, rank) => box.classList.toggle("quiet", rank >= 3));
    byScore(prisms).forEach((p, rank) => p.classList.toggle("quiet", rank >= 3));
    const tEmpty = $(".t-empty");
    if (tEmpty) tEmpty.hidden = visible > 0;

    // The verdict and per-type counts follow the threshold; "Showing" also follows the filters.
    $$("[data-count]").forEach((el) => { el.textContent = shown; });
    $$("[data-plural]").forEach((el) => { el.textContent = shown === 1 ? "" : "s"; });
    $$("[data-visible]").forEach((el) => { el.textContent = visible; });
    $$(".lg b[data-class]").forEach((el) => {
      const n = perClass[el.dataset.class] || 0;
      el.textContent = n;
      el.parentElement.classList.toggle("zero", !n);
    });
    $(".verdict").dataset.state = shown ? "found" : "none";

    const empty = $(".empty");
    empty.hidden = visible > 0;
    if (!visible) {
      $("[data-empty-text]", empty).textContent = shown
        ? `All ${shown} region${shown === 1 ? " is" : "s are"} of hidden damage types. Turn a type back on above.`
        : `No region reached ${t}% confidence.` + (boxes.length ? " Move the slider left to see weaker candidates." : "");
    }
    $$("[data-again]").forEach((a) => {             // "new photo" links keep the chosen threshold
      const u = new URL(a.getAttribute("href"), location.href);
      u.searchParams.set("threshold", t);
      a.setAttribute("href", u.pathname + u.search + u.hash);
    });
    if (pinned !== null) {                     // a pinned box that is now hidden is unpinned
      const b = boxes.find((x) => x.dataset.i === pinned);
      if (!b || b.classList.contains("off") || b.classList.contains("filtered")) pin(null);
    }
  }

  // ---- pin (click) and hover highlighting between boxes and rows
  const byIndex = (i) => $$(`[data-i="${i}"]`);
  function pin(i) {
    $$(".pinned").forEach((el) => el.classList.remove("pinned"));
    pinned = i === pinned ? null : i;
    if (pinned !== null) byIndex(pinned).forEach((el) => el.classList.add("pinned"));
    stage.classList.toggle("has-pin", pinned !== null);
  }
  const scrollRowIntoList = (i) => {           // scrolls the list only, never the page
    const row = $(`.det li[data-i="${i}"]`);
    if (!row) return;
    const list = row.parentElement;
    if (row.offsetTop < list.scrollTop || row.offsetTop + row.offsetHeight > list.scrollTop + list.clientHeight) {
      list.scrollTo({ top: row.offsetTop - list.clientHeight / 3, behavior: "smooth" });
    }
  };
  [...boxes, ...rows].forEach((el) => {
    el.addEventListener("mouseenter", () => {
      byIndex(el.dataset.i).forEach((x) => x.classList.add("hot"));
      if (el.classList.contains("box")) scrollRowIntoList(el.dataset.i);
    });
    el.addEventListener("mouseleave", () => byIndex(el.dataset.i).forEach((x) => x.classList.remove("hot")));
    el.addEventListener("click", () => { pin(el.dataset.i); if (el.classList.contains("box")) scrollRowIntoList(el.dataset.i); });
  });
  rows.forEach((li) => li.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); pin(li.dataset.i); }
  }));
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && pinned !== null) pin(pinned); });

  // ---- toolbar
  $(".toolbar").hidden = false;
  $$(".lg[data-filter]").forEach((btn) => btn.addEventListener("click", () => {
    const id = btn.dataset.filter;
    const on = hidden.has(id);
    if (on) hidden.delete(id); else hidden.add(id);
    btn.setAttribute("aria-pressed", String(on));
    apply();
  }));
  $("[data-reset]").addEventListener("click", () => {
    slider.value = result.dataset.default;
    hidden.clear();
    $$(".lg[data-filter]").forEach((b) => b.setAttribute("aria-pressed", "true"));
    paint(); apply();
  });
  $("#all-labels").addEventListener("change", (ev) => stage.classList.toggle("all-labels", ev.target.checked));

  // Download the photo with the boxes that are currently visible, at full resolution.
  $("[data-download]").addEventListener("click", () => {
    const img = $("#photo");
    const W = img.naturalWidth, H = img.naturalHeight;
    const canvas = document.createElement("canvas");
    canvas.width = W; canvas.height = H;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0);
    const root = getComputedStyle(document.documentElement);
    const lw = Math.max(2, Math.round(W / 320));
    const fs = Math.max(12, Math.round(W / 55));
    ctx.font = `700 ${fs}px "Segoe UI", system-ui, sans-serif`;
    ctx.textBaseline = "top";
    boxes.filter((b) => !b.classList.contains("off") && !b.classList.contains("filtered"))
      .sort((a, b) => a.dataset.score - b.dataset.score)            // strongest drawn last, on top
      .forEach((b) => {
        const [x1, y1, x2, y2] = b.dataset.box.split(",").map(Number);
        const colour = root.getPropertyValue("--c" + b.dataset.class).trim();
        ctx.setLineDash(b.classList.contains("weak") ? [lw * 4, lw * 3] : []);
        ctx.lineWidth = lw; ctx.strokeStyle = colour;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.setLineDash([]);
        const text = b.dataset.label, pad = Math.round(fs * 0.3);
        const tw = ctx.measureText(text).width + pad * 2, th = fs + pad * 2;
        const ty = y1 - th >= 0 ? y1 - th : y1;
        ctx.fillStyle = colour; ctx.fillRect(x1, ty, tw, th);
        ctx.fillStyle = "#0b0f17"; ctx.fillText(text, x1 + pad, ty + pad);
      });
    canvas.toBlob((blob) => {
      const a = document.createElement("a");
      const base = (result.dataset.filename || "photo").replace(/\.[^.]+$/, "");
      a.href = URL.createObjectURL(blob);
      a.download = `${base}_detections_${slider.value}pct.png`;
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    }, "image/png");
  });

  slider.addEventListener("input", apply);
  apply();

  // Fill the confidence bars once the rows have slid in (only the first rows are staggered).
  rows.forEach((li, i) => {
    const b = $(".bar span", li);
    setTimeout(() => { b.style.width = b.dataset.w + "%"; }, 450 + Math.min(i, 10) * 90);
  });
})();
