// Progressive enhancements. The app works without JavaScript (the server validates
// everything and renders each page for the chosen threshold); this adds the live widgets.
(function () {
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

  // ---------------------------------------------------------------- upload page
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
      form.classList.add("busy");
      btn.disabled = true;
      btn.querySelector(".txt").textContent = "Analysing on CPU…";
      hint.textContent = "This usually takes 1–3 seconds.";
    });
    // Coming back with the browser's Back button: undo the busy state, keep the chosen file.
    window.addEventListener("pageshow", () => {
      form.classList.remove("busy");
      btn.querySelector(".txt").textContent = "Detect damage";
      if (input.files[0]) show(input.files[0]); else reset();
    });
    reset();
  }

  // ---------------------------------------------------------------- slider (both pages)
  const slider = $("#threshold");
  const paint = () => {
    const min = +slider.min, max = +slider.max, v = +slider.value;
    slider.style.setProperty("--p", ((v - min) / (max - min)) * 100 + "%");
    $$("[data-thr]").forEach((el) => { el.textContent = v; });
  };
  if (slider) { paint(); slider.addEventListener("input", paint); }

  // ---------------------------------------------------------------- result page
  const result = $("#result");
  if (!result || !slider) return;

  const stage = $("#stage");
  const boxes = $$(".box[data-score]");
  const rows = $$(".det li[data-score]");
  const hidden = new Set();          // damage types switched off with the filter buttons
  let pinned = null;                 // index of a box/row the user clicked

  const replay = (el, on, cls) => {  // toggling display replays the entry animation
    if (el.classList.contains(cls) === on) { el.style.animationDelay = "0s"; el.classList.toggle(cls, !on); }
  };

  const apply = () => {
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

    // Label only the 3 strongest visible boxes (the rest on hover, or all with the switch).
    boxes.filter((b) => !b.classList.contains("off") && !b.classList.contains("filtered"))
      .sort((a, b) => b.dataset.score - a.dataset.score)
      .forEach((box, rank) => box.classList.toggle("quiet", rank >= 3));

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
    const again = $("[data-again]");
    if (again) again.href = "/?threshold=" + t;
    if (pinned !== null) {                     // a pinned box that is now hidden is unpinned
      const b = boxes.find((x) => x.dataset.i === pinned);
      if (!b || b.classList.contains("off") || b.classList.contains("filtered")) pin(null);
    }
  };

  // ---- pin (click) and hover highlighting between boxes and rows
  const byIndex = (i) => $$(`[data-i="${i}"]`);
  const pin = (i) => {
    $$(".pinned").forEach((el) => el.classList.remove("pinned"));
    pinned = i === pinned ? null : i;
    if (pinned !== null) byIndex(pinned).forEach((el) => el.classList.add("pinned"));
    stage.classList.toggle("has-pin", pinned !== null);
  };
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
    const bar = $(".bar span", li);
    setTimeout(() => { bar.style.width = bar.dataset.w + "%"; }, 450 + Math.min(i, 10) * 90);
  });
})();
