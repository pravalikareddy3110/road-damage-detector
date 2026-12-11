// Small progressive enhancements. The app works without JavaScript; this only adds
// drag-and-drop, a preview, a loading state and the result animations.
(function () {
  const form = document.getElementById("upload");
  if (form) {
    const drop = document.getElementById("drop");
    const input = document.getElementById("file");
    const preview = document.getElementById("preview");
    const thumb = document.getElementById("thumb");
    const hint = document.getElementById("hint");
    const btn = document.getElementById("go");

    const show = (file) => {
      if (!file) return;
      document.getElementById("fname").textContent = file.name;
      document.getElementById("fsize").textContent = (file.size / 1024 / 1024).toFixed(2) + " MB";
      if (file.type.startsWith("image/")) {
        thumb.src = URL.createObjectURL(file);
        thumb.style.display = "";
      } else {
        thumb.style.display = "none";
      }
      preview.classList.remove("show"); void preview.offsetWidth; preview.classList.add("show");
      hint.textContent = "Ready. Click Detect damage.";
    };

    input.addEventListener("change", () => show(input.files[0]));
    ["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", (ev) => {
      if (ev.dataTransfer.files.length) { input.files = ev.dataTransfer.files; show(input.files[0]); }
    });

    form.addEventListener("submit", () => {
      // The server checks the file; this only shows that work is happening.
      form.classList.add("busy");
      btn.setAttribute("disabled", "");
      btn.querySelector(".txt").textContent = "Analysing on CPU…";
      hint.textContent = "This usually takes 1–3 seconds.";
    });
    window.addEventListener("pageshow", () => {           // back button: reset the button
      form.classList.remove("busy"); btn.removeAttribute("disabled");
      btn.querySelector(".txt").textContent = "Detect damage";
    });
  }

  // Confidence slider (upload and result pages): fill the track up to the thumb and
  // show the value. On the result page it also re-filters the boxes live.
  const slider = document.getElementById("threshold");
  const paint = () => {
    const min = +slider.min, max = +slider.max, v = +slider.value;
    slider.style.setProperty("--p", ((v - min) / (max - min)) * 100 + "%");
    document.querySelectorAll("[data-thr]").forEach((el) => { el.textContent = v; });
  };
  const result = document.getElementById("result");

  const applyThreshold = () => {
    const t = +slider.value;
    let shown = 0;
    const perClass = {};
    document.querySelectorAll(".box[data-score]").forEach((box) => {
      const on = +box.dataset.score >= t;
      if (on) { shown += 1; perClass[box.dataset.class] = (perClass[box.dataset.class] || 0) + 1; }
      if (box.classList.contains("off") === on) {     // state changed: replay the entry animation
        box.style.animationDelay = "0s";
        box.classList.toggle("off", !on);
      }
    });
    document.querySelectorAll(".det li[data-score]").forEach((li) => {
      const on = +li.dataset.score >= t;
      if (li.classList.contains("off") === on) { li.style.animationDelay = "0s"; li.classList.toggle("off", !on); }
    });
    // Keep the photo readable: label only the 3 strongest visible boxes (others on hover).
    const visible = [...document.querySelectorAll(".box[data-score]:not(.off)")].sort((a, b) => b.dataset.score - a.dataset.score);
    visible.forEach((box, rank) => box.classList.toggle("quiet", rank >= 3));
    document.querySelectorAll("[data-count]").forEach((el) => { el.textContent = shown; });
    document.querySelectorAll("[data-plural]").forEach((el) => { el.textContent = shown === 1 ? "" : "s"; });
    document.querySelectorAll("[data-class]").forEach((el) => {
      if (el.tagName === "B") {
        el.textContent = perClass[el.dataset.class] || 0;
        el.parentElement.classList.toggle("zero", !perClass[el.dataset.class]);
      }
    });
    document.querySelector(".verdict").dataset.state = shown ? "found" : "none";
    document.querySelector(".empty").hidden = shown > 0;
    const again = document.querySelector("[data-again]");
    if (again) again.href = "/?threshold=" + t;
  };

  if (slider) {
    paint();
    slider.addEventListener("input", () => { paint(); if (result) applyThreshold(); });
    if (result) applyThreshold();
  }

  // Result page: fill confidence bars, link boxes and list rows on hover.
  document.querySelectorAll(".det .bar span").forEach((bar, i) => {
    setTimeout(() => { bar.style.width = bar.dataset.w + "%"; }, 450 + Math.min(i, 10) * 90);  // stagger only the first rows
  });
  const link = (i, on) => document.querySelectorAll(`[data-i="${i}"]`).forEach((el) => el.classList.toggle("hot", on));
  document.querySelectorAll("[data-i]").forEach((el) => {
    el.addEventListener("mouseenter", () => {
      link(el.dataset.i, true);
      if (el.classList.contains("box")) {             // bring the matching row into view in the list
        const row = document.querySelector(`.det li[data-i="${el.dataset.i}"]`);
        const list = row && row.parentElement;
        if (row && (row.offsetTop < list.scrollTop || row.offsetTop + row.offsetHeight > list.scrollTop + list.clientHeight)) {
          list.scrollTo({ top: row.offsetTop - list.clientHeight / 3, behavior: "smooth" });  // scrolls the list only, not the page
        }
      }
    });
    el.addEventListener("mouseleave", () => link(el.dataset.i, false));
  });
})();
