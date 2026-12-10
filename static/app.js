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

  // Result page: fill confidence bars, link boxes and list rows on hover.
  document.querySelectorAll(".det .bar span").forEach((bar, i) => {
    setTimeout(() => { bar.style.width = bar.dataset.w + "%"; }, 450 + i * 90);
  });
  const link = (i, on) => document.querySelectorAll(`[data-i="${i}"]`).forEach((el) => el.classList.toggle("hot", on));
  document.querySelectorAll("[data-i]").forEach((el) => {
    el.addEventListener("mouseenter", () => link(el.dataset.i, true));
    el.addEventListener("mouseleave", () => link(el.dataset.i, false));
  });
})();
