/* Shared page behaviour: theme toggle, figure gallery with lightbox. */
(function () {
  "use strict";
  const root = document.documentElement;
  const btn = document.createElement("button");
  btn.className = "theme-toggle";
  const label = () => (btn.textContent = (root.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark" ? "light mode" : "dark mode");
  btn.addEventListener("click", () => {
    const cur = root.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    root.dataset.theme = cur === "dark" ? "light" : "dark";
    label();
  });
  document.addEventListener("DOMContentLoaded", () => { document.body.appendChild(btn); label(); });

  window.gallery = function (container, dir, items, captions) {
    container.replaceChildren();
    const lb = document.createElement("div");
    lb.className = "lightbox";
    const big = document.createElement("img");
    lb.appendChild(big);
    lb.addEventListener("click", () => (lb.style.display = "none"));
    document.body.appendChild(lb);
    for (const stem of items) {
      const f = document.createElement("figure");
      const img = document.createElement("img");
      img.loading = "lazy";
      img.src = `${dir}/${stem}.png`;
      img.alt = captions[stem] || stem;
      img.addEventListener("click", () => { big.src = img.src; lb.style.display = "flex"; });
      const cap = document.createElement("figcaption");
      const b = document.createElement("strong");
      b.textContent = stem.split("_")[0] + " ";
      cap.appendChild(b);
      cap.appendChild(document.createTextNode(captions[stem] || stem.replace(/_/g, " ")));
      f.appendChild(img);
      f.appendChild(cap);
      container.appendChild(f);
    }
  };
})();
