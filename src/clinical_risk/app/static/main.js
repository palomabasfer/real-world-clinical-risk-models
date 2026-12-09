/* App shell: data loading, routing and theme. */
"use strict";

const App = { meta: null, results: {}, schema: null };

const ROUTES = {
  overview: { title: "Results", render: renderOverview },
  fairness: { title: "Fairness", render: renderFairness },
  stay: { title: "Score a stay", render: renderStay },
  survival: { title: "Survival", render: renderSurvival },
  method: { title: "Method", render: renderMethod },
};

function route() {
  const name = (location.hash.replace(/^#\/?/, "") || "overview").split("?")[0];
  const id = ROUTES[name] ? name : "overview", entry = ROUTES[id];
  hideTip();
  document.querySelectorAll("#tabs a").forEach((a) => a.classList.toggle("active", a.dataset.route === id));
  document.title = `${entry.title} · RiskLens`;
  const view = h("div", { class: "view" });
  $("#view").replaceChildren(view);
  entry.render(view);
  window.scrollTo({ top: 0 });
}

function initTheme() {
  const saved = localStorage.getItem("risklens-theme");
  document.documentElement.dataset.theme = saved || (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
  $("#theme").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("risklens-theme", next);
    route();
  });
}

async function boot() {
  initTheme();
  $("#view").replaceChildren(loading("Loading results"));
  try {
    const [meta, results] = await Promise.all([api("/api/meta"), api("/api/results")]);
    App.meta = meta; App.results = results;
    $("#repo").href = meta.repository;
  } catch (error) {
    $("#view").replaceChildren(h("div", { class: "loading-screen err" }, `Could not load the app data: ${error.message}`));
    return;
  }
  window.addEventListener("hashchange", route);
  route();
}

/* The models are fitted on first use; the first call can take a few seconds. */
async function schema() {
  if (!App.schema) App.schema = await api("/api/schema");
  return App.schema;
}

const hex = (name) => cssVar("--" + name);
const sectionHead = (title, text) => h("div", { class: "section-head" }, h("div", {}, h("h2", {}, title), h("p", {}, text)));
const noResults = () => h("div", { class: "card" }, h("h2", {}, "No results yet"), h("p", { class: "muted" }, "Run the experiments and build the report:"), h("pre", {}, "make data benchmark report"));

boot();
