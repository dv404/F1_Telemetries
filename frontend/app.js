import { plot, track } from "./plot.js";
const $ = (id) => document.getElementById(id);
const esc = (value) =>
  String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
const pct = (x) => (100 * x).toFixed(1) + "%";
const fixed = (x) => Number(x).toFixed(1);
const pad = (x) => String(x).padStart(2, "0");
const fmt = (date) =>
  new Date(date + "T12:00:00Z").toLocaleDateString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
    timeZone: "UTC",
  });
const lap = (x) =>
  Math.floor(x / 60) + ":" + (x % 60).toFixed(3).padStart(6, "0");
const colors = {
  ferrari: "#ff565a",
  red_bull: "#5591ff",
  mercedes: "#53e3cd",
  mclaren: "#ff9539",
  alpine: "#f09bce",
  rb: "#97aaff",
  haas: "#ddd",
  williams: "#46bcff",
  aston_martin: "#30af8f",
  cadillac: "#bbb4a0",
  audi: "#e95f44",
};
const color = (d) => colors[d.team] || "#c2fa52";
const name = (d) =>
  `<span class="name" style="--c:${color(d)}">${esc(d.name)}</span>`;
const stat = (k, v) => `<div><div class="eyebrow">${k}</div><b>${v}</b></div>`;
const option = (k, v) => `<option value="${esc(k)}">${esc(v)}</option>`;
const tabs = (id, items) =>
  `<div class="tabs" id="${id}">${items.map((v, i) => `<button class="${i ? "" : "on"}">${v}</button>`).join("")}</div>`;
function toggle(id, callback) {
  const group = $(id);
  for (const btn of group.children)
    btn.onclick = () => {
      group.querySelector(".on").classList.remove("on");
      btn.classList.add("on");
      callback(btn.textContent);
    };
}
const table = (headers, rows) =>
  `<div class="table"><table><thead><tr>${headers.map((x) => `<th>${x}</th>`).join("")}</tr></thead><tbody>${rows.map((row) => `<tr>${row.map((v) => `<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
let data,
  view,
  sessionKey,
  revision = 0,
  plotVersion = 0,
  redraw = () => {};
async function request(url, body) {
  const r = await fetch(
    url,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  const json = await r.json();
  if (!r.ok)
    throw Error(
      typeof json.detail === "string" ? json.detail : "Check the input values.",
    );
  return json;
}
function error(e) {
  $("message").textContent = e.message;
}
function board(type) {
  $("pick")
    ?.parentElement.querySelector("h2")
    ?.replaceChildren(type === "Pole" ? "Pole probability" : "Win probability");
  const key = type === "Pole" ? "pole" : "win";
  const list = data.forecast
    ? [...data.forecast.rows].sort((a, b) => b[key] - a[key])
    : data.results;
  $("leaders").innerHTML = list
    .slice(0, 5)
    .map(
      (d, i) =>
        `<div class="leader"><span class="rank">${pad(i + 1)}</span><div>${name(d)} <small> &nbsp; ${esc(d.constructor)}</small><div class="meter"><i style="--c:${color(d)};width:${100 * (data.forecast ? d[key] / list[0][key] : d.points / 25)}%"></i></div></div><strong>${data.forecast ? pct(d[key]) : d.points + " pts"}</strong></div>`,
    )
    .join("");
}
function news(type) {
  $("news").innerHTML =
    data.news
      .filter((x) => x.source === type)
      .slice(0, 5)
      .map(
        (x) =>
          `<a class="news" href="${esc(x.url)}" target="_blank" rel="noopener noreferrer">${esc(x.title)} <span>↗</span></a>`,
      )
      .join("") || "<p>Use Refresh to check for updates.</p>";
}
function dashboard() {
  const { event: e, layout, forecast: f, weather: w } = data;
  const next = e.round === data.completed + 1;
  $("page").innerHTML = `<div id="live"></div><div class="grid">
 <section class="card hero">
 <div><div class="row"><span class="pill">${f ? (next ? "Up next" : "Upcoming") : "Completed"} &nbsp; / &nbsp; Round ${pad(e.round)}</span><span class="eyebrow">${e.sprint ? "Sprint weekend" : "Race weekend"}</span></div>
 <h2>${esc(e.name)} <br>Grand Prix</h2><p>${esc(data.track.name)}<br>${fmt(e.date)}</p></div>
 <canvas id="map" aria-label="${esc(e.name)} circuit map"></canvas>
 <div class="stats">${stat("Location", esc(data.track.location))}${stat("Circuit length", layout ? (layout.meters / 1000).toFixed(3) + " km" : "—")}${stat("Rain", w ? w.rain + "% max" : "Pending")}${stat("Air high", w ? w.temp + "°C" : "—")}</div></section>
 <section class="card"><div class="row"><h2>${f ? "Win probability" : "Classification"}</h2>${f ? tabs("pick", ["Race", "Pole"]) : ""}</div>
 <div id="leaders"></div><div class="row end"><small>${f ? "5,000 simulations" : "Recorded results"}</small><a class="link" href="#forecast">Full field ↗</a></div></section>
 <section class="card"><div class="row"><h2>Session telemetry</h2><a class="link" href="#telemetry">Compare drivers ↗</a></div><div id="traces"></div></section>
 <section class="card"><div class="row"><h2>Paddock updates</h2>${tabs("bulletins", ["F1", "FIA"])}</div><div id="news"></div></section>
 </div>`;
  board("Race");
  if (f) toggle("pick", board);
  news("F1");
  toggle("bulletins", news);
  track(layout?.path);
  redraw = () => track(layout?.path);
  live();
  loadSession(data.sessions[0]?.key, true);
}
async function live() {
  if (!$("live")) return;
  try {
    const s = await request("/api/live");
    if (!$("live")) return;
    if (!s.updated) {
      $("live").replaceChildren();
      return;
    }
    const drivers = Object.entries(s.drivers || {})
      .filter(([, d]) => Number(d.Position) > 0)
      .sort((a, b) => a[1].Position - b[1].Position);
    $("live").innerHTML =
      `<section class="card" style="margin-bottom:18px"><div class="row"><span class="pill">Live timing</span><h2>${esc(s.meeting)} · ${esc(s.session)}</h2><span>Lap ${esc(s.lap || "—")} / ${esc(s.total || "—")} · ${esc(s.flag)} · Track ${esc(s.temp || "—")}°C</span></div>
 <div class="legend">${drivers.map(([n, d]) => `<span>${esc(d.Position)} <b>${esc(d.Tla || n)}</b> ${esc(d.Retired ? "OUT" : d.InPit ? "PIT" : d.GapToLeader)}</span>`).join("")}</div></section>`;
  } catch {
    $("live")?.replaceChildren();
  }
}
setInterval(() => {
  if (!document.hidden) live();
}, 5000);
function telemetry() {
  $("page").innerHTML =
    `<div class="card"><div class="row"><h2>Recorded sessions</h2><select id="session" aria-label="Recorded session">${data.sessions.map((s) => option(s.key, s.year + " · " + s.location + " · " + s.kind)).join("")}</select></div><div id="traces"></div></div>`;
  $("session").value = sessionKey || data.sessions[0]?.key;
  $("session").onchange = () => {
    sessionKey = Number($("session").value);
    loadSession(sessionKey, false);
  };
  loadSession(Number($("session").value), false);
}
async function loadSession(key, mini) {
  const el = $("traces");
  if (!key) {
    el.innerHTML =
      "<p>No archived sessions yet. Use Refresh to load the latest available session.</p>";
    return;
  }
  const token = ++plotVersion;
  el.textContent = "Loading session…";
  try {
    const s = await request("/api/session/" + key);
    if (token !== plotVersion) return;
    const drivers = s.drivers;
    const options = drivers
      .map((d, i) => option(i, d.code + " · " + d.name))
      .join("");
    const channels = ["Speed", "Throttle", "Brake", "Gear", "RPM"];
    const units = ["km/h", "%", "%", "gear", "rpm"];
    const w = s.weather;
    el.innerHTML = `<p>${esc(s.location)} · ${esc(s.kind)} · ${fmt(s.start.slice(0, 10))} &nbsp; / &nbsp; OpenF1 archive</p>
 ${mini ? "" : `<div class="actions"><label>Driver A<select id="first">${options}</select></label><label>Driver B<select id="second">${options}</select></label><label>Channel<select id="channel">${channels.map((c, i) => option(i, c)).join("")}</select></label></div>`}
 <div id="graph"></div>
 ${
   mini
     ? ""
     : `<div class="stats">${stat("Track", esc(w.track_temperature ?? "—") + "°C")}${stat("Air", esc(w.air_temperature ?? "—") + "°C")}${stat("Humidity", esc(w.humidity ?? "—") + "%")}${stat("Wind", esc(w.wind_speed ?? "—") + " m/s")}</div>
 <div class="end"><h2>Lap & pit data</h2>${table(
   [
     "Driver",
     "Best lap",
     "Lap",
     "S1",
     "S2",
     "S3",
     "Clean median",
     "Tire stints · laps",
     "Pit lane / stop (s)",
   ],
   drivers.map((d) => [
     esc(d.code),
     lap(d.best),
     d.lap,
     ...d.sectors.map((t) => t ?? "—"),
     lap(d.pace),
     `<div class="chips">${d.stints.map(([c, a, b]) => `<span class="stint" style="background:${{ HARD: "#efefef", MEDIUM: "#ffdc46", SOFT: "#ff6666", INTERMEDIATE: "#77e185", WET: "#70afff" }[c] || "#aaa"}">${esc(c?.[0])} ${a}–${b}</span>`).join("")}</div>`,
     d.pits
       .map(([l, t, v]) => "L" + l + " · " + (t ?? "—") + " / " + (v ?? "—"))
       .join(" · ") || "—",
   ]),
 )}</div>
 <div class="end"><h2>Race control</h2>${s.flags.map((x) => `<p>${esc(x)}</p>`).join("") || "<p>No messages</p>"}</div>`
 }`;
    let drawId = 0;
    async function draw() {
      const current = ++drawId;
      const selection = mini
        ? drivers.slice(0, 2)
        : [drivers[$("first").value], drivers[$("second").value]];
      const channel = mini ? 0 : Number($("channel").value);
      $("graph").innerHTML = "<p>Loading fastest laps…</p>";
      try {
        const traces = await Promise.all(
          selection.map((d) => request("/api/trace/" + key + "/" + d.number)),
        );
        if (token !== plotVersion || current !== drawId) return;
        $("graph").innerHTML =
          `<div class="legend">${selection.map((d, i) => `<span><i class="dot" style="background:${i ? "#79caff" : "#c2fa52"}"></i>${esc(d.code)} &nbsp;${lap(d.best)}</span>`).join("")}<small>${channels[channel]} · ${units[channel]}</small></div><canvas id="lines" class="chart" aria-label="Fastest laps by elapsed seconds"></canvas><div class="readout"></div>`;
        redraw = () => {
          if (mini) track(data.layout?.path);
          if ($("lines")) plot($("lines"), traces, channel + 1, units[channel]);
        };
        redraw();
      } catch (e) {
        if (current === drawId && token === plotVersion)
          $("graph").textContent = e.message;
      }
    }
    if (!mini) {
      $("second").value = "1";
      for (const id of ["first", "second", "channel"]) $(id).onchange = draw;
    }
    await draw();
  } catch (e) {
    el.textContent = e.message;
  }
}

function predictions() {
  const f = data.forecast;
  if (!f) {
    $("page").innerHTML =
      `<section class="card"><h2>Final classification</h2>${table(
        ["Pos", "Driver", "Team", "Grid", "Weekend points"],
        data.results.map((d) => [
          d.finish,
          name(d),
          esc(d.constructor),
          d.grid || "Pit",
          d.points,
        ]),
      )}</section>`;
    return;
  }
  $("page").innerHTML =
    `<div class="stack"><div id="output" class="stack"></div><details class="card" id="whatif"><summary>Optional what-if simulation</summary><p>Changes apply to this race only.</p>
 <form class="actions" id="simulate">
 <label>Rain chance (%)<input type="number" id="rain" min="0" max="100" value="${f.rain}" required></label>
 <label>Driver<select id="driver">${f.rows.map((d) => option(d.id, d.name + " · " + d.constructor)).join("")}</select></label>
 <label>Grid drop<input type="number" id="penalty" min="0" max="26" value="0" required></label>
 <label>Safety car chance, dry (%)<input type="number" id="caution" min="0" max="100" value="30" required></label>
 <label>Stops<select id="stops">${["Auto", "One", "Two", "Three"].map((s, i) => option(i, s)).join("")}</select></label>
 <label>Team pace gain (rating)<input type="number" id="gain" min="-1" max="1" step="0.05" value="0" required></label>
 <label>Entry<select id="exclude">${option(0, "Racing") + option(1, "Suspended")}</select></label>
 <button class="primary">Simulate</button><button type="reset">Reset</button></form>
 <p>${data.weather ? "Open-Meteo daily rain maximum." : "Rain is a scenario assumption."} ${f.practice ? "Practice included." : "No practice data yet."} ${f.reference ? "Pit reference · " + f.reference : "Default pit assumptions."} ${f.decision ? esc(f.decision) : ""}</p></details></div>`;
  showForecast(f, false);
  $("simulate").onreset = () => showForecast(f, false);
  $("simulate").onsubmit = async (e) => {
    e.preventDefault();
    const d = f.rows.find((x) => x.id === $("driver").value);
    const settings = {
      rain: +$("rain").value,
      caution: +$("caution").value,
      driver: d.id,
      team: d.team,
      penalty: +$("penalty").value,
      gain: +$("gain").value,
      stops: +$("stops").value,
      exclude: $("exclude").value === "1",
    };
    try {
      const result = await request(
        "/api/scenario/" + data.event.round,
        settings,
      );
      if ($("output") && data.forecast === f) {
        showForecast(result, true);
        $("output").scrollIntoView({ behavior: "smooth" });
      }
    } catch (e) {
      error(e);
    }
  };
}
function showForecast(f, custom) {
  const most = (key) => [...f.rows].sort((a, b) => b[key] - a[key])[0];
  const q = most("pole"),
    r = most("win");
  $("output").innerHTML =
    `<section class="card"><div class="row"><h2>${custom ? "Scenario" : "Automatic forecast"} · ${esc(data.event.name)}</h2><small>5,000 simulations · ${esc(f.gridSource)}</small></div>
 <div class="stats">${stat("Race pick", name(r) + " &nbsp; " + pct(r.win))}${f.qualifying.length ? stat("Qualifying P1", esc(f.qualifying[0])) : stat("Pole forecast", name(q) + " &nbsp; " + pct(q.pole))}${stat("Pit lane", f.loss + " s")}${stat(data.weather && !custom ? "Daily rain risk" : "Rain assumption", f.rain + "%")}</div>
 <p class="end">Results through ${fmt(data.through)} · ${f.practice ? "Practice included" : "Awaiting practice"}${f.sprintUsed ? " · Sprint included" : ""} · ${f.reference ? "Pit data from " + f.reference : "Estimated pit time"}${f.decision ? " · " + esc(f.decision) : ""}</p></section>
 <section class="card"><div class="row"><h2>Projected field</h2>${tabs("sort", ["Win", "Pole", "Finish", "Pace"])}</div><div id="standings"></div></section>`;
  function order(type) {
    const arr = [...f.rows].sort((a, b) =>
      type === "Finish"
        ? a.finish - b.finish
        : b[type === "Pace" ? "race" : type.toLowerCase()] -
          a[type === "Pace" ? "race" : type.toLowerCase()],
    );
    if (type === "Pace") {
      $("standings").innerHTML =
        "<p>Relative ratings · higher is faster. Uncertainty is the estimated spread of strength.</p>" +
        table(
          [
            "#",
            "Driver",
            "Driver rating",
            "Car",
            "Circuit fit",
            "Qualifying",
            "Race",
            "Uncertainty",
            "Season starts",
          ],
          arr.map((x, i) => [
            i + 1,
            name(x),
            ...[x.driver, x.car, x.fit, x.quali, x.race, x.uncertainty].map(
              (v) => v.toFixed(2),
            ),
            x.starts,
          ]),
        );
    } else {
      $("standings").innerHTML = table(
        [
          "#",
          "Driver",
          "Team",
          "Win",
          "Pole",
          "Avg grid",
          "Podium",
          "Avg finish",
          "GP pts",
          "Sprint pts",
          "Stops",
          "Setback risk",
        ],
        arr.map((x, i) => [
          i + 1,
          name(x),
          esc(x.constructor),
          `<b class="accent">${pct(x.win)}</b>`,
          pct(x.pole),
          fixed(x.grid),
          pct(x.podium),
          fixed(x.finish),
          fixed(x.points),
          fixed(x.sprint),
          fixed(x.stops),
          pct(x.incident),
        ]),
      );
    }
  }
  toggle("sort", order);
  order("Win");
}
function season() {
  const s = data.season;
  $("page").innerHTML =
    `<div class="stack"><div class="card"><h2>${data.event.year} championship outlook</h2><p>${s.remaining} rounds remaining · 2,000 simulated seasons · Projected totals include Sprints</p><div class="stats">${[s.drivers, s.teams].map((rows, i) => stat(i ? "Constructor favorite" : "Driver favorite", name(rows[0]) + " · " + pct(rows[0].chance))).join("")}</div></div>
 <div class="split">${[s.drivers, s.teams]
   .map(
     (rows, i) =>
       `<section class="card"><h2>${i ? "Constructors" : "Drivers"}</h2>${table(
         ["#", "Name", "Pts", "Projected", "Middle 80%", "Title"],
         rows.map((d, i) => [
           i + 1,
           name(d),
           d.current,
           Math.round(d.expected),
           d.low + "–" + d.high,
           `<b class="accent">${pct(d.chance)}</b>`,
         ]),
       )}</section>`,
   )
   .join("")}</div></div>`;
}
async function replay() {
  $("page").textContent = "Loading the 2026 replay…";
  try {
    const { races, metrics, count } = await request("/api/replay");
    if (view !== "replay") return;
    const summary = (label, key) =>
      stat(
        label,
        pct(metrics[key].hits / count) +
          " · " +
          metrics[key].hits +
          "/" +
          count,
      );
    const pick = (x) =>
      `<span class="${x.hit ? "accent" : ""}">${esc(x.pick)} ${x.hit ? "✓" : ""}</span> <small>${pct(x.p)}</small>`;
    $("page").innerHTML =
      `<div class="stack"><section class="card"><h2>2026 winner accuracy</h2><p>Training starts with results through 2025. Each round is scored before the model learns its outcome.</p>
 <div class="stats">${summary("Before practice", "early")}${summary("After practice", "practice")}${summary("With FIA grid", "post")}${summary("Qualifying P1", "pole")}</div>
 <p class="end">Development replay · The first starter won ${metrics.front} of ${count} races. Forecasts use archived timing and official grids. Rain uses the default assumption.</p></section>
 <section class="card"><h2>Round by round</h2><p>✓ marks a correct pick. Select a circuit for its pre-race FIA updates. Percentages show model confidence.</p>
 ${table(
   [
     "Round",
     "Circuit",
     "Results through",
     "Early",
     "Practice",
     "FIA grid pick",
     "Winner",
     "Pole pick",
     "Qualifying P1",
     "Source",
   ],
   races.map((x) => [
     pad(x.round),
     `<button class="venue" data-round="${x.round}">${esc(x.venue)} ↗</button>`,
     fmt(x.trainedThrough),
     pick(x.early),
     pick(x.practice),
     pick(x.post),
     esc(x.winner),
     pick(x.pole),
     esc(x.qualifying),
     `<a class="link" target="_blank" rel="noopener noreferrer" href="${esc(x.url)}">Grid ↗</a>`,
   ]),
 )}</section></div>`;
    for (const button of document.querySelectorAll(".venue")) {
      button.onclick = () => {
        const race = races[Number(button.dataset.round) - 1];
        $("sources").querySelector("h2").textContent =
          race.venue + " · FIA updates";
        $("feed").innerHTML =
          `<p>Final grid published ${esc(new Date(race.published).toUTCString())}. The model uses the grid to account for penalties. Other notices are shown for context.</p>
     <p>${race.unlisted ? race.unlisted + " unlisted entries placed at the back." : "All seats matched to grid positions."}</p>
     ${race.updates.map((u) => `<a class="news" href="${esc(u.url)}" rel="noopener noreferrer" target="_blank">${esc(u.title)} <span>${esc(new Date(u.issued).toUTCString())}</span></a>`).join("")}`;
        $("sources").showModal();
      };
    }
  } catch (e) {
    error(e);
  }
}
function render() {
  if (!data) return;
  plotVersion++;
  redraw = () => {};
  const pages = { dashboard, telemetry, forecast: predictions, season, replay };
  view = location.hash.slice(1);
  if (!Object.hasOwn(pages, view)) view = "dashboard";
  for (const a of document.querySelectorAll("nav a"))
    a.classList.toggle("active", a.hash === "#" + view);
  $("stamp").textContent =
    view === "replay"
      ? "2026 / DEVELOPMENT RESULTS"
      : data.event.year +
        " SEASON   /   " +
        data.completed +
        " OF " +
        data.calendar.length +
        " COMPLETE";
  $("title").textContent = {
    dashboard: "Race dashboard",
    telemetry: "Telemetry",
    forecast: "Predictions",
    season: "Championship",
    replay: "Season replay",
  }[view];
  $("event").hidden = ["telemetry", "season", "replay"].includes(view);
  $("event").innerHTML = data.calendar
    .map((e) => option(e.round, pad(e.round) + "   ·   " + e.name + " GP"))
    .join("");
  $("event").value = data.event.round;
  pages[view]();
}
async function load(round = 0) {
  const id = ++revision;
  try {
    const snapshot = await request("/api/desk?round=" + round);
    if (id !== revision) return;
    data = snapshot;
    $("message").textContent = Object.values(data.status).some((x) => x.error)
      ? "Some sources are unavailable. Check Data sources for timestamps."
      : "";
    render();
  } catch (e) {
    error(e);
  }
}
async function sync() {
  if ($("sync").disabled) return;
  $("sync").disabled = true;
  $("sync").textContent = "Refreshing…";
  try {
    let status = await request("/api/refresh", {});
    while (status.running) {
      await new Promise((r) => setTimeout(r, 1400));
      status = await request("/health");
    }
    if (status.error) throw Error(status.error);
    await load(
      data?.event.round === data?.completed + 1 ? 0 : data?.event.round || 0,
    );
  } catch (e) {
    error(e);
  } finally {
    $("sync").disabled = false;
    $("sync").textContent = "↻  Refresh";
  }
}
$("health").onclick = () => {
  $("sources").querySelector("h2").textContent = "Data sources";
  $("feed").innerHTML =
    `<p>Race history through ${data.through} · ${data.directory ? "F1 directory" : "Last known lineup"}</p>${Object.entries(
      data.status,
    )
      .map(
        ([k, v]) =>
          `<div>${esc(k)} · ${esc(v.info)}<small>${v.updated ? new Date(v.updated).toLocaleString() : "No successful refresh"}</small></div>`,
      )
      .join(
        "",
      )}<div><p>OpenF1 completed sessions · Jolpica results · Open-Meteo forecasts · FIA and Formula 1 updates · Circuit geometry by Tomislav Bacinger</p></div>`;
  $("sources").showModal();
};
$("close").onclick = () => $("sources").close();
$("sync").onclick = sync;
$("event").onchange = () => load(Number($("event").value));
window.onhashchange = render;
window.onresize = () => redraw();
await load();
if (
  data &&
  view !== "replay" &&
  (!data.status.Results?.updated ||
    Date.now() - Date.parse(data.status.Results.updated) > 600000)
)
  sync();
setInterval(() => {
  if (
    !document.hidden &&
    ["dashboard", "forecast", "season"].includes(view) &&
    !$("whatif")?.open
  )
    sync();
}, 600000);
