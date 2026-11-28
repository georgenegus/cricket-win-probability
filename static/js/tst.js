// Test Matches tab (Phase 10 of markdowns/win_predictor/test_match_win_predictor_plan.md).
//
// Self-contained: app.js is not touched. The tab initialises the first time it becomes active (a class
// watch, so clicks and the arrow-key tab navigation both trigger it). Endpoints: /api/tst/*.
//
// A Test has three outcomes, so the chart is a stacked area of team 1 / draw / team 2 that always sums
// to 100%. Team 1 is the side that batted first. Colours follow the side, not its rank: blue is always
// team 1 and orange team 2 (validated as a pair for CVD and the dark surface); the draw is a neutral grey.

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v) => `${(v * 100).toFixed(1)}%`;

let catalogue = [];
let meta = null;
let chart = null;
let current = null;
let started = false;
let requestSeq = 0;

async function getJSON(url, options) {
    const res = await fetch(url, options);
    let body = null;
    try { body = await res.json(); } catch (e) { /* not JSON */ }
    if (!res.ok) throw new Error((body && body.error) || `Request failed (${res.status})`);
    return body;
}

const colours = () => {
    const s = getComputedStyle($("tab-tst"));
    const v = (n, d) => (s.getPropertyValue(n).trim() || d);
    return { team1: v("--tst-team1", "#338ced"), draw: v("--tst-draw", "#5d6a8a"), team2: v("--tst-team2", "#e76624"),
             surface: v("--tst-surface", "#0d1121"), text: v("--tst-text", "#94a3b8"), grid: "rgba(255,255,255,0.05)" };
};

// ---------------------------------------------------------------- catalogue and filters

function fillSelect(sel, values, keepFirst = true) {
    const first = keepFirst ? sel.options[0].outerHTML : "";
    sel.innerHTML = first + values.map((v) => `<option value="${esc(v)}">${esc(v)}</option>`).join("");
}

function renderMatchOptions() {
    const year = $("tst-filter-year").value, team = $("tst-filter-team").value;
    const rows = catalogue.filter((m) => m.scored && (!year || m.date.startsWith(year)) && (!team || m.team_1 === team || m.team_2 === team));
    const sel = $("tst-match-select");
    const keep = sel.value;
    sel.innerHTML = '<option value="">-- Select a Test match --</option>' + rows.map((m) =>
        `<option value="${esc(m.match_id)}">${esc(m.date)} · ${esc(m.team_1)} v ${esc(m.team_2)} · ${esc(m.city || m.venue)}</option>`).join("");
    if (rows.some((m) => m.match_id === keep)) sel.value = keep;
    $("tst-match-count").textContent = `(${rows.length})`;
}

async function loadCatalogue() {
    catalogue = await getJSON("/api/tst/matches");
    const scored = catalogue.filter((m) => m.scored);
    fillSelect($("tst-filter-year"), [...new Set(scored.map((m) => m.date.slice(0, 4)))].sort().reverse());
    fillSelect($("tst-filter-team"), [...new Set(scored.flatMap((m) => [m.team_1, m.team_2]))].sort());
    renderMatchOptions();
}

// ---------------------------------------------------------------- the chart

const marksPlugin = {
    id: "tstMarks",
    afterDatasetsDraw(c) {
        if (!current) return;
        const { ctx, chartArea: a, scales: { x } } = c;
        const P = current.points, col = colours();
        ctx.save();
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "rgba(255,255,255,0.35)";
        ctx.fillStyle = col.text;
        ctx.font = "11px Outfit, sans-serif";
        ctx.textBaseline = "top";
        current.innings.forEach((inn) => {
            if (inn.start_overs == null) return;
            const px = x.getPixelForValue(inn.start_overs);
            if (inn.innings > 1) {
                ctx.beginPath(); ctx.moveTo(px, a.top); ctx.lineTo(px, a.bottom); ctx.stroke();
            }
            const label = `Inn ${inn.innings}`;
            const w = ctx.measureText(label).width;
            ctx.fillText(label, Math.min(px + 4, a.right - w - 2), a.top + 14);
        });
        ctx.setLineDash([]);
        ctx.fillStyle = "#f8fafc";
        P.wicket.forEach((w, i) => {
            if (!w) return;
            const px = x.getPixelForValue(P.overs[i]);
            ctx.beginPath(); ctx.moveTo(px - 3, a.top); ctx.lineTo(px + 3, a.top); ctx.lineTo(px, a.top + 7); ctx.closePath(); ctx.fill();
        });
        ctx.restore();
    },
    afterDraw(c) {
        const t = c.tooltip;
        if (!t || !t.getActiveElements || !t.getActiveElements().length) return;
        const px = t.getActiveElements()[0].element.x, a = c.chartArea;
        c.ctx.save();
        c.ctx.strokeStyle = "rgba(255,255,255,0.6)";
        c.ctx.lineWidth = 1;
        c.ctx.beginPath(); c.ctx.moveTo(px, a.top); c.ctx.lineTo(px, a.bottom); c.ctx.stroke();
        c.ctx.restore();
    },
};

function overLabel(balls) { return `${Math.floor(balls / 6)}.${balls % 6}`; }

function drawChart(m) {
    const col = colours(), P = m.points;
    const series = (key) => P.overs.map((o, i) => ({ x: o, y: P[key][i] * 100 }));
    const mk = (label, key, colour) => ({ label, data: series(key), parsing: false, normalized: true, borderColor: col.surface, borderWidth: 1.5,
                                          backgroundColor: colour, fill: true, pointRadius: 0, pointHoverRadius: 0, tension: 0, stack: "result" });
    if (chart) chart.destroy();
    chart = new Chart($("tst-chart").getContext("2d"), {
        type: "line",
        plugins: [marksPlugin],
        data: { datasets: [mk(`${m.team_1} win`, "p_team_1", col.team1), mk("Draw", "p_draw", col.draw), mk(`${m.team_2} win`, "p_team_2", col.team2)] },
        options: {
            responsive: true, maintainAspectRatio: false, animation: false,
            interaction: { mode: "index", axis: "x", intersect: false },
            scales: {
                x: { type: "linear", min: 0, max: Math.ceil(P.overs[P.overs.length - 1]), grid: { color: col.grid }, ticks: { color: col.text, maxTicksLimit: 12 },
                     title: { display: true, text: "Overs bowled in the match", color: col.text } },
                y: { stacked: true, min: 0, max: 100, grid: { color: col.grid }, ticks: { color: col.text, callback: (v) => `${v}%` },
                     title: { display: true, text: "Probability of each result", color: col.text } },
            },
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        title: (items) => {
                            const i = items[0].dataIndex, inn = P.innings[i];
                            const team = (m.innings.find((x) => x.innings === inn) || {}).team || "";
                            return `Innings ${inn} · ${team} ${P.runs[i]}/${P.wickets[i]} (${overLabel(P.legal_balls[i])} ov)`;
                        },
                        label: (ctx) => {
                            const i = ctx.dataIndex, key = ["p_team_1", "p_draw", "p_team_2"][ctx.datasetIndex];
                            return `${ctx.dataset.label}: ${pct(P[key][i])}`;
                        },
                        footer: (items) => (P.wicket[items[0].dataIndex] ? "Wicket" : (P.decided[items[0].dataIndex] ? "Result decided on the scoreboard" : "")),
                    },
                },
            },
        },
    });
    $("tst-legend").innerHTML = [
        [col.team1, `${m.team_1} win`], [col.draw, "Draw"], [col.team2, `${m.team_2} win`],
    ].map(([c, t]) => `<span class="legend-item"><span class="legend-dot tst-swatch" style="background:${c}"></span> ${esc(t)}</span>`).join("")
        + '<span class="legend-item"><span class="tst-wicket-mark" aria-hidden="true"></span> Wicket</span>'
        + '<span class="legend-item"><span class="tst-innings-mark" aria-hidden="true"></span> Innings start</span>';
}

// ---------------------------------------------------------------- table view and scorecard

function triBar(p1, pd, p2, col) {
    return `<span class="tst-tribar" role="img" aria-label="${pct(p1)} / ${pct(pd)} / ${pct(p2)}">`
        + `<span style="width:${p1 * 100}%;background:${col.team1}"></span><span style="width:${pd * 100}%;background:${col.draw}"></span>`
        + `<span style="width:${p2 * 100}%;background:${col.team2}"></span></span>`;
}

function renderTable(m) {
    const rows = [["Before play", "", m.p_pre.team_1, m.p_pre.draw, m.p_pre.team_2]];
    m.innings.forEach((i) => rows.push([`End of innings ${i.innings}`, `${i.team} ${i.runs}${i.wickets < 10 ? `/${i.wickets}` : ""}${i.declared ? " dec" : ""}`,
        i.p_team_1_at_end, i.p_draw_at_end, i.p_team_2_at_end]));
    $("tst-table-wrap").innerHTML = `<table class="elo-compare-table tst-table"><thead><tr><th>Point</th><th>Score</th><th>${esc(m.team_1)}</th><th>Draw</th><th>${esc(m.team_2)}</th></tr></thead><tbody>`
        + rows.map((r) => `<tr><td>${esc(r[0])}</td><td>${esc(r[1])}</td><td>${pct(r[2])}</td><td>${pct(r[3])}</td><td>${pct(r[4])}</td></tr>`).join("")
        + "</tbody></table>";
}

function renderScorecard(m) {
    const col = colours();
    const rows = [`<div class="tst-score-row"><div class="tst-score-main"><strong>Before play</strong><span>${esc(m.toss)}</span></div>${triBar(m.p_pre.team_1, m.p_pre.draw, m.p_pre.team_2, col)}</div>`];
    m.innings.forEach((i) => {
        const how = i.declared ? "declared" : (i.ended_by === "all_out" ? "all out" : esc(i.ended_by.replace("_", " ")));
        rows.push(`<div class="tst-score-row"><div class="tst-score-main"><strong>Innings ${i.innings} · ${esc(i.team)}</strong>`
            + `<span>${i.runs}${i.wickets < 10 ? `/${i.wickets}` : ""} (${esc(i.overs)} ov), ${how}${i.follow_on ? ", following on" : ""}</span></div>`
            + triBar(i.p_team_1_at_end, i.p_draw_at_end, i.p_team_2_at_end, col) + "</div>");
    });
    $("tst-scorecard").innerHTML = rows.join("");
    $("tst-scorecard-note").textContent = m.held_out
        ? "Probabilities come from the model fold that never saw this Test while training. Bars show team 1 / draw / team 2 after each innings."
        : "This Test is newer than the model's training folds, so the final model is used. Bars show team 1 / draw / team 2 after each innings.";
}

async function selectMatch(id) {
    const seq = ++requestSeq;
    $("tst-error").style.display = "none";
    if (!id) {
        ["tst-summary", "tst-chart-card", "tst-scorecard-card"].forEach((k) => { $(k).style.display = "none"; });
        $("tst-empty").style.display = "";
        current = null;
        return;
    }
    $("tst-empty").style.display = "";
    $("tst-empty").textContent = "Loading the ball-by-ball probabilities…";
    try {
        const m = await getJSON(`/api/tst/match/${encodeURIComponent(id)}`);
        if (seq !== requestSeq) return;  // a newer pick superseded this one
        current = m;
        $("tst-empty").style.display = "none";
        $("tst-team-1").textContent = m.team_1;
        $("tst-team-2").textContent = m.team_2;
        $("tst-venue").textContent = m.venue;
        $("tst-dates").textContent = `${m.date} to ${m.last_date}`;
        $("tst-toss").textContent = m.toss;
        $("tst-result").textContent = m.result;
        ["tst-summary", "tst-chart-card", "tst-scorecard-card"].forEach((k) => { $(k).style.display = ""; });
        drawChart(m);
        renderTable(m);
        renderScorecard(m);
        $("tst-caption").textContent = `Overs are counted across the whole match, with a two-over allowance between innings. The model estimates time left from overs bowled at a flat 90 a day, `
            + `so lost time to rain is not known to it. ${m.held_out ? "" : "Final model (this Test is newer than the training folds). "}`;
    } catch (e) {
        if (seq !== requestSeq) return;
        $("tst-empty").style.display = "none";
        $("tst-error").style.display = "";
        $("tst-error").textContent = e.message;
        ["tst-summary", "tst-chart-card", "tst-scorecard-card"].forEach((k) => { $(k).style.display = "none"; });
    }
}

// ---------------------------------------------------------------- manual predictor

function teamNames() {
    return [$("tst-f-team1").value, $("tst-f-team2").value];
}

function renderPrevious() {
    const innings = Number($("tst-f-innings").value);
    const followOn = innings >= 3 && $("tst-f-followon").value === "1";
    $("tst-f-followon-wrap").style.display = innings >= 3 ? "" : "none";
    const [t1, t2] = teamNames();
    const order = [t1, t2, followOn ? t2 : t1, followOn ? t1 : t2];
    const old = [...document.querySelectorAll(".tst-prev")].map((r) => ({ runs: r.querySelector(".tst-p-runs").value, overs: r.querySelector(".tst-p-overs").value, dec: r.querySelector(".tst-p-dec").checked }));
    let html = "";
    for (let k = 1; k < innings; k++) {
        const o = old[k - 1] || { runs: "", overs: "", dec: false };
        html += `<div class="tst-prev tst-row-3"><div class="form-group"><label for="tst-p-runs-${k}">Innings ${k} runs (${esc(order[k - 1])})</label>`
            + `<input type="number" class="tst-p-runs" id="tst-p-runs-${k}" min="0" max="1500" step="1" value="${esc(o.runs)}"></div>`
            + `<div class="form-group"><label for="tst-p-overs-${k}">Innings ${k} overs</label><input type="text" class="tst-p-overs" id="tst-p-overs-${k}" inputmode="decimal" value="${esc(o.overs)}"></div>`
            + `<div class="form-group tst-check"><label><input type="checkbox" class="tst-p-dec" ${o.dec ? "checked" : ""}> Declared</label></div></div>`;
    }
    $("tst-f-previous").innerHTML = html;
}

function resultBar(p, names) {
    const col = colours();
    const parts = [[names[0], p.p_team_1, col.team1], ["Draw", p.p_draw, col.draw], [names[1], p.p_team_2, col.team2]];
    return `<div class="tst-bar" role="img" aria-label="${parts.map((x) => `${x[0]} ${pct(x[1])}`).join(", ")}">`
        + parts.map((x) => `<div class="tst-bar-seg" style="width:${x[1] * 100}%;background:${x[2]}"></div>`).join("") + "</div>"
        + '<div class="tst-bar-key">' + parts.map((x) => `<div class="tst-key-item"><span class="legend-dot tst-swatch" style="background:${x[2]}"></span>`
            + `<span class="tst-key-name">${esc(x[0])}</span><strong>${pct(x[1])}</strong></div>`).join("") + "</div>";
}

async function submitForm(ev) {
    ev.preventDefault();
    const err = $("tst-f-error"), out = $("tst-f-result");
    err.style.display = "none";
    const innings = Number($("tst-f-innings").value);
    const body = {
        team_1: $("tst-f-team1").value, team_2: $("tst-f-team2").value, host: $("tst-f-host").value,
        scheduled_days: Number($("tst-f-days").value), innings, follow_on: $("tst-f-followon").value === "1",
        previous: [...document.querySelectorAll(".tst-prev")].map((r) => ({ runs: r.querySelector(".tst-p-runs").value, overs: r.querySelector(".tst-p-overs").value, declared: r.querySelector(".tst-p-dec").checked })),
        runs: $("tst-f-runs").value, wickets: $("tst-f-wickets").value, overs: $("tst-f-overs").value,
    };
    [["batter_avg", "tst-f-batter"], ["non_striker_avg", "tst-f-nonstriker"], ["bowler_avg", "tst-f-bowler"]].forEach(([k, id]) => { if ($(id).value !== "") body[k] = $(id).value; });
    const btn = $("tst-f-submit");
    btn.disabled = true;
    try {
        const p = await getJSON("/api/tst/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
        const names = [p.team_1, p.team_2];
        out.innerHTML = `<h3 class="tst-result-title">${esc(p.batting)} batting, ${esc(p.bowling)} bowling</h3>` + resultBar(p, names)
            + `<p class="tst-hint">Before the match this pairing was ${pct(p.p_pre.team_1)} ${esc(p.team_1)}, ${pct(p.p_pre.draw)} draw, ${pct(p.p_pre.team_2)} ${esc(p.team_2)}.`
            + `${p.target != null ? ` Target ${Math.round(p.target)}.` : ""} About ${Math.round(p.overs_left)} overs are left on a flat 90-over day.`
            + `${p.decided ? " The scoreboard has already decided the result." : ""}</p><p class="tst-hint">${esc(p.note)}</p>`;
        out.style.display = "";
    } catch (e) {
        out.style.display = "none";
        err.textContent = e.message;
        err.style.display = "";
    } finally {
        btn.disabled = false;
    }
}

async function setupForm() {
    meta = await getJSON("/api/tst/meta");
    const opts = meta.teams.map((t) => `<option value="${esc(t.name)}">${esc(t.name)} (Elo ${Math.round(t.elo)})</option>`).join("");
    $("tst-f-team1").innerHTML = opts;
    $("tst-f-team2").innerHTML = opts;
    $("tst-f-team2").selectedIndex = Math.min(1, meta.teams.length - 1);
    $("tst-f-batter").placeholder = meta.defaults.batter_avg;
    $("tst-f-nonstriker").placeholder = meta.defaults.non_striker_avg;
    $("tst-f-bowler").placeholder = meta.defaults.bowler_avg;
    ["tst-f-innings", "tst-f-followon", "tst-f-team1", "tst-f-team2"].forEach((id) => $(id).addEventListener("change", renderPrevious));
    $("tst-form").addEventListener("submit", submitForm);
    renderPrevious();
}

// ---------------------------------------------------------------- live Tests (read-only)

const LIVE_REFRESH_MS = 60000;
let liveGames = [];
let liveSeq = 0;
let liveTimer = null;

async function loadLiveGames() {
    const sel = $("tst-live-select"), body = $("tst-live-body");
    const keep = sel.value;
    try {
        liveGames = await getJSON("/api/tst/live/games");
    } catch (e) {
        sel.innerHTML = '<option value="">Unavailable</option>';
        sel.disabled = true;
        body.innerHTML = `<p class="tst-hint">${esc(e.message)}</p>`;
        return;
    }
    if (!liveGames.length) {
        sel.innerHTML = '<option value="">None right now</option>';
        sel.disabled = true;
        body.innerHTML = '<p class="tst-hint">No men\'s international Test is in progress or listed as upcoming on ESPN.</p>';
        return;
    }
    sel.disabled = false;
    sel.innerHTML = liveGames.map((g) => `<option value="${esc(g.event_id)}">${esc(g.name)} (${g.state === "in" ? "live" : "upcoming"})</option>`).join("");
    if (liveGames.some((g) => g.event_id === keep)) sel.value = keep;
    await showLiveMatch();
}

function liveView(m) {
    const score = m.innings.map((i) => `<div class="tst-score-row"><div class="tst-score-main"><strong>Innings ${i.innings} · ${esc(i.team)}</strong>`
        + `<span>${i.runs}${i.wickets < 10 ? `/${i.wickets}` : ""}${i.declared ? " dec" : ""} (${overLabel(i.balls)} ov)</span></div></div>`).join("");
    const clock = [m.day ? `Day ${m.day}` : "", m.session, m.local_time ? `${m.local_time} local` : ""].filter(Boolean).join(" · ");
    const crease = m.batters.length ? `At the crease: ${m.batters.map((b) => esc(b.name)).join(" and ")}${m.bowler ? `. Bowling: ${esc(m.bowler.name)}` : ""}.` : "";
    let html = `<h3 class="tst-result-title">${esc(m.status || "")}</h3><p class="tst-hint">${esc(clock)}${clock ? ". " : ""}${crease}</p>`;
    const p = m.prediction;
    if (!p) return html + `<p class="tst-hint">${esc(m.unpriced_reason || "No estimate for this match.")}</p><div class="tst-scorecard">${score}</div>`;
    const assumed = Object.entries({ batter: p.players.batter_rating_known, "non-striker": p.players.non_striker_rating_known, bowler: p.players.bowler_rating_known })
        .filter(([, known]) => !known).map(([k]) => k);
    html += resultBar(p, [p.team_1, p.team_2])
        + `<p class="tst-hint">Before the match: ${pct(p.p_pre.team_1)} ${esc(p.team_1)}, ${pct(p.p_pre.draw)} draw, ${pct(p.p_pre.team_2)} ${esc(p.team_2)}. `
        + `Home side: ${p.host ? esc(p.host) : "neutral venue"}.${p.target != null ? ` Target ${Math.round(p.target)}.` : ""}`
        + `${p.between_innings ? " Between innings: this is the position at the end of the last one." : ""}${p.decided ? " The scoreboard has decided the result." : ""}</p>`
        + `<p class="tst-hint">Time input: about ${Math.round(p.proxy.overs_left)} overs left, estimated from overs bowled at a full day each day. ESPN's day and session are shown above but not used by the model, `
        + `so rain-lost time isn't reflected.${assumed.length ? ` Typical Test average assumed for the ${assumed.join(", ")}.` : ""}</p>`
        + `<div class="tst-scorecard">${score}</div>`;
    return html;
}

async function showLiveMatch() {
    const id = $("tst-live-select").value;
    const game = liveGames.find((g) => g.event_id === id);
    const seq = ++liveSeq;
    if (!game) return;
    try {
        const m = await getJSON(`/api/tst/live/${encodeURIComponent(id)}?league_id=${encodeURIComponent(game.league_id)}`);
        if (seq === liveSeq) $("tst-live-body").innerHTML = liveView(m);
    } catch (e) {
        if (seq === liveSeq) $("tst-live-body").innerHTML = `<p class="tst-hint">${esc(e.message)}</p>`;
    }
}

function watchLive() {
    // Refresh only while this tab is on screen.
    if (liveTimer) return;
    liveTimer = setInterval(() => {
        const game = liveGames.find((g) => g.event_id === $("tst-live-select").value);
        if (!document.hidden && $("tab-tst").classList.contains("active") && game && game.state === "in") showLiveMatch();
    }, LIVE_REFRESH_MS);
}

// ---------------------------------------------------------------- start

async function start() {
    if (started) return;
    started = true;
    try {
        $("tst-live-select").addEventListener("change", showLiveMatch);
        $("tst-live-refresh").addEventListener("click", loadLiveGames);
        loadLiveGames();
        watchLive();
        $("tst-filter-year").addEventListener("change", renderMatchOptions);
        $("tst-filter-team").addEventListener("change", renderMatchOptions);
        $("tst-match-select").addEventListener("change", (e) => selectMatch(e.target.value));
        $("tst-table-toggle").addEventListener("click", (e) => {
            const wrap = $("tst-table-wrap"), open = wrap.style.display === "none";
            wrap.style.display = open ? "" : "none";
            e.currentTarget.setAttribute("aria-expanded", String(open));
            e.currentTarget.textContent = open ? "Hide table" : "Show as table";
        });
        await Promise.all([loadCatalogue(), setupForm()]);
    } catch (e) {
        started = false;
        $("tst-empty").textContent = `Could not load Test data: ${e.message}`;
    }
}

const panel = $("tab-tst");
if (panel) {
    new MutationObserver(() => { if (panel.classList.contains("active")) start(); }).observe(panel, { attributes: true, attributeFilter: ["class"] });
    if (panel.classList.contains("active")) start();
}
