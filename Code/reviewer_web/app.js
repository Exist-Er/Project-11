"use strict";

const el = id => document.getElementById(id);
const before = el("before");
const after = el("after");
const state = { vertices: [], pair: null, result: null, bounds: null, busy: false, models: [] };
let records = [];
let replay = null;

function status(message, error = false) {
  el("status").textContent = message;
  el("status").classList.toggle("error", error);
}

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed");
  return data;
}

async function decode(source) {
  if (!source) return null;
  const image = new Image();
  image.src = source;
  await image.decode();
  return image;
}

function readFile(input) {
  const file = el(input).files[0];
  if (!file) return Promise.resolve(null);
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",")[1]);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

function updateButtons() {
  const ready = Boolean(el("model").value && el("inference-run").value);
  const footprintModel = el("model").value === "changeformer_footprints";
  const current = state.pair?.modelId === el("model").value && state.pair?.runId === el("inference-run").value
    && (!footprintModel || state.pair?.footprintCoverage === Number(el("footprint-coverage").value));
  el("vertex-count").textContent = state.vertices.length + " vertices";
  el("screen").disabled = state.busy || !current || !state.pair?.screening || state.vertices.length < 3;
  el("undo").disabled = state.busy || !state.vertices.length;
  el("reset").disabled = state.busy || !state.vertices.length;
  el("demo").disabled = state.busy || !ready || !el("sample").options.length;
  el("upload").querySelector("button").disabled = state.busy || !ready;
  el("model").disabled = state.busy || !state.models.length;
  el("inference-run").disabled = state.busy || !el("model").value;
  const binary = state.pair?.screening === false;
  el("binary-legend").hidden = !binary;
  el("draw-hint").hidden = binary;
  el("instance-upload").hidden = el("model").value !== "changeformer_footprints";
  el("footprint-coverage-controls").hidden = !footprintModel;
  el("footprint-coverage").disabled = state.busy;
  for (const label of document.querySelectorAll("[data-directional]")) label.hidden = binary;
}

function selectedModel() {
  return state.models.find(choice => choice.id === el("model").value);
}

function showRun() {
  const model = selectedModel();
  const run = model?.runs.find(choice => choice.id === el("inference-run").value);
  const detail = el("checkpoint");
  detail.textContent = [model?.label, run?.detail,
    model?.id === "changeformer_footprints" ? `Minimum overlap ${el("footprint-coverage").value}%` : null,
  ].filter(Boolean).join(" · ");
  detail.title = run?.checkpoints?.join(" · ") ?? run?.label ?? "";
}

function fillRuns(runId = "") {
  const runs = selectedModel()?.runs ?? [];
  const input = el("inference-run");
  input.replaceChildren(new Option("Select a run", ""), ...runs.map(run => new Option(run.label, run.id)));
  input.value = runId;
  showRun();
  updateButtons();
}

function draw() {
  if (!state.pair) return;
  const { images } = state.pair;
  const layer = el("layer").value;
  const beforeCtx = before.getContext("2d");
  beforeCtx.drawImage(images.before, 0, 0);
  const ctx = after.getContext("2d");
  ctx.drawImage(images.after, 0, 0);
  if (images[layer]) ctx.drawImage(images[layer], 0, 0);
  const footprints = state.pair.footprintLayers[layer];
  if (footprints) {
    beforeCtx.drawImage(footprints.before, 0, 0);
    ctx.drawImage(footprints.after, 0, 0);
  }
  if (state.result?.[layer]) ctx.drawImage(state.result[layer].image, 0, 0);
  const marker = Math.max(2, after.width / 210);
  if (state.vertices.length) {
    ctx.beginPath();
    state.vertices.forEach(([x, y], index) => {
      if (index === 0) ctx.moveTo(x + .5, y + .5);
      else ctx.lineTo(x + .5, y + .5);
    });
    if (state.vertices.length > 2) {
      ctx.closePath();
      ctx.fillStyle = "#76d4ff19";
      ctx.fill();
    }
    ctx.lineWidth = marker * .67;
    ctx.strokeStyle = "#76d4ff";
    ctx.stroke();
    ctx.fillStyle = "#c6efff";
    for (const [x, y] of state.vertices) {
      ctx.beginPath();
      ctx.arc(x + .5, y + .5, marker, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  if (state.bounds) {
    const [left, top, right, bottom] = state.bounds;
    ctx.lineWidth = marker * .8;
    ctx.strokeStyle = "#ffffff";
    ctx.strokeRect(left - marker, top - marker, right - left + 2 * marker, bottom - top + 2 * marker);
  }
}

function clearResults() {
  state.result = null;
  state.bounds = null;
  el("results").hidden = true;
}

function updatePolygon() {
  clearResults();
  updateButtons();
  draw();
  if (!state.pair?.screening) status("Binary change overlay. Polygon screening requires a construction mask.");
  else status(state.vertices.length ? "Screen the polygon when it is ready." : "Draw the permitted area on the after image.");
}

function showFootprintDecisions(footprints) {
  el("footprint-details").hidden = !footprints;
  const body = el("footprint-rows");
  body.replaceChildren();
  if (!footprints) return;
  el("footprint-source").textContent = footprints.decisions.map(group =>
    group.direction + " · " + group.source + " · " + group.detected + " detected · cutoff " + group.threshold_percent + "%").join(" | ");
  if (footprints.warning) el("footprint-source").textContent += " · " + footprints.warning;
  for (const group of footprints.decisions) {
    for (const instance of group.instances) {
      const row = body.insertRow();
      for (const cell of [group.direction + " " + instance.instance, instance.intersection, instance.area,
        (instance.footprint_coverage * 100).toFixed(1) + "%", instance.accepted ? "Whole instance marked" : "Below cutoff"]) {
        row.insertCell().textContent = cell;
      }
    }
  }
  el("footprint-empty").hidden = footprints.decisions.some(group => group.instances.length > 0);
}

async function analyze(buildPayload, preservePolygon = false) {
  if (state.busy || !el("inference-run").value) return;
  state.busy = true;
  updateButtons();
  status(el("model").value === "changeformer_footprints"
    ? "Detecting changes and building instances…" : "Analyzing the image pair…");
  try {
    const payload = await buildPayload();
    const data = await api("/api/analyze", {
      ...payload, model_id: el("model").value, run_id: el("inference-run").value,
      footprint_coverage_percent: Number(el("footprint-coverage").value),
    });
    const keys = ["before", "after", "predicted", "annotated"];
    const images = await Promise.all(keys.map(key => decode(data[key])));
    const footprintLayers = Object.fromEntries(await Promise.all(
      Object.entries(data.footprints?.layers ?? {}).map(async ([key, layer]) => {
        const [before, after] = await Promise.all([decode(layer.before), decode(layer.after)]);
        return [key, {before, after}];
      })
    ));
    state.pair = { token: data.token, modelId: data.model_id, runId: data.run_id, payload, screening: data.screening_available,
      footprintCoverage: data.footprints?.threshold_percent,
      footprintLayers, images: Object.fromEntries(keys.map((key, index) => [key, images[index]])) };
    showRun();
    showFootprintDecisions(data.footprints);
    for (const canvas of [before, after]) {
      canvas.width = data.width;
      canvas.height = data.height;
    }
    el("grid-size").textContent = data.width + " × " + data.height;
    const overlay = el("layer");
    overlay.options[1].disabled = !data.annotated;
    for (const option of overlay.options) {
      if (option.value === "proposed" || option.value === "refined") {
        option.hidden = option.disabled = !data.footprints;
        if (option.value === "refined" && data.footprints) option.textContent = `Whole instances at ≥${data.footprints.threshold_percent}%`;
      }
    }
    overlay.disabled = false;
    if (!preservePolygon || overlay.selectedOptions[0]?.disabled || (data.footprints && overlay.value === "predicted")) {
      overlay.value = data.footprints ? "refined" : "predicted";
    }
    after.classList.add("ready");
    if (!preservePolygon) state.vertices = [];
    updatePolygon();
    if (preservePolygon && state.pair.screening && state.vertices.length >= 3) await screenPolygon();
  } catch (error) {
    const previous = state.pair && (state.pair.modelId !== el("model").value
      || state.pair.runId !== el("inference-run").value
      || (el("model").value === "changeformer_footprints" && state.pair.footprintCoverage !== Number(el("footprint-coverage").value)));
    if (previous) clearResults();
    status(error.message + (previous ? " The preview still shows the last successful model. Load or analyze the pair again to retry." : ""), true);
  } finally {
    state.busy = false;
    updateButtons();
  }
}

function renderRegions() {
  const wrapper = el("region-tables");
  wrapper.replaceChildren();
  for (const [kind, result] of Object.entries(state.result)) {
    const section = document.createElement("section");
    const label = kind === "predicted" ? "Predicted construction" : "Annotated construction";
    if (!result.regions.length) {
      const heading = document.createElement("h2");
      heading.textContent = label;
      const empty = document.createElement("p");
      empty.textContent = "No construction pixels outside the polygon.";
      section.append(heading, empty);
    } else {
      const table = document.createElement("table");
      table.createCaption().textContent = label + " · " + result.regions.length + " flagged";
      const head = table.createTHead().insertRow();
      for (const value of ["Region", "Outside pixels", "Outside %"]) {
        const cell = document.createElement("th");
        cell.scope = "col";
        cell.textContent = value;
        head.append(cell);
      }
      const rows = table.createTBody();
      result.regions.forEach((region, index) => {
        const row = rows.insertRow();
        const focus = document.createElement("button");
        focus.type = "button";
        focus.textContent = "Region " + (index + 1);
        focus.addEventListener("click", () => {
          el("layer").value = kind;
          state.bounds = region.outside_bounds;
          draw();
          after.scrollIntoView({ block: "nearest" });
        });
        row.insertCell().append(focus);
        row.insertCell().textContent = region.outside_pixels.toLocaleString();
        row.insertCell().textContent = region.outside_percentage.toFixed(2) + "%";
      });
      section.append(table);
    }
    wrapper.append(section);
  }
  el("results").hidden = false;
}

el("demo").addEventListener("click", () => analyze(async () => ({ sample_id: el("sample").value })));
el("model").addEventListener("change", () => {
  const model = selectedModel();
  const run = model?.runs.length === 1 ? model.runs[0].id : "";
  fillRuns(run);
  if (run && state.pair) analyze(() => state.pair.payload, true);
  else if (run) status("Load a validation sample or upload a pair to begin.");
  else status(model ? "Select an inference run." : "Select a model and inference run.");
});
el("inference-run").addEventListener("change", () => {
  showRun();
  updateButtons();
  if (!el("inference-run").value) status("Select an inference run.");
  else if (state.pair) analyze(() => state.pair.payload, true);
  else status("Load a validation sample or upload a pair to begin.");
});
el("footprint-coverage").addEventListener("change", () => {
  showRun();
  updateButtons();
  if (state.pair && el("model").value === "changeformer_footprints") analyze(() => state.pair.payload, true);
});
el("upload").addEventListener("submit", event => {
  event.preventDefault();
  analyze(async () => {
    const [first, second, reference_new, reference_demolition] = await Promise.all(
      ["before-file", "after-file", "new-file", "demolition-file"].map(readFile)
    );
    const [before_instances, after_instances] = el("instance-upload").hidden ? [null, null]
      : await Promise.all(["before-instances", "after-instances"].map(readFile));
    return { before: first, after: second, reference_new, reference_demolition, before_instances, after_instances };
  });
});
after.addEventListener("click", event => {
  if (!state.pair?.screening || state.busy) return;
  if (state.vertices.length >= 512) return status("A polygon can have up to 512 vertices.", true);
  const rect = after.getBoundingClientRect();
  const x = Math.min(after.width - 1, Math.floor((event.clientX - rect.left) * after.width / rect.width));
  const y = Math.min(after.height - 1, Math.floor((event.clientY - rect.top) * after.height / rect.height));
  if (state.vertices.some(point => point[0] === x && point[1] === y)) return;
  state.vertices.push([x, y]);
  updatePolygon();
});
el("undo").addEventListener("click", () => { state.vertices.pop(); updatePolygon(); });
el("reset").addEventListener("click", () => { state.vertices = []; updatePolygon(); });
el("layer").addEventListener("change", () => { state.bounds = null; draw(); });
async function screenPolygon() {
  status("Comparing construction pixels with the permitted area…");
  const {footprint_comparison: comparison, ...data} = await api(
    "/api/screen", { token: state.pair.token, vertices: state.vertices });
  for (const record of Object.values(data)) record.image = await decode(record.outside);
  state.result = data;
  const note = el("footprint-screening");
  note.hidden = !comparison;
  if (comparison) {
    note.textContent = "Construction pixels outside the polygon · Original " + comparison.original.toLocaleString()
      + " · With all proposed footprints " + comparison.proposed.toLocaleString()
      + ` · In the ${state.pair.footprintCoverage}% whole-instance mask ` + comparison.refined.toLocaleString()
      + ". Screening uses the original mask.";
  }
  renderRegions();
  draw();
  status("Screening complete.");
}

el("screen").addEventListener("click", async () => {
  state.busy = true;
  updateButtons();
  try {
    await screenPolygon();
  } catch (error) {
    status(error.message, true);
  } finally {
    state.busy = false;
    updateButtons();
  }
});

const metricLabels = {
  changed_f1: "Changed F1", iou: "IoU", precision: "Precision", recall: "Recall",
  macro_f1: "Macro F1", changed_area_error_pixels_per_pair: "Area error (px/pair)",
  new_construction_f1: "Construction F1", new_construction_precision: "Construction precision",
  new_construction_iou: "Construction IoU", new_construction_recall: "Construction recall",
  demolition_f1: "Demolition F1", demolition_precision: "Demolition precision",
  demolition_iou: "Demolition IoU", demolition_recall: "Demolition recall",
};

function selectedRun() {
  return records[Number(el("run").value)];
}

function stopReplay() {
  clearInterval(replay);
  replay = null;
  el("play").textContent = "Replay";
}

function drawCurve() {
  const run = selectedRun();
  const canvas = el("curve");
  const ctx = canvas.getContext("2d");
  const limit = Number(el("epoch").value);
  const rows = run.curve.slice(0, limit);
  const { width, height } = canvas;
  const left = 52, right = width - 57, top = 20, bottom = height - 35;
  const lastEpoch = run.curve.at(-1).epoch;
  const lossMax = Math.max(...run.curve.map(row => row.train_loss), 0.01);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#a0b3bb";
  ctx.font = "14px system-ui";
  ctx.strokeStyle = "#2a3d46";
  ctx.lineWidth = 1;
  for (let step = 0; step <= 4; step += 1) {
    const value = step / 4;
    const y = bottom - value * (bottom - top);
    ctx.fillText(value.toFixed(2), 8, y + 4);
    ctx.fillText((value * lossMax).toFixed(2), right + 10, y + 4);
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(right, y);
    ctx.stroke();
  }
  ctx.fillText("Epoch 1", left, height - 8);
  if (lastEpoch > 1) ctx.fillText("Epoch " + lastEpoch, right - 65, height - 8);
  for (const [field, color] of [
    ["changed_f1", "#35ef87"], ["new_construction_f1", "#f6e463"],
    ["demolition_f1", "#ff8229"], ["train_loss", "#ff388b"],
  ]) {
    const points = rows.filter(row => Number.isFinite(row[field]));
    if (!points.length) continue;
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    let x = left, y = bottom;
    points.forEach((row, index) => {
      x = left + (row.epoch - 1) / Math.max(1, lastEpoch - 1) * (right - left);
      y = bottom - (row[field] / (field === "train_loss" ? lossMax : 1)) * (bottom - top);
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, 2 * Math.PI);
    ctx.fill();
  }
  el("epoch-label").textContent = "Recorded epoch " + rows.at(-1).epoch + " / " + lastEpoch;
}

function renderComparison(comparison) {
  el("comparison").hidden = !comparison;
  if (!comparison) return;
  const { pairs, initially_missed, methods, verdict, nearest_lower_threshold, nearest_signed_alert_gap_per_image } = comparison;
  const nearest = Number(nearest_lower_threshold.replace("lower_", "")).toFixed(2);
  const gap = Math.abs(nearest_signed_alert_gap_per_image).toFixed(2);
  el("comparison-detail").textContent = `${pairs} validation pairs · ${initially_missed} baseline misses · `
    + `Decision: ${verdict}. The nearest lower threshold (${nearest}) differs by ${gap} extra alerts per image.`;
  const percent = value => value == null ? "—" : `${(value * 100).toFixed(1)}%`;
  const labels = { baseline: "ChangeFormer 0.50", hybrid: "ChangeFormer + AnyChange" };
  el("comparison-rows").replaceChildren(...Object.entries(methods).map(([name, result]) => {
    const row = document.createElement("tr");
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = labels[name] || `ChangeFormer ${name.replace("lower_", "")}`;
    row.append(label);
    const pixel = result.pixel_metrics;
    for (const value of [
      result.recovered, percent(result.missed_recovered_fraction), result.extra_false_alerts_per_image.toFixed(2),
      result.boundary_improvements, percent(pixel.precision), percent(pixel.recall), percent(pixel.changed_f1),
      percent(pixel.iou),
    ]) {
      row.insertCell().textContent = value;
    }
    return row;
  }));
}

function renderRun() {
  stopReplay();
  const run = selectedRun();
  const metrics = el("run-metrics");
  metrics.replaceChildren();
  el("curve-section").hidden = !run?.curve.length;
  el("run-report").hidden = !run?.has_report;
  if (run?.has_report) el("report-link").href = `/api/experiment-report?run=${encodeURIComponent(run.name)}`;
  renderComparison(run?.comparison);
  if (!run) {
    el("run-detail").textContent = "No saved runs found.";
    return;
  }
  el("run-detail").textContent = [
    run.status, run.split, run.seconds == null ? null : run.seconds.toFixed(1) + " seconds", run.source,
    run.selection?.selected == null ? null : `${run.selection.selected}/${run.selection.available} pairs (${run.selection.full_split ? "full split" : "subset"})`,
    run.progress?.processed_pairs == null ? null : `${run.progress.processed_pairs}/${run.progress.total_pairs} processed`,
    run.progress?.actual_devices == null ? null : [...new Set(Object.values(run.progress.actual_devices))].join(", "),
    run.progress?.cached_pairs_reused == null ? null : `${run.progress.fresh_pairs} fresh, ${run.progress.cached_pairs_reused} cached`,
  ].filter(Boolean).join(" · ");
  for (const [key, label] of Object.entries(metricLabels)) {
    if (run.metrics[key] == null) continue;
    const card = document.createElement("div");
    card.className = "metric";
    card.append(label);
    const value = document.createElement("strong");
    value.textContent = run.metrics[key].toFixed(key.includes("area_error") ? 1 : 3);
    card.append(value);
    metrics.append(card);
  }
  if (run.curve.length) {
    for (const label of el("curve-legend").children) {
      label.hidden = !run.curve.some(row => Number.isFinite(row[label.dataset.series]));
    }
    el("epoch").max = String(run.curve.length);
    el("epoch").value = el("epoch").max;
    el("play").disabled = run.curve.length < 2;
    drawCurve();
  }
}

async function refreshRuns() {
  try {
    records = await api("/api/experiments");
    el("run").replaceChildren(...records.map((run, index) => new Option(run.name, index)));
    renderRun();
  } catch (error) {
    el("run-detail").textContent = error.message;
  }
}

function view(experiments) {
  el("review-view").hidden = experiments;
  el("experiments-view").hidden = !experiments;
  for (const [id, enabled] of [["review-tab", !experiments], ["experiments-tab", experiments]]) {
    el(id).classList.toggle("active", enabled);
    el(id).setAttribute("aria-pressed", String(enabled));
  }
  if (experiments) refreshRuns();
  else stopReplay();
}

el("review-tab").addEventListener("click", () => view(false));
el("experiments-tab").addEventListener("click", () => view(true));
el("refresh").addEventListener("click", refreshRuns);
el("run").addEventListener("change", renderRun);
el("epoch").addEventListener("input", () => { stopReplay(); drawCurve(); });
el("play").addEventListener("click", () => {
  if (replay) return stopReplay();
  el("epoch").value = "1";
  drawCurve();
  el("play").textContent = "Pause";
  replay = setInterval(() => {
    const next = Number(el("epoch").value) + 1;
    if (next > Number(el("epoch").max)) return stopReplay();
    el("epoch").value = String(next);
    drawCurve();
  }, 110);
});

api("/api/info").then(info => {
  state.models = info.models;
  el("model").replaceChildren(new Option("Select a model", ""), ...info.models.map(model => new Option(model.label, model.id)));
  el("model").value = info.default_model ?? "";
  fillRuns(info.default_run ?? "");
  el("sample").replaceChildren(...info.sample_ids.map(id => new Option(id, id)));
  if (info.sample_ids.includes("3431")) el("sample").value = "3431";
  if (!info.default_run) {
    status(info.models.length ? "Select a model and inference run." : "No inference runs are available.");
  }
  updateButtons();
}).catch(error => status(error.message, true));
updateButtons();
