"use strict";

let defaults, limits, draft, result, controller, timer;
let workspace, savePending = false, restored = false, incompleteRun = false;
let designs, currentDesign, previousInputs;
let solution = "transient";  // or "steady", where the backend offers it

function labelDesign(id) {
  currentDesign = id;
  $("design").value = id;
  $("designNote").textContent = designs[id]?.description || "";
  $("designNote").hidden = !$("designNote").textContent;
}

function message(text = "") {
  $("message").textContent = text;
  $("message").hidden = !text;
}

function status(text) {
  $("status").textContent = text;
  $("status").dataset.busy = text !== "Complete";
}

function changed() {
  launchControls();
  remember();
  message();
  if (currentDesign) labelDesign("");
  if (result && !controller) status("Inputs changed");
}

const jetDemo = location.hash === "#jet";
const charts = [
  chart("temperature","#de622b"),
  chart(jetDemo ? "pressure" : "evaporation","#2674cb"),
  chart(jetDemo ? "reverse_volume" : "recovery","#008776")
];

const clockTime = t=>Number(t.toFixed(8))+" s";

// The launch is entered as a time. The case stores it as a whole solver step.
let launchAt = 0;  // s
const seconds = t=>Number.isFinite(t) ? Number(t.toFixed(8)) : "";

function showLaunch() {
  launchAt = draft.trajectory_step*draft.dt;
  $("launchAt").value = seconds(launchAt);
}

/** Keep the launch time when the time step changes. */
function relaunch() {
  if (!(draft.dt>0) || !Number.isFinite(launchAt)) return;
  draft.trajectory_step = Math.round(launchAt/draft.dt);
  $("launchAt").value = seconds(draft.trajectory_step*draft.dt);
}

function launchControls() {
  const frame = result?.frames[+$("time").value];
  const last = Math.ceil(draft.duration/draft.dt-1e-12)-1;
  const step = draft.trajectory_step;
  const valid = Number.isFinite(last) && Number.isInteger(step) && step>=0 && step<=last;
  const latest = clockTime(last*draft.dt);
  $("launchPanel").hidden = !patch("atomizer").feed || solution==="steady";
  $("launchAt").disabled = !!controller;
  $("launchAt").max = Number.isFinite(last) ? seconds(last*draft.dt) : 0;
  $("useFrame").disabled = !!controller || !frame || frame.step>last || draft.dt!==result.case.dt;
  $("useFrame").textContent = frame ? "Use "+clockTime(frame.step*result.case.dt) : "Use current frame";
  const actual = result?.case.trajectory_step ?? 0;
  const applied = clockTime(actual*(result?.case.dt ?? 0));
  let note = "Choose a time before the end of the run. Only the diagnostic droplets start here.";
  if (!valid) note = Number.isFinite(last) && last>=0 ? "Enter a time from 0 to "+latest+"." : "Check the duration and time step.";
  else if (frame && (step!==actual || draft.dt!==result.case.dt))
    note = "Run simulation to apply. Current results launch at "+applied+".";
  else if (frame && frame.step<actual) note = "Before launch. Move playback to "+applied+" or later.";
  else if (!controller) note = "Scrub to an earlier frame or enter a time from 0 to "+latest+". Run simulation to apply.";
  $("launchNote").textContent = note;
}

$("launchAt").oninput = ()=>{
  launchAt = $("launchAt").valueAsNumber;
  draft.trajectory_step = Math.round(launchAt/draft.dt);
  changed();
};
$("useFrame").onclick = ()=>{
  pause();
  draft.trajectory_step = result.frames[+$("time").value].step;
  showLaunch();
  changed();
};

function show() {
  launchControls();
  const index = +$("time").value;
  const frame = result?.frames[index];
  if (!frame) return;
  result.draw(frame,index);
  if (!$("drying").hidden) dryingPanel(result.case,result.frames.slice(0,index+1));
  $("timestamp").textContent = result.steady
    ? "Iteration "+frame.step+(frame.converged ? " · steady state" : " · residual "+frame.residual.toExponential(1))
    : frame.time.toFixed(3)+" / "+result.case.duration+" s";
  monitor(frame);
}

function monitor(frame) {
  $("drop").innerHTML = reading(frame,"pressure");
  $("reverse").innerHTML = reading(frame,"reverse_volume");
  const peak = Math.max(frame.peak_courant,frame.peak_spray_courant);
  $("courant").textContent = result.steady ? "—"
    : compact(frame.peak_courant)+" / "+compact(frame.peak_spray_courant);
  $("stepEstimate").textContent = result.steady
    ? "Steady solve · scaled residual "+frame.residual.toExponential(2)
    : peak ? "Estimated step for peak Co ≈ 1 · "+compact(result.case.dt/peak)+" s"
    : "Waiting for transport";
  $("continuity").textContent = frame.continuity.toExponential(3);
  $("moisture").innerHTML = reading(frame,"moisture");
  $("step").textContent = (result.steady ? "Iteration " : "Step ")+frame.step;
  outletHistogram(frame);
  economicsPanel(frame);
  sensitivityChart(result);
  charts.forEach(render=>render(frame,result));
  $("error").textContent = "Max "+d3.format(".1e")(d3.max(Object.values(frame.errors)));
  $("balances").replaceChildren();
  for (const [k,v] of Object.entries(frame.errors)) {
    const row = document.createElement("div");
    row.className = "row";
    row.append(k,document.createElement("span"));
    row.lastChild.textContent = v.toExponential(3);
    $("balances").append(row);
  }
}

function pause() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = "▶";
}
$("play").onclick = () => {
  if (timer || !result?.frames.length) return pause();
  const t = $("time");
  if (t.value === t.max) t.value = 0;
  $("play").textContent = "Ⅱ";
  timer = setInterval(()=>{
    t.stepUp();
    remember();
    show();
    if (t.value === t.max) pause();
  },80);
};
$("view").onchange = ()=>{
  if ($("view").value==="spatial") $("paths").checked = true;
  show();
};
$("time").oninput = () => { pause(); show(); remember(); };
for (const id of ["paths","mesh","vectors","interval"]) $(id).onchange = show;
for (const id of ["phase","quantity","component","wrt"]) $(id).onchange = ()=>{
  const value = $(id).value;
  const influence = picked.phase==="influence";
  const slot = id==="quantity" && influence ? "output" : id==="component" && influence ? "source" : id;
  picked[slot] = value;
  show();
  remember();
};
const detailTabs = Array.from(document.querySelectorAll("#detailTabs button"));
detailTabs.forEach(button=>button.onclick = ()=>{
  for (const other of detailTabs) {
    other.classList.toggle("selected",other===button);
    other.setAttribute("aria-selected",other===button);
    $(other.dataset.panel).hidden = other!==button;
  }
  if (button.dataset.panel==="drying") show();
  remember();
});
$("sensitivityOutput").onchange = ()=>{ sensitivityChart(result); remember(); };
for (const id of ["sensitivityUnit","fieldUnit"]) $(id).onchange = ()=>{
  setSensitivityUnit($(id).value);
  show();
  remember();
};

async function run() {
  if (controller) return controller.abort();
  pause();
  message();
  controller = new AbortController();
  launchControls();
  incompleteRun = true;
  remember();
  status("Running");
  $("run").textContent = "■  Stop simulation";
  for (const id of ["play","time","download","load","reset","design","undoDesign"]) $(id).disabled = true;
  document.querySelector(".panes").inert = true;
  try {
    const start = performance.now();
    const steady = solution==="steady" && backend.steady;
    const records = steady ? backend.steady(draft,controller.signal) : backend.run(draft,controller.signal);
    $("progress").hidden = false;
    $("done").removeAttribute("value");
    $("percent").textContent = "Preparing mesh";
    $("elapsed").textContent = $("snapshot").textContent = "";
    let last = 0, pending = false;
    for await (const data of records) {
      if (data.error) throw Error(data.error);
      if (data.grid) {
        result = {...data,frames:[],history:[]};
        result.draw = chamber(result);
        continue;
      }
      if (data.note) {
        $("percent").textContent = data.note;
        $("elapsed").textContent = ((performance.now()-start)/1000).toFixed(1)+" s elapsed";
        continue;
      }
      if (data.sensitivity) {
        // The steady state is complete. Its sensitivities follow one input at a time.
        const {done,total,input} = data.sensitivity;
        $("done").value = done/total;
        $("percent").textContent = "Sensitivity "+(done+1)+"/"+total+" · "+input;
        $("elapsed").textContent = ((performance.now()-start)/1000).toFixed(1)+" s elapsed";
        continue;
      }
      if (data.sensitivities && !data.fields) {
        result.frames.at(-1).sensitivities = data.sensitivities;
        show();
        continue;
      }
      const {fields,tracks,path,trajectories,tangents,...sample} = data.progress || data;
      result.history.push(sample);
      if (fields) {
        result.frames.push(data);
        $("time").max = result.frames.length-1;
        $("time").value = $("time").max;
        pending = true;
      }
      const now = performance.now();
      if (now-last<70 && !data.progress) continue;
      last = now;
      if (pending) {
        show();
        pending = false;
      }
      if (data.progress) monitor(sample);
      $("elapsed").textContent = ((now-start)/1000).toFixed(1)+" s elapsed";
      if (result.steady) {
        // Convergence is not linear in the iterations. Show the residual on a log scale.
        const target = Math.log10(result.tolerance ?? 1e-9);
        $("done").value = Math.min(1,Math.max(0,Math.log10(sample.residual)/target));
        $("percent").textContent = "Iteration "+sample.step+" · residual "+sample.residual.toExponential(1);
        $("snapshot").textContent = "Showing iteration "+result.frames.at(-1).step;
        continue;
      }
      const fraction = sample.time/result.case.duration;
      $("done").value = fraction;
      const steps = data.steps || Math.ceil(result.case.duration/result.case.dt-1e-12);
      $("percent").textContent = (100*fraction).toFixed(1)+"% · "+sample.step+"/"+steps;
      $("snapshot").textContent = "Showing field at "+result.frames.at(-1).time.toFixed(4)+" s";
    }
    const final = result.frames.at(-1);
    if (final?.warning) message(final.warning);
    if (result.steady ? !final?.converged : Math.abs(final.time-result.case.duration)>1e-8) throw Error("Incomplete stream");
    const {draw,...completed} = result;
    await workspace.results(completed);
    incompleteRun = false;
    status("Complete");
  } catch (e) {
    status(controller.signal.aborted ? "Stopped" : "Run failed");
    if (!controller.signal.aborted) message(e.message);
    else if (result?.steady && result.frames.at(-1)?.converged) {
      // Stopped among the sensitivities. The steady state itself is complete.
      const {draw,...completed} = result;
      await workspace.results(completed);
      incompleteRun = false;
      status("Complete");
    }
  } finally {
    $("progress").hidden = true;
    controller = null;
    remember();
    document.querySelector(".panes").inert = false;
    $("run").textContent = "▶  Run simulation";
    for (const id of ["play","time","download","load","reset","design","undoDesign"]) $(id).disabled = false;
    $("download").disabled = !result?.frames.length;
    show();
  }
}

function save(name,data) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data,null,name==="case"?2:0)],{type:"application/json"}));
  a.download = "spraydryer-"+name+".json";
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
$("run").onclick = run;
function loadInputs(c, design="") {
  pause();
  previousInputs = {draft, design:currentDesign};
  $("undoDesign").hidden = false;
  edit(c,design);
}
$("design").onchange = e=>{
  const id = e.target.value;
  loadInputs(id==="default" ? defaults : designs[id].case, id);
};
$("undoDesign").onclick = ()=>{
  edit(previousInputs.draft,previousInputs.design);
  previousInputs = null;
  $("undoDesign").hidden = true;
};
$("reset").onclick = () => loadInputs(defaults,"default");
$("load").onclick = () => $("file").click();
$("file").onchange = async e => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    loadInputs((await backend.mesh(JSON.parse(await file.text()))).case);
  } catch(err) { message(err.message); }
  e.target.value = "";
};
$("save").onclick = async () => {
  try {
    save("case",(await backend.mesh(draft)).case);
    message();
  } catch(err) { message(err.message); }
};
$("download").onclick = () => save("results",result);
const checks = ["mesh","vectors","paths"];
const chartSelectors = ()=>Array.from(document.querySelectorAll("#charts select"));

function storageWarning(text) {
  $("storageWarning").textContent = text;
  $("storageWarning").hidden = false;
}

function remember() {
  if (!restored || savePending) return;
  savePending = true;
  // Some edits rebuild the controls. Save after their handlers finish.
  queueMicrotask(()=>{
    savePending = false;
    workspace.save({
      draft, design:currentDesign, previousInputs, solution,
      tab:document.querySelector("#setup .tabs .selected").dataset.tab,
      detail:document.querySelector("#detailTabs .selected").dataset.panel,
      inlet:$("inlets").value, wall:$("wallControls").querySelector("select").value,
      splitter:!$("splitter").hidden, segment:$("segment").value, position:$("position").value,
      picked, frame:incompleteRun ? null : +$("time").value,
      overlays:Object.fromEntries(checks.map(id=>[id,$(id).checked])),
      charts:chartSelectors().map(el=>el.value),
      sensitivity:$("sensitivityOutput").value || sensitivityChoice, sensitivityUnit,
      balances:document.querySelector("#monitor details").open,
      view:$("view").value, orbit:$("orbit").value, tilt:$("tilt").value,
      ray:pickedRay, rayMetric:$("rayMetric").value, interval:$("interval").value,
      incompleteRun
    });
  });
}

function restoreInputs(state) {
  if (state.solution==="steady" && backend.steady) solution = "steady";
  sensitivityChoice = state.sensitivity ?? null;
  setSensitivityUnit(state.sensitivityUnit==="unit" ? "unit" : "relative");
  edit(state.draft,state.design);
  previousInputs = state.previousInputs;
  $("undoDesign").hidden = !previousInputs;
  document.querySelectorAll("#setup .tabs button").forEach(button=>{
    if (button.dataset.tab===state.tab) button.click();
  });
  if (inlets(draft)[+state.inlet]) boundaries(+state.inlet);
  const wall = $("wallControls").querySelector("select");
  if (wall.options[+state.wall]) {
    wall.value = state.wall;
    wall.onchange();
  }
  $("splitter").hidden = !state.splitter;
  if (state.segment!=null) $("segment").value = state.segment;
  $("position").value = state.position ?? 50;
  for (const id of checks) $(id).checked = state.overlays?.[id] ?? $(id).checked;
  document.querySelector("#monitor details").open = Boolean(state.balances);
  const restoreOption = (el,key)=>{
    if (Array.from(el.options).some(o=>o.value===key)) el.value = key;
  };
  chartSelectors().forEach((el,i)=>restoreOption(el,state.charts?.[i]));
  for (const id of ["orbit","tilt"]) if (state[id]!=null) $(id).value = state[id];
  for (const id of ["view","rayMetric","interval"]) restoreOption($(id),state[id]);
  if (state.ray!=null) pickedRay = +state.ray;
  Object.assign(picked,state.picked);
  detailTabs.find(button=>button.dataset.panel===state.detail)?.click();
}

async function restoreRun(state) {
  const saved = await workspace.results();
  if (saved?.frames?.length) {
    result = {...saved,draw:chamber(saved)};
    $("time").max = saved.frames.length-1;
    $("time").value = state.frame ?? $("time").max;
    for (const id of ["time","play","download"]) $(id).disabled = false;
    show();
    if (saved.frames.at(-1).warning) message(saved.frames.at(-1).warning);
    const matches = JSON.stringify(draft)===JSON.stringify(saved.case);
    status(matches ? "Complete" : "Inputs changed");
  } else {
    $("timestamp").textContent = "Run simulation to view results";
    status("Ready");
  }
  if (state.incompleteRun) {
    status("Run interrupted");
    message(saved ? "Run interrupted. Showing the previous completed run."
                  : "Run interrupted. Your inputs were restored.");
  }
}

async function start(data) {
  defaults = data.case;
  limits = data.limits;
  designs = data.designs;
  for (const [id,d] of Object.entries(designs)) $("design").add(new Option(d.name,id));
  const id = new URLSearchParams(location.search).get("design");
  const preset = Object.hasOwn(designs,id) ? id : null;
  workspace = browserWorkspace(jetDemo ? "jet-demo" : preset || "main",storageWarning);
  const state = workspace.load();
  let resume = false;
  if (state?.draft) {
    try {
      restoreInputs(state);
      resume = true;
    } catch {
      storageWarning("The saved workspace could not be restored. Loading the starting case.");
    }
  }
  if (resume) {
    await restoreRun(state);
  } else if (jetDemo) {
    edit((await backend.mesh(await backend.jet())).case);
    Object.assign(picked,{quantity:"velocity",component:"z"});
    $("vectors").checked = true;
  } else if (preset) {
    edit(designs[preset].case,preset);
  } else edit(defaults,"default");

  $("design").disabled = false;
  document.querySelector("main").inert = false;
  document.addEventListener("change",remember);
  $("position").oninput = remember;
  $("setup").addEventListener("click",remember);
  // The native toggle event can arrive after an immediate reload.
  new MutationObserver(remember).observe(document.querySelector("#monitor details"),{
    attributeFilter:["open"]
  });
  restored = true;
}

// The primer is static. Its topic list comes from the headings.
for (const heading of $("theory").querySelectorAll("h3")) {
  const button = document.createElement("button");
  button.textContent = heading.textContent;
  button.onclick = ()=>heading.scrollIntoView();
  $("topics").append(button);
}
$("openTheory").onclick = ()=>$("theory").showModal();
$("closeTheory").onclick = ()=>$("theory").close();
// A click on the backdrop targets the dialog itself.
$("theory").onclick = e=>{ if (e.target===$("theory")) $("theory").close(); };

backend.defaults().then(start).catch(e=>message(e.message));
