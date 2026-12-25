"use strict";
const $ = id => document.getElementById(id);
const svg = id => d3.select($(id));
const compact = d3.format(".3~g");
const line = d3.line();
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

function input(value, label, update, bounds) {
  const el = document.createElement("input");
  el.setAttribute("aria-label", label);
  if (bounds) {
    Object.assign(el, {type:"number", min:bounds[0], max:bounds[1], step:"any"});
  } else el.maxLength = 40;
  el.value = value;
  el.oninput = () => {
    update(bounds ? el.valueAsNumber : el.value);
    changed();
  };
  return el;
}

function group(parent, title, labels, target = draft, onEdit = ()=>{}) {
  const heading = document.createElement("h3");
  heading.className = "group";
  heading.textContent = title;
  $(parent).append(heading);
  for (const [key,label] of Object.entries(labels)) {
    const row = document.createElement("label");
    row.append(label,input(target[key],label,v => { target[key] = v; onEdit(); },limits[key]));
    $(parent).append(row);
  }
}

const patch = (kind,c=draft) => c.patches.find(p=>p.kind===kind);
const inlets = c => c.patches.filter(p=>p.kind==="gas_inlet").sort((a,b)=>a.inner-b.inner);
const walls = () => draft.patches.filter(p=>p.kind==="wall").sort((a,b)=>a.segment-b.segment);
const inletColor = i => ["#49cdb9","#ffb456","#ad9afa","#68bafa"][i%4];

function nextName(prefix) {
  let i = 1;
  while (draft.patches.some(p=>p.name.trim()===prefix+" "+i)) i++;
  return prefix+" "+i;
}

function splitInlet(inlet, name) {
  const {inner,outer,air,swirl} = inlet;
  const mid = +((inner+outer)/2).toFixed(8);
  if (!(mid>inner && mid<outer && air>=0.002)) return null;
  // Divide total dry flow using the same pipe profile as the solver.
  const flux = x=>2*x*x-x**4;
  const share = (flux(mid)-flux(inner))/(flux(outer)-flux(inner));
  const rate = Math.max(0.001,Math.min(air-0.001,+(air*share).toFixed(10)));
  const next = {...inlet,name,inner:mid,air:+(air-rate).toFixed(10)};
  Object.assign(inlet,{outer:mid,air:rate,swirl:+(swirl*mid/outer).toFixed(10)});
  return next;
}

function removeInlet(c,active) {
  const gas = inlets(c);
  if (gas.length===1) return;
  const inlet = gas[active];
  if (active) gas[active-1].outer = inlet.outer;
  else gas[1].inner = inlet.inner;
  c.patches.splice(c.patches.indexOf(inlet),1);
}

function swirlControl(p, speed) {
  const key = "swirl", angle = "swirl_angle";
  const row = document.createElement("div");
  row.className = "row swirl";
  const mode = document.createElement("select");
  mode.setAttribute("aria-label","Gas swirl input");
  mode.add(new Option("Rim swirl (m/s)",key));
  mode.add(new Option("Swirl angle (°)",angle));
  mode.value = p[angle] == null ? key : angle;
  function render() {
    const field = mode.value;
    const value = input(p[field],mode.selectedOptions[0].text,v=>p[field]=v,limits[field]);
    row.replaceChildren(mode,value);
  }
  mode.onchange = () => {
    if (mode.value===angle) {
      p[angle] = +Math.max(-85,Math.min(85,Math.atan2(p[key],speed())*180/Math.PI)).toFixed(4);
    } else {
      p[key] = +(speed()*Math.tan(p[angle]*Math.PI/180)).toFixed(5);
      p[angle] = null;
    }
    changed();
    render();
  };
  render();
  $("conditions").append(row);
}

function wallControls() {
  const box = $("wallControls");
  if (!box) return;
  const segments = walls();
  box.replaceChildren();
  const select = document.createElement("select");
  select.setAttribute("aria-label","Wall segment");
  segments.forEach((p,i)=>select.add(new Option((i+1)+" → "+(i+2)+" · "+p.name,i)));
  const form = document.createElement("div");
  function render() {
    const wall = segments[select.selectedIndex];
    form.replaceChildren();
    for (const [key,label] of [["heat_transfer","U (W/m² K)"],["ambient","Ambient (°C)"]]) {
      const row = document.createElement("label");
      row.append(label,input(wall[key],label,v=>wall[key]=v,limits[key]));
      form.append(row);
    }
    const all = document.createElement("button");
    all.className = "plain";
    all.textContent = "Apply to all segments";
    all.onclick = () => {
      for (const p of segments) {
        p.heat_transfer = wall.heat_transfer;
        p.ambient = wall.ambient;
      }
      changed();
      all.textContent = "Applied to all segments";
    };
    form.append(all);
  }
  select.onchange = render;
  box.append(select,form);
  render();
}

function boundaries(active=0) {
  const gas = inlets(draft), inlet = gas[active];
  const pane = $("conditions");
  pane.innerHTML = `
    <div class="row"><h3>Gas inlets</h3><button class="plain" id="split">+ Split inlet</button></div>
    <div id="bands"></div>
    <div class="row"><select id="inlets" aria-label="Gas inlet"></select>
      <button class="plain" id="remove">Remove</button></div>`;
  const select = $("inlets");
  gas.forEach((p,i)=>select.add(new Option(p.name,i)));
  select.selectedIndex = active;
  select.onchange = () => boundaries(select.selectedIndex);
  function paint() {
    $("bands").replaceChildren(...gas.map((p,i)=>{
      const band = document.createElement("button");
      band.style.width = 100*(p.outer-p.inner)+"%";
      band.style.background = inletColor(i);
      band.title = p.name+" · "+p.inner+"–"+p.outer+" R";
      band.setAttribute("aria-label",band.title);
      band.classList.toggle("active",i===active);
      band.onclick = () => boundaries(i);
      return band;
    }));
  }
  paint();
  // Each interior edge belongs to both neighbours.
  for (const [key,label,neighbor,other] of [
    ["inner","Inner radius / R",gas[active-1],"outer"],
    ["outer","Outer radius / R",gas[active+1],"inner"]
  ]) {
    const row = document.createElement("label");
    const edge = input(inlet[key],label,v=>{
      inlet[key] = neighbor[other] = v;
      paint();
    },limits[key]);
    edge.disabled = !neighbor;
    row.append(label,edge);
    pane.append(row);
  }
  $("split").onclick = () => {
    const next = splitInlet(inlet,nextName("Inlet"));
    if (!next) return message("Check the inlet width and flow before splitting.");
    draft.patches.push(next);
    changed();
    boundaries(active+1);
  };
  $("remove").disabled = gas.length===1;
  $("remove").onclick = () => {
    removeInlet(draft,active);
    changed();
    boundaries(Math.max(0,active-1));
  };
  group("conditions","Gas conditions",{
    name:"Patch", air:"Dry air (kg/s)", air_temp:"Temperature (°C)",
    humidity:"Vapour (kg/kg dry air)"
  },inlet,()=>{
    select.options[active].text = inlet.name;
    paint();
  });
  // Bulk inlet speed of humid air as an ideal gas at 1 atm.
  swirlControl(inlet,()=>{
    const w = inlet.humidity, rho = 101325*(1+w)/(287.05*(inlet.air_temp+273.15)*(1+w/0.622));
    return inlet.air*(1+w)/(rho*Math.PI*draft.profile[0][0]**2*(inlet.outer**2-inlet.inner**2));
  });
  if (draft.turbulence==="k-epsilon") {
    group("conditions","Inlet turbulence",{
      intensity:"Intensity (%)", length_scale:"Length scale (m)"
    },inlet);
  }
  const nozzle = patch("atomizer");
  group("conditions","Atomizer",{
    name:"Patch", feed:"Wet feed (kg/s)", solids:"Solids fraction",
    feed_temp:"Temperature (°C)", critical_moisture:"Critical water loading (kg/kg dry)",
    monolayer_moisture:"Sorption monolayer (kg/kg dry)", gab_c:"Sorption GAB C",
    gab_k:"Sorption GAB K",
    diameter:"Droplet diameter (µm)", spray:"Outer radius / local R",
    inner_diameter:"Inner cone diameter (m)",
    depth:"Insertion depth (m)", speed:"Axial speed (m/s)", angle:"Outer half-angle (°)"
  },nozzle,()=>{
    if (nozzle.inner_diameter===0) {
      nozzle.inner_angle = null;
      $("innerAngle").value = "";
    }
    editor();
  });
  const label = document.createElement("label");
  const innerAngle = input(nozzle.inner_angle ?? "","Inner half-angle (°)",v=>{
    nozzle.inner_angle = Number.isFinite(v) ? v : null;
    editor();
  },limits.inner_angle);
  innerAngle.id = "innerAngle";
  label.append("Inner half-angle (°)",innerAngle);
  pane.append(label);
  pane.insertAdjacentHTML("beforeend",'<p id="cone"></p>');
  pane.insertAdjacentHTML("beforeend","<p>Droplets launch without swirl and can acquire it through gas drag.</p>");
  pane.insertAdjacentHTML("beforeend",`
    <h3 class="group">Wall heat exchange</h3>
    <div id="wallControls"></div>
    <p>Set U to 0 for an insulated segment. Positive heat flow warms the gas.</p>`);
  wallControls();
  group("conditions","Outlet",{name:"Patch · 0 Pa gauge"},patch("outlet"));
  group("conditions","Symmetry",{name:"Axis patch"},patch("axis"),editor);
  editor();
}

function solutionControls() {
  if (!backend.steady) return;
  $("solver").insertAdjacentHTML("beforeend",`
    <h3 class="group">Solution</h3>
    <label>Solve for <select id="solution">
      <option value="transient">Transient run</option>
      <option value="steady">Steady state</option>
    </select></label>
    <p id="solutionNote"></p>`);
  const select = $("solution");
  const note = ()=>{
    $("solutionNote").textContent = solution==="steady" ? backend.steadyNote
      : "Marches the balances in time from a chamber full of inlet gas.";
  };
  select.value = solution;
  note();
  select.onchange = ()=>{
    solution = select.value;
    note();
    changed();
  };
}

function turbulenceControls() {
  $("solver").insertAdjacentHTML("beforeend",`
    <h3 class="group">Turbulence</h3>
    <label>Gas model <select id="turbulence">
      <option value="laminar">Laminar</option>
      <option value="k-epsilon">k–ε</option>
    </select></label>
    <div id="mixing">
      <p>Set intensity and length scale for each gas inlet in Boundaries.</p>
      <label>Droplet diffusion <input type="checkbox" id="dispersion"></label>
      <label id="schmidt">Particle Schmidt number</label>
      <p>Lower values increase spreading. View Particle loading to see the
      dispersed spray. Paths show deterministic launch trajectories.</p>
    </div>`);
  const model = $("turbulence"), diffusion = $("dispersion");
  model.value = draft.turbulence;
  diffusion.checked = draft.drop_diffusion;
  const sc = input(draft.particle_schmidt,"Particle Schmidt number",
    v=>draft.particle_schmidt=v,limits.particle_schmidt);
  $("schmidt").append(sc);
  $("mixing").hidden = model.value==="laminar";
  sc.disabled = !diffusion.checked;
  model.onchange = () => {
    draft.turbulence = model.value;
    $("mixing").hidden = model.value==="laminar";
    boundaries($("inlets").selectedIndex);
    changed();
  };
  diffusion.onchange = () => {
    draft.drop_diffusion = diffusion.checked;
    sc.disabled = !diffusion.checked;
    changed();
  };
}

function edit(c, design="") {
  draft = structuredClone(c);
  draft.economics = {...defaults.economics,...draft.economics};
  if (!("trajectory_step" in draft)) draft.trajectory_step = 0;
  showLaunch();
  boundaries();
  // Kept across rebuilds of the pane, to sit with the time integration.
  const launch = $("launchPanel");
  $("solver").replaceChildren();
  solutionControls();
  turbulenceControls();
  group("solver","Mesh",{nr:"Radial rings", nz:"Axial rows"});
  $("solver").insertAdjacentHTML("beforeend",`
    <label>Spray mesh <select id="sprayMesh">
      <option value="fit">Fit nozzle rims</option>
      <option value="cell">Chamber grid</option>
    </select></label>
    <p>For a small nozzle, Chamber grid distributes the spray over intersecting
    cells without adding thin rings. It averages detail near the nozzle.
    Gas inlet edges and injection depth stay fitted.</p>`);
  $("sprayMesh").value = draft.fit_nozzle ? "fit" : "cell";
  $("sprayMesh").onchange = e=>{
    draft.fit_nozzle = e.target.value==="fit";
    changed();
  };
  group("solver","Time integration",{duration:"Duration (s)",dt:"Time step (s)"},draft,relaunch);
  $("solver").append(launch);
  $("solver").insertAdjacentHTML("beforeend",
    `<p>Transient low-Mach Navier–Stokes for an ideal gas, with swirl and spray feedback.
    Each step checks local continuity and the five inventory balances.</p>
    <p>Up to ${limits.nr[1]} rings × ${limits.nz[1]} rows and 100,000 steps.
    Rows and rings increase automatically to fit boundaries. Angles accept decimals.</p>
    <p>Check gas and spray Courant numbers. Values above one can blur
    transients. Compare with half the time step to check accuracy.</p>
    <p><a href="#jet" target="_blank" rel="noopener">Open jet recirculation demo ↗</a></p>`);
  $("costs").replaceChildren();
  group("costs","Prices and recovery · assumed values",economicsLabels,draft.economics);
  $("splitter").hidden = true;
  vertices();
  changed();
  labelDesign(design);
}

document.querySelectorAll("#setup .tabs button").forEach(button => button.onclick = () => {
  document.querySelectorAll("#setup .tabs button").forEach(b => {
    b.classList.toggle("selected",b === button);
    $(b.dataset.tab).hidden = b !== button;
  });
});

function vertices() {
  const {profile} = draft, segments = walls();
  $("vertices").replaceChildren();
  $("segment").replaceChildren(...segments.map((p,i)=>new Option((i+1)+" → "+(i+2)+" · "+p.name,i)));
  wallControls();
  profile.forEach(([r,z],i) => {
    const row = document.createElement("div");
    row.className = "vertex";
    const depth = input(z,"Depth "+i,v => { profile[i][1] = v; editor(); },[0,20]);
    depth.disabled = i === 0;
    row.append(String(i+1),input(r,"Radius "+i,v => { profile[i][0] = v; editor(); },[0.001,5]),depth);
    if (segments[i]) row.append(input(segments[i].name,"Segment "+(i+1)+" to "+(i+2),v => {
      segments[i].name = v;
      $("segment").options[i].text = (i+1)+" → "+(i+2)+" · "+v;
      wallControls();
    }));
    else row.append("Outlet");
    if (i && profile.length > 2) {
      const del = document.createElement("button");
      del.textContent = "×";
      del.title = "Delete vertex "+(i+1);
      del.onclick = () => {
        profile.splice(i,1);
        const removed = segments.splice(Math.min(i,segments.length-1),1)[0];
        draft.patches.splice(draft.patches.indexOf(removed),1);
        segments.forEach((p,j)=>p.segment=j);
        changed();
        vertices();
      };
      row.append(del);
    }
    $("vertices").append(row);
  });
  $("add").disabled = profile.length >= 48;
  editor();
}

function splitWall(c,i,t,name) {
  const a = c.profile[i], b = c.profile[i+1];
  const point = a.map((v,j)=>+(v+t*(b[j]-v)).toPrecision(14));
  if (c.profile.length>=48 || !point.every(Number.isFinite) ||
      point[1]-a[1] < 0.0001-1e-12 || b[1]-point[1] < 0.0001-1e-12) return false;
  const original = c.patches.find(p=>p.kind==="wall" && p.segment===i);
  c.profile.splice(i+1,0,point);
  for (const p of c.patches) if (p.kind==="wall" && p.segment>i) p.segment++;
  c.patches.push({...original,segment:i+1,name});
  return true;
}

function insert(i,t) {
  if (!splitWall(draft,i,t,nextName("Wall"))) {
    return message("Keep adjacent vertices at least 0.1 mm apart, with up to 48 vertices.");
  }
  $("splitter").hidden = true;
  changed();
  vertices();
}

$("add").onclick = () => $("splitter").hidden = !$("splitter").hidden;
$("insert").onclick = () => insert(+$("segment").value,$("position").valueAsNumber/100);

function autoInnerAngle(nozzle,outerDiameter) {
  const slope = Math.tan(nozzle.angle*Math.PI/180)*nozzle.inner_diameter/outerDiameter;
  return Math.atan(slope)*180/Math.PI;
}

// Draw the active part of one half of the nozzle and its launch directions.
function conePath(nozzle,R,X,h,length,sign=1) {
  const outer = nozzle.spray*R, inner = nozzle.inner_diameter/2;
  if (!(inner>=0 && inner<outer)) return "";
  const ray = (r,angle)=>{
    const a = angle*Math.PI/180;
    const start = X(sign*r);
    return line([[start,h],[start+sign*length*Math.sin(a),h+length*Math.cos(a)]]);
  };
  const innerAngle = nozzle.inner_angle ?? autoInnerAngle(nozzle,2*outer);
  return line([[X(sign*inner),h],[X(sign*outer),h]])+ray(outer,nozzle.angle)
    +(inner ? ray(inner,innerAngle) : "");
}

function axisTitle(g,x,y,text,anchor="middle") {
  return g.append("text").attr("class","axisTitle").attr("x",x).attr("y",y)
    .attr("text-anchor",anchor).text(text);
}

// Place the long quantity name above the y axis to keep small charts legible.
function chartTitles(g,horizontal,vertical,wide=false) {
  axisTitle(g,wide ? 60 : 56,13,vertical,"start");
  axisTitle(g,wide ? 226 : 172,wide ? 175 : 125,horizontal);
  g.attr("aria-label",vertical+" versus "+horizontal);
}

function editor() {
  const g = svg("editor");
  g.selectAll("*").remove();
  const p = draft.profile;
  if (!p.flat().every(Number.isFinite)) return;
  const scale = Math.min(151/Math.max(0.03,d3.max(p,d=>d[0])),150/Math.max(0.01,d3.max(p,d=>d[1])));
  const x = r => 90+r*scale, y = z => 20+z*scale;
  const outline = () => [[0,0],...p,[0,p.at(-1)[1]]].map(([r,z])=>[x(r),y(z)]);
  const path = g.append("path").attr("fill","#cbeee9").attr("stroke","#008878").attr("stroke-width",1.8);
  const axis = g.append("path").attr("stroke","#537780").attr("stroke-dasharray","4 3");
  axisTitle(g,7,12,"Depth z (m) ↓","start");
  axisTitle(g,171,206,"Radius r (m) →");
  const xAxis = g.append("g").attr("transform","translate(0,177)");
  const yAxis = g.append("g").attr("transform","translate(66,0)");
  xAxis.call(d3.axisBottom(d3.scaleLinear([0,151/scale],[90,241])).ticks(3).tickSize(3).tickFormat(compact));
  yAxis.call(d3.axisLeft(d3.scaleLinear([0,150/scale],[20,170])).ticks(4).tickSize(3).tickFormat(compact));
  g.append("text").attr("transform","translate(83,95) rotate(-90)").attr("text-anchor","middle").text(patch("axis").name);
  const edges = g.selectAll(".edge").data(p.slice(1)).join("path").attr("class","edge")
    .on("click",function(e,d) {
      const i = p.indexOf(d)-1;
      const [px,py] = d3.pointer(e,g.node());
      const [r,z] = p[i], dr = d[0]-r, dz = d[1]-z;
      insert(i,((px-x(r))*dr+(py-y(z))*dz)/(scale*(dr*dr+dz*dz)));
    });
  const sprayer = g.append("path").attr("stroke","#bc5d27").attr("stroke-width",2)
    .attr("fill","none").attr("pointer-events","none");
  const points = g.append("g").selectAll("g").data(p).join("g");
  points.append("circle").attr("r",5);
  points.append("text").attr("x",10).attr("y",4).text((_,i)=>i+1);
  function paint() {
    const profile = outline();
    path.attr("d",line(profile));
    edges.attr("d",(_,i)=>line(profile.slice(i+1,i+3)));
    const nozzle = patch("atomizer");
    const {depth,spray,angle,inner_diameter} = nozzle;
    const R = d3.scaleLinear(p.map(d=>d[1]),p.map(d=>d[0])).clamp(true)(depth);
    const h = y(depth), outer = 2*spray*R;
    const valid = [R,depth,spray,angle,inner_diameter].every(Number.isFinite);
    sprayer.attr("d",valid ? line([[x(0),y(0)],[x(0),h]])+conePath(nozzle,R,x,h,12) : null);
    const field = $("innerAngle");
    field.disabled = !(inner_diameter>0);
    field.max = angle;
    field.placeholder = field.disabled ? "0" : "Auto";
    const info = $("cone");
    if (!valid || inner_diameter<0 || inner_diameter>=outer)
      info.textContent = "Enter an inner diameter from 0 to less than the outer diameter.";
    else if (nozzle.inner_angle!=null && (nozzle.inner_angle<0 || nozzle.inner_angle>angle))
      info.textContent = "Choose an inner half-angle between 0° and "+angle+"°.";
    else if (!inner_diameter)
      info.textContent = "Full cone · Outer diameter "+compact(outer)+" m. Set a positive inner diameter for a hollow cone.";
    else
      info.textContent = "Hollow cone · Outer diameter "+compact(outer)+" m. Leave the inner half-angle blank for auto ("+compact(autoInnerAngle(nozzle,outer))+"°).";
    axis.attr("d",line([outline()[0],outline().at(-1)]));
    points.attr("transform",([r,z])=>"translate("+x(r)+","+y(z)+")");
  }
  points.call(d3.drag().subject((_,[r,z])=>({x:x(r),y:y(z)})).on("drag",(e,d)=>{
    const i = p.indexOf(d);
    d[0] = Math.max(0.001,Math.min(5,+((e.x-90)/scale).toFixed(5)));
    if (i) d[1] = +Math.max(p[i-1][1]+0.0001,Math.min((p[i+1]?.[1]??20.0001)-0.0001,(e.y-20)/scale)).toFixed(6);
    const inputs = $("vertices").children[i].querySelectorAll("input");
    inputs[0].value = d[0];
    inputs[1].value = d[1];
    changed();
    paint();
  }).on("end",editor));
  paint();
}

// The chamber shows one cell field, picked by phase, quantity and, for
// velocities, component. A steady state adds the change of that field for a
// 1 % rise of any input, and a third phase that maps where a source in the
// chamber would change an output.
const phases = {
  gas:["Gas",{
    temperature:["temperature","°C"], velocity:["velocity","m/s"], pressure:["pressure","Pa"],
    humidity:["vapour","kg/kg dry air"], density:["density","kg/m³"], viscosity:["viscosity","µPa·s",1e6],
    k:["turbulent energy k","m²/s²"], epsilon:["dissipation ε","m²/s³"], eddy_viscosity:["eddy viscosity","m²/s"]
  }],
  particle:["Particles",{
    particle_temp:["temperature","°C"], particle:["velocity","m/s"], concentration:["loading","kg/m³"],
    moisture:["water loading","kg/kg dry"], diameter:["diameter","µm"], drop_diffusivity:["droplet diffusivity","m²/s"]
  }]
};
const velocities = {velocity:"gas", particle:"particle"};  // quantity: prefix of its fields
const components = {magnitude:"Magnitude", z:"Axial (down)", r:"Radial", theta:"Swirl"};
const sources = {heat:"Heat", vapour:"Vapour", push:"Downward force"};
/**
 * What 1 % of a source refers to, in the unit of its influence map (kW, g/s, N),
 * and its name. The map is per unit of the source where the reference is zero.
 */
const sourceReference = {
  heat:frame=>[frame.heat_input/1000,"of the heat input","kW"],
  vapour:frame=>[frame.evaporation*1000,"of the evaporation","g/s"],
  push:(frame,c)=>[inletMomentum(c),"of the inlet gas momentum","N"]
};
/** Axial momentum flow of the gas inlets (N). */
function inletMomentum(c) {
  const R = c.profile[0][0];
  return d3.sum(inlets(c),p=>{
    const kelvin = p.air_temp+273.15, y = p.humidity;
    const density = 101325*(1+y)/(287.05*kelvin*(1+y/0.622));
    return (p.air*(1+y))**2/(density*Math.PI*R**2*(p.outer**2-p.inner**2));
  });
}
// An influence map is called influence_<output>_<source>.
const influenceKey = key=>key.match(/^influence_(.+)_([a-z]+)$/);
let picked = {phase:"gas", quantity:"temperature", component:"magnitude", source:"heat", wrt:""};

const componentKeys = quantity=>["z","r","theta"].map(c=>velocities[quantity]+"_"+c);
const hasQuantity = (frame,quantity)=>
  (velocities[quantity] ? componentKeys(quantity)[0] : quantity) in frame.fields;

function setOptions(select,entries,value) {
  if (JSON.stringify(Array.from(select.options,o=>[o.value,o.text]))!==JSON.stringify(entries))
    select.replaceChildren(...entries.map(([key,label])=>new Option(label,key)));
  select.value = entries.some(([key])=>key===value) ? value : entries[0]?.[0] ?? "";
  return select.value;
}

/** Offer what this frame holds, keeping the choice where it can. Returns the choice. */
function fieldOptions(frame) {
  const outputs = [...new Set(Object.keys(frame.fields).map(key=>influenceKey(key)?.[1]).filter(Boolean))];
  const offered = Object.entries(phases).map(([key,[label]])=>[key,label]);
  if (outputs.length) offered.push(["influence","Output influence"]);
  const phase = setOptions($("phase"),offered,picked.phase);
  const influence = phase==="influence";
  const quantity = setOptions($("quantity"),influence
    ? outputs.map(key=>[key,outputMetric(key)[0]])
    : Object.entries(phases[phase][1]).filter(([key])=>hasQuantity(frame,key))
      .map(([key,[label]])=>[key,label.charAt(0).toUpperCase()+label.slice(1)]),
    influence ? picked.output : picked.quantity);
  const vector = !influence && quantity in velocities;
  $("component").hidden = !vector && !influence;
  $("component").setAttribute("aria-label",influence ? "Source in the chamber" : "Velocity component");
  const component = vector || influence ? setOptions($("component"),
    Object.entries(influence ? sources : components), influence ? picked.source : picked.component) : "";
  // One per cent of zero is zero, so inputs at zero are not offered.
  const inputs = influence ? [] : Object.keys(frame.tangents ?? {})
    .filter(name=>result.frames.at(-1).sensitivities.inputs[name]);
  $("wrt").hidden = !inputs.length;
  const wrt = inputs.length ? setOptions($("wrt"),
    [["","Value"],...inputs.map(name=>[name,"Sensitivity to "+inputLabel(name,Infinity)])],picked.wrt) : "";
  $("fieldUnit").hidden = !influence && !wrt;
  return {phase,quantity,component,wrt};
}

/** Values, title, unit and colour rule of the picked field. */
function chosenField(frame) {
  const {phase,quantity,component,wrt} = fieldOptions(frame);
  if (phase==="influence") {
    const metric = outputMetric(quantity), [title,unit,factor] = metric;
    const [reference,name,per] = sourceReference[component](frame,result.case);
    const known = Number.isFinite(reference) && reference!==0;
    const relative = known && sensitivityUnit==="relative" && Boolean(frame[quantity]);
    const size = known ? sensitivity.scale(relative ? "relative" : "unit",reference,metric,frame[quantity]) : factor;
    const shown = (relative ? "%" : unit)+"/"+(known ? "%" : per);
    return {
      values:frame.fields["influence_"+quantity+"_"+component].map(v=>v*size),
      title:title+" for "+sources[component].toLowerCase()+" added here · "+shown+(known ? " "+name : ""),
      unit:shown, centred:true
    };
  }
  const [label,unit,factor=1] = phases[phase][1][quantity];
  const vector = quantity in velocities;
  const keys = vector ? componentKeys(quantity) : [quantity];
  const slopes = wrt ? frame.tangents[wrt] : null;
  let values, base;
  if (vector && component==="magnitude") {
    const [z,r,theta] = keys.map(key=>frame.fields[key]);
    values = base = z.map((v,i)=>Math.hypot(v,r[i],theta[i]));
    // The change of the speed is the change of the velocity along its direction.
    if (slopes) {
      const [dz,dr,dtheta] = keys.map(key=>slopes[key]);
      values = values.map((speed,i)=>speed ? (z[i]*dz[i]+r[i]*dr[i]+theta[i]*dtheta[i])/speed : 0);
    }
  } else {
    const key = vector ? keys[["z","r","theta"].indexOf(component)] : quantity;
    base = frame.fields[key];
    values = slopes ? slopes[key] : base;
  }
  let size = factor, shown = unit;
  if (wrt) {
    // Fields can cross zero, so relative changes refer to the largest value on show.
    const peak = d3.max(base,(v,i)=>phase==="particle" && frame.fields.concentration[i]<=1e-10 ? 0 : Math.abs(v));
    const relative = sensitivityUnit==="relative" && peak>0;
    size = sensitivity.scale(relative ? "relative" : "unit",
      result.frames.at(-1).sensitivities.inputs[wrt],[label,unit,factor],peak);
    shown = relative ? "%/%" : unit+"/%";
  }
  const name = (phase==="gas" ? "Gas " : "Particle ")+
    (vector && component!=="magnitude" ? components[component].toLowerCase().replace(" (down)","")+" " : "")+label;
  return {
    values:size===1 ? values : values.map(v=>v*size),
    title:wrt ? name+" by "+inputLabel(wrt,Infinity)+" · "+shown+(shown==="%/%" ? " of the largest value" : "")
      : name+" · "+unit,
    unit:shown, particle:phase==="particle", centred:Boolean(wrt),
    signed:Boolean(wrt) || (vector && component!=="magnitude")
  };
}

const palette = ["#3843ad","#137ec7","#20c6ca","#94e5b4","#ffe898","#ff944e","#ed4534"];
const signed = ["#214ca1","#39b6d4","#f5f5ee","#ff904d","#b52936"];

/** Unit gas velocity arrows on the slice. In 3D the swirl tips them out of it. */
function arrows(samples,fields,view,toWorld) {
  let path = "";
  for (const [x,y,i,sign] of samples) {
    // The velocity in (x, y, z) at this point of the y = 0 plane, z down.
    const u = sign*fields.gas_r[i], w = fields.gas_z[i];
    const v = view.spatial ? sign*fields.gas_theta[i] : 0;
    const speed = Math.hypot(u,v,w);
    if (speed < 1e-8) continue;
    const h = 5/speed;
    const [tail,tip] = [-h,h].map(t=>view.point(toWorld(x+t*u,t*v,y+t*w),sign));
    const dx = tip[0]-tail[0], dy = tip[1]-tail[1];
    const head = side=>[tip[0]-0.4*dx-side*0.2*dy,tip[1]-0.4*dy+side*0.2*dx];
    path += line([tail,tip])+line([head(1),tip,head(-1)]);
  }
  return path;
}

const rayMetrics = {
  evaporation:["Evaporation","µg/s",1e9],
  drying_rate:["Drying rate","kg/kg dry/s",1],
  moisture:["Water loading","kg/kg dry",1],
  temperature:["Temperature","°C",1],
  gas_temperature:["Surrounding gas","°C",1],
  equilibrium:["Equilibrium loading","kg/kg dry",1],
  diameter:["Diameter","µm",1],
  speed:["Speed","m/s",1],
  water:["Water left","µg",1e9],
  z:["Depth","m",1],
  radius:["Radius","m",1],
  azimuth:["Azimuth","°",180/Math.PI],
  tangential_speed:["Tangential velocity","m/s",1],
  x:["Position x","m",1], y:["Position y","m",1]
};
for (const [key,[name,unit]] of Object.entries(rayMetrics))
  $("rayMetric").add(new Option(name+" · "+unit,key));
const rayNames = ["Inner","Middle","Outer"];
const rayStyles = [
  {color:"#245fbd",light:"#76baff",dash:"2 3"},
  {color:"#007c66",light:"#53efd3",dash:"7 3"},
  {color:"#bc4c13",light:"#ffbf69",dash:null}
];
rayStyles.forEach((style,k)=>{
  const button = document.createElement("button");
  button.style.setProperty("--series",style.color);
  button.innerHTML = '<span>'+rayNames[k]+'</span><strong></strong>';
  button.onclick = ()=>{
    chooseRay(k);
    remember();
  };
  $("rayLegend").append(button);
  style.button = button;
  style.reading = button.querySelector("strong");
});

// Orthographic camera about the chamber center. The gas field remains on
// y=0. Only the diagnostic droplets have out-of-plane coordinates.
function chamberView(plane, guides, canvas, c, R, H, scale) {
  const spatial = $("view").value==="spatial";
  $("camera").hidden = !spatial;
  $("plot").classList.toggle("spatial",spatial);
  $("plot").setAttribute("aria-label",spatial ? "3D trajectories and x–z slice" : "Mirrored chamber section");
  const yaw = spatial ? +$("orbit").value*Math.PI/180 : 0;
  const pitch = spatial ? +$("tilt").value*Math.PI/180 : 0;
  const ca = Math.cos(yaw), sa = Math.sin(yaw), ct = Math.cos(pitch), st = Math.sin(pitch);
  const s = spatial ? Math.min(290/(2*R),345/(H*ct+2*R*st)) : scale;
  const project = (x,y,z)=>[
    220+s*(ca*x-sa*y), 225+s*(ct*(z-H/2)+st*(sa*x+ca*y))
  ];
  // Same affine transform on the raster and its vector overlays.
  const a = ca*s/scale, b = sa*st*s/scale, d = ct*s/scale;
  const matrix = "matrix("+[a,b,0,d,0,0].join(",")+")";
  canvas.style.transform = spatial ? matrix : "";
  canvas.style.opacity = spatial ? 0.7 : 1;
  plane.attr("transform","translate(220 225) "+matrix+" translate(-220 -225)");
  const unproject = (px,py)=>{
    if (Math.abs(a)<1e-6) return [-1,-1];
    const x = (px-220)/a;
    return [220+x,225+(py-225-b*x)/d];
  };
  guides.selectAll("*").remove();
  const top = project(0,0,0)[1], bottom = project(0,0,H)[1];
  const depth = d3.scaleLinear([0,H],[top,bottom]);
  const n = Math.max(1,Math.floor((bottom-top)/48));
  guides.append("g").attr("transform","translate(54,0)")
    .call(d3.axisLeft(depth).ticks(n).tickFormat(compact).tickSize(4));
  axisTitle(guides,5,top-17,"Depth z (m)","start");
  if (!spatial) {
    const across = d3.scaleLinear([-R,R],[220-s*R,220+s*R]);
    guides.append("g").attr("transform","translate(0,"+(bottom+10)+")")
      .call(d3.axisBottom(across).ticks(Math.max(1,Math.floor(2*s*R/45))).tickFormat(compact).tickSize(4));
    axisTitle(guides,220,bottom+42,"Signed radius (m)");
    guides.append("text").attr("x",220).attr("y",top-17).attr("text-anchor","middle")
      .text(patch("atomizer",c).name);
  } else {
    const cage = guides.append("g").attr("fill","none").attr("stroke","#bcdbee");
    for (const [r,z] of c.profile) {
      const ring = Array.from({length:97},(_,i)=>{
        const angle = i*Math.PI/48;
        return project(r*Math.cos(angle),r*Math.sin(angle),z);
      });
      cage.append("path").attr("d",line(ring)).attr("opacity",0.6);
    }
    for (let i=0;i<12;i++) {
      const angle = i*Math.PI/6-yaw;
      const edge = c.profile.map(([r,z])=>project(r*Math.cos(angle),r*Math.sin(angle),z));
      cage.append("path").attr("d",line(edge)).attr("opacity",i%6 ? 0.16 : 0.75);
    }
    // Same camera for the coordinate triad and the trajectories.
    for (const [label,dx,dy,color] of [
      ["x",ca,sa*st,"#ffbd76"],["y",-sa,ca*st,"#77e4c9"],["z",0,ct,"#8ac2ff"]
    ]) {
      const end = [383+31*dx,48+31*dy];
      guides.append("path").attr("d",line([[383,48],end])).attr("stroke",color).attr("stroke-width",2);
      guides.append("circle").attr("cx",end[0]).attr("cy",end[1]).attr("r",2.5).attr("fill",color);
      const offset = label!=="z" && Math.abs(dx)<0.25 ? 13 : 0;
      axisTitle(guides,383+43*dx+offset,52+43*dy,label).style("fill",color);
    }
    axisTitle(guides,383,110,"x, y, z (m)");
    const unit = 10**Math.floor(Math.log10(115/s));
    const length = unit*[5,2,1].find(v=>v*unit*s<=115);
    const start = 220-length*s/2;
    guides.append("path").attr("d","M"+start+",411v8m0,-4h"+(length*s)+"m0,-4v8")
      .attr("stroke","#bcdbee");
    axisTitle(guides,220,436,"Scale · "+compact(length)+" m");
  }
  return {
    spatial, unproject,
    point:(p,sign)=>spatial ? project(p.x,p.y,p.z) : project(sign*p.radius,0,p.z),
    behind:p=>spatial && p.y*ca<0
  };
}

let pickedRay = 2;  // the outer drop
let chooseRay = ()=>{};
// The flight time under the cursor, shared with the Drying tab. Null follows the latest.
let flightAge = null;
let showFlight = ()=>{};

function inspectPaths(layer, frame, index, view) {
  layer.selectAll("*").remove();
  showFlight = ()=>{};
  $("trajectory").hidden = !$("paths").checked || !frame.trajectories.length;
  if ($("trajectory").hidden) return;
  const history = result.frames.slice(0,index+1);
  const rays = frame.trajectories.map((_,k)=>history.flatMap(f=>f.trajectories[k] || []));
  for (const option of $("rayMetric").options) option.disabled = !(option.value in rays[0][0]);
  if ($("rayMetric").selectedOptions[0].disabled) $("rayMetric").value = "evaporation";
  const paths = [];
  for (const [k,ray] of rays.entries()) {
    const group = layer.append("g");
    paths.push(group);
    for (const sign of view.spatial ? [1] : [1,-1]) {
      const pts = ray.map(p=>view.point(p,sign));
      const curve = line(pts);
      group.append("path").attr("d",curve).attr("stroke","#0c2032bb").attr("stroke-width",3.5);
      // Break at plane crossings so the far side reads through the translucent slice.
      let start = 0;
      for (let i=1;i<=ray.length;i++) {
        const far = view.behind(ray[start]);
        if (i<ray.length && far===view.behind(ray[i])) continue;
        group.append("path").attr("d",line(pts.slice(start,i+1))).attr("class","rayLine")
          .attr("opacity",far ? 0.68 : 1).attr("stroke-dasharray",far ? "3 3" : null);
        start = i;
      }
      group.append("path").attr("d",curve).attr("stroke","transparent").attr("stroke-width",10)
        .attr("pointer-events","stroke").attr("data-ray",k).style("cursor","crosshair");
    }
  }
  const plot = svg("trend");
  const all = rays.flat();
  const ages = rays.map(ray=>ray.map(p=>p.age));
  const x = d3.scaleLinear([0,d3.max(all,p=>p.age) || result.case.dt],[58,395]);
  const dots = rays.map((_,k)=>layer.append("circle").attr("fill",rayStyles[k].light)
    .attr("stroke","#172d40").attr("stroke-width",1.3));
  let active, current, side, metric, y, cursor, curves, markers;
  const value = p=>p[metric]*rayMetrics[metric][2];

  function drawHistories() {
    metric = $("rayMetric").value;
    const [quantity,unit] = rayMetrics[metric];
    plot.selectAll("*").remove();
    chartTitles(plot,"Flight time (s)",quantity+" ("+unit+")",true);
    let [lo,hi] = d3.extent(all,value);
    if (hi-lo<1e-10) { lo-=0.5; hi+=0.5; }
    y = d3.scaleLinear([lo,hi],[140,26]).nice(4);
    plot.append("g").attr("transform","translate(58,0)").call(
      d3.axisLeft(y).ticks(4).tickFormat(compact).tickSize(-337));
    plot.selectAll("line").attr("stroke","#e0e9ed");
    plot.append("g").attr("transform","translate(0,144)").call(
      d3.axisBottom(x).ticks(5).tickFormat(compact).tickSize(0));
    plot.selectAll(".domain").remove();
    curves = rays.map((ray,k)=>plot.append("path").attr("class","historyLine")
      .attr("d",line(ray.map(p=>[x(p.age),y(value(p))]))).attr("fill","none")
      .attr("stroke",rayStyles[k].color).attr("stroke-dasharray",rayStyles[k].dash));
    cursor = plot.append("line").attr("y1",26).attr("y2",140)
      .attr("stroke","#526d80").attr("stroke-dasharray","2 3");
    markers = rays.map((_,k)=>plot.append("circle").attr("fill",rayStyles[k].color)
      .attr("stroke","white").attr("stroke-width",1));
  }

  function select(k) {
    active = k;
    if (pickedRay!==k) remember();
    pickedRay = k;
    paths.forEach((g,i)=>{
      g.selectAll(".rayLine").attr("stroke",rayStyles[i].light)
        .attr("stroke-width",i===k ? 2.5 : 1.6);
      curves[i].attr("stroke-width",i===k ? 2.3 : 1.5);
      dots[i].attr("r",i===k ? 4.5 : 3.2);
      markers[i].attr("r",i===k ? 4 : 3);
      rayStyles[i].button.setAttribute("aria-pressed",i===k);
    });
  }

  // Most samples share a time. An outlet crossing can fall between them.
  // Read along the drawn line at that time, never beyond the last point.
  function atAge(k,age) {
    const ray = rays[k];
    if (age>ray.at(-1).age) return null;
    const i = d3.bisectRight(ages[k],age)-1;
    const a = ray[i], b = ray[i+1];
    if (age===a.age || !b) return a;
    const t = (age-a.age)/(b.age-a.age);
    return Object.fromEntries(Object.keys(a).map(key=>[key,a[key]+t*(b[key]-a[key])]));
  }

  function focus(p,sign) {
    current = p;
    side = sign;
    cursor.attr("x1",x(p.age)).attr("x2",x(p.age));
    rays.forEach((_,k)=>{
      const sample = atAge(k,p.age);
      markers[k].attr("display",sample ? null : "none");
      dots[k].attr("display",sample ? null : "none");
      rayStyles[k].reading.textContent = sample
        ? compact(value(sample))+" "+rayMetrics[metric][1] : "Exited";
      if (!sample) return;
      const [px,py] = view.point(sample,sign);
      dots[k].attr("cx",px).attr("cy",py);
      markers[k].attr("cx",x(p.age)).attr("cy",y(value(sample)));
    });
    const stats = [["Flight time",compact(p.age)+" s"],["Simulation time",clockTime(p.time ?? p.age)]];
    for (const [key,[name,unit,multiplier]] of Object.entries(rayMetrics)) {
      if (key in p) stats.push([name,compact(p[key]*multiplier)+" "+unit]);
    }
    $("rayStats").replaceChildren(...stats.map(([name,reading])=>{
      const el = document.createElement("div");
      el.append(document.createElement("small"),document.createElement("strong"));
      el.firstChild.textContent = name;
      el.lastChild.textContent = reading;
      return el;
    }));
  }
  drawHistories();
  select(pickedRay);
  showFlight = age=>focus((age===null ? null : atAge(active,age)) || rays[active].at(-1),side ?? 1);
  showFlight(flightAge);
  // A cursor at the end of the path goes on following the droplet.
  const point = p=>{ flightAge = p.age<rays[active].at(-1).age ? p.age : null; };
  $("rayMetric").onchange = ()=>{
    drawHistories();
    select(active);
    focus(current,side);
  };
  // The three buttons above the histories pick the drop.
  chooseRay = k=>{
    select(k);
    focus(atAge(active,current.age) || rays[active].at(-1),side);
  };
  plot.on("pointermove",function(e){
    const [px,py] = d3.pointer(e,this);
    const distance = p=>Math.abs(x(p.age)-px);
    const age = all.reduce((a,b)=>distance(a)<distance(b) ? a : b).age;
    const samples = rays.map((_,k)=>atAge(k,age));
    const gap = k=>samples[k] ? Math.abs(y(value(samples[k]))-py) : Infinity;
    const nearest = samples.reduce((best,_,k)=>gap(k)<gap(best) ? k : best,active);
    if (!samples[active] || (nearest!==active && gap(nearest)<8)) select(nearest);
    focus(samples[active],1);
    point(samples[active]);
  });
  return (k,px,py)=>{
    if (active!==k) select(k);
    const sign = px<220 ? -1 : 1;
    const distance = p=>{
      const [x,y] = view.point(p,sign);
      return (x-px)**2+(y-py)**2;
    };
    const p = rays[k].reduce((a,b)=>distance(a)<distance(b) ? a : b);
    focus(p,sign);
    point(p);
    if (!$("drying").hidden) drawDrying();
    return rayNames[k]+" · "+compact(p.temperature)+" °C\n"+
      "Flight "+clockTime(p.age)+" · Sim "+clockTime(p.time ?? p.age)+"\n"+
      "Evaporation "+compact(p.evaporation*1e9)+" µg/s\n"+
      "Drying "+compact(p.drying_rate)+" kg/kg dry/s\n"+
      "Water loading "+compact(p.moisture)+" kg/kg dry";
  };
}

function chamber({grid,case:c}) {
  const {z,radius,x,nz,nr} = grid;
  const g = svg("plot");
  g.selectAll("*").remove();
  const R = d3.max(radius), H = z.at(-1);
  const scale = Math.min(296/(2*R),344/H);
  const X = r => 220+scale*r, Y = h => 225+scale*(h-H/2);
  const wall = d3.scaleLinear(z,radius);
  function cellAt(px,py) {
    const h = (py-225)/scale+H/2;
    if (h<0 || h>=H) return -1;
    const frac = Math.abs(px-220)/(scale*wall(h));
    if (frac>=1) return -1;
    return (d3.bisectRight(z,h)-1)*nr + d3.bisectRight(x,frac)-1;
  }
  // Rasterize once per geometry. Subsequent frames only recolor the pixels.
  const canvas = $("fieldMap"), ctx = canvas.getContext("2d");
  const {width,height} = canvas;
  const image = ctx.createImageData(width,height);
  const pixels = new Uint32Array(image.data.buffer);
  const cells = new Int32Array(pixels.length);
  for (let y=0;y<height;y++) {
    for (let x=width/2;x<width;x++) {
      const cell = cellAt((x+0.5)*440/width,(y+0.5)*450/height);
      if (cell<0) break;
      cells[y*width+x] = cells[(y+1)*width-1-x] = cell+1;
    }
  }
  const plane = g.append("g");
  const guides = g.append("g").attr("pointer-events","none");
  const lines = z.map((h,i)=>line([[X(-radius[i]),Y(h)],[X(radius[i]),Y(h)]]));
  for (const sign of [-1,1]) {
    const edge = f=>line(c.profile.map(([r,h])=>[X(sign*f*r),Y(h)]));
    lines.push(...x.slice(0,-1).map(edge));
    plane.append("path").attr("d",edge(1)).attr("stroke","#ebf6ff")
      .attr("stroke-width",1.6).attr("fill","none");
  }
  const gridLines = plane.append("path").attr("d",lines.join("")).attr("fill","none")
    .attr("stroke","#152a4577").attr("stroke-width",Math.min(0.6,100/nz));
  const nozzle = patch("atomizer",c);
  inlets(c).forEach((p,i)=>{
    for (const sign of [-1,1]) {
      const points = [p.inner,p.outer].map(f=>[X(sign*f*radius[0]),Y(0)-3]);
      plane.append("path").attr("d",line(points)).attr("stroke",inletColor(i))
        .attr("stroke-width",5).append("title").text(p.name+" · "+p.air+" kg/s dry air");
    }
  });
  const tip = Y(nozzle.depth);
  const marker = plane.append("g").attr("pointer-events","none").attr("fill","none");
  const length = Math.min(20,Y(H)-tip);
  const outline = line([[220,Y(0)-7],[220,tip]])+
    [-1,1].map(s=>conePath(nozzle,radius[grid.nozzle_row],X,tip,length,s)).join("");
  marker.append("path").attr("d",outline).attr("stroke","#112639").attr("stroke-width",4);
  marker.append("path").attr("d",outline).attr("stroke","white").attr("stroke-width",1.8);
  $("cells").textContent = nr+" × "+nz+" cells";
  $("thermal").textContent = c.patches.some(p=>p.heat_transfer>0) ? "Wall heat exchange" : "Adiabatic walls";
  // Sample on a regular display grid so the arrows stay legible in the neck.
  const samples = [];
  for (let h=9/scale;h<H;h+=18/scale) {
    const i = d3.bisectRight(z,h)-1;
    for (let r=9/scale;r<wall(h);r+=18/scale) {
      const j = d3.bisectRight(x,r/wall(h))-1;
      for (const sign of [-1,1]) samples.push([X(sign*r),Y(h),i*nr+j,sign]);
    }
  }
  // Not inside the slice group: arrows with swirl point out of its plane.
  const vectors = g.append("g").attr("fill","none").attr("pointer-events","none")
    .attr("stroke-linejoin","round").attr("stroke-linecap","round");
  vectors.append("path").attr("stroke","#0c213abb").attr("stroke-width",3);
  vectors.append("path").attr("stroke","white").attr("stroke-width",1.3);
  const traces = g.append("g").attr("fill","none").attr("pointer-events","none");
  let view, inspect, shownFrame, shownIndex;
  function orient() {
    if (!shownFrame) return;
    view = chamberView(plane,guides,canvas,c,R,H,scale);
    const toWorld = (px,py,pz)=>({x:(px-220)/scale,y:py/scale,z:(pz-225)/scale+H/2,
      radius:Math.abs(px-220)/scale});
    vectors.selectAll("path").attr("d",
      $("vectors").checked ? arrows(samples,shownFrame.fields,view,toWorld) : null);
    $("orbitAngle").textContent = $("orbit").value+"°";
    $("tiltAngle").textContent = $("tilt").value+"°";
    $("viewHint").textContent = Math.abs(+$("orbit").value)===90
      ? "Slice viewed edge-on · Drag to reveal the field"
      : "Drag to rotate · Field on x–z plane · Dashed paths behind slice";
    inspect = inspectPaths(traces,shownFrame,shownIndex,view);
  }
  let turning = false, yaw, pitch;
  g.call(d3.drag().filter(e=>$("view").value==="spatial" && !e.button)
    .on("start",()=>{
      turning = true;
      $("tip").hidden = true;
      yaw = +$("orbit").value;
      pitch = +$("tilt").value;
    })
    .on("drag",e=>{
      yaw = ((yaw+e.dx+540)%360)-180;
      pitch = Math.min(80,Math.max(5,pitch-e.dy/2));
      $("orbit").value = yaw;
      $("tilt").value = pitch;
      orient();
    }).on("end",()=>{ turning=false; remember(); }));
  for (const id of ["orbit","tilt"]) $(id).oninput = ()=>{ orient(); remember(); };
  $("resetView").onclick = ()=>{
    $("orbit").value = 36;
    $("tilt").value = 28;
    orient();
    remember();
  };
  return function(frame,index) {
    const {values,title,unit,particle,centred,signed:twoSided} = chosenField(frame);
    const visible = i => !particle || frame.fields.concentration[i] > 1e-10;
    let [lo,hi] = d3.extent(values.filter((v,i)=>visible(i)));
    if (lo == null) { lo=0; hi=1; }
    // Sensitivities and influences can be tiny, so only an exact constant is widened.
    if (centred ? lo===hi && !lo : hi-lo < 1e-10) { lo-=0.5; hi+=0.5; }
    else if (lo===hi) { lo-=Math.abs(lo)/2; hi+=Math.abs(hi)/2; }
    const diverging = (centred || twoSided) && lo<0 && hi>0;
    const ramp = diverging ? signed : palette;
    const stops = diverging ? [lo,lo/2,0,hi/2,hi] : ramp.map((_,i)=>lo+(hi-lo)*i/(ramp.length-1));
    const color = d3.scaleLinear(stops,ramp);
    $("scaleTitle").textContent = title;
    $("ramp").style.background = "linear-gradient(to right,"+ramp.join(",")+")";
    const colors = new Uint32Array(values.length+1);
    const rgba = new Uint8ClampedArray(colors.buffer);
    for (let i=0;i<values.length;i++) {
      const rgb = d3.rgb(visible(i) ? color(values[i]) : "#273e50");
      rgba.set([rgb.r,rgb.g,rgb.b,255],4*(i+1));
    }
    for (let i=0;i<pixels.length;i++) pixels[i] = colors[cells[i]];
    ctx.putImageData(image,0,0);
    gridLines.attr("display",$("mesh").checked ? null : "none");
    shownFrame = frame;
    shownIndex = index;
    orient();
    g.on("pointermove",function(e){
      if (turning) return;
      const xy = d3.pointer(e,this), i = cellAt(...view.unproject(...xy)), tip = $("tip");
      const ray = e.target.dataset.ray;
      tip.hidden = i<0 && ray==null;
      if (tip.hidden) return;
      const {left,top,width} = this.closest(".viewport").getBoundingClientRect();
      tip.textContent = ray!=null ? inspect(+ray,...xy)
        : visible(i) ? compact(values[i])+" "+unit : "No spray";
      tip.style.left = Math.max(0,Math.min(width-tip.offsetWidth,e.clientX-left-tip.offsetWidth/2))+"px";
      tip.style.top = Math.max(0,e.clientY-top-tip.offsetHeight-10)+"px";
    }).on("pointerleave",()=> $("tip").hidden = true);
    $("ticks").replaceChildren(...d3.range(5).map(i=>{
      const el = document.createElement("span");
      el.textContent = compact(diverging ? stops[i] : lo+i*(hi-lo)/4);
      return el;
    }));

  };
}

const metrics = {
  temperature:["Outlet temperature","°C",1,1],
  evaporation:["Evaporation","g/s",1000,2],
  recovery:["Solids recovery","%",100,1],
  moisture:["Powder water loading","kg/kg dry",1,3],
  humidity:["Outlet vapour","g/kg dry",1000,2],
  gas_in:["Gas inlet","kg/s",1,4], gas_out:["Net gas outlet","kg/s",1,4],
  gas_backflow:["Outlet backflow","kg/s",1,4], reverse_volume:["Upward flow","%",100,1],
  feed:["Wet feed","g/s",1000,2], powder_out:["Powder outlet","g/s",1000,2],
  wall_heat:["Wall heat flow","W",1,1], wall_energy:["Wall energy","kJ",0.001,2],
  pressure:["Pressure drop","Pa",1,2],
  powder_temperature:["Powder temperature","°C",1,1]
};
Object.assign(metrics,economicsMetrics);
function reading(frame,key) {
  const [,unit,factor,digits] = metrics[key];
  return frame[key] == null ? "—" : (frame[key]*factor).toFixed(digits)+" <small>"+unit+"</small>";
}

function outletHistogram(frame) {
  const g = svg("histogram"), info = $("binInfo");
  g.selectAll("*").remove();
  chartTitles(g,"Water loading (kg water/kg dry solids)","Particle share (%)");
  const data = frame.outlet_moisture, sample = $("interval").value;
  const counts = data[sample], total = counts.reduce((a,b)=>a+b,0);
  const mean = sample==="step_counts" ? frame.moisture : data.cumulative_mean;
  if (mean==null || !total) {
    g.append("text").attr("x",155).attr("y",66).attr("text-anchor","middle")
      .text("No measurable particle discharge");
    info.textContent = "";
    return;
  }
  // Keep the dry fraction separate. Group adjacent wet bins for legibility.
  const share = count=>100*count/total;
  const bars = [{label:"Dry",value:share(counts[0])}];
  // Tiny startup fluxes can span the whole feed range. Put the wet tail
  // beyond the 99.5th percentile in a separate bar without losing counts.
  let cutoff = counts.length-1, tail = 0;
  while (cutoff && tail+counts[cutoff]<=0.005*total) tail += counts[cutoff--];
  const stride = Math.max(1,Math.ceil(cutoff/16));
  for (let i=1; i<=cutoff; i+=stride) {
    const n = counts.slice(i,i+stride).reduce((a,b)=>a+b,0);
    const lo = (i-1)*data.bin_width, hi = Math.min(i-1+stride,counts.length-1)*data.bin_width;
    bars.push({label:compact(lo)+"–"+compact(hi),hi,value:share(n)});
  }
  const extra = counts.slice(1+(bars.length-1)*stride).reduce((a,b)=>a+b,0);
  if (extra) bars.push({label:"> "+compact(bars.at(-1).hi || 0),value:share(extra)});
  const summary = "Mean "+compact(mean)+" · Dry "+compact(bars[0].value)+"%";
  info.textContent = summary;
  const y = d3.scaleLinear([0,d3.max(bars,b=>b.value)],[91,26]).nice(3);
  const dx = 226/Math.max(3,bars.length);
  g.append("g").attr("transform","translate(56,0)").call(
    d3.axisLeft(y).ticks(3).tickFormat(compact).tickSize(-226));
  g.selectAll("line").attr("stroke","#e0e9ed");
  g.selectAll(".domain").remove();
  bars.forEach((bar,i)=>{
    const x = 56+i*dx;
    g.append("rect").attr("x",x+1).attr("width",dx-2)
      .attr("y",y(bar.value)).attr("height",91-y(bar.value))
      .attr("fill",!i ? "#008776" : bar.hi ? "#2674cb" : "#de622b");
    if (!i || (bar.hi && i%Math.ceil(bars.length/4)===0)) {
      g.append("text").attr("x",x+(i ? dx : dx/2)).attr("y",106)
        .attr("text-anchor","middle").text(i ? compact(bar.hi) : "Dry");
    }
    g.append("rect").attr("x",x).attr("width",dx).attr("y",20).attr("height",76).attr("fill","transparent")
      .on("pointerenter",()=>info.textContent = bar.label+" · "+compact(bar.value)+"% of particles")
      .on("pointerleave",()=>info.textContent = summary);
  });
}

function chart(initial,color) {
  const div = document.createElement("div");
  div.className = "chart";
  div.innerHTML = '<div class="row"><select aria-label="Monitor metric"></select><strong></strong></div><svg viewBox="0 0 310 130"></svg>';
  $("charts").append(div);
  const select = div.querySelector("select");
  for (const [k,[label]] of Object.entries(metrics)) select.add(new Option(label,k));
  select.value = initial;
  select.onchange = show;
  const g = d3.select(div).select("svg");
  return function(frame) {
    const key = select.value, factor = metrics[key][2];
    div.querySelector("strong").innerHTML = reading(frame,key);
    const data = result.history.filter(f=>f[key]!=null);
    g.selectAll("*").remove();
    const [quantity,unit] = metrics[key];
    chartTitles(g,result.steady ? "Iteration" : "Simulation time (s)",quantity+" ("+unit+")");
    if (!data.length) return;
    let [min,max] = d3.extent(data,d=>d[key]*factor);
    if (max-min < 1e-8) { min-=0.5; max+=0.5; }
    const end = result.steady ? Math.max(1,result.history.at(-1).time) : result.case.duration;
    const x = d3.scaleLinear([0,end],[56,288]);
    const y = d3.scaleLinear([min,max],[91,26]).nice(3);
    const X = f=>x(f.time), Y = f=>y(f[key]*factor);
    g.append("g").attr("transform","translate(56,0)").call(d3.axisLeft(y).ticks(3).tickFormat(compact).tickSize(-232));
    g.selectAll("line").attr("stroke","#e0e9ed");
    g.append("g").attr("transform","translate(0,94)").call(d3.axisBottom(x).ticks(4).tickSize(0).tickFormat(compact));
    g.selectAll(".domain").remove();
    g.append("path").attr("d",d3.area().x(X).y0(91).y1(Y)(data)).attr("fill",color).attr("opacity",0.08);
    g.append("path").attr("d",d3.line().x(X).y(Y)(data)).attr("fill","none").attr("stroke",color).attr("stroke-width",2);
    if (frame[key]!=null) g.append("circle").attr("cx",X(frame)).attr("cy",Y(frame)).attr("r",3.3).attr("fill",color);
  };
}
// Sensitivities of a steady state, as they arrive on its last frame:
// {inputs:{name:value}, gradients:{output:{name:slope}}, method?, approximate?}.
// Every output and input in them is drawn. A new output needs at most a row in
// metrics for its title and unit. The charts are in sensitivity.js.
const prettyKey = key=>key.charAt(0).toUpperCase()+key.slice(1).replaceAll("_"," ");
const outputMetric = key=>metrics[key] ?? [prettyKey(key),"",1,3];
const splitInput = name=>name.split(/\.(?=[^.]*$)/);
/** Patch and field of an input. In the charts the patch name gives way first. */
const inputLabel = (name,room=34)=>{
  const [patch,field=""] = splitInput(name), short = (text,n)=>text.length>n ? text.slice(0,n-1)+"…" : text;
  const end = field.replaceAll("_"," ");
  return short(patch,Math.max(4,room-3-end.length))+" · "+end;
};
let sensitivityUnit = "relative";  // %/%, or "unit" for the unit of the result per %
let sensitivityChoice = null;  // restored before the outputs are known

function sensitivityChart() {
  const data = result?.frames.at(-1)?.sensitivities;
  $("sensitivity").hidden = !data;
  $("sensitivities").querySelector(".hint").hidden = Boolean(data);
  if (!data) return;
  const select = $("sensitivityOutput"), outputs = Object.keys(data.gradients);
  const options = [...outputs,sensitivity.ALL];
  if (Array.from(select.options,o=>o.value).join()!==options.join()) {
    const previous = select.value || sensitivityChoice;
    select.replaceChildren(...outputs.map(key=>new Option(outputMetric(key)[0],key)),
      new Option("All outputs × inputs",sensitivity.ALL));
    if (options.includes(previous)) select.value = previous;
  }
  sensitivity.draw({data,results:result.frames.at(-1),choice:select.value,mode:sensitivityUnit,
    outputs:Object.fromEntries(outputs.map(key=>[key,outputMetric(key)])),
    label:name=>inputLabel(name,Infinity),
    method:data.method ?? (data.approximate ? "finite differences" : ""),
    pick:key=>{
      select.value = key;
      sensitivityChart();
      remember();
    }});
}

/** The charts and the chamber share one unit. */
function setSensitivityUnit(unit) {
  sensitivityUnit = unit;
  for (const id of ["sensitivityUnit","fieldUnit"]) $(id).value = unit;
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
  sensitivityChart();
  charts.forEach(render=>render(frame));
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
$("sensitivityOutput").onchange = ()=>{ sensitivityChart(); remember(); };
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
        result = {...data,draw:chamber(data),frames:[],history:[]};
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
  if (!resume) run();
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
