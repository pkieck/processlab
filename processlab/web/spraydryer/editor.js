"use strict";

const $ = id => document.getElementById(id);
const svg = id => d3.select($(id));
const compact = d3.format(".3~g");
const line = d3.line();

// Case controls and chamber geometry editor.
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
