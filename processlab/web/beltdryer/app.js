"use strict";

const {el,fmt} = ui;
const $ = id=>document.getElementById(id);
const TEAL = "#00796f", ORANGE = "#de622b", BLUE = "#2674cb";
const FRAME = {left:46,right:12,top:24,bottom:34};

const is = kind=>c=>c.distribution===kind;
const FORMS = {
  feed:[
    "Feed",
    {key:"feed",label:"Wet feed (kg/h)"},
    {key:"moisture",label:"Feed water loading (kg/kg dry)"},
    {key:"feed_temp",label:"Feed temperature (°C)"},
    {key:"target_moisture",label:"Target water loading (kg/kg dry)"},
    "Belt",
    {key:"width",label:"Belt width (m)"},
    {key:"speed",label:"Belt speed (m/min)"},
    "Fresh air",
    {key:"ambient_temp",label:"Fresh air temperature (°C)"},
    {key:"ambient_humidity",label:"Fresh air humidity (kg/kg)"}
  ],
  solids:[
    "Particle size distribution by mass",
    {key:"distribution",label:"Type",options:{lognormal:"Log-normal",rrsb:"RRSB (Rosin–Rammler)",table:"Sieve table"}},
    {key:"median",label:"Median size (µm)",show:is("lognormal")},
    {key:"spread",label:"Geometric standard deviation",show:is("lognormal")},
    {key:"median",label:"Characteristic size d′ (µm)",show:is("rrsb"),hint:"63.2 % of the mass is finer"},
    {key:"uniformity",label:"Uniformity exponent n",show:is("rrsb")},
    {key:"classes",label:"Size classes",integer:true,show:c=>c.distribution!=="table"},
    "Bed",
    {key:"particle_density",label:"Dry particle density (kg/m³)"},
    {key:"voidage",label:"Bed voidage"},
    {key:"heat_capacity",label:"Heat capacity (J/kg K)"},
    {key:"shrinkage",label:"Shrinkage",hint:"Share of the particle volume lost on drying from the feed loading to zero. The bed settles and its flow resistance changes"},
    {key:"belt_loss",label:"Belt loss (velocity heads)",hint:"Pressure loss of the belt. A higher loss evens out the air along a zone"},
    "Drying kinetics",
    {key:"critical_moisture",label:"Critical loading (kg/kg dry)",hint:"Water loading below which the drying rate falls"},
    {key:"exponent",label:"Drying curve exponent",hint:"The rate below the critical loading scales with the normalized loading to this power"},
    {key:"diffusivity",label:"Moisture diffusivity (m²/s)",hint:"Limits drying of large particles. Zero switches the limit off"},
    {key:"equilibrium_moisture",label:"Equilibrium loading (kg/kg dry)",hint:"Water the solids keep in the drying air. Drying stops there"}
  ],
  resolution:[
    "Resolution",
    {key:"layers",label:"Layers over the bed height",integer:true},
    {key:"stations",label:"Stations along the belt",integer:true}
  ]
};
const ZONE = [
  {key:"name",label:"Name",text:true},
  {key:"length",label:"Length (m)"},
  {key:"air_temp",label:"Air temperature (°C)"},
  {key:"velocity",label:"Air velocity (m/s)",hint:"Superficial, at the bed inlet"},
  {key:"direction",label:"Air flow",options:{up:"Upward",down:"Downward"}},
  {key:"recirculation",label:"Own exhaust share",hint:"Share of this zone's inlet air taken from its own exhaust"},
  {key:"turn",label:"Mix bed on entry",checkbox:true,hint:"As at a transfer between two belts"}
];

// Use the spray dryer field colours for values and signed influences.
const palette = ["#3843ad","#137ec7","#20c6ca","#94e5b4","#ffe898","#ff944e","#ed4534"];
const signed = ["#214ca1","#39b6d4","#f5f5ee","#ff904d","#b52936"];
const FIELDS = {
  solids:{moisture:"Water loading",solid_temp:"Temperature"},
  air:{gas_temp:"Temperature",gas_humidity:"Humidity",gas_rh:"Relative humidity",pressure:"Pressure above outlet"}
};
const TITLES = {
  moisture:"Solids water loading · kg/kg dry",solid_temp:"Solids temperature · °C",
  gas_temp:"Air temperature · °C",gas_humidity:"Air humidity · kg/kg",
  gas_rh:"Air relative humidity",pressure:"Air pressure above outlet · Pa"
};
const METRICS = {
  moisture:"Water loading (kg/kg dry)",
  temperature:"Mean solids temperature (°C)",
  exhaust_temp:"Exhaust temperature (°C)",
  exhaust_humidity:"Exhaust humidity (kg/kg)",
  drying_rate:"Drying rate (kg/m² h)",
  above_target:"Mass share above target",
  velocity:"Air velocity at the inlet (m/s)",
  bed_drop:"Pressure drop of the bed (Pa)",
  bed_height:"Bed height (m)"
};
const CHARTS = ["moisture","drying_rate","temperature"];  // along the belt

// Outputs of the sensitivities: title, unit and factor, like economicsMetrics.
const OUTPUTS = {
  moisture:["Product water loading","kg/kg",1], temperature:["Product temperature","°C",1],
  evaporation:["Evaporation","kg/h",1], heater:["Heater duty","kW",1],
  fan:["Bed fan power","kW",1], product:["Product flow","kg/h",1],
  specific_cost:economicsMetrics.specific_cost, specific_energy:["Heat per kg water","kJ/kg",1]
};

let defaults, current, grid, frames = [], summary, used, controller, runInput, timer;
let workspace, previousInputs, restored = false, savePending = false, incompleteRun = false;

function updateFlow() {
  if (!$("flowView").hidden) {
    flowchart.render(current,summary && !stale() ? summary : null);
  }
}

/** Whether the inputs have changed since the run on show. */
const stale = ()=>runInput!==JSON.stringify(current);

function setStatus(text,busy=false) {
  $("status").textContent = text;
  $("status").dataset.busy = busy;
}

const detailTabs = Array.from(document.querySelectorAll("#detailTabs button"));

function selectDetail(panel) {
  for (const tab of detailTabs) {
    const target = tab.getAttribute("aria-controls"), active = target===panel;
    tab.classList.toggle("selected",active);
    tab.setAttribute("aria-selected",String(active));
    tab.tabIndex = active ? 0 : -1;
    $(target).hidden = !active;
  }
  // The other detail panels can be used with either drawing.
  if (panel==="flows" && $("flowView").hidden) switchView("flowchart");
  if (panel==="profiles" && $("bedView").hidden) switchView("section");
}

function setupDetails() {
  detailTabs.forEach((tab,i)=>{
    tab.onclick = ()=>selectDetail(tab.getAttribute("aria-controls"));
    tab.onkeydown = event=>{
      const n = detailTabs.length;
      const next = {ArrowLeft:(i+n-1)%n,ArrowRight:(i+1)%n,Home:0,End:n-1}[event.key];
      if (next===undefined) return;
      event.preventDefault();
      detailTabs[next].click();
      detailTabs[next].focus();
    };
  });
  $("flowDiagram").onclick = e=>{ if (e.target.closest("button")) selectDetail("flows"); };
  $("flowZone").addEventListener("change",()=>selectDetail("flows"));
}

function switchView(view) {
  $("view").value = view;
  for (const element of document.querySelectorAll("[data-view]"))
    element.hidden = element.dataset.view!==view;
  if (view==="flowchart") {
    $("heatHint").hidden = true;
    $("showHeat").textContent = "Heat influence map";
    updateFlow();
  } else draw();
}

function note(text) {
  $("message").textContent = text ?? "";
  $("message").hidden = !text;
}

/** After every edit. Anything but a price changes the drying and brings up the bed. */
function edited(drying=true) {
  remember();
  note();
  $("design").value = "";
  $("designNote").textContent = "";
  if (drying && $("bedView").hidden) {
    if ($("flows").hidden) switchView("section"); else selectDetail("profiles");
  }
  derived();
  showStale();
}

function showStale() {
  if (controller || !summary) return;
  setStatus(stale() ? "Inputs changed" : "Complete",stale());
  draw();
}

/** Bed height and residence time follow from feed, width and belt speed. */
function derived() {
  updateFlow();
  if (!frames.length) draw();
  if ($("psd")) psd.draw($("psd"),$("psdInfo"),current);
  const c = current;
  const dry = c.feed/(1+c.moisture)/3600;
  const height = dry/(c.particle_density*(1-c.voidage)*c.width*c.speed/60);
  const length = d3.sum(c.zones,z=>z.length);
  $("derived").textContent = `Bed height ${fmt(height*1000)} mm · ${fmt(length)} m belt · residence ${fmt(length/c.speed)} min · ${fmt(dry*3600)} kg/h dry solids`;
}

function sizeTable() {
  const area = el("textarea",{spellcheck:false,value:current.sizes.map(r=>r.join("  ")).join("\n"),
    onchange:()=>{
      const rows = area.value.split("\n").map(line=>line.trim().split(/[\s,;]+/).map(Number)).filter(r=>r.length===2 && r.every(Number.isFinite));
      if (rows.length) { current.sizes = rows; edited(); }
      area.value = current.sizes.map(r=>r.join("  ")).join("\n");
    }});
  return el("div",{},el("p",{},"One row per sieve class: diameter in µm, then mass share. Shares are normalized."),area);
}

function buildZones() {
  const pane = $("zones");
  pane.replaceChildren(el("div",{className:"row"},el("h3",{},"Air connections"),
    el("button",{className:"plain",onclick:()=>{
      selectDetail("flows");
      $("results").scrollIntoView({block:"nearest"});
    }},"View flowchart")));
  current.zones.forEach((zone,i)=>{
    const body = el("div");
    const name = zone.name;
    zone.supply ??= {};
    ui.fields(body,ZONE,zone,defaults.zone_limits,key=>{
      if (key==="name") {
        // Other zones refer to this one by name.
        for (const other of current.zones) if (other.supply && name in other.supply) {
          other.supply[zone.name] = other.supply[name];
          delete other.supply[name];
        }
        buildZones();
      }
      edited();
    });
    const others = current.zones.filter(z=>z!==zone);
    if (others.length) body.append(el("h3",{className:"group"},"Inlet air share from the exhaust of"));
    for (const other of others) {
      const input = el("input",{type:"number",step:"any",min:0,max:1,value:zone.supply[other.name] ?? 0,
        onchange:()=>{
          const value = Number(input.value);
          if (value>0 && value<=1) zone.supply[other.name] = value; else delete zone.supply[other.name];
          input.value = zone.supply[other.name] ?? 0;
          edited();
        }});
      body.append(el("label",{title:"The rest of the inlet air is fresh"},other.name,input));
    }
    const remove = el("button",{className:"plain",disabled:current.zones.length<2,
      onclick:()=>{
        current.zones.splice(i,1);
        for (const other of current.zones) delete other.supply?.[name];
        edited(); buildZones();
      }},"Remove");
    pane.append(el("div",{className:"card"},el("div",{className:"row"},el("h3",{},`${i+1} · ${zone.name}`),remove),body));
  });
  pane.append(el("button",{onclick:()=>{
    const names = new Set(current.zones.map(z=>z.name));
    let n = current.zones.length+1;
    while (names.has("Zone "+n)) n++;
    current.zones.push({...current.zones.at(-1),name:"Zone "+n,turn:false,supply:{}});
    edited(); buildZones();
  }},"+ Add zone"));
}

function buildForms() {
  for (const [id,specs] of Object.entries(FORMS)) {
    ui.fields($(id),specs,current,defaults.limits,key=>{
      edited();
      if (key==="distribution") buildForms();
    });
  }
  $("feed").append(el("p",{className:"note",id:"derived"}));
  const bed = Array.from($("solids").querySelectorAll("h3")).find(h=>h.textContent==="Bed");
  if (current.distribution==="table") bed.before(sizeTable());
  bed.before(d3.create("svg").attr("id","psd").attr("role","img")
    .attr("aria-label","Mass share of each size class and share finer than each diameter").node(),
    el("small",{id:"psdInfo"}));
  ui.fields($("costs"),["Prices and recovery · assumed values",
    ...Object.entries(economicsLabels).map(([key,label])=>({key,label}))],
    current.economics,defaults.economics_limits,()=>edited(false));
  buildZones();
  derived();
}

function useCase(data,design="") {
  current = structuredClone({...defaults.case,...data,
    economics:{...defaults.case.economics,...data.economics}});
  current.zones = current.zones.map(z=>({...structuredClone(defaults.zone),...z}));
  $("design").value = design;
  $("designNote").textContent = design ? defaults.designs[design].description : "";
  buildForms();
  showStale();
  remember();
}

/** Replace all inputs, keeping the present ones for Undo. */
function loadInputs(data,design="") {
  previousInputs = {case:current,design:$("design").value};
  $("undoDesign").hidden = false;
  note();
  useCase(data,design);
}

function fieldOptions() {
  const select = $("field"), before = select.value;
  const phase = $("phase").value;
  select.replaceChildren(...Object.entries(FIELDS[phase]).map(([value,label])=>el("option",{value},label)));
  if (phase==="solids") {
    if (summary?.sensitivities) select.append(el("option",{value:"heat"},"Heat influence"));
    if (grid) grid.diameters.forEach((d,i)=>select.append(el("option",{value:"class"+i},`Water loading of ${fmt(d)} µm class`)));
  }
  select.value = Array.from(select.options).some(o=>o.value===before) ? before : select.options[0].value;
}

/** Values of the selected field by layer at one station, and its title and colors. */
function layerValues(frame,key) {
  if (key.startsWith("class")) return frame.class_moisture.map(row=>row[Number(key.slice(5))]);
  return frame.fields[key];
}

/** Case or grid as the bed section needs it: zones, length (m), height (m) and layers. */
function layout() {
  if (frames.length) return grid;
  const c = current, dry = c.feed/(1+c.moisture)/3600;
  return {zones:c.zones,length:d3.sum(c.zones,z=>z.length),layers:c.layers,
    height:dry/(c.particle_density*(1-c.voidage)*c.width*c.speed/60)};
}

/** Axes, zones and exhaust links of the bed section. */
function bedFrame(root,{x,y,MARGIN,width,height,grid,links}) {
  const axis = root.append("g").attr("class","axis");
  axis.append("g").attr("transform",`translate(0,${height-MARGIN.bottom})`).call(d3.axisBottom(x).ticks(8).tickSizeOuter(0));
  axis.append("g").attr("transform",`translate(${MARGIN.left},0)`).call(d3.axisLeft(y).ticks(4).tickSizeOuter(0));
  root.append("text").attr("class","axisTitle").attr("x",(MARGIN.left+width-MARGIN.right)/2).attr("y",height-4).attr("text-anchor","middle").text("Distance along the belt (m)");
  root.append("text").attr("class","axisTitle").attr("x",4).attr("y",12).text("Height (mm)");
  let start = 0;
  for (const zone of grid.zones) {
    const g = root.append("g").attr("class","mark");
    if (start>0) g.append("line").attr("x1",x(start)).attr("x2",x(start)).attr("y1",MARGIN.top-6).attr("y2",height-MARGIN.bottom);
    g.append("text").attr("x",x(start+zone.length/2)).attr("y",MARGIN.top-8).attr("text-anchor","middle")
      .text(`${zone.name} ${zone.direction==="up" ? "↑" : "↓"}`+(zone.recirculation ? ` ↻ ${fmt(zone.recirculation*100,2)} %` : ""));
    start += zone.length;
  }
  // Exhaust led from one zone to the inlet of another, as arcs above the zone names.
  const centre = i=>x(d3.sum(grid.zones.slice(0,i),z=>z.length)+grid.zones[i].length/2);
  const foot = MARGIN.top-20;
  links.forEach((link,k)=>{
    const from = centre(link.from)+(link.from<link.to ? 8 : -8), to = centre(link.to)+(link.from<link.to ? -8 : 8);
    const rise = Math.min(14+10*(k%3),foot-12), peak = foot-rise;
    const g = root.append("g").attr("class","wire");
    g.append("path").attr("d",`M${from},${foot}C${from},${peak-rise/3} ${to},${peak-rise/3} ${to},${foot}`);
    g.append("path").attr("d",`M${to-4},${foot-6}L${to},${foot}L${to+4},${foot-6}`);
    g.append("text").attr("x",(from+to)/2).attr("y",foot-rise*.75-3).attr("text-anchor","middle").text(`${fmt(link.share*100,2)} %`);
  });
}

/** Scales and links of the bed section for the present panel size. */
function bedGeometry(grid) {
  const [width,height] = ui.fit($("overlay"));
  const links = !$("exhaust").checked ? [] : grid.zones.flatMap((zone,to)=>Object.entries(zone.supply ?? {}).map(([name,share])=>({from:grid.zones.findIndex(z=>z.name===name),to,share})));
  const MARGIN = {...FRAME,top:links.length ? 64 : 24};
  const x = d3.scaleLinear().domain([0,grid.length]).range([MARGIN.left,width-MARGIN.right]);
  const y = d3.scaleLinear().domain([0,grid.height*1000]).range([height-MARGIN.bottom,MARGIN.top]);
  return {x,y,MARGIN,width,height,grid,links,
    inner:{w:width-MARGIN.left-MARGIN.right,h:height-MARGIN.top-MARGIN.bottom}};
}

/** The bed of the case being edited, before its first run. */
function drawPreview() {
  const bed = layout(), geometry = bedGeometry(bed), {MARGIN,inner} = geometry;
  const root = d3.select($("overlay"));
  root.selectAll("*").remove();
  $("heat").width = 0;
  $("legend").hidden = true;
  $("cells").textContent = "Case preview";
  const valid = Number.isFinite(bed.height) && bed.height>0 && bed.length>0;
  $("readout").textContent = valid ? `${fmt(bed.height*1000)} mm bed · ${fmt(bed.length/current.speed)} min on the belt` : "Check the inputs";
  $("timestamp").textContent = "Run to see results";
  if (!valid) return;
  root.append("rect").attr("class","emptyBed").attr("x",MARGIN.left).attr("y",MARGIN.top)
    .attr("width",inner.w).attr("height",inner.h);
  bedFrame(root,geometry);
  root.append("text").attr("class","axisTitle").attr("x",MARGIN.left+inner.w/2).attr("y",MARGIN.top+inner.h/2)
    .attr("text-anchor","middle").text("Run the simulation to see the drying bed");
}

/** Heat worth 1 % of the heater duty instead of 1 kW, in the unit chosen for the sensitivities. */
function influenceMap() {
  const picked = $("sensitivityOutput").value, key = picked===sensitivity.ALL ? "moisture" : picked;
  const mode = $("sensitivityUnit").value, [title,unit] = OUTPUTS[key];
  const factor = sensitivity.scale(mode,summary.heater,OUTPUTS[key],outputValue(key));
  $("heatHint").textContent = `Change for heat worth 1 % of the heater duty (${fmt(Math.abs(summary.heater)/100)} kW), put into the solids of one layer over one station interval. Blue lowers the result, red raises it.`;
  return {title:`${title} · ${mode==="relative" ? "%" : unit} per % of heater duty`,
    values:summary.sensitivities.heat[key].map(row=>row.map(v=>Number.isFinite(factor) ? v*factor : 0))};
}

function drawBed(index) {
  const key = $("field").value;
  const influence = key==="heat" ? influenceMap() : null;
  $("heatHint").hidden = !influence;
  $("showHeat").textContent = influence ? "Back to water loading" : "Heat influence map";
  const title = influence ? influence.title :
    key.startsWith("class") ? $("field").selectedOptions[0].textContent+" · kg/kg dry" : TITLES[key];
  const svg = $("overlay"), canvas = $("heat");
  const geometry = bedGeometry(grid), {x,MARGIN,height,inner} = geometry;
  $("legend").hidden = false;
  const values = influence ? influence.values : frames.map(f=>layerValues(f,key));
  let [lo,hi] = d3.extent(values.flat());
  if (influence) { hi = Math.max(Math.abs(lo),Math.abs(hi)); lo = -hi; }
  if (hi===lo) { lo-=0.5; hi+=0.5; }
  const ramp = influence ? signed : palette;
  const color = d3.scaleLinear(ramp.map((_,i)=>lo+(hi-lo)*i/(ramp.length-1)),ramp);

  // One canvas pixel per station and layer, stretched over the plot area.
  const columns = Math.max(Math.round(inner.w),2);
  canvas.width = columns; canvas.height = grid.layers;
  Object.assign(canvas.style,{left:12+MARGIN.left+"px",top:MARGIN.top+"px",width:inner.w+"px",height:inner.h+"px"});
  const context = canvas.getContext("2d");
  const image = context.createImageData(columns,grid.layers);
  const positions = frames.map(f=>f.x), reach = positions.at(-1);
  for (let px = 0; px<columns; px++) {
    const at = (px+.5)/columns*grid.length;
    const station = at>reach ? -1 : Math.min(influence ? d3.bisectLeft(positions,at) :
      d3.bisectCenter(positions,at),frames.length-1);
    for (let layer = 0; layer<grid.layers; layer++) {
      const offset = 4*((grid.layers-1-layer)*columns+px);
      if (station<0) { image.data[offset+3] = 0; continue; }
      const c = d3.rgb(color(values[station][layer]));
      image.data.set([c.r,c.g,c.b,255],offset);
    }
  }
  context.putImageData(image,0,0);

  const root = d3.select(svg);
  root.selectAll("*").remove();
  if ($("mesh").checked) {
    const lines = positions.slice(1).map((at,i)=>`M${x(influence ? at : (positions[i]+at)/2)},${MARGIN.top}v${inner.h}`);
    for (let j=1;j<grid.layers;j++)
      lines.push(`M${MARGIN.left},${MARGIN.top+j*inner.h/grid.layers}H${x(reach)}`);
    root.append("path").attr("class","mesh").attr("d",lines.join("")).attr("stroke","#152a4577").attr("stroke-width",0.6);
  }
  bedFrame(root,geometry);
  const frame = frames[index];
  root.append("line").attr("class","cursor").attr("x1",x(frame.x)).attr("x2",x(frame.x)).attr("y1",MARGIN.top).attr("y2",height-MARGIN.bottom).attr("stroke","white");

  $("scaleTitle").textContent = title;
  $("ramp").style.background = "linear-gradient(to right,"+ramp.join(",")+")";
  $("ticks").replaceChildren(...d3.range(5).map(i=>el("span",{},fmt(lo+i*(hi-lo)/4))));
  return {title,values:values[index]};
}

function draw() {
  $("charts").hidden = !frames.length || !grid;
  if (!frames.length || !grid) {
    if (current && !$("bedView").hidden) drawPreview();
    return;
  }
  const index = Math.min(Number($("station").value),frames.length-1);
  const frame = frames[index];
  drawAlong(frame);
  if (!$("bedView").hidden) drawSection(index,frame);
}

function drawSection(index,frame) {
  const bed = drawBed(index);
  const zone = grid.zones[frame.zone];
  $("timestamp").textContent = `${fmt(frame.x,4)} m · ${fmt(frame.time,3)} min`;
  $("cells").textContent = (stale() ? "Previous run · " : "")+`${grid.layers} layers · ${grid.diameters.length} size classes`;
  $("readout").textContent = `${zone.name} · ${fmt(grid.height*1000)} mm bed · ${fmt(frame.moisture)} kg/kg dry · ${fmt(frame.temperature)} °C`;

  $("profileCharts").hidden = false;
  ui.lineChart($("byClass"),{bars:true,yLabel:"kg/kg dry",series:[{label:"loading",color:TEAL,
    points:frame.by_class.map((v,i)=>[fmt(grid.diameters[i]/1000,2),v])}],
    marks:[{y:used.target_moisture,label:"target"}],xLabel:"Class diameter (mm)"});
  const step = grid.height*1000/grid.layers;
  $("profileTitle").textContent = $("field").value==="heat" ? "Heat influence by layer" :
    bed.title.split(" · ")[0]+" over the bed height";
  ui.lineChart($("profile"),{series:[{label:"profile",color:BLUE,points:bed.values.map((v,i)=>[(i+.5)*step,v])}],
    xLabel:"Height above the belt (mm)",zero:false,xDomain:[0,grid.height*1000]});
}

/** Profiles along the belt, next to either drawing. */
function drawAlong(frame) {
  CHARTS.forEach((key,i)=>{
    const series = [{label:"Mean",color:TEAL,width:2.4,points:frames.map(f=>[f.x,f[key]])}];
    const marks = [];
    if (key==="moisture") {
      const last = grid.diameters.length-1;
      if (last>0) {
        series.push({label:`${fmt(grid.diameters[0],2)} µm`,color:BLUE,points:frames.map(f=>[f.x,f.by_class[0]])});
        series.push({label:`${fmt(grid.diameters[last],2)} µm`,color:ORANGE,points:frames.map(f=>[f.x,f.by_class[last]])});
      }
      marks.push({y:used.target_moisture,label:"target"});
    }
    $("value"+i).textContent = fmt(frame[key],4);
    ui.lineChart($("chart"+i),{series,marks,xLabel:"Distance along the belt (m)",cursor:frame.x,xDomain:[0,grid.length],zero:key==="moisture" || key==="above_target"});
  });
}

function showSummary(s) {
  $("zoneComparison").hidden = !s;
  economicsPanel(s?.economics);
  $("mMoisture").innerHTML = s ? `${fmt(s.moisture)} <small>kg/kg</small>` : "…";
  $("mAbove").innerHTML = s ? `${fmt(s.above_target*100,3)} <small>%</small>` : "…";
  $("mEvaporation").innerHTML = s ? `${fmt(s.evaporation)} <small>kg/h</small>` : "…";
  $("mEnergy").innerHTML = s ? `${fmt(s.specific_energy,4)} <small>kJ/kg</small>` : "…";
  $("warnings").replaceChildren(...(s?.warnings ?? []).map(w=>el("p",{},"⚠ "+w)));
  if (!s) {
    $("error").textContent = $("step").textContent = "";
    $("balances").replaceChildren();
    return;
  }
  $("step").textContent = `${frames.length} stations`;
  const measures = [
    ["Inlet humidity (g/kg)",z=>fmt(z.inlet_humidity*1000)],
    ["Exhaust (°C)",z=>fmt(z.exhaust_temp)],
    ["Exhaust RH (%)",z=>fmt(z.exhaust_rh*100)],
    ["Evaporation (kg/h)",z=>fmt(z.evaporation)],
    ["Heater duty (kW)",z=>fmt(z.heater)],
    ["Pressure drop (Pa)",z=>fmt(z.pressure_drop)],
    ["Air speed (m/s)",z=>`${fmt(z.velocity[0],2)}–${fmt(z.velocity[1],2)}`],
    ["Vented (kg/h)",z=>fmt(z.vent)],
    ["Loading out (kg/kg)",z=>fmt(z.moisture_out)]
  ];
  $("zoneTable").replaceChildren(
    el("tr",{},el("th",{},"Zone"),...s.zones.map(z=>el("th",{scope:"col"},z.name))),
    ...measures.map(([name,value])=>el("tr",{},el("th",{scope:"row"},name),
      ...s.zones.map(z=>el("td",{},value(z))))));
  $("error").textContent = "Max "+Math.max(...Object.values(s.errors).map(Math.abs)).toExponential(1);
  $("balances").replaceChildren(
    el("div",{className:"row"},el("span",{},"Water lost by solids against water gained by air"),el("span",{},s.errors.water.toExponential(1))),
    el("div",{className:"row"},el("span",{},"Fresh air against vented air"),el("span",{},s.errors.air.toExponential(1))),
    el("div",{className:"row"},el("span",{},"Heat supplied against heat leaving"),el("span",{},s.errors.energy.toExponential(1))),
    ...s.zones.map(z=>el("div",{className:"row"},el("span",{},`${z.name}: exhaust sampled at stations`),el("span",{},z.balance.toExponential(1)))),
    el("div",{className:"row"},el("span",{},"Fan power for bed and belt, ideal"),el("span",{},fmt(s.fan)+" kW")),
    el("div",{className:"row"},el("span",{},"Fresh air"),el("span",{},fmt(s.fresh_air)+" kg/h")),
    el("div",{className:"row"},el("span",{},"Zone marches"),el("span",{},s.marches)));
}

function charts() {
  CHARTS.forEach((key,i)=>{
    const select = el("select",{"aria-label":"Quantity along the belt",onchange:()=>{ CHARTS[i] = select.value; draw(); remember(); }},
      ...Object.entries(METRICS).map(([value,label])=>el("option",{value},label)));
    select.value = key;
    $("charts").append(el("div",{className:"chart"},
      el("div",{className:"row"},select,el("strong",{id:"value"+i})),
      d3.create("svg").attr("id","chart"+i).attr("viewBox","0 0 300 170").node()));
  });
}

/** Value of a sensitivity output in the run on show. */
const outputValue = key=>summary[key] ?? summary.economics[key];

/** Title of an input as in the forms: "Zone 1 · Air temperature". */
function inputLabel(name) {
  const zone = used.zones.filter(z=>name.startsWith(z.name+".")).sort((a,b)=>b.name.length-a.name.length)[0];
  const key = zone ? name.slice(zone.name.length+1) : name;
  if (zone && key.startsWith("supply.")) return `${zone.name} · from ${key.slice(7)}`;
  const spec = (zone ? ZONE : Object.values(FORMS).flat()).find(s=>s.key===key && (!s.show || s.show(used)));
  const title = (spec?.label ?? economicsLabels[key] ?? key).replace(/ \([^)]*\)$/,"");
  return zone ? `${zone.name} · ${title}` : title;
}

function showSensitivities() {
  const data = summary?.sensitivities, select = $("sensitivityOutput");
  $("sensitivity").hidden = !data;
  if (!data) return;
  const keys = Object.keys(data.gradients), options = [...keys,sensitivity.ALL];
  if (Array.from(select.options,o=>o.value).join()!==options.join()) {
    const before = select.value || select.dataset.saved;
    select.replaceChildren(...keys.map(key=>new Option(OUTPUTS[key][0],key)),
      new Option("All outputs × inputs",sensitivity.ALL));
    if (options.includes(before)) select.value = before;
  }
  sensitivity.draw({data,outputs:OUTPUTS,results:Object.fromEntries(keys.map(key=>[key,outputValue(key)])),
    choice:select.value,mode:$("sensitivityUnit").value,label:inputLabel,
    pick:key=>{ select.value = key; select.onchange(); }});
}

/** Show a finished run, new or restored. */
function showRun() {
  $("station").max = frames.length-1;
  for (const id of ["station","play","saveResults"]) $(id).disabled = false;
  showSummary(summary);
  fieldOptions();
  showSensitivities();
  updateFlow();
}

function pause() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = "▶";
}

function play() {
  if (timer || !frames.length) return pause();
  const slider = $("station");
  if (slider.value===slider.max) slider.value = 0;
  $("play").textContent = "Ⅱ";
  timer = setInterval(()=>{
    slider.stepUp();
    draw();
    if (slider.value===slider.max) { pause(); remember(); }
  },80);
}

async function run() {
  if (controller) { controller.abort(); return; }
  pause();
  note();
  controller = new AbortController();
  const method = $("method").value, input = JSON.stringify(current);
  // Frames arrive together with the summary, so the previous run stays until then.
  let next = null, done = false;
  incompleteRun = true;
  remember();
  $("run").textContent = "■  Stop simulation";
  const locked = ["load","reset","design","undoDesign"];
  for (const id of locked) $(id).disabled = true;
  document.querySelector(".panes").inert = true;
  setStatus("Running",true);
  try {
    for await (const record of backend.run(current,controller.signal,method)) {
      if (record.error) throw Error(record.error);
      if (record.grid) next = {input,case:record.case,grid:record.grid,frames:[]};
      else if (record.summary) next.summary = record.summary;
      else {
        next.frames.push(record);
        if (method==="adjoint") setStatus("Sensitivities",true);
      }
    }
    if (!next?.summary) throw Error("Incomplete stream");
    done = true;
  } catch (error) {
    const stopped = controller.signal.aborted;
    if (!stopped) note(error.message);
    setStatus(stopped ? "Stopped" : "Run failed",!stopped);
  } finally {
    controller = null;
    incompleteRun = false;
    document.querySelector(".panes").inert = false;
    for (const id of locked) $(id).disabled = false;
    $("run").textContent = "▶  Run simulation";
  }
  if (done) {
    show(next);
    setStatus("Complete");
    await workspace.results(next);
  }
  remember();
}

/** Put a run on the page: {input,case,grid,frames,summary}. */
function show(result,station=result.frames.length-1) {
  ({grid,frames,summary} = result);
  used = result.case;
  runInput = result.input;
  showRun();
  $("station").value = station;
  draw();
}

const overlays = ["mesh","exhaust","airPaths","particlePaths"];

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
      draft:current,design:$("design").value,previousInputs,method:$("method").value,
      tab:document.querySelector("#setup .tabs .selected").dataset.tab,
      phase:$("phase").value,field:$("field").value,station:+$("station").value,
      overlays:Object.fromEntries(overlays.map(id=>[id,$(id).checked])),charts:CHARTS,
      sensitivity:$("sensitivityOutput").value || $("sensitivityOutput").dataset.saved,
      sensitivityUnit:$("sensitivityUnit").value,
      balances:document.querySelector("#monitor details").open,incompleteRun
    });
  });
}

function restore(state) {
  const pick = (select,value)=>{
    if (Array.from(select.options).some(o=>o.value===value)) select.value = value;
  };
  useCase(state.draft,Object.hasOwn(defaults.designs,state.design) ? state.design : "");
  previousInputs = state.previousInputs;
  $("undoDesign").hidden = !previousInputs;
  pick($("method"),state.method);
  document.querySelector(`#setup .tabs [data-tab="${state.tab}"]`)?.click();
  for (const id of overlays) $(id).checked = state.overlays?.[id] ?? $(id).checked;
  state.charts?.forEach((key,i)=>{ if (i<CHARTS.length && Object.hasOwn(METRICS,key)) CHARTS[i] = key; });
  if (state.sensitivity) $("sensitivityOutput").dataset.saved = state.sensitivity;
  pick($("sensitivityUnit"),state.sensitivityUnit);
  document.querySelector("#monitor details").open = Boolean(state.balances);
}

async function restoreRun(state) {
  const saved = await workspace.results();
  if (saved?.summary?.economics) {
    show(saved,state.station);
    for (const id of ["phase","field"]) {
      if (Array.from($(id).options).some(o=>o.value===state[id])) $(id).value = state[id];
      if (id==="phase") fieldOptions();
    }
    draw();
    showStale();
  }
  if (state.incompleteRun) {
    setStatus("Run interrupted",true);
    note(saved ? "Run interrupted. Showing the previous completed run." : "Run interrupted. Your inputs were restored.");
  }
}

function overlayClasses() {
  $("flowView").classList.toggle("hideAir",!$("airPaths").checked);
  $("flowView").classList.toggle("hideParticles",!$("particlePaths").checked);
}

async function start() {
  defaults = await backend.defaults();
  for (const [key,entry] of Object.entries(defaults.designs)) $("design").append(el("option",{value:key},entry.name));
  ui.tabs(document.querySelector("#setup .tabs"));
  setupDetails();
  // Direct links have their own drafts, separate from the main dashboard.
  const params = new URLSearchParams(location.search);
  const id = params.get("design");
  const preset = Object.hasOwn(defaults.designs,id) ? id : null;
  workspace = browserWorkspace(preset ?? "main",storageWarning);
  let state = workspace.load();
  if (!state?.draft) {
    // Drafts of the first version held only the case.
    const draft = ui.storage("beltdryer.v1.case"+(preset ? "."+preset : "")).load();
    state = draft && {draft};
  }
  if (state) {
    try { restore(state); } catch {
      storageWarning("The saved workspace could not be restored. Loading the starting case.");
      state = null;
    }
  }
  if (!state) useCase(defaults.designs[preset ?? "default"].case,preset ?? "default");
  charts();
  showSummary(null);
  fieldOptions();
  overlayClasses();
  $("methodNote").hidden = $("method").value!=="adjoint";

  $("design").onchange = ()=>loadInputs(defaults.designs[$("design").value].case,$("design").value);
  $("undoDesign").onclick = ()=>{
    const {case:data,design} = previousInputs;
    previousInputs = null;
    $("undoDesign").hidden = true;
    useCase(data,design);
  };
  $("reset").onclick = ()=>loadInputs(defaults.designs.default.case,"default");
  $("method").onchange = ()=>{ $("methodNote").hidden = $("method").value!=="adjoint"; remember(); };
  $("sensitivityOutput").onchange = $("sensitivityUnit").onchange = ()=>{ showSensitivities(); draw(); remember(); };
  $("view").onchange = ()=>selectDetail($("view").value==="flowchart" ? "flows" : "profiles");
  $("phase").onchange = ()=>{ fieldOptions(); draw(); remember(); };
  $("field").onchange = $("mesh").onchange = $("exhaust").onchange = ()=>{ draw(); remember(); };
  $("airPaths").onchange = $("particlePaths").onchange = event=>{
    const air = $("airPaths"), particles = $("particlePaths");
    if (!air.checked && !particles.checked)
      (event.target===air ? particles : air).checked = true;
    overlayClasses();
    remember();
  };
  $("showHeat").onclick = ()=>{
    $("phase").value = "solids";
    fieldOptions();
    $("field").value = $("flowView").hidden && $("field").value==="heat" ? "moisture" : "heat";
    switchView("section");
  };
  $("run").onclick = run;
  $("play").onclick = play;
  $("station").oninput = ()=>{ pause(); draw(); remember(); };
  $("setup").addEventListener("click",remember);
  document.querySelector("#monitor details").addEventListener("toggle",remember);
  addEventListener("resize",()=>{ draw(); updateFlow(); });
  $("save").onclick = ()=>ui.download("beltdryer-case.json",current);
  $("saveResults").onclick = ()=>ui.download("beltdryer-results.json",{case:used,grid,frames,summary});
  $("load").onclick = ()=>$("file").click();
  $("file").onchange = async ()=>{
    try {
      const data = JSON.parse(await $("file").files[0].text());
      loadInputs(data.case ?? data);
    } catch { note("Could not read that case file."); }
    $("file").value = "";
  };
  // The page always opens on the flowchart. An edit brings up the bed.
  selectDetail(params.get("view")==="section" ? "profiles" : "flows");
  document.querySelector("main").inert = false;
  if (state) await restoreRun(state);
  restored = true;
  remember();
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

start().catch(error=>note(error.message));
