"use strict";

const {el,fmt} = ui;
const $ = id=>document.getElementById(id);
let store;
const TEAL = "#4cd7ba", ORANGE = "#ffb456", GREY = "#8fa5b5";

const continuous = c=>c.mode==="continuous";
const train = c=>c.chambers?.length>0;
const vessel = c=>!train(c);
const classifier = c=>continuous(c) && c.discharge==="classifier";
const opening = c=>continuous(c) && vessel(c);
const cycle = c=>continuous(c) && c.discharge==="screen-mill";

const FORMS = {
  process:[
    "Operation",
    {key:"mode",label:"Mode",options:{batch:"Batch",continuous:"Continuous"}},
    {key:"diameter",label:"Bed diameter (m)",show:vessel},
    {key:"height",label:"Vessel height (m)",hint:"From the distributor to the exhaust. The freeboard is what the bed leaves of it"},
    "Fluidizing air",
    {key:"air",label:"Dry air (kg/h)",show:vessel},
    {key:"air_temp",label:"Inlet temperature (°C)",show:vessel},
    {key:"humidity",label:"Inlet humidity (kg/kg)"},
    {key:"wall_loss",label:"Wall loss UA (W/K)"},
    {key:"ambient",label:"Ambient temperature (°C)"},
    "Spray",
    {key:"spray",label:"Spray rate (kg/h)",show:vessel},
    {key:"solids",label:"Solids mass fraction"},
    {key:"spray_temp",label:"Spray temperature (°C)"},
    {key:"film_thickness",label:"Liquid film thickness (µm)",hint:"Sets how much water the bed holds at a given degree of wetting"},
    "Nozzle",
    {key:"nozzle",label:"Position",options:{top:"Top spray, downward",bottom:"Bottom spray, upward"}},
    {key:"nozzle_height",label:"Height above distributor (m)"},
    {key:"drop_diameter",label:"Drop diameter (µm)"},
    {key:"drop_velocity",label:"Drop velocity (m/s)"},
    {key:"jet_voidage",label:"Voidage in the spray jet",hint:"The atomizing air thins the bed along the spray. Higher values let drops travel further"}
  ],
  solids:[
    "Bed",
    {key:"bed_mass",label:"Bed mass (kg)",hint:"Initial hold-up. Also the setpoint in continuous operation"},
    {key:"bed_temp",label:"Start temperature (°C)"},
    {key:"seed_diameter",label:"Start size, mean (µm)"},
    {key:"seed_spread",label:"Start size, spread (µm)"},
    {key:"particle_density",label:"Particle density (kg/m³)"},
    {key:"heat_capacity",label:"Heat capacity (J/kg K)"},
    {key:"mixing_time",label:"Mixing time over height (s)"},
    "Dust and nuclei",
    {key:"overspray",label:"Overspray share",hint:"Share of sprayed solids that dries to dust before reaching a particle"},
    {key:"dust_return",label:"Dust returned by the filter",hint:"Share of the dust blown back into the bed. The rest leaves the process with the exhaust. Zero removes all dust"},
    {key:"dust_integration",label:"Returned dust sticking to particles",hint:"Share of the returned dust that is picked up by particles and grows them. The rest stays in the bed as new nuclei"},
    {key:"seed_feed",label:"Nuclei feed (kg/h)",show:continuous},
    {key:"nuclei_diameter",label:"Nuclei size, mean (µm)"},
    {key:"nuclei_spread",label:"Nuclei size, spread (µm)"}
  ],
  outlet:[
    "Product outlet",
    {key:"discharge",label:"Type",options:{classifier:"Classifying outlet","screen-mill":"Screens and mill"},show:opening},
    {key:"discharge",label:"Type",options:{weir:"Over the last weir","screen-mill":"Over the last weir, then screens and mill"},show:train},
    {key:"outlet_diameter",label:"Outlet opening diameter (m)",show:opening,hint:"Round opening in the side wall. It limits how much bed material can leave"},
    {key:"outlet_height",label:"Outlet height (m)",show:opening,hint:"Centre of the opening above the distributor. Nothing leaves while the bed surface is below it"},
    {key:"outlet_coefficient",label:"Discharge coefficient",show:opening,hint:"About 0.5 for a sharp-edged opening, towards 1 for a shaped nozzle"},
    {key:"max_discharge",label:"Conveying capacity (kg/h)",show:opening},
    {key:"cut_diameter",label:"Cut size (µm)",show:classifier},
    {key:"screen_upper",label:"Upper screen (µm)",show:cycle},
    {key:"screen_lower",label:"Lower screen (µm)",show:cycle},
    {key:"cut_sharpness",label:"Separation spread / cut",show:c=>classifier(c) || cycle(c),hint:"Standard deviation of the separation curve over the cut size"},
    {key:"mill_diameter",label:"Milled size, mean (µm)",show:cycle},
    {key:"mill_spread",label:"Milled size, spread (µm)",show:cycle}
  ],
  solver:[
    "Size grid",
    {key:"grid",label:"Class widths",options:{linear:"Equal (linear)",geometric:"Proportional to size (geometric)"}},
    {key:"classes",label:"Size classes",integer:true},
    {key:"min_diameter",label:"Smallest size (µm)",show:c=>c.grid==="geometric"},
    {key:"max_diameter",label:"Largest size (µm)"},
    "Bed height",
    {key:"compartments",label:"Compartments",integer:true},
    "Time",
    {key:"duration",label:"Duration (h)"},
    {key:"interval",label:"Snapshot interval (h)"}
  ]
};

const CHAMBERS = [
  "Geometry",
  {key:"width",label:"Chamber width (m)",hint:"Across the solids path, the same for all chambers"},
  {key:"weir_coefficient",label:"Weir discharge coefficient"}
];
const CHAMBER = [
  {key:"name",label:"Name",text:true},
  {key:"length",label:"Length (m)"},
  {key:"velocity",label:"Air velocity (m/s)",hint:"Superficial, at the inlet temperature"},
  {key:"air_temp",label:"Air temperature (°C)"},
  {key:"spray",label:"Spray rate (kg/h)"},
  {key:"weir",label:"Weir to the next chamber",options:{overflow:"Overflow: over the crest",underflow:"Underflow: through a gap"}},
  {key:"weir_height",label:"Crest or gap height (m)",hint:"Crest height of an overflow weir above the distributor, or height of the gap under an underflow weir"}
];

const METRICS = {
  d50:["Median size d₅₀ (µm)"], d32:["Sauter diameter (µm)"], bed_mass:["Bed mass (kg)"],
  product_rate:["Product rate (kg/h)"], product_d50:["Product median size (µm)"],
  growth:["Growth rate dd/dt (µm/h)"], layer:["Layer thickness (µm)"],
  recycle_rate:["Recycle rate (kg/h)"], milled_rate:["Milled rate (kg/h)"],
  particles:["Particles in bed"], surface:["Particle surface (m²)"],
  bed_temp:["Bed temperature (°C)"], outlet_humidity:["Outlet humidity (kg/kg)"],
  outlet_rh:["Outlet relative humidity"], wetting:["Degree of wetting, mean"], wetting_max:["Degree of wetting, spray zone"],
  spray_dust:["Spray share lost as dust"],
  moisture:["Bed water loading (kg/kg dry)"], evaporation:["Evaporation (kg/h)"],
  voidage:["Bed voidage"], bed_height:["Bed height (m)"], pressure_drop:["Bed pressure drop (Pa)"]
};
const CHARTS = ["d50","product_rate","bed_temp"];

let defaults, current, grid, frames = [], view = [], used, controller, playing;

function note(text) {
  $("message").textContent = text ?? "";
  $("message").hidden = !text;
}

function edited() {
  store.save(current);
  $("design").value = "";
  $("designNote").textContent = "";
}

/** Dry air a chamber takes, from its velocity at the inlet temperature. */
function chamberAir(chamber) {
  const y = current.humidity, rho = 101325*(1+y)/(287.05*(chamber.air_temp+273.15)*(1+y/.622));
  return chamber.velocity*rho/(1+y)*chamber.length*current.width*3600;
}

function buildChambers() {
  const pane = $("chambers");
  pane.replaceChildren();
  const list = current.chambers ??= [];
  if (!list.length) pane.append(el("p",{},"The granulator is one round vessel. Add a chamber to make it a horizontal granulator: a row of fluidized chambers, each with its own air and spray, joined by weirs."));
  else {
    const shared = el("div");
    ui.fields(shared,CHAMBERS,current,defaults.limits,()=>{ edited(); buildChambers(); });
    pane.append(shared);
  }
  list.forEach((chamber,i)=>{
    const body = el("div");
    ui.fields(body,CHAMBER,chamber,defaults.chamber_limits,()=>{ edited(); buildChambers(); });
    body.append(el("p",{className:"note"},`${fmt(chamberAir(chamber))} kg/h dry air`+(i===list.length-1 ? " · its weir leads to the product" : "")));
    const remove = el("button",{className:"plain",onclick:()=>{
      list.splice(i,1);
      if (!list.length && current.discharge==="weir") current.discharge = "classifier";
      edited(); buildForms();
    }},"Remove");
    pane.append(el("div",{className:"card"},el("div",{className:"row"},el("h3",{},`${i+1} · ${chamber.name}`),remove),body));
  });
  pane.append(el("button",{onclick:()=>{
    const names = new Set(list.map(c=>c.name));
    let n = list.length+1;
    while (names.has("Chamber "+n)) n++;
    const model = list.at(-1) ?? {length:.4,velocity:1.6,air_temp:current.air_temp,spray:current.spray,weir:"overflow",weir_height:.3};
    list.push({...model,name:"Chamber "+n,weir:"overflow"});
    current.mode = "continuous";
    if (current.discharge==="classifier") current.discharge = "weir";
    edited(); buildForms();
  }},"+ Add chamber"));
}

function buildForms() {
  for (const [id,specs] of Object.entries(FORMS)) {
    ui.fields($(id),specs,current,defaults.limits,key=>{
      edited();
      if (key==="mode" || key==="discharge" || key==="grid") buildForms();
    });
  }
  buildChambers();
  if (train(current)) $("process").prepend(el("p",{},"Air, spray and size of each chamber are set on the Chambers tab."));
  if (!continuous(current)) $("outlet").append(el("p",{},"A batch has no outlet. Switch the mode to Continuous on the Process tab to withdraw product."));
}

function useCase(data,design="") {
  current = structuredClone({...defaults.case,...data});
  store.save(current);
  $("design").value = design;
  $("designNote").textContent = design ? defaults.designs[design].description : "";
  buildForms();
}

function charts() {
  $("charts").replaceChildren();
  CHARTS.forEach((key,i)=>{
    const select = el("select",{onchange:()=>{ CHARTS[i] = select.value; draw(); }},
      ...Object.entries(METRICS).map(([value,[label]])=>el("option",{value},label)));
    select.value = key;
    $("charts").append(el("div",{className:"chart"},
      el("div",{className:"row"},select,el("strong",{id:"value"+i})),
      d3.create("svg").attr("id","chart"+i).attr("viewBox","0 0 420 150").node()));
  });
}

function cumulative(q3) {
  let total = 0;
  return q3.map((v,i)=>total += v*grid.widths[i]);
}

function drawDistribution(frame) {
  const kind = $("view").value;
  const curve = q3=>{
    if (!q3) return [];
    const values = kind==="density" ? q3.map(v=>v*1000) : cumulative(q3).map(v=>v*100);
    return values.map((v,i)=>[kind==="density" ? grid.diameters[i] : grid.edges[i+1],v]);
  };
  // Show the sizes that hold mass in any snapshot so far.
  let top = 0, bottom = grid.diameters.length-1;
  for (const f of view) f.q3.forEach((v,i)=>{
    if (v*grid.widths[i]<1e-4) return;
    if (i>top) top = i;
    if (i<bottom) bottom = i;
  });
  const log = $("logAxis").checked;
  const limit = Math.min(grid.diameters.length-1,top+Math.ceil((top-bottom)*.08)+2);
  const first = log ? Math.max(bottom-2,0) : 0;
  const cut = points=>points.slice(first,limit+1);
  const series = [{label:"Bed",color:TEAL,width:2.4,points:cut(curve(frame.q3))}];
  if ($("showStart").checked) series.push({label:"Start",color:GREY,dash:"4 3",points:cut(curve(view[0].q3))});
  if ($("showProduct").checked && frame.product_q3) series.push({label:"Product",color:ORANGE,points:cut(curve(frame.product_q3))});
  const marks = [];
  if (classifier(used)) marks.push({x:used.cut_diameter,label:"cut"});
  if (cycle(used)) marks.push({x:used.screen_lower,label:"lower"},{x:used.screen_upper,label:"upper"},{x:used.mill_diameter,label:"mill"});
  ui.fit($("psd"));
  // One y axis for all snapshots, so that the curves move and the axis does not.
  const peak = kind==="density" ? 1000*d3.max(view,f=>Math.max(d3.max(f.q3),f.product_q3 && $("showProduct").checked ? d3.max(f.product_q3) : 0)) : 100;
  ui.lineChart($("psd"),{series,marks,log,yDomain:[0,peak],xDomain:[log ? grid.edges[first] || grid.edges[1] : 0,grid.edges[limit+1]],
    xLabel:"Particle diameter (µm)",yLabel:kind==="density" ? "q₃ (1/mm)" : "Q₃ (%)"});
}

/** Deterministic pseudo-random numbers, so particles keep their place between snapshots. */
function mulberry(seed) {
  return ()=>{
    seed = seed+0x6D2B79F5|0;
    let t = Math.imul(seed^seed>>>15,1|seed);
    t = t+Math.imul(t^t>>>7,61|t)^t;
    return ((t^t>>>14)>>>0)/4294967296;
  };
}
const random = mulberry(7);
const PARTICLES = d3.range(140).map(()=>({x:random(),y:random(),q:random(),phase:random()*6.28}));

/** Draw the apparatus: compartments shaded by wetting, particles by mass, nozzle and streams. */
function drawVessel(frame,index) {
  const svg = $("vessel"), root = d3.select(svg);
  const [width,height] = ui.fit(svg);
  root.selectAll("*").remove();
  const c = used, profile = frame.profile, n = profile.height.length;
  const up = c.nozzle==="bottom";
  const top = 62, base = height-58, room = {w:width-78,h:base-top};
  // The vessel is drawn to scale from the case alone, so it and the nozzle stay put from
  // snapshot to snapshot.
  const scale = Math.min(room.w/c.diameter,room.h/c.height);
  const roof = base-c.height*scale;
  const w = c.diameter*scale, left = 14+(room.w-w)/2, right = left+w, middle = left+w/2;
  const bed = Math.min(frame.bed_height*scale,room.h);
  const surface = base-bed, band = bed/n;
  const text = (x,y,value,anchor="start")=>root.append("text").attr("x",x).attr("y",y).attr("text-anchor",anchor).text(value);
  const arrow = (x1,y1,x2,y2)=>{
    const angle = Math.atan2(y2-y1,x2-x1), tip = 5;
    root.append("path").attr("class","flow").attr("d",`M${x1},${y1}L${x2},${y2}`+
      `M${x2-tip*Math.cos(angle-.5)},${y2-tip*Math.sin(angle-.5)}L${x2},${y2}L${x2-tip*Math.cos(angle+.5)},${y2-tip*Math.sin(angle+.5)}`);
  };

  // Shell and distributor. Each compartment is shaded by its degree of wetting.
  root.append("path").attr("class","wall").attr("d",`M${left},${roof}V${base+16}H${right}V${roof}`);
  root.append("line").attr("class","wall").attr("stroke-dasharray","3 3").attr("x1",left).attr("x2",right).attr("y1",base).attr("y2",base);
  const wettest = Math.max(d3.max(view,f=>f.wetting_max),1e-9);
  profile.wetting.forEach((value,k)=>{
    root.append("rect").attr("x",left).attr("y",base-(k+1)*band).attr("width",w).attr("height",band)
      .attr("fill","#3aa0ff").attr("opacity",.05+.5*Math.min(value/wettest,1))
      .append("title").text(`${fmt(profile.height[k])} m: wetting ${fmt(value*100,2)} %, solids ${fmt(profile.solid_temp[k])} °C, ${fmt(profile.spray[k]*100,2)} % of the spray`);
  });
  root.append("line").attr("class","wall faint").attr("x1",left).attr("x2",right).attr("y1",surface).attr("y2",surface).attr("stroke-width",.8);

  // Particles sampled by mass. Radius follows the diameter, colour the local solids temperature.
  const cumulative = [0];
  frame.q3.forEach((v,i)=>cumulative.push(cumulative[i]+v*grid.widths[i]));
  // Particle radii are relative to the coarsest size the case can reach, not to the run so far.
  const grown = c.seed_diameter*Math.cbrt(1+c.spray*c.solids*c.duration/c.bed_mass);
  const reference = 1.15*(continuous(c) ? (cycle(c) ? c.screen_upper : c.cut_diameter) : grown);
  const warmth = d3.scaleLinear().domain([Math.min(c.spray_temp,c.ambient),c.air_temp]).range([.12,.7]).clamp(true);
  for (const p of PARTICLES) {
    const k = Math.min(d3.bisectLeft(cumulative,p.q*cumulative.at(-1)),grid.diameters.length);
    const r = Math.max(grid.diameters[Math.max(k-1,0)]/reference*5.5,.8);
    const level = p.y;
    const cell = Math.min(Math.floor(level*n),n-1), film = Math.min(profile.wetting[cell],1);
    root.append("circle").attr("cx",left+r+p.x*(w-2*r)).attr("cy",base-level*(bed-2*r)-r).attr("r",r)
      .attr("fill",d3.interpolateYlOrRd(warmth(profile.solid_temp[cell]))).attr("fill-opacity",.85)
      .attr("stroke","#8fd8ff").attr("stroke-width",film>0.005 ? .6+2.2*film : 0);
  }

  // Nozzle and spray. The cone ends where 95 % of the drops have been caught.
  if (c.spray>0) {
    const mouth = base-c.nozzle_height*scale;
    const entry = base-frame.spray_start*scale;
    const reach = Math.max(frame.spray_reach*scale,3), end = up ? Math.max(entry-reach,top) : Math.min(entry+reach,base);
    const spreadAt = y=>Math.min(w*.45,3+Math.abs(y-mouth)*.38);
    const cone = y=>`M${middle},${mouth}L${middle-spreadAt(y)},${y}H${middle+spreadAt(y)}Z`;
    root.append("path").attr("d",cone(end)).attr("fill","#8fd8ff").attr("opacity",.22);
    root.append("path").attr("class","flow faint").attr("stroke-dasharray","2 3").attr("d",cone(end));
    root.append("rect").attr("x",middle-3).attr("y",up ? mouth : mouth-12).attr("width",6).attr("height",12).attr("fill","#c0cede");
    const label = `Spray ${fmt(c.spray)} kg/h`+(frame.spray_dust>0.005 ? ` · ${fmt(frame.spray_dust*100,2)} % dust` : "");
    text(up ? right+4 : middle+8,up ? base+14 : mouth-14,label);
    if (up && frame.spray_passing>0.02) arrow(middle,surface-2,middle,Math.max(surface-22,roof));
  }

  // Streams.
  arrow(left+w*.25,height-14,left+w*.25,base+18);
  text(4,height-2,`Air ${fmt(c.air)} kg/h · ${fmt(c.air_temp)} °C`);
  arrow(left+w*.2,roof-2,left+w*.2,roof-26);
  text(4,12,`Exhaust ${fmt(frame.outlet_temp)} °C · ${fmt(frame.outlet_rh*100,2)} %`);
  text(4,26,`Bed ${fmt(frame.bed_temp)} °C · ${fmt(frame.bed_height)} m · ε ${fmt(frame.voidage,2)}`).attr("class","faint");
  if (continuous(c)) {
    // The outlet is an opening in one side of the wall, drawn to scale at its height.
    const y = base-c.outlet_height*scale, half = Math.max(c.outlet_diameter*scale/2,1.5);
    root.append("path").attr("class","wall").attr("d",`M${right},${y-half}h9M${right},${y+half}h9`);
    root.append("line").attr("x1",right).attr("x2",right).attr("y1",y-half+1).attr("y2",y+half-1).attr("stroke","#10212f").attr("stroke-width",3);
    arrow(right+10,y,right+30,y);
    text(right+4,y-22,"Product");
    text(right+4,y-9,`${fmt(frame.product_rate)} kg/h`);
    if (frame.product_d50) text(right+4,y+14,`${fmt(frame.product_d50)} µm`).attr("class","faint");
    if (cycle(c)) {
      const back = Math.min(y+42,base-6);
      arrow(right+26,back,right,back);
      text(right+4,back+13,"Recycle").attr("class","faint");
      text(right+4,back+26,`${fmt(frame.recycle_rate)} kg/h`).attr("class","faint");
    }
  }
  if (frame.wetting>=1) text(middle,surface-6,"flooded","middle").attr("fill","#ffb456");
}

/** Profiles over the bed height at the selected snapshot, on axes that hold for the whole run. */
function drawProfiles(frame) {
  const p = frame.profile, n = p.height.length;
  const line = (values,factor=1)=>values.map((v,k)=>[(k+.5)/n,v*factor]);
  const temps = view.flatMap(f=>[...f.profile.solid_temp,...f.profile.gas_temp]);
  const xLabel = "Height / bed height";
  ui.lineChart($("pSpray"),{bars:true,yDomain:[0,100],series:[{label:"spray",color:"#2674cb",points:p.spray.map((v,k)=>[k+1,v*100])}],
    xLabel:"Compartment, bottom to top"});
  ui.lineChart($("pWet"),{series:[{label:"wetting",color:"#2674cb",points:line(p.wetting,100)}],xDomain:[0,1],xLabel,
    yDomain:[0,100*d3.max(view,f=>f.wetting_max) || 1]});
  ui.lineChart($("pTemp"),{series:[{label:"Solids",color:"#de622b",points:line(p.solid_temp)},{label:"Air",color:"#00796f",dash:"4 3",points:line(p.gas_temp)}],
    xDomain:[0,1],yDomain:d3.extent(temps),zero:false,xLabel});
}

/** The snapshot of the chamber on show, with the product of the whole train. */
function pick(frame) {
  if (!frame.chambers) return frame;
  const k = Math.min(Number($("chamber").value),frame.chambers.length-1);
  const {product,product_rate,product_d50,product_q3,recycle_rate,milled_rate,errors,warnings} = frame;
  return {...frame.chambers[k],product,product_rate,product_d50,product_q3,recycle_rate,milled_rate,errors,warnings,holdup:frame.bed_mass};
}

/** Side view of a row of chambers: bed levels, weirs, nozzles and the solids path. */
function drawTrain(raw) {
  const svg = $("vessel"), root = d3.select(svg);
  const [width,height] = ui.fit(svg);
  root.selectAll("*").remove();
  const c = used, list = raw.chambers, chosen = Math.min(Number($("chamber").value),list.length-1);
  const top = 40, base = height-64, left = 10, room = {w:width-44,h:base-top};
  const total = d3.sum(list,r=>r.length);
  const scale = Math.min(room.w/total,room.h/c.height);
  const roof = base-c.height*scale;
  const text = (x,y,value,anchor="middle")=>root.append("text").attr("x",x).attr("y",y).attr("text-anchor",anchor).text(value);
  const warmth = d3.scaleLinear().domain([c.ambient,d3.max(c.chambers,ch=>ch.air_temp)]).range([.1,.75]).clamp(true);
  const reference = 1.15*(cycle(c) ? c.screen_upper : Math.max(d3.max(frames,f=>d3.max(f.chambers,r=>r.d90)),1));
  let x0 = left;
  list.forEach((r,k)=>{
    const w = r.length*scale, x1 = x0+w, middle = x0+w/2;
    const bed = Math.min(r.bed_height,c.height)*scale;
    root.append("rect").attr("x",x0).attr("y",base-bed).attr("width",w).attr("height",bed)
      .attr("fill",d3.interpolateYlOrRd(warmth(r.bed_temp))).attr("opacity",.32);
    const radius = Math.max(r.d50/reference*5,.8);
    PARTICLES.slice(k*12,k*12+12).forEach(p=>root.append("circle").attr("cx",x0+radius+p.x*(w-2*radius))
      .attr("cy",base-radius-p.y*Math.max(bed-2*radius,0)).attr("r",radius).attr("fill",d3.interpolateYlOrRd(warmth(r.bed_temp))).attr("fill-opacity",.9));
    if (r.spray>0) {
      const mouth = base-c.nozzle_height*scale, up = c.nozzle==="bottom";
      const entry = base-r.spray_start*scale, end = up ? entry-Math.max(r.spray_reach*scale,3) : entry+Math.max(r.spray_reach*scale,3);
      const half = Math.min(w*.4,3+Math.abs(end-mouth)*.3);
      root.append("path").attr("d",`M${middle},${mouth}L${middle-half},${end}H${middle+half}Z`).attr("fill","#8fd8ff").attr("opacity",.25);
      root.append("rect").attr("x",middle-2).attr("y",up ? mouth : mouth-8).attr("width",4).attr("height",8).attr("fill","#c0cede");
    }
    // The weir at the downstream end: a wall up to its crest, or a wall down to its gap.
    const edge = base-r.weir_height*scale;
    root.append("line").attr("class","weir").attr("x1",x1).attr("x2",x1)
      .attr("y1",r.weir==="overflow" ? base : roof).attr("y2",edge);
    if (r.transfer>0) {
      const y = r.weir==="overflow" ? Math.min(edge,base-bed)-4 : edge+Math.max((base-edge)/2,2);
      root.append("path").attr("class","flow").attr("d",`M${x1-7},${y}h14M${x1+3},${y-3}l4,3l-4,3`);
    }
    root.append("rect").attr("x",x0).attr("y",roof).attr("width",w).attr("height",base-roof+12)
      .attr("fill","transparent").attr("stroke",k===chosen ? TEAL : "none").attr("stroke-width",1.6).style("cursor","pointer")
      .on("click",()=>{ $("chamber").value = k; draw(); })
      .append("title").text(`${r.name}: ${fmt(r.bed_mass)} kg, ${fmt(r.d50)} µm, ${fmt(r.bed_temp)} °C, ${fmt(r.transfer)} kg/h over its weir`);
    text(middle,base+24,r.name.length>9 ? r.name.slice(0,8)+"…" : r.name).attr("fill",k===chosen ? TEAL : null);
    text(middle,base+36,`${fmt(r.d50,3)} µm`).attr("class","faint");
    text(middle,base+48,`${fmt(r.bed_temp,3)} °C`).attr("class","faint");
    text(middle,base+60,`${fmt(r.velocity,2)} m/s`).attr("class","faint");
    x0 = x1;
  });
  root.append("path").attr("class","wall").attr("d",`M${left},${roof}V${base+12}H${x0}`);
  root.append("line").attr("class","wall").attr("stroke-dasharray","3 3").attr("x1",left).attr("x2",x0).attr("y1",base).attr("y2",base);
  text(left,12,`${list.length} chambers · hold-up ${fmt(raw.bed_mass)} kg`,"start");
  text(left,26,`Product ${fmt(raw.product_rate)} kg/h`+(raw.product_d50 ? ` · ${fmt(raw.product_d50)} µm` : "")+(cycle(c) ? ` · recycle ${fmt(raw.recycle_rate)} kg/h` : ""),"start").attr("class","faint");
}

function draw() {
  if (!frames.length) return;
  const index = Math.min(Number($("time").value),frames.length-1);
  const chambers = frames[0].chambers;
  $("chamber").hidden = !chambers;
  if (chambers && $("chamber").options.length!==chambers.length) {
    $("chamber").replaceChildren(...chambers.map((r,k)=>el("option",{value:k},r.name)));
    $("chamber").value = chambers.length-1;
  }
  view = frames.map(pick);
  const frame = view[index];
  drawDistribution(frame);
  if (chambers) drawTrain(frames[index]); else drawVessel(frame,index);
  drawProfiles(frame);
  $("timestamp").textContent = `${fmt(frame.time,4)} h · ${index}/${frames.length-1}`;
  $("cells").textContent = `${grid.diameters.length} ${used.grid} classes`;
  $("mBed").innerHTML = `${fmt(frame.bed_mass)} <small>kg</small>`;
  $("mSize").innerHTML = `${fmt(frame.d50,4)} <small>µm</small>`;
  $("mTemp").innerHTML = `${fmt(frame.bed_temp)} <small>°C</small>`;
  $("mWet").innerHTML = `${fmt(frame.wetting*100,2)} <small>%</small>`;
  CHARTS.forEach((key,i)=>{
    $("value"+i).textContent = fmt(frame[key],4);
    ui.lineChart($("chart"+i),{series:[{label:key,color:"#00796f",points:view.map(f=>[f.time,f[key]])}],
      cursor:frame.time,zero:false});
  });
  $("warnings").replaceChildren(...frame.warnings.map(w=>el("p",{},"⚠ "+w)));
  const rows = [
    ["Sizes d₁₀ / d₅₀ / d₉₀",`${fmt(frame.d10,4)} / ${fmt(frame.d50,4)} / ${fmt(frame.d90,4)} µm`],
    ["Layer added to every particle",`${fmt(frame.layer)} µm`],
    ["Spray reach / lost as dust",`${fmt(frame.spray_reach*1000)} mm · ${fmt(frame.spray_dust*100,2)} %`],
    ["Wetting, mean / spray zone",`${fmt(frame.wetting*100,2)} / ${fmt(frame.wetting_max*100,2)} %`],
    ["Sprayed solids / product",`${fmt(frame.sprayed)} / ${fmt(frame.product)} kg`],
    ["Outlet air",`${fmt(frame.outlet_temp)} °C · ${fmt(frame.outlet_humidity*1000)} g/kg · ${fmt(frame.outlet_rh*100,2)} % RH`],
    ["Gas velocity / minimum fluidization",`${fmt(frame.velocity)} / ${fmt(frame.minimum_fluidization)} m/s`],
    ["Dust formed / lost with the exhaust",`${fmt(frame.dust_rate)} kg/h · ${fmt(frame.dust_lost)} kg`],
    ...(train(used) ? [["Over its weir / hold-up of all chambers",`${fmt(frame.transfer)} kg/h · ${fmt(frame.holdup)} kg`]] : []),
    ...(opening(used) ? [["Outlet can pass / covered by the bed",`${fmt(frame.outlet_capacity)} kg/h · ${fmt(frame.outlet_covered*100,2)} %`]] : []),
    ["Bed height / freeboard / pressure drop",`${fmt(frame.bed_height)} m · ${fmt(frame.freeboard)} m · ${fmt(frame.pressure_drop)} Pa`]
  ];
  $("state").replaceChildren(...rows.map(([name,value])=>el("tr",{},el("td",{},name),el("td",{},value))));
  const worst = Math.max(...Object.values(frame.errors).map(Math.abs));
  $("error").textContent = worst.toExponential(1);
  $("balances").replaceChildren(...Object.entries(frame.errors).map(([name,value])=>
    el("div",{className:"row"},el("span",{},name[0].toUpperCase()+name.slice(1)+" balance error"),el("span",{},value.toExponential(1)))));
}

function setStatus(text,busy) {
  $("status").textContent = text;
  $("status").dataset.busy = busy;
}

const objectives = {
  d50:["Bed d₅₀","µm",1],bed_temp:["Bed temperature","°C",1],
  moisture:["Water loading","kg/kg",1],bed_mass:["Bed mass","kg",1],
  product:["Product mass","kg",1],product_rate:["Product rate","kg/h",1],
  product_d50:["Product d₅₀","µm",1],recycle_rate:["Recycle rate","kg/h",1],
  d50_std:["Bed d₅₀ std. dev.","µm",1]
};
let slopes;

function resetSlopes() {
  slopes = null;
  $("objectiveValue").textContent = "";
  $("sensitivityChart").hidden = true;
  const key = $("objective").value;
  const product = key.startsWith("product") || key==="recycle_rate" || key==="d50_std";
  $("window").options[0].disabled = product;
  if (product && !$("window").selectedIndex) $("window").value = "0.25";
}

function setupSlopes() {
  $("objective").replaceChildren();
  for (const [value,[title]] of Object.entries(objectives)) {
    if (!continuous(used) && value.startsWith("product")) continue;
    if (value==="recycle_rate" && !cycle(used)) continue;
    const suffix = train(used) && ["bed_temp","d50","moisture","d50_std"].includes(value) ? " · last chamber" : "";
    $("objective").append(el("option",{value},title+suffix));
  }
  $("window").value = continuous(used) ? "0.25" : "0";
  resetSlopes();
  $("sensitivityPanel").hidden = false;
}

function drawSlopes() {
  if (!slopes) return;
  const choice = $("objective").value, data = slopes.sensitivities;
  const label = name=>{
    const parts = name.split("."), field = parts.pop();
    const specs = parts.length ? CHAMBER : [...Object.values(FORMS).flat(),...CHAMBERS];
    const title = specs.find(s=>s.key===field)?.label ?? field;
    return parts.length ? used.chambers[Number(parts[0])-1].name+" · "+title : title;
  };
  $("sensitivityChart").hidden = false;
  sensitivity.draw({data,outputs:objectives,results:{[choice]:slopes.value},choice,
    mode:$("scaleMode").value,label,method:data.method});
}

async function differentiate() {
  if (controller) { controller.abort(); return; }
  resetSlopes();
  const output = $("objective").value, window = Number($("window").value);
  controller = new AbortController();
  $("adjoint").textContent = "■   Stop";
  for (const id of ["run","objective","window"]) $(id).disabled = true;
  try {
    for await (const record of backend.adjoint({case:used,output,window},controller.signal)) {
      if (record.error) throw Error(record.error);
      if (record.sensitivities) {
        slopes = record;
        $("objectiveValue").textContent = fmt(record.value,5)+" "+objectives[output][1];
        drawSlopes();
      } else {
        const forward = record.progress<0.5;
        $("objectiveValue").textContent = (forward ? "Forward run " : "Reverse sweep ")+
          Math.round((record.progress-(forward ? 0 : 0.5))*200)+"%";
      }
    }
    if (!slopes) throw Error("Incomplete stream");
  } catch (error) {
    $("objectiveValue").textContent = error.name==="AbortError" ? "Stopped" : error.message;
  } finally {
    controller = null;
    $("adjoint").textContent = "Calculate sensitivities";
    for (const id of ["run","objective","window"]) $(id).disabled = false;
  }
}

async function run() {
  if (controller) { controller.abort(); return; }
  note();
  $("sensitivityPanel").hidden = true;
  slopes = null;
  controller = new AbortController();
  $("run").textContent = "■   Stop";
  setStatus("Running",true);
  const follow = ()=>Number($("time").value)>=frames.length-2;
  try {
    let pending = false, first = true;
    for await (const record of backend.run(current,controller.signal)) {
      if (record.error) throw Error(record.error);
      if (record.grid) {
        if (first) {
          $("saveResults").disabled = true;
          frames = [];
          first = false;
          $("chamber").replaceChildren();
        }
        grid = record.grid; used = record.case;
        continue;
      }
      const stay = follow();
      frames.push(record);
      $("time").max = frames.length-1;
      if (stay) $("time").value = frames.length-1;
      $("time").disabled = $("play").disabled = false;
      if (!pending) { pending = true; requestAnimationFrame(()=>{ pending = false; draw(); }); }
    }
    const end = frames.at(-1)?.time;
    if (first || !Number.isFinite(end) || Math.abs(end-used.duration)>1e-8)
      throw Error("Incomplete stream");
    setStatus("Complete",false);
    setupSlopes();
    $("saveResults").disabled = false;
  } catch (error) {
    if (error.name!=="AbortError") note(error.message);
    setStatus(error.name==="AbortError" ? "Stopped" : "Failed",false);
  } finally {
    controller = null;
    $("run").innerHTML = "▶ &nbsp; Run simulation";
    draw();
  }
}

function play() {
  if (playing) { clearInterval(playing); playing = null; $("play").textContent = "▶"; return; }
  if (Number($("time").value)>=frames.length-1) $("time").value = 0;
  $("play").textContent = "❚❚";
  playing = setInterval(()=>{
    const next = Number($("time").value)+1;
    if (next>=frames.length) return play();
    $("time").value = next;
    draw();
  },60);
}

async function start() {
  defaults = await backend.defaults();
  for (const [key,entry] of Object.entries(defaults.designs)) $("design").append(el("option",{value:key},entry.name));
  ui.tabs(document.querySelector(".tabs"));
  charts();
  // Direct links have their own drafts, separate from the main dashboard.
  const id = new URLSearchParams(location.search).get("design");
  const preset = Object.hasOwn(defaults.designs,id) ? id : null;
  store = ui.storage("granulator.v1.case"+(preset ? "."+preset : ""));
  const saved = store.load();
  if (saved) useCase(saved);
  else useCase(defaults.designs[preset ?? "batch"].case,preset ?? "batch");
  $("design").onchange = ()=>useCase(defaults.designs[$("design").value].case,$("design").value);
  $("reset").onclick = ()=>useCase(defaults.designs.batch.case,"batch");
  $("run").onclick = run;
  $("adjoint").onclick = differentiate;
  $("objective").onchange = $("window").onchange = resetSlopes;
  $("scaleMode").onchange = drawSlopes;
  $("play").onclick = play;
  $("time").oninput = draw;
  for (const id of ["view","chamber","showStart","showProduct","logAxis"]) $(id).onchange = draw;
  addEventListener("resize",draw);
  $("save").onclick = ()=>ui.download("granulator-case.json",current);
  $("saveResults").onclick = ()=>ui.download("granulator-results.json",{case:used,grid,frames,...(slopes ? {adjoint:slopes} : {})});
  $("load").onclick = ()=>$("file").click();
  $("file").onchange = async ()=>{
    try {
      const data = JSON.parse(await $("file").files[0].text());
      useCase(data.case ?? data);
      note();
    } catch { note("Could not read that case file."); }
    $("file").value = "";
  };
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
