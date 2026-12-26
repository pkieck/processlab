"use strict";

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
function fieldOptions(frame,result) {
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
function chosenField(frame,result) {
  const {phase,quantity,component,wrt} = fieldOptions(frame,result);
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

function inspectPaths(layer, frame, index, view, result) {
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

function chamber(result) {
  const {grid,case:c} = result;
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
    inspect = inspectPaths(traces,shownFrame,shownIndex,view,result);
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
    const {values,title,unit,particle,centred,signed:twoSided} = chosenField(frame,result);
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
