"use strict";

// Drying progress of one launch drop: its stages, locking point and approach
// to the GAB isotherm. Uses the helpers and drop styles of app.js.
let dryingShown = null;  // the data on screen, to redraw after a change of cursor or drop

const dryingStages = {
  shrinking:{name:"Shrinking droplet",color:"#2674cb"},
  porous:{name:"Locked shell · falling rate",color:"#b06a1f"},
  equilibrium:{name:"At equilibrium",color:"#4d8b4a"}
};
// Water loading (kg/kg dry) above equilibrium at which drying counts as finished.
const SETTLED = 0.005;

/** Moisture at which the outer diameter locks, as Nozzle.shell in case.py. */
const lockMoisture = nozzle=>Math.min(nozzle.critical_moisture,(1-nozzle.solids)/nozzle.solids);

/** Bound water (kg/kg dry) on the GAB isotherm, capped at the critical moisture. */
function isotherm(nozzle,activity) {
  const a = nozzle.gab_k*activity, c = nozzle.gab_c;
  return Math.min(nozzle.monolayer_moisture*c*a/((1-a)*(1-a+c*a)),nozzle.critical_moisture);
}

function dryingStage(p,lock) {
  if (p.moisture-p.equilibrium<SETTLED) return "equilibrium";
  return p.moisture>lock*(1+1e-9) ? "shrinking" : "porous";
}

/** The sample at a flight time, interpolated between the saved ones. */
function dropAt(ray,age) {
  const i = Math.max(0,d3.bisector(p=>p.age).right(ray,age)-1);
  const a = ray[i], b = ray[i+1];
  if (!b || age<=a.age) return a;
  const t = (age-a.age)/(b.age-a.age);
  return Object.fromEntries(Object.keys(a).map(key=>[key,a[key]+t*(b[key]-a[key])]));
}

/** The first point at or below the locking moisture, or null. */
function lockPoint(ray,lock) {
  const i = ray.findIndex(p=>p.moisture<=lock*(1+1e-9));
  if (i<1) return i<0 ? null : ray[0];
  const a = ray[i-1], b = ray[i];
  return dropAt(ray,a.age+(b.age-a.age)*(a.moisture-lock)/(a.moisture-b.moisture));
}

function dryingPanel(c,frames) {
  const latest = frames.at(-1);
  const rays = latest?.trajectories.map((_,k)=>frames.flatMap(f=>f.trajectories[k] || []));
  const ready = rays?.[0]?.length>1;
  $("dryingBody").hidden = !ready;
  $("dryingHint").hidden = ready;
  dryingShown = ready ? {nozzle:patch("atomizer",c),rays} : null;
  if (ready) drawDrying();
}

function drawDrying() {
  const {nozzle,rays} = dryingShown, ray = rays[pickedRay], lock = lockMoisture(nozzle);
  const end = ray.at(-1);
  const age = flightAge===null ? end.age : Math.min(flightAge,end.age);
  const now = dropAt(ray,age), locked = lockPoint(ray,lock), stage = dryingStage(now,lock);
  const color = rayStyles[pickedRay].color;
  document.querySelectorAll("#dropChoice button").forEach((button,k)=>
    button.setAttribute("aria-pressed",k===pickedRay));
  $("dryingAge").max = end.age;
  $("dryingAge").value = age;
  $("stageName").textContent = dryingStages[stage].name;
  $("stageName").style.color = dryingStages[stage].color;
  $("lockNote").textContent = locked
    ? "Locks at "+compact(locked.age)+" s, "+compact(locked.z)+" m below the top: diameter "+
      compact(locked.diameter)+" µm, water loading "+compact(lock)+" kg/kg, droplet at "+
      compact(locked.temperature)+" °C. Last point: "+compact(end.moisture)+" kg/kg against "+
      compact(end.equilibrium)+" at equilibrium."
    : "Not locked yet at "+compact(end.age)+" s. The shell forms at "+compact(lock)+" kg/kg.";

  drawParticle(ray[0],now,lock,stage);

  const readings = [
    ["Flight time",compact(now.age)+" s"],
    ["Water loading",compact(now.moisture)+" kg/kg"],
    ["GAB equilibrium loading",compact(now.equilibrium)+" kg/kg"],
    ["Water activity of gas",compact(now.activity)],
    ["Droplet / gas",compact(now.temperature)+" / "+compact(now.gas_temperature)+" °C"],
    ["Diameter",compact(now.diameter)+" µm"]
  ];
  $("dryingStats").replaceChildren(...readings.map(([name,reading])=>{
    const el = document.createElement("div");
    el.append(document.createElement("small"),document.createElement("strong"));
    el.firstChild.textContent = name;
    el.lastChild.textContent = reading;
    return el;
  }));

  // Stretches of one stage, drawn as bands behind the histories.
  const bands = [];
  for (const [i,p] of ray.entries()) {
    const key = dryingStage(p,lock);
    if (bands.at(-1)?.key===key) continue;
    const start = key==="porous" && locked && bands.at(-1)?.key==="shrinking" ? locked.age : p.age;
    if (i) bands.at(-1).to = start;
    bands.push({key,from:start});
  }
  bands.at(-1).to = end.age;

  dryingHistory("moistureChart",ray,age,bands,locked,"Water loading (kg/kg dry)",[
    {key:"moisture",label:"Droplet",color},
    {key:"equilibrium",label:"Equilibrium",color:"#4d8b4a",dash:"5 3"}
  ],{value:lock,label:"shell locks"});
  dryingHistory("heatingChart",ray,age,bands,locked,"Temperature (°C)",[
    {key:"temperature",label:"Droplet",color},
    {key:"gas_temperature",label:"Surrounding gas",color:"#8a98a5",dash:"5 3"}
  ]);
  drawIsotherm(nozzle,ray,now,locked,color);
  showFlight(age);
}

/** Cross-section of the drop, to scale with its size at the nozzle. */
function drawParticle(first,now,lock,stage) {
  const g = svg("particle");
  g.selectAll("*").remove();
  const R = 62, cx = 85, cy = 76, r = R*now.diameter/first.diameter;
  const circle = (radius,fill)=>g.append("circle").attr("cx",cx).attr("cy",cy)
    .attr("r",radius).attr("fill",fill);
  circle(R,"none").attr("stroke","#8a98a5").attr("stroke-dasharray","3 3");
  // Sunflower spiral, for grains of solid that do not move between frames.
  const grains = (n,from,to,size,fill)=>{
    for (let i=0;i<n;i++) {
      const s = Math.sqrt(from**2+(to**2-from**2)*(i+0.5)/n), a = i*2.39996;
      g.append("circle").attr("cx",cx+s*Math.cos(a)).attr("cy",cy+s*Math.sin(a))
        .attr("r",size).attr("fill",fill);
    }
  };
  const key = [["#8ec5f2","Liquid"],["#7a4a18","Solids"]];
  if (stage==="shrinking") {
    circle(r,"#8ec5f2");
    grains(70,0,r-3,2.4,"#7a4a18");
  } else {
    // The pores empty from the outside. The wet core holds the water that is left.
    const core = (r-7)*Math.cbrt(Math.min(1,now.moisture/lock));
    circle(r,"#d8a861");
    circle(r-7,"#f4e7d3");
    circle(core,"#8ec5f2");
    grains(55,0,r-9,2.4,"#7a4a1899");
    key.push(["#d8a861","Shell"],["#f4e7d3","Dry pores"]);
  }
  key.forEach(([fill,label],i)=>{
    g.append("circle").attr("cx",185).attr("cy",34+19*i).attr("r",5).attr("fill",fill);
    g.append("text").attr("x",196).attr("y",38+19*i).text(label);
  });
  g.append("circle").attr("cx",185).attr("cy",34+19*key.length).attr("r",5)
    .attr("fill","none").attr("stroke","#8a98a5").attr("stroke-dasharray","2 2");
  g.append("text").attr("x",196).attr("y",38+19*key.length)
    .text("Size at launch, "+compact(first.diameter)+" µm");
}

function dryingHistory(id,ray,age,bands,locked,title,series,level) {
  const g = svg(id);
  g.selectAll("*").remove();
  const x = d3.scaleLinear([0,ray.at(-1).age],[58,395]);
  const values = series.flatMap(s=>ray.map(p=>p[s.key]));
  if (level) values.push(level.value);
  const y = d3.scaleLinear([Math.min(0,d3.min(values)),d3.max(values)],[140,26]).nice(4);
  chartTitles(g,"Flight time (s)",title,true);
  for (const band of bands) {
    g.append("rect").attr("x",x(band.from)).attr("width",Math.max(0,x(band.to)-x(band.from)))
      .attr("y",26).attr("height",114).attr("fill",dryingStages[band.key].color).attr("opacity",0.09);
  }
  g.append("g").attr("transform","translate(58,0)")
    .call(d3.axisLeft(y).ticks(4).tickFormat(compact).tickSize(-337))
    .selectAll("line").attr("stroke","#e0e9ed");
  g.append("g").attr("transform","translate(0,144)")
    .call(d3.axisBottom(x).ticks(5).tickFormat(compact).tickSize(0));
  g.selectAll(".domain").remove();
  if (level) {
    g.append("path").attr("d",line([[58,y(level.value)],[395,y(level.value)]]))
      .attr("stroke","#b06a1f").attr("stroke-dasharray","2 3");
    g.append("text").attr("x",393).attr("y",y(level.value)-4).attr("text-anchor","end")
      .style("fill","#b06a1f").text(level.label);
  }
  series.forEach((s,i)=>{
    g.append("path").attr("d",line(ray.map(p=>[x(p.age),y(p[s.key])])))
      .attr("fill","none").attr("stroke",s.color).attr("stroke-width",2)
      .attr("stroke-dasharray",s.dash ?? null);
    const lx = 213+80*i;
    g.append("path").attr("d","M"+lx+",13h20").attr("stroke",s.color).attr("stroke-width",2)
      .attr("stroke-dasharray",s.dash ?? null);
    g.append("text").attr("x",lx+25).attr("y",17).text(s.label);
  });
  if (locked) {
    g.append("path").attr("class","lockLine").attr("d",line([[x(locked.age),26],[x(locked.age),140]]))
      .attr("stroke","#b06a1f");
    g.append("path").attr("class","lockMark").attr("d",d3.symbol(d3.symbolDiamond,60)())
      .attr("transform","translate("+x(locked.age)+","+y(locked[series[0].key])+")")
      .attr("fill","#b06a1f").attr("stroke","white");
  }
  const now = dropAt(ray,age);
  g.append("path").attr("d",line([[x(age),26],[x(age),140]]))
    .attr("stroke","#526d80").attr("stroke-dasharray","2 3");
  for (const s of series) {
    g.append("circle").attr("cx",x(age)).attr("cy",y(now[s.key])).attr("r",3.5)
      .attr("fill",s.color).attr("stroke","white");
  }
  g.on("pointermove",e=>{
    const [px] = d3.pointer(e,g.node());
    flightAge = Math.max(0,Math.min(x.invert(px),ray.at(-1).age));
    drawDrying();
  });
}

/** The drop's path in water loading against water activity, over the GAB isotherm. */
function drawIsotherm(nozzle,ray,now,locked,color) {
  const g = svg("isothermChart");
  g.selectAll("*").remove();
  const curve = d3.range(201).map(i=>[(i/200)**2,isotherm(nozzle,(i/200)**2)]);
  // The gas is nearly dry. A square-root axis spreads the low activities.
  const x = d3.scaleSqrt([0,1],[58,395]);
  const top = Math.max(d3.max(ray,p=>p.moisture),d3.max(curve,p=>p[1]));
  const y = d3.scaleLinear([0,top],[140,26]).nice(4);
  chartTitles(g,"Water activity of the gas","Water loading (kg/kg dry)",true);
  g.append("g").attr("transform","translate(58,0)")
    .call(d3.axisLeft(y).ticks(4).tickFormat(compact).tickSize(-337))
    .selectAll("line").attr("stroke","#e0e9ed");
  g.append("g").attr("transform","translate(0,144)")
    .call(d3.axisBottom(x).tickValues([0,0.01,0.05,0.2,0.4,0.6,0.8,1]).tickFormat(compact).tickSize(0));
  g.selectAll(".domain").remove();
  const path = d3.line(p=>x(p[0]),p=>y(p[1]));
  g.append("path").attr("d",path(curve)).attr("fill","none")
    .attr("stroke","#4d8b4a").attr("stroke-width",2);
  g.append("path").attr("d",path(ray.map(p=>[p.activity,p.moisture])))
    .attr("fill","none").attr("stroke",color).attr("stroke-width",2);
  g.append("text").attr("x",393).attr("y",y(curve.at(-1)[1])-6).attr("text-anchor","end")
    .style("fill","#4d8b4a").text("GAB isotherm");
  if (locked) {
    g.append("path").attr("d",d3.symbol(d3.symbolDiamond,60)())
      .attr("transform","translate("+x(locked.activity)+","+y(locked.moisture)+")")
      .attr("fill","#b06a1f").attr("stroke","white");
  }
  g.append("circle").attr("cx",x(now.activity)).attr("cy",y(now.moisture)).attr("r",4)
    .attr("fill",color).attr("stroke","white");
  // The distance still to dry at this water activity.
  g.append("path").attr("d",path([[now.activity,now.moisture],[now.activity,now.equilibrium]]))
    .attr("stroke","#526d80").attr("stroke-dasharray","2 3");
}

rayNames.forEach((name,k)=>{
  const button = document.createElement("button");
  button.textContent = name;
  button.onclick = ()=>{
    pickedRay = k;
    chooseRay(k);
    drawDrying();
    remember();
  };
  $("dropChoice").append(button);
});
$("dryingAge").oninput = ()=>{
  const slider = $("dryingAge");
  // The right end follows the drop as the run goes on.
  flightAge = +slider.value>=+slider.max ? null : +slider.value;
  drawDrying();
};
