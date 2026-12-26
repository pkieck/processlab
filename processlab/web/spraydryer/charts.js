"use strict";

// Monitor charts, outlet distribution and steady sensitivities.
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
  return function(frame,result) {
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

function sensitivityChart(result) {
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
      sensitivityChart(result);
      remember();
    }});
}

/** The charts and the chamber share one unit. */
function setSensitivityUnit(unit) {
  sensitivityUnit = unit;
  for (const id of ["sensitivityUnit","fieldUnit"]) $(id).value = unit;
}
