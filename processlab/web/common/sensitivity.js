"use strict";

// Shared by the spray dryer and belt dryer dashboards. Keep the two copies identical.
// Tornado of one output, or a map of all outputs by all inputs. Slopes arrive as {inputs:{name:value}, gradients:{output:{name:slope}}}.
// They are shown for a 1 % rise of each input, either as a percentage of the
// output (%/%) or in the unit of the output (unit/%).
const sensitivity = (()=>{
  const ALL = "*", RISE = "#de622b", FALL = "#2674cb";
  const byId = id=>document.getElementById(id);
  const compact = d3.format(".3~g"), signed = d3.format("+.3~g");

  /** Factor from a slope in SI or case units to the shown sensitivity to an input value. */
  function scale(mode,value,[,,factor],result) {
    if (mode==="relative") return result ? Math.abs(value/result) : NaN;
    return factor*Math.abs(value)/100;
  }

  /**
   * outputs maps each key to [title,unit,factor], results holds their values and
   * label(name) gives the title of an input. pick(key) selects another output.
   * method, if given, says how the slopes were found.
   */
  function draw({data,outputs,results,choice,mode,label,pick,method}) {
    const g = d3.select(byId("tornado")), info = byId("sensitivityInfo");
    const keys = Object.keys(data.gradients), names = Object.keys(data.inputs);
    g.selectAll("*").remove();
    const unit = key=>mode==="relative" ? "%/%" : (outputs[key][1] || "1")+"/%";
    // One per cent of zero is zero, so these inputs have no such sensitivity.
    const zero = names.filter(name=>!data.inputs[name]).length;
    const rows = names.filter(name=>data.inputs[name]).map(name=>({
      name,values:keys.map(key=>(data.gradients[key][name] ?? 0)*scale(mode,data.inputs[name],outputs[key],results[key]))
    }));
    const left = (zero ? ` ${zero} input${zero>1 ? "s" : ""} at zero left out.` : "")+(method ? ` Slopes by ${method}.` : "");
    const describe = (row,n)=>`${label(row.name)} ${compact(data.inputs[row.name])} +1 % → `+
      `${signed(row.values[n])} ${mode==="relative" ? "%" : outputs[keys[n]][1]} ${outputs[keys[n]][0].toLowerCase()}`;
    const hover = (target,text,summary)=>target
      .on("pointerenter",()=>{ info.textContent = text; })
      .on("pointerleave",()=>{ info.textContent = summary; });
    const args = {g,info,rows,keys,outputs,unit,left,describe,hover,label,pick};
    if (choice===ALL) map(args); else bars({...args,n:keys.indexOf(choice)});
  }

  /** Every input that moves one output, largest first. */
  function bars({g,info,rows,keys,outputs,unit,left,describe,hover,label,n}) {
    const [title] = outputs[keys[n]];
    const finite = rows.every(row=>Number.isFinite(row.values[n]));
    const list = rows.filter(row=>finite && row.values[n])
      .sort((a,b)=>Math.abs(b.values[n])-Math.abs(a.values[n]));
    const idle = finite ? rows.length-list.length : 0;
    const summary = `${title} in ${unit(keys[n])}: change for a 1 % rise of each input. Temperatures count in °C.`+
      (idle ? ` ${idle} input${idle>1 ? "s" : ""} without effect not shown.` : "")+left;
    info.textContent = summary;
    g.attr("viewBox","0 0 480 "+(14+Math.max(1,list.length)*19));
    if (!list.length) {
      g.append("text").attr("x",240).attr("y",20).attr("text-anchor","middle")
        .text(finite ? "No input changes this output" : "This output is zero. Choose unit/%");
      return;
    }
    const reach = Math.abs(list[0].values[n]);
    const x = d3.scaleLinear([-reach,reach],[310,420]);
    g.append("line").attr("x1",x(0)).attr("x2",x(0)).attr("y1",6).attr("y2",10+list.length*19).attr("stroke","#8fa3b0");
    list.forEach((row,i)=>{
      const y = 10+i*19, value = row.values[n];
      g.append("text").attr("x",214).attr("y",y+10).attr("text-anchor","end").text(short(label(row.name)));
      g.append("rect").attr("x",Math.min(x(0),x(value))).attr("width",Math.abs(x(value)-x(0)))
        .attr("y",y).attr("height",13).attr("fill",value>0 ? RISE : FALL);
      g.append("text").attr("x",425).attr("y",y+10).text(d3.format("+.2~g")(value));
      hover(g.append("rect").attr("x",0).attr("width",480).attr("y",y-3).attr("height",19).attr("fill","transparent"),
        describe(row,n),summary);
    });
  }

  /** Units can differ, so each column is shaded against its own largest change. */
  function map({g,info,rows,keys,outputs,unit,left,describe,hover,label,pick}) {
    const size = v=>Number.isFinite(v) ? Math.abs(v) : 0;
    const peaks = keys.map((_,n)=>d3.max(rows,row=>size(row.values[n])) || 1);
    const weight = row=>d3.max(row.values,(v,n)=>size(v)/peaks[n]) ?? 0;
    rows = rows.slice().sort((a,b)=>weight(b)-weight(a));
    const summary = "Change of each output for a 1 % rise of each input, shaded against the largest in its "+
      "column. Red raises, blue lowers. Click a column for its chart."+left;
    info.textContent = summary;
    const top = 142, pitch = 14, width = Math.min(28,210/Math.max(1,keys.length));  // room for the last slanted title
    g.attr("viewBox","0 0 480 "+(top+rows.length*pitch+4));
    keys.forEach((key,n)=>{
      const [title] = outputs[key], x = 220+n*width;
      const head = g.append("text").attr("transform",`translate(${x+width/2+3},${top-5}) rotate(-70)`)
        .attr("cursor","pointer").text(title).on("click",()=>pick(key));
      hover(head,`${title} · largest ${compact(peaks[n])} ${unit(key)}`,summary);
      rows.forEach((row,i)=>{
        const value = row.values[n], share = size(value)/peaks[n];
        const fill = !share ? "#f1f5f7" : d3.interpolateRgb("#ffffff",value>0 ? RISE : FALL)(0.12+0.88*share);
        hover(g.append("rect").attr("x",x+0.5).attr("width",width-1).attr("y",top+i*pitch+0.5).attr("height",pitch-1)
          .attr("fill",fill).attr("cursor","pointer").on("click",()=>pick(key)),
          share ? describe(row,n) : `${label(row.name)} does not change ${title.toLowerCase()}`,summary);
      });
    });
    rows.forEach((row,i)=>g.append("text").attr("x",214).attr("y",top+i*pitch+10).attr("text-anchor","end")
      .text(short(label(row.name))));
  }

  /** Zone and field of an input. The zone name gives way first. */
  function short(text,room=33) {
    if (text.length<=room) return text;
    const [zone,field] = text.split(" · ");
    if (!field) return text.slice(0,room-1)+"…";
    return zone.slice(0,Math.max(3,room-4-field.length))+"… · "+field;
  }

  return {ALL,draw,scale};
})();
