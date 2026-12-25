"use strict";

// The case gives shares of *receiving* dry air. Only a solved case gives
// absolute stream rates and the exhaust left to vent at each source.
const flowchart = (()=>{
  const {el,fmt} = ui;
  const byId = id=>document.getElementById(id);
  const pct = value=>fmt(100*value,4)+"%";
  const rate = value=>fmt(value,5)+" kg/h";
  let selected = 0;

  function streams(zones,results) {
    const rows = zones.map((zone,i)=>{
      const own = zone.recirculation ?? 0;
      const links = Object.entries(zone.supply ?? {}).filter(([,v])=>v>0)
        .map(([name,v])=>({from:zones.findIndex(z=>z.name===name),to:i,share:v}));
      const reused = d3.sum(links,link=>link.share);
      const fresh = 1-own-reused;
      return {zone,own,links,reused,fresh:Math.abs(fresh)<1e-9 ? 0 : fresh,result:results?.zones[i]};
    });
    const links = rows.flatMap(r=>r.links);
    for (const [i,row] of rows.entries()) row.outgoing = links.filter(l=>l.from===i);
    return rows;
  }

  function details(rows,i,c) {
    const {zone,own,links,outgoing,fresh,result} = rows[i];
    const before = i ? rows[i-1].result?.moisture_out : c.moisture;
    const particles = result
      ? `Water loading ${fmt(before)} → ${fmt(result.moisture_out)} kg/kg dry · ${rate(result.evaporation)} evaporated`
      : `${fmt(zone.length)} m · ${fmt(zone.length/c.speed)} min · Air flows ${zone.direction} through the bed`;
    const inlet = el("div",{},el("h3",{},"Air in · "+fmt(zone.air_temp)+" °C"));
    const outlet = el("div",{},el("h3",{},"Exhaust"+(result ? " · "+fmt(result.exhaust_temp)+" °C" : "")));
    function line(parent,kind,name,share,flow) {
      const label = el("span",{},name);
      const value = el("strong",{},share==null ? "—" : pct(share));
      if (result) value.append(el("small",{},rate(flow)));
      parent.append(el("div",{className:"stream "+kind},label,value));
    }
    line(inlet,"fresh","Fresh air",fresh,result?.fresh);
    if (own) {
      line(inlet,"recycle","Own exhaust",own,own*result?.air);
      line(outlet,"recycle","Back to inlet",own,own*result?.air);
    }
    for (const link of links)
      line(inlet,"reuse","From "+rows[link.from].zone.name,link.share,link.share*result?.air);
    for (const link of outgoing) {
      const target = rows[link.to];
      const flow = result && link.share*target.result.air;
      line(outlet,"reuse","To "+target.zone.name,result ? flow/result.air : null,flow);
    }
    const vent = result ? result.vent/result.air : outgoing.length ? null : 1-own;
    line(outlet,"vent","Vented",vent,result?.vent);
    byId("zoneTitle").textContent = zone.name;
    byId("flowData").replaceChildren(
      el("p",{className:"particleSummary"},particles),
      el("div",{className:"flowColumns"},inlet,outlet),
      el("p",{},result ? rate(result.air)+" of dry air · Each column shows its own split." :
        "Run the simulation to see exhaust splits and dry air flow rates."));
  }

  function diagram(rows,c,results,choose) {
    const area = byId("flowDiagram");
    area.replaceChildren();
    // One vertical return line per source. Dots mark connections, while a
    // dark outline separates unrelated pipes at crossings.
    const sources = [...new Set(rows.flatMap(r=>r.links.map(link=>link.from)))];
    const rail = Math.max(0,sources.length-1)*15;
    const width = Math.max(348+rail,byId("flowScroll").clientWidth);
    const mid = (width-rail)/2, half = Math.min(108,Math.round(mid*.42));
    const left = mid-half, right = mid+half;
    const y = i=>102+126*i;
    const end = y(rows.length-1)+102;
    const lane = source=>width-12-sources.indexOf(source)*15;
    Object.assign(area.style,{width:width+"px",height:end+"px"});
    const svg = d3.select(area).append("svg").attr("width",width).attr("height",end)
      .attr("aria-hidden","true");
    const defs = svg.append("defs");
    for (const kind of ["particles","fresh","recycle","reuse","vent"]) {
      defs.append("marker").attr("id","arrow-"+kind).attr("viewBox","0 0 10 10")
        .attr("refX",9).attr("refY",5).attr("markerWidth",6).attr("markerHeight",6)
        .attr("orient","auto").append("path").attr("class",kind)
        .attr("d","M2,1 L9,5 L2,9").attr("stroke","currentColor").attr("stroke-width",1.7);
    }
    function pipe(kind,path,arrow=true) {
      if (kind==="reuse") svg.append("path").attr("class","reuse").attr("d",path).attr("stroke","#102334").attr("stroke-width",6);
      return svg.append("path").attr("class",kind).attr("d",path).attr("stroke","currentColor")
        .attr("stroke-width",kind==="particles" ? 2 : 1.5)
        .attr("marker-end",arrow ? "url(#arrow-"+kind+")" : null);
    }
    function label(kind,x,v,text,anchor="middle") {
      return svg.append("text").attr("class",kind).attr("x",x).attr("y",v)
        .attr("text-anchor",anchor).text(text);
    }
    // Give upstream returns the upper port to keep cascade legs separate.
    const returnsUp = rows.map((row,i)=>row.outgoing.some(link=>link.to<i) &&
      row.links.every(link=>link.from>i));
    const inputY = i=>y(i)+(returnsUp[i] ? 2 : -22);
    const outputY = i=>y(i)+(returnsUp[i] ? -22 : 2);
    for (const source of sources) {
      const targets = rows[source].outgoing.map(link=>inputY(link.to));
      const out = outputY(source);
      pipe("reuse",`M${lane(source)},${Math.min(out,...targets)} V${Math.max(out,...targets)}`,false);
    }
    const junctions = [];
    label("particles endpoint",mid,24,"Wet feed · "+rate(c.feed));
    for (const [i,row] of rows.entries()) {
      const {zone,fresh,own,reused,links,result} = row;
      const v = y(i), start = i ? y(i-1)+40 : 33;
      pipe("particles",`M${mid},${start} V${v-41}`);
      if (i && results) {
        const wet = c.feed*(1+rows[i-1].result.moisture_out)/(1+c.moisture);
        label("particles wet",mid-13,v-60,rate(wet),"end");
      }
      if (zone.turn) label("particles transfer",mid+13,v-60,"Mix bed","start");
      if (fresh>0) {
        pipe("fresh",`M14,${v-21} H${left-1}`);
        label("fresh",left/2,v-29,"Fresh "+pct(fresh));
      }
      if (own>0) {
        const x = Math.max(14,left-110);
        pipe("recycle",`M${left},${v+31} H${x+9} q-9,0 -9,-9 v-12 q0,-9 9,-9 H${left-1}`);
        label("recycle",(x+left)/2,v+20,pct(own));
      }
      if (sources.includes(i)) {
        pipe("reuse",`M${right},${outputY(i)} H${lane(i)}`,false);
        pipe("reuse",`M${right},${outputY(i)} h21`);
        junctions.push([lane(i),outputY(i)]);
      }
      if (reused>0) {
        const xs = links.map(link=>lane(link.from));
        pipe("reuse",`M${Math.max(...xs)},${inputY(i)} H${right+1}`);
        for (const x of xs) junctions.push([x,inputY(i)]);
        label("reuse",right+left/2-7,inputY(i)-8,pct(reused));
      }
      if (!result || result.vent>1e-6) {
        const tip = width-rail-(sources.length ? 28 : 14);
        pipe("vent",`M${right},${v+26} H${tip}`);
        const x = (right+tip)/2;
        label("vent",x,v+19,"Vent");
        if (result) label("vent",x,v+44,fmt(result.vent,4)+" kg/h");
      }
      const node = el("button",{className:"flowNode",title:zone.name,
        onclick:()=>choose(i),"aria-pressed":String(i===selected)},
        el("strong",{},zone.name),
        el("span",{className:"inlet"},`Air ${zone.direction==="up" ? "↑" : "↓"} ${fmt(zone.air_temp)} °C`),
        el("small",{className:"particles"},result ? fmt(result.moisture_out)+" kg/kg dry" : fmt(zone.length)+" m · "+fmt(zone.length/c.speed)+" min"));
      Object.assign(node.style,{left:left+"px",top:(v-40)+"px",width:2*half+"px"});
      area.append(node);
    }
    for (const [x,v] of junctions)
      svg.append("circle").attr("class","reuse").attr("cx",x).attr("cy",v).attr("r",3.5).attr("fill","currentColor");
    pipe("particles",`M${mid},${end-62} V${end-33}`);
    label("particles endpoint",mid,end-13,"Product"+(results ? " · "+rate(results.product) : ""));
  }

  function render(c,results) {
    const rows = streams(c.zones,results);
    const select = byId("flowZone");
    const names = rows.map(r=>r.zone.name);
    byId("flowState").textContent = results ? "Solved flows" : "Case preview";
    const invalid = !rows.length || rows.some((r,i)=>r.fresh<0 || r.own<0 || !r.zone.name?.trim() ||
      Object.values(r.zone.supply ?? {}).some(v=>v<0) || r.links.some(l=>l.from<0 || l.from===i)) || new Set(names).size!==names.length;
    byId("flowDetails").hidden = invalid;
    select.disabled = invalid;
    if (invalid) {
      select.replaceChildren(el("option",{},"Check zones"));
      byId("flowDiagram").replaceChildren();
      byId("flowDiagram").removeAttribute("style");
      byId("flowHint").textContent = "Check zone names and exhaust connections. Inlet shares must add up to at most 100%.";
      return;
    }
    byId("flowHint").textContent = "Percentages show shares of inlet air. Select a zone for its flows.";
    select.replaceChildren(...names.map((name,i)=>el("option",{value:i},name)));
    function choose(i) {
      selected = i;
      select.value = String(i);
      byId("flowDiagram").querySelectorAll("button").forEach((btn,j)=>
        btn.setAttribute("aria-pressed",String(j===i)));
      details(rows,i,c);
    }
    select.onchange = ()=>choose(Number(select.value));
    diagram(rows,c,results,choose);
    choose(Math.min(selected,rows.length-1));
  }
  return {render};
})();
