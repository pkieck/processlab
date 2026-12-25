"use strict";

// Helpers shared by the granulator and belt dryer dashboards.
const ui = (()=>{
  /** Create an element. Attributes starting with "on" attach listeners. */
  function el(tag,attrs={},...children) {
    const node = document.createElement(tag);
    for (const [key,value] of Object.entries(attrs)) {
      if (key.startsWith("on")) node.addEventListener(key.slice(2),value);
      else if (key in node && key!=="list") node[key] = value;
      else node.setAttribute(key,value);
    }
    node.append(...children.filter(c=>c!=null));
    return node;
  }

  function fmt(value,digits=3) {
    if (value==null || !Number.isFinite(value)) return "–";
    if (value!==0 && Math.abs(value)<1e-4) return value.toExponential(1);
    const text = Number(value.toPrecision(digits));
    return Math.abs(text)>=10000 ? d3.format(",")(Math.round(text)) : String(text);
  }

  /**
   * Fill a container with labelled inputs bound to target.
   * Each spec is a group title (string) or {key,label,options,checkbox,show}.
   * options maps values to labels. changed(key) runs after every edit.
   */
  function fields(container,specs,target,limits,changed) {
    container.replaceChildren();
    for (const spec of specs) {
      if (typeof spec==="string") {
        container.append(el("h3",{className:"group"},spec));
        continue;
      }
      if (spec.show && !spec.show(target)) continue;
      const {key} = spec;
      let input;
      if (spec.options) {
        input = el("select",{onchange:()=>{ target[key] = input.value; changed(key); }},
          ...Object.entries(spec.options).map(([value,label])=>el("option",{value},label)));
        input.value = target[key];
      } else if (spec.checkbox) {
        input = el("input",{type:"checkbox",checked:target[key],
          onchange:()=>{ target[key] = input.checked; changed(key); }});
      } else if (spec.text) {
        input = el("input",{type:"text",value:target[key],maxLength:40,
          onchange:()=>{ target[key] = input.value; changed(key); }});
      } else {
        const [min,max] = limits[key] ?? [];
        input = el("input",{type:"number",step:"any",min,max,value:target[key],
          onchange:()=>{
            const value = Number(input.value);
            if (input.value==="" || !Number.isFinite(value)) { input.value = target[key]; return; }
            target[key] = spec.integer ? Math.round(value) : value;
            changed(key);
          }});
      }
      container.append(el("label",{title:spec.hint ?? ""},spec.label,input));
    }
  }

  /**
   * Draw lines into an svg with a viewBox.
   * series: [{label,color,dash,width,points:[[x,y],...]}]. cursor marks an x value.
   * marks: [{x,label}] vertical guides. zero forces the y axis to include zero.
   * log draws a logarithmic x axis. yDomain fixes the y axis.
   */
  function lineChart(svg,{series,cursor,marks=[],zero=true,xLabel="",yLabel="",xDomain,yDomain,bars,log}) {
    const root = d3.select(svg);
    root.selectAll("*").remove();
    const [,, width,height] = svg.getAttribute("viewBox").split(" ").map(Number);
    const m = {left:44,right:10,top:series.length>1 || yLabel ? 22 : 8,bottom:xLabel ? 32 : 20};
    const all = series.flatMap(s=>s.points).filter(p=>p[1]!=null && Number.isFinite(p[1]));
    if (!all.length) {
      root.append("text").attr("x",width/2).attr("y",height/2).attr("text-anchor","middle").text("No data yet");
      return;
    }
    const x = (bars ? d3.scaleBand().padding(.18).domain(series[0].points.map(p=>p[0]))
      : (log ? d3.scaleLog() : d3.scaleLinear()).domain(xDomain ?? d3.extent(all,p=>p[0])))
      .range([m.left,width-m.right]);
    let [lo,hi] = d3.extent(all,p=>p[1]);
    if (zero) { lo = Math.min(lo,0); hi = Math.max(hi,0); }
    for (const mark of marks) if (mark.y!=null) { lo = Math.min(lo,mark.y); hi = Math.max(hi,mark.y); }
    if (yDomain) [lo,hi] = yDomain;
    if (hi===lo) { hi += Math.abs(hi)*.1 || 1; lo -= zero ? 0 : Math.abs(lo)*.1 || 1; }
    const y = d3.scaleLinear().domain([lo,hi]).nice(4).range([height-m.bottom,m.top]);
    const axis = root.append("g").attr("class","axis");
    axis.append("g").attr("transform",`translate(0,${height-m.bottom})`)
      .call(bars ? d3.axisBottom(x).tickSizeOuter(0) : d3.axisBottom(x).ticks(log ? 3 : 6,log ? "~g" : null).tickSizeOuter(0));
    axis.append("g").attr("transform",`translate(${m.left},0)`)
      .call(d3.axisLeft(y).ticks(4).tickSizeOuter(0).tickFormat(v=>fmt(v,3)));
    axis.append("g").selectAll("line").data(y.ticks(4)).join("line").attr("class","rule")
      .attr("x1",m.left).attr("x2",width-m.right).attr("y1",y).attr("y2",y);
    if (xLabel) root.append("text").attr("x",(m.left+width-m.right)/2).attr("y",height-4)
      .attr("text-anchor","middle").text(xLabel);
    if (yLabel) root.append("text").attr("x",4).attr("y",11).text(yLabel);
    let stagger = 0;
    for (const mark of marks) {
      const g = root.append("g").attr("class","mark");
      if (mark.y!=null) {
        g.append("line").attr("x1",m.left).attr("x2",width-m.right).attr("y1",y(mark.y)).attr("y2",y(mark.y));
        g.append("text").attr("x",width-m.right-2).attr("y",y(mark.y)-3).attr("text-anchor","end").text(mark.label);
      } else if (!bars && mark.x>=x.domain()[0] && mark.x<=x.domain()[1]) {
        g.append("line").attr("x1",x(mark.x)).attr("x2",x(mark.x)).attr("y1",m.top).attr("y2",height-m.bottom);
        g.append("text").attr("x",x(mark.x)+3).attr("y",m.top+9+11*stagger++).text(mark.label);
      }
    }
    if (bars) {
      root.append("g").selectAll("rect").data(series[0].points).join("rect")
        .attr("x",p=>x(p[0])).attr("width",x.bandwidth())
        .attr("y",p=>y(Math.max(p[1],0))).attr("height",p=>Math.abs(y(p[1])-y(0)))
        .attr("fill",series[0].color).append("title").text(p=>`${p[0]}: ${fmt(p[1])}`);
    } else {
      const line = d3.line().defined(p=>p[1]!=null && Number.isFinite(p[1])).x(p=>x(p[0])).y(p=>y(p[1]));
      for (const s of series) {
        root.append("path").attr("d",line(s.points)).attr("fill","none").attr("stroke",s.color)
          .attr("stroke-width",s.width ?? 1.8).attr("stroke-dasharray",s.dash ?? null)
          .attr("stroke-linejoin","round");
      }
      if (cursor!=null && cursor>=x.domain()[0] && cursor<=x.domain()[1]) {
        root.append("line").attr("class","cursor").attr("x1",x(cursor)).attr("x2",x(cursor))
          .attr("y1",m.top).attr("y2",height-m.bottom);
      }
    }
    if (series.length>1) {
      let offset = m.left+(yLabel ? yLabel.length*6.6+8 : 0);
      const legend = root.append("g").attr("class","legend");
      for (const s of series) {
        legend.append("line").attr("x1",offset).attr("x2",offset+14).attr("y1",8).attr("y2",8)
          .attr("stroke",s.color).attr("stroke-width",2).attr("stroke-dasharray",s.dash ?? null);
        const text = legend.append("text").attr("x",offset+18).attr("y",11).text(s.label);
        offset += 30+s.label.length*5.6;
        text.attr("fill",s.color);
      }
    }
  }

  /** Match an svg's viewBox to its size on screen so text keeps its shape. Returns [width,height]. */
  function fit(svg) {
    const box = svg.getBoundingClientRect();
    const size = [Math.max(Math.round(box.width),120),Math.max(Math.round(box.height),90)];
    svg.setAttribute("viewBox",`0 0 ${size[0]} ${size[1]}`);
    return size;
  }

  function download(name,data) {
    const link = el("a",{download:name,href:URL.createObjectURL(new Blob([JSON.stringify(data,null,1)],{type:"application/json"}))});
    link.click();
    URL.revokeObjectURL(link.href);
  }

  /** Wire tab buttons with data-tab to the panes of the same id. */
  function tabs(container) {
    const buttons = Array.from(container.querySelectorAll("button[data-tab]"));
    for (const button of buttons) {
      button.addEventListener("click",()=>{
        for (const other of buttons) {
          other.classList.toggle("selected",other===button);
          document.getElementById(other.dataset.tab).hidden = other!==button;
        }
      });
    }
  }

  /** Remember the case in this browser between visits. */
  function storage(key) {
    return {
      load() { try { return JSON.parse(localStorage.getItem(key)); } catch { return null; } },
      save(value) { try { localStorage.setItem(key,JSON.stringify(value)); } catch { /* private mode */ } }
    };
  }

  return {el,fmt,fields,lineChart,fit,download,tabs,storage};
})();
