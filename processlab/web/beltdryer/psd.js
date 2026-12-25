"use strict";

// Particle size distribution of the case being edited. The classes match
// size_classes in model.py, which the solver uses.
const psd = (()=>{
  const {fmt} = ui;
  const TAIL = 0.005;  // mass share cut from each end of an analytic distribution
  const Z = 2.5758293035489004;  // standard normal quantile at 1 - TAIL
  const FINER = "#2674cb", SHARE = "#00796f";

  /** Standard normal CDF, by its series. */
  function normal(x) {
    if (Math.abs(x)>7) return x<0 ? 0 : 1;
    let term = x, total = x;
    for (let i=3;i<200 && Math.abs(term)>1e-17;i+=2) {
      term *= x*x/i;
      total += term;
    }
    return 0.5+total*Math.exp(-0.5*x*x)/Math.sqrt(2*Math.PI);
  }

  /** Classes {d,lo,hi,share} with sizes in µm, and the mass share finer than a size. */
  function classes(c) {
    if (c.distribution==="table") {
      const rows = c.sizes.filter(r=>r[1]>0).sort((a,b)=>a[0]-b[0]);
      const total = d3.sum(rows,r=>r[1]), n = rows.length;
      // A sieve row has one size. Its bar reaches halfway to its neighbours.
      const between = i=>Math.sqrt(rows[i][0]*rows[i+1][0]);
      const list = rows.map(([d,share],i)=>{
        const lo = i ? between(i-1) : n>1 ? d*d/between(0) : d/1.25;
        const hi = i<n-1 ? between(i) : n>1 ? d*d/between(n-2) : d*1.25;
        return {d,lo,hi,share:share/total};
      });
      return {list,passing:d=>d3.sum(list,r=>r.d<=d ? r.share : 0)};
    }
    const log = c.distribution==="lognormal", sigma = Math.log(c.spread), n = c.uniformity;
    const passing = d=>log ? normal(Math.log(d/c.median)/sigma) : -Math.expm1(-((d/c.median)**n));
    const low = c.median*(log ? Math.exp(-sigma*Z) : (-Math.log1p(-TAIL))**(1/n));
    const high = c.median*(log ? Math.exp(sigma*Z) : (-Math.log(TAIL))**(1/n));
    const edge = i=>low*(high/low)**(i/c.classes);
    const list = d3.range(c.classes).map(i=>{
      const lo = edge(i), hi = edge(i+1);
      return {d:c.classes===1 ? c.median : Math.sqrt(lo*hi),lo,hi,share:passing(hi)-passing(lo)};
    });
    const total = d3.sum(list,r=>r.share);
    for (const row of list) row.share /= total;
    return {list,passing};
  }

  function draw(svg,info,c) {
    const root = d3.select(svg), width = 330, height = 176;
    const m = {left:34,right:10,top:26,bottom:34};
    root.attr("viewBox",`0 0 ${width} ${height}`).selectAll("*").remove();
    const {list,passing} = classes(c);
    const valid = list.length && list.every(r=>r.share>=0 && r.lo>0 && r.hi>r.lo && Number.isFinite(r.hi));
    if (!valid) {
      root.append("text").attr("x",width/2).attr("y",height/2).attr("text-anchor","middle")
        .text("Check the size distribution");
      info.textContent = "";
      return;
    }
    const mm = d=>d/1000, lo = list[0].lo, hi = list.at(-1).hi;
    const x = d3.scaleLog([mm(lo),mm(hi)],[m.left,width-m.right]);
    // Shares and the share finer are both in % of the mass, so one axis serves both.
    const y = d3.scaleLinear([0,100],[height-m.bottom,m.top]);
    const axis = root.append("g").attr("class","axis");
    // A log axis over a narrow range needs its own round ticks.
    const wide = hi/lo>20;
    const ticks = wide ? x.ticks().filter(v=>/^[125]/.test(v.toExponential())) : d3.ticks(mm(lo),mm(hi),5).filter(v=>v>0);
    axis.append("g").attr("transform",`translate(0,${height-m.bottom})`)
      .call(d3.axisBottom(x).tickValues(ticks).tickFormat(v=>fmt(v,3)).tickSizeOuter(0));
    axis.append("g").attr("transform",`translate(${m.left},0)`).call(d3.axisLeft(y).ticks(4).tickSizeOuter(0));
    axis.append("g").selectAll("line").data(y.ticks(4)).join("line").attr("class","rule")
      .attr("x1",m.left).attr("x2",width-m.right).attr("y1",y).attr("y2",y);
    root.append("text").attr("class","axisTitle").attr("x",(m.left+width-m.right)/2).attr("y",height-4)
      .attr("text-anchor","middle").text("Particle diameter (mm)");
    root.append("text").attr("class","axisTitle").attr("x",2).attr("y",12).text("Mass (%)");
    const bars = root.append("g");
    const points = c.distribution==="table"
      ? [[lo,0],...list.map(r=>[r.d,passing(r.d)]),[hi,1]]
      : d3.range(61).map(i=>lo*(hi/lo)**(i/60)).map(d=>[d,passing(d)]);
    root.append("path").attr("fill","none").attr("stroke",FINER).attr("stroke-width",2)
      .attr("d",d3.line().x(p=>x(mm(p[0]))).y(p=>y(100*p[1]))
        .curve(c.distribution==="table" ? d3.curveStepAfter : d3.curveLinear)(points));
    // Name both series in ink, with a mark in the colour of the series.
    [["Per class",SHARE,118],["Finer than",FINER,216]].forEach(([label,color,at])=>{
      root.append("rect").attr("x",at).attr("y",4).attr("width",10).attr("height",9).attr("rx",2).attr("fill",color);
      root.append("text").attr("x",at+15).attr("y",12).text(label);
    });
    const sauter = 1/d3.sum(list,r=>r.share/r.d);
    const summary = `Sauter mean ${fmt(mm(sauter))} mm · ${list.length} size class${list.length>1 ? "es" : ""}`;
    info.textContent = summary;
    for (const r of list) {
      const left = x(mm(r.lo)), wide = x(mm(r.hi))-left;
      bars.append("rect").attr("x",left+1).attr("width",Math.max(wide-2,1)).attr("y",y(100*r.share))
        .attr("height",y(0)-y(100*r.share)).attr("fill",SHARE).attr("rx",Math.min(2,wide/4));
      root.append("rect").attr("x",left).attr("width",wide).attr("y",m.top).attr("height",y(0)-m.top)
        .attr("fill","transparent")
        .on("pointerenter",()=>{ info.textContent = `${fmt(mm(r.d))} mm class · ${fmt(100*r.share)} % of the mass · ${fmt(100*passing(r.hi))} % finer than ${fmt(mm(r.hi))} mm`; })
        .on("pointerleave",()=>{ info.textContent = summary; });
    }
  }
  return {classes,draw};
})();
