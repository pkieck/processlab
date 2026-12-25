"use strict";

// Panel for energy, heat losses and cost. The app's own economics.js names the
// metrics (label, unit, factor from SI, digits) and the rows it shows.
function economicsPanel(values) {
  const panel = document.getElementById("economics");
  panel.replaceChildren(...economicsRows.map(([key,level=0])=>{
    const [label,unit,factor,digits] = economicsMetrics[key];
    const row = document.createElement("div");
    row.className = "row level"+level;
    const value = document.createElement("strong");
    value.textContent = values?.[key]==null ? "—"
      : (Number((values[key]*factor).toFixed(digits)) || 0).toFixed(digits)+" "+unit;
    row.append(label,value);
    return row;
  }));
}
