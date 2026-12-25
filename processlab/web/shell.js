"use strict";

// One tab per app. A page loads into its frame on first use and then stays,
// so a run goes on while another tab is open. The address keeps the tab: #beltdryer.
const tabs = [...document.querySelectorAll("#apps [role=tab]")];
const names = tabs.map(tab=>tab.dataset.app);
const frameOf = name=>document.getElementById("frame-"+name);

function load(name) {
  const frame = frameOf(name);
  frame.dataset.loaded = "";
  frame.addEventListener("load",()=>{
    // The tab names the app, so its page drops its own title. See common/base.css.
    try { frame.contentDocument.documentElement.classList.add("embedded"); } catch { /* other origin */ }
    frame.dataset.loaded = "done";
    reveal();
  });
  // The standalone build embeds the pages. Otherwise the server has them.
  const page = document.getElementById("page-"+name);
  if (page) frame.srcdoc = JSON.parse(page.textContent);
  else frame.src = name+"/"+location.search;
}

function reveal() {
  for (const tab of tabs) {
    const frame = frameOf(tab.dataset.app);
    frame.classList.toggle("shown",tab.ariaSelected==="true" && frame.dataset.loaded==="done");
  }
}

function show(name) {
  if (!names.includes(name)) name = names[0];
  for (const tab of tabs) {
    const selected = tab.dataset.app===name;
    tab.ariaSelected = String(selected);
    tab.tabIndex = selected ? 0 : -1;
    if (selected) document.title = tab.textContent+" · Process lab";
  }
  if (!("loaded" in frameOf(name).dataset)) load(name);
  reveal();
  try { localStorage.setItem("processlab.tab",name); } catch { /* private mode */ }
}

function stored() {
  try { return localStorage.getItem("processlab.tab"); } catch { return null; }
}

for (const [i,tab] of tabs.entries()) {
  tab.onclick = ()=>{ location.hash = tab.dataset.app; };
  tab.onkeydown = e=>{
    const step = {ArrowRight:1,ArrowLeft:-1}[e.key];
    if (!step) return;
    const next = tabs[(i+step+tabs.length)%tabs.length];
    next.focus();
    next.click();
  };
}
addEventListener("hashchange",()=>show(location.hash.slice(1)));
show(location.hash.slice(1) || stored());
