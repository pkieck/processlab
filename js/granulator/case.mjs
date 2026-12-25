// Match Case.read in case.py. The build supplies the dataclass defaults and limits.
function check(ok,message) {
  if (!ok) throw Error(message);
}

function checkLimits(input,limits,prefix="") {
  for (const [key,[lo,hi]] of Object.entries(limits)) {
    const value = input[key];
    check(Number.isFinite(value) && value>=lo && value<=hi,
      `${prefix}${key} must be between ${lo} and ${hi}`);
  }
}

const object = value=>value!==null && typeof value==="object" && !Array.isArray(value);

function chambers(c,defaults) {
  check(Array.isArray(c.chambers),"Expected a list of chambers");
  const row = c.chambers.map(entry=>{
    check(object(entry) && Object.keys(entry).every(key=>Object.hasOwn(defaults.chamber,key)),
      "Missing or unexpected chamber field");
    return {...defaults.chamber,...entry};
  });
  if (!row.length) {
    check(c.discharge!=="weir","A weir outlet needs chambers");
    return row;
  }
  check(c.mode==="continuous","Chambers need continuous mode");
  check(c.discharge!=="classifier","With chambers the discharge is weir or screen-mill");
  check(row.length<=12,"Use at most 12 chambers");
  const names = new Set();
  for (const chamber of row) {
    const {name,weir,weir_height} = chamber;
    check(typeof name==="string" && name.length && [...name].length<=40,
      "Use chamber names of 1–40 characters");
    check(!names.has(name),"Chamber names must be distinct");
    names.add(name);
    check(["overflow","underflow"].includes(weir),name+" weir must be overflow or underflow");
    checkLimits(chamber,defaults.chamber_limits,name+" ");
    check(weir_height<c.height,name+" weir must be lower than the vessel");
  }
  check(row.at(-1).weir==="overflow","The last chamber needs an overflow weir. It sets the bed level");
  return row;
}

export function readCase(input,defaults) {
  check(object(input),"Expected a case object");
  for (const key of Object.keys(input).sort())
    check(Object.hasOwn(defaults.case,key),"Unknown case field "+key);
  const c = {...defaults.case,...input};
  check(["batch","continuous"].includes(c.mode),"mode must be batch or continuous");
  check(["classifier","screen-mill","weir"].includes(c.discharge),
    "discharge must be classifier, screen-mill or weir");
  c.chambers = chambers(c,defaults);
  check(["top","bottom"].includes(c.nozzle),"nozzle must be top or bottom");
  check(Number.isInteger(c.compartments),"compartments must be an integer");
  check(["linear","geometric"].includes(c.grid),"grid must be linear or geometric");
  checkLimits(c,defaults.limits);
  check(Number.isInteger(c.classes),"classes must be an integer");
  check(c.duration/c.interval<=5000,"Use at most 5000 snapshots");
  const top = c.max_diameter, bottom = c.grid==="geometric" ? c.min_diameter : 0;
  check(bottom<top/2,"min_diameter must be below half of max_diameter");
  for (const key of ["seed","nuclei","mill"]) {
    const mean = c[key+"_diameter"], spread = c[key+"_spread"];
    check(mean+2*spread<=top && mean-2*spread>=bottom,
      `${key}_diameter ± 2 ${key}_spread must lie within the size grid`);
  }
  check(c.nozzle_height<=c.height,"nozzle_height must lie within the vessel height");
  check(c.outlet_height+c.outlet_diameter/2<=c.height,"The outlet opening must lie within the vessel height");
  check(c.outlet_height>=c.outlet_diameter/2,"The outlet opening must lie above the distributor");
  check(c.outlet_diameter<c.diameter,"outlet_diameter must be smaller than the bed diameter");
  check(Math.max(c.cut_diameter,c.screen_upper)<top,"Cut and screen sizes must be below max_diameter");
  check(c.screen_lower<c.screen_upper,"screen_lower must be smaller than screen_upper");
  check(c.mill_diameter<c.screen_upper,"mill_diameter must be smaller than screen_upper");
  return c;
}
