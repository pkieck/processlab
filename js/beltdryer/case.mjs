// Match Case.read and Zone in case.py. The build embeds their defaults and limits.
export const dryFeed = c=>c.feed/(1+c.moisture)/3600;
export const bulkDensity = c=>c.particle_density*(1-c.voidage);
export const bedHeight = c=>dryFeed(c)/(bulkDensity(c)*c.width*c.speed/60);

// Python rounds a halfway value toward the even integer (notably for stations).
export function rounded(value) {
  const lower = Math.floor(value);
  return value-lower===0.5 && lower%2===0 ? lower : Math.round(value);
}

function check(ok,message) {
  if (!ok) throw Error(message);
}

function number(name,value,lo,hi) {
  check(Number.isFinite(value) && value>=lo && value<=hi,`${name} must be between ${lo} and ${hi}`);
}

function checkLimits(input,limits,prefix="") {
  for (const [key,[lo,hi]] of Object.entries(limits)) number(prefix+key,input[key],lo,hi);
}

const object = value=>value!==null && typeof value==="object" && !Array.isArray(value);

export function readCase(input,defaults) {
  check(object(input),"Expected a case object");
  check(Object.keys(input).every(key=>Object.hasOwn(defaults.case,key)),
    "Unknown case field. Air conditions belong on zones.");
  const c = {...defaults.case,...input};
  check(Array.isArray(c.zones),"Expected a list of zones");
  c.zones = c.zones.map(entry=>{
    check(object(entry) && Object.keys(entry).every(key=>Object.hasOwn(defaults.zone,key)),
      "Missing or unexpected zone field");
    return {...defaults.zone,...entry};
  });
  const prices = input.economics ?? {};
  check(object(prices) && Object.keys(prices).every(key=>Object.hasOwn(defaults.case.economics,key)),
    "Unknown economics input");
  c.economics = {...defaults.case.economics,...prices};
  check(["lognormal","rrsb","table"].includes(c.distribution),
    "distribution must be lognormal, rrsb or table");
  checkLimits(c,defaults.limits);
  checkLimits(c.economics,defaults.economics_limits,"economics ");
  check(Number.isInteger(c.classes) && Number.isInteger(c.layers),"classes and layers must be integers");
  check(Number.isInteger(c.stations),"stations must be an integer");
  check(c.zones.length>=1 && c.zones.length<=12,"Use 1–12 zones");
  const names = new Set();
  for (const z of c.zones) {
    const {name,direction,turn} = z;
    check(typeof name==="string" && name.trim() && [...name.trim()].length<=40,
      "Use zone names of 1–40 characters");
    check(!names.has(name),"Zone names must be distinct");
    names.add(name);
    checkLimits(z,defaults.zone_limits,name+" ");
    check(direction==="up" || direction==="down",name+" direction must be up or down");
    check(typeof turn==="boolean",name+" turn must be true or false");
  }
  for (const {name,supply,recirculation} of c.zones) {
    check(object(supply),name+" supply must map zone names to shares");
    let total = 0;
    for (const [source,share] of Object.entries(supply)) {
      check(source!==name && names.has(source),
        name+" supply must name other zones. Use recirculation for its own exhaust");
      number(name+" supply from "+source,share,0,1);
      total += share;
    }
    check(recirculation+total<=1+1e-9,name+" takes more than all of its air from exhausts");
  }
  check(c.stations>=c.zones.length,"Use at least one station per zone");
  if (c.distribution==="table") {
    const rows = c.sizes;
    check(Array.isArray(rows) && rows.length>=1 && rows.length<=40,"Use 1–40 rows in the size table");
    for (const row of rows) {
      check(Array.isArray(row) && row.length===2,"Each size row must be [diameter, mass share]");
      number("Table diameter",row[0],...defaults.limits.median);
      number("Table mass share",row[1],0,1e9);
    }
    check(rows.some(r=>r[1]>0),"The size table needs a positive mass share");
    check(new Set(rows.map(r=>r[0])).size===rows.length,"Diameters in the size table must be distinct");
  }
  const height = bedHeight(c);
  check(height>=0.005 && height<=1,`Bed height is ${rounded(height*1000)} mm. `+
    "Change feed, width or belt speed to bring it between 5 and 1000 mm");
  return c;
}
