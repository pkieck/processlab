// Case format and validation, ported from src/spraydryer/case.py.
// Default values and limits come from Python through configure().

let defaultCase, limits, templates;

export function configure(defaults) {
  defaultCase = defaults.omitted;
  limits = defaults.limits;
  templates = Object.fromEntries(defaultCase.patches.map(p=>[p.kind,p]));
}

const isObject = v=>v!==null && typeof v==="object" && !Array.isArray(v);

function check(name,value,[lo,hi]) {
  if (typeof value!=="number" || !(value>=lo && value<=hi))
    throw Error(`${name} must be between ${lo} and ${hi}`);
}

function readPatch(data) {
  if (!isObject(data) || typeof data.kind!=="string" || !Object.hasOwn(data,"name")
      || !Object.hasOwn(templates,data.kind))
    throw Error("Each patch needs a name and a valid kind");
  const {kind,...values} = data;
  const template = templates[kind];
  if (Object.keys(values).some(k=>!Object.hasOwn(template,k))
      || (kind==="wall" && !Object.hasOwn(values,"segment")))
    throw Error(`Missing or unexpected field for ${kind} patch`);
  // The template fixes the key order so equal cases serialize identically.
  return {...template,...values,kind};
}

export function readCase(input) {
  if (!isObject(input)) throw Error("Expected a case object");
  const data = structuredClone(input);
  if (Object.hasOwn(data,"patches")) {
    if (!Array.isArray(data.patches)) throw Error("Expected a list of patches");
    data.patches = data.patches.map(readPatch);
  }
  if (Object.keys(data).some(k=>!Object.hasOwn(defaultCase,k)))
    throw Error("Unknown case field. Specify boundary conditions on patches.");
  const prices = defaultCase.economics;
  if (Object.hasOwn(data,"economics")) {
    if (!isObject(data.economics) || Object.keys(data.economics).some(k=>!Object.hasOwn(prices,k)))
      throw Error("Unknown economics input");
    data.economics = {...prices,...data.economics};
  }
  const c = {...structuredClone(defaultCase),...data};
  validate(c);
  return c;
}

export const stepCount = c=>Math.ceil(c.duration/c.dt-1e-12);
export const patchesOf = (c,kind)=>c.patches.filter(p=>p.kind===kind);
export const atomizer = c=>c.patches.find(p=>p.kind==="atomizer");
export const gasInlets = c=>patchesOf(c,"gas_inlet").sort((a,b)=>a.inner-b.inner);
export const wallPatches = c=>patchesOf(c,"wall").sort((a,b)=>a.segment-b.segment);

export function radiusAt(c,depth) {
  for (let i=1;i<c.profile.length;i++) {
    const [r0,z0] = c.profile[i-1], [r1,z1] = c.profile[i];
    if (z0<=depth && depth<z1) return r0+(r1-r0)*(depth-z0)/(z1-z0);
  }
  throw Error("The nozzle must be above the outlet");
}

/** Inner spray radius as a fraction of the local chamber radius. */
export function sprayInner(c) {
  const nozzle = atomizer(c);
  return nozzle.inner_diameter/(2*radiusAt(c,nozzle.depth));
}

export function radialEdges(c) {
  const edges = new Set([0,...gasInlets(c).map(p=>p.outer)]);
  if (c.fit_nozzle)
    for (const rim of [atomizer(c).spray,sprayInner(c)])
      if ([...edges].every(edge=>Math.abs(rim-edge)>1e-8)) edges.add(rim);
  return [...edges].sort((a,b)=>a-b);
}

function validate(c) {
  if (!Array.isArray(c.profile) || c.profile.length<2 || c.profile.length>48)
    throw Error("Use 2–48 wall vertices");
  let last = -1;
  for (const point of c.profile) {
    if (!Array.isArray(point) || point.length!==2) throw Error("Each vertex must be [radius, z]");
    const [r,z] = point;
    check("Radius (m)",r,[0.001,5]);
    check("Depth (m)",z,[0,20]);
    if ((last===-1 && z!==0) || z-last<0.0001-1e-12)
      throw Error("Start at z = 0 and increase depth by at least 0.1 mm");
    last = z;
  }
  for (const key of ["nr","nz","dt","duration","particle_schmidt"]) check(key,c[key],limits[key]);
  if (!Number.isInteger(c.nr) || !Number.isInteger(c.nz)) throw Error("nr and nz must be integers");
  if (typeof c.fit_nozzle!=="boolean") throw Error("fit_nozzle must be true or false");
  if (!["laminar","k-epsilon"].includes(c.turbulence))
    throw Error("Choose laminar or k-epsilon turbulence");
  if (typeof c.drop_diffusion!=="boolean") throw Error("drop_diffusion must be true or false");
  if (c.duration/c.dt>100_000) throw Error("Use at most 100,000 time steps");
  const launch = c.trajectory_step;
  if (!Number.isInteger(launch) || launch<0 || launch>=stepCount(c))
    throw Error(`Trajectory launch step must be an integer from 0 to ${stepCount(c)-1}`);
  validatePatches(c);
  for (const [key,value] of Object.entries(c.economics))
    check(`economics ${key}`,value,limits[key]);
  if (c.economics.condenser_temperature<c.economics.ambient_temperature)
    throw Error("The condenser outlet cannot be colder than ambient");
}

function validatePatches(c) {
  const names = new Set();
  for (const p of c.patches) {
    if (typeof p.name!=="string" || !p.name.trim() || [...p.name].length>40)
      throw Error("Use patch names of 1–40 characters");
    if (names.has(p.name.trim())) throw Error("Patch names must be distinct");
    names.add(p.name.trim());
    for (const [key,value] of Object.entries(p)) {
      if (value===null && (key==="swirl_angle" || key==="inner_angle")) continue;
      if (Object.hasOwn(limits,key)) check(`${p.name} ${key}`,value,limits[key]);
    }
  }
  for (const kind of ["axis","atomizer","outlet"])
    if (patchesOf(c,kind).length!==1) throw Error(`Expected one ${kind} patch`);
  const walls = wallPatches(c);
  if (walls.length!==c.profile.length-1 || walls.some((p,i)=>p.segment!==i))
    throw Error("Assign one wall patch to each profile segment");
  let edge = 0;
  for (const inlet of gasInlets(c)) {
    if (inlet.inner!==edge || inlet.outer-inlet.inner<1e-6)
      throw Error("Gas inlets must tile the top from 0 to 1 without gaps or overlaps");
    edge = inlet.outer;
  }
  if (edge!==1) throw Error("Gas inlets must cover the full top radius");
  const nozzle = atomizer(c);
  const outer = 2*radiusAt(c,nozzle.depth)*nozzle.spray;
  if (nozzle.inner_diameter>=outer || sprayInner(c)>=nozzle.spray)
    throw Error("Inner cone diameter must be smaller than the outer diameter ("
      +Number(outer.toPrecision(6))+" m)");
  if (nozzle.inner_angle!==null) {
    if (nozzle.inner_angle && !nozzle.inner_diameter)
      throw Error("A positive inner half-angle needs a positive inner diameter");
    if (nozzle.inner_angle>nozzle.angle)
      throw Error("Inner half-angle cannot exceed the outer half-angle");
  }
  if (radialEdges(c).length-1>limits.nr[1])
    throw Error("Too many inlet edges for the maximum number of rings");
}
