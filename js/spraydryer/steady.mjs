// Steady state and sensitivities, as records in the layout of the server's steady stream.
// newton.mjs solves the balances by Newton's method and takes adjoint
// gradients, as src/spraydryer/steady.py does. Where that finds no steady
// state, or its factors would not fit, the transient solver marches until its
// outlet stops changing, then repeats that from the settled state with each
// input raised a little.
import {atomizer,gasInlets,patchesOf,readCase} from "./case.mjs";
import {buildMesh,gridJson} from "./mesh.mjs";
import {Dryer} from "./dryer.mjs";
import {INLET,NOZZLE,SteadyState,TRACE,WALL} from "./newton.mjs";
import {SENSITIVE} from "./economics.mjs";

// The bundle shares one scope with the other modules, so names here are distinct.
const SOLID_HEAT = 1500, LIQUID_HEAT = 4180;  // J/(kg K), as in dryer.mjs
export const SETTLED = 1e-7;  // relative change of the outlet over a quarter residence time
const BLOCKS = 300;  // quarter residence times before giving up
const OUTPUTS = ["moisture","powder_temperature","temperature","humidity","evaporation","pressure"];
// The sources whose influence on each output is mapped: unknown, name and size
// of the source in SI units (1 kW, 1 g/s, 1 N).
const SOURCES = [["enthalpy","heat",1e3],["vapour","vapour",1e-3],["u_z","push",1]];
// Largest mesh whose field sensitivities are sent to the page, as in steady.py.
const TANGENT_CELLS = 12000;
export const CONVERGED = 1e-9;  // scaled residual of the balances at the steady state
// Most memory for the factors of Newton's method (bytes). With k-epsilon and a
// spray, 32 x 96 cells take 0.48 GB and the pipe designs' 32 x 128 take 0.63 GB.
const FACTOR_LIMIT = 768*2**20;
// Rise of an input that is zero. Others rise by 1 %, temperatures by 1 K.
const STEPS = {swirl:0.1,swirl_angle:1,angle:1,inner_angle:1,heat_transfer:0.1,humidity:0.001};

/** Every input the Python solver differentiates, as [name, patch index, field]. */
export function inputs(c) {
  const found = [], nozzle = atomizer(c);
  const add = (p,key)=>found.push([p.name+"."+key,c.patches.indexOf(p),key]);
  for (const p of gasInlets(c)) {
    INLET.forEach(key=>add(p,key));
    add(p,p.swirl_angle==null ? "swirl" : "swirl_angle");
  }
  NOZZLE.forEach(key=>add(nozzle,key));
  if (nozzle.inner_angle!=null) add(nozzle,"inner_angle");
  for (const p of patchesOf(c,"wall")) WALL.forEach(key=>add(p,key));
  return found;
}

function rise(key,value) {
  if (key.endsWith("temp") || key==="ambient" || key.endsWith("angle")) return 1;
  return value ? 0.01*Math.abs(value) : STEPS[key] ?? 0;
}

/** Headline results of the current state, with rates in place of cumulative values. */
function results(dryer) {
  const report = dryer.report(), [solid,liquid,,heat] = dryer.powder;
  report.powder_temperature = report.moisture==null ? null : heat/(SOLID_HEAT*solid+LIQUID_HEAT*liquid);
  report.recovery = dryer.inflow[2] ? solid/dryer.inflow[2] : null;
  const counts = report.outlet_moisture;
  counts.cumulative_counts = counts.step_counts;
  counts.cumulative_mean = report.moisture;
  return report;
}

const measured = report=>OUTPUTS.map(key=>report[key]).concat(report.gas_out,report.powder_out);

/** March in blocks of a quarter residence time. Yields the relative change over each. */
function *march(dryer,limit=BLOCKS) {
  const {c} = dryer, {air,water} = dryer.report().inventory;
  const residence = (air+water)/dryer.report().gas_in;
  const steps = Math.max(10,Math.ceil(residence/4/c.dt));
  let before = measured(results(dryer));
  for (let block=1;block<=limit;block++) {
    for (let i=0;i<steps;i++) dryer.step(c.dt);
    const now = measured(results(dryer));
    let residual = 0;
    now.forEach((v,i)=>{
      if (v==null || before[i]==null) residual = Math.max(residual,v===before[i] ? 0 : 1);
      else residual = Math.max(residual,Math.abs(v-before[i])/(Math.abs(v)+1e-12));
    });
    before = now;
    yield residual;
    if (residual<SETTLED) return;
  }
  throw Error(`No steady state after ${(limit*steps*c.dt).toFixed(0)} s. The flow may be unsteady. Try k-epsilon.`);
}

/**
 * Copy the evolving state of a settled dryer into a new one with other inputs.
 * State is whatever the march changed, compared with an unstepped dryer of
 * the settled case. Everything else follows from the inputs and stays.
 */
export function adopt(target,fresh,settled,seen=new Set()) {
  for (const key of Object.keys(settled)) {
    const a = fresh?.[key], b = settled[key];
    if (typeof b==="number") {
      if (a!==b) target[key] = b;
    } else if (ArrayBuffer.isView(b)) {
      if (!a || a.length!==b.length || a.some((v,i)=>v!==b[i])) target[key] = b.slice();
    } else if (b!==null && typeof b==="object" && !seen.has(b)) {
      seen.add(b);
      if (target[key]==null) target[key] = structuredClone(b);
      else adopt(target[key],a,b,seen);
    }
  }
}

/** Fly fresh diagnostic drops through the settled gas. */
function paths(dryer) {
  const {m,c} = dryer, rays = new Dryer(m,c).rays, steps = dryer.steps;
  const samples = rays.map(()=>[]);
  dryer.steps = c.trajectory_step;
  for (let i=0;i<20000;i++) {
    if (i) {
      rays.forEach(ray=>ray.advance(dryer,c.dt));
      dryer.steps++;
    }
    rays.forEach((ray,k)=>{
      const point = ray.sample(dryer);
      if (point) samples[k].push(point);
    });
    if (rays.every(ray=>ray.z>=m.z[m.nz])) break;
  }
  dryer.steps = steps;
  // Keep the launch in full and thin the rest for display.
  return samples.map(ray=>ray.length<=25 ? ray : [
    ...ray.slice(0,24),
    ...ray.slice(24,-1).filter((_,i)=>i%Math.max(1,Math.floor(ray.length/400))===0),
    ray.at(-1)
  ]);
}

/** Slopes of the outputs in each input, by one settled march per input. */
function *sensitivities(dryer,base) {
  const {m,c} = dryer, fresh = new Dryer(m,c), grid = JSON.stringify(gridJson(m));
  const outputs = [...OUTPUTS,...SENSITIVE].filter(key=>base[key]!=null);
  const values = {}, gradients = Object.fromEntries(outputs.map(key=>[key,{}]));
  const list = inputs(c);
  for (const [n,[name,patch,key]] of list.entries()) {
    const value = values[name] = c.patches[patch][key];
    yield {sensitivity:{done:n,total:list.length,input:name}};
    const zero = ()=>outputs.forEach(output=>{ gradients[output][name] = 0; });
    const step = rise(key,value);
    // The room temperature of an insulated wall and a spray without feed change nothing.
    const idle = (key==="ambient" && !c.patches[patch].heat_transfer)
      || (c.patches[patch].kind==="atomizer" && key!=="feed" && !c.patches[patch].feed);
    if (!step || idle) {
      zero();
      continue;
    }
    let changed = null;
    for (const h of [step,-step]) {
      // An input at its limit, or one that moves the mesh, steps the other way.
      try {
        const raw = structuredClone(c);
        raw.patches[patch][key] = value+h;
        const other = readCase(raw), mesh = buildMesh(other);
        if (JSON.stringify(gridJson(mesh))!==grid) continue;
        const trial = new Dryer(mesh,other);  // the mesh carries the wall data
        adopt(trial,fresh,dryer);
        for (const _ of march(trial,200));
        changed = [h,results(trial)];
        break;
      } catch {
        continue;
      }
    }
    if (!changed) continue;
    for (const output of outputs)
      gradients[output][name] = (changed[1][output]-base[output])/changed[0];
  }
  yield {sensitivities:{inputs:values,gradients,approximate:true}};
}

// Meshes of this many cells or more are first solved on coarser ones, and the
// iterations a warm start may go without halving its residual, as in steady.py.
const DIRECT_CELLS = 1500, PATIENCE = 20;

/** Meshes of about a quarter and a half of the rings and rows, coarsest first. */
function coarser(c,m,direct) {
  if (m.nr*m.nz<direct) return [];
  const found = [];
  let size = m.nr*m.nz;
  for (const factor of [2,4]) {
    const grid = buildMesh({...c,nr:Math.max(4,Math.floor(c.nr/factor)),
      nz:Math.max(12,Math.floor(c.nz/factor))});
    // A mesh that fits its boundaries may not shrink with the request.
    if (grid.nr*grid.nz<=size/2) {
      found.unshift(grid);
      size = grid.nr*grid.nz;
    }
  }
  return found;
}

/** The state of a solved case carried to another mesh of it, as a first guess. */
function prolong(coarse,fine) {
  const middle = edges=>Array.from({length:edges.length-1},(_,i)=>(edges[i]+edges[i+1])/2);
  // For each new cell centre, the old pair around it and the share of the upper.
  const stencil = (from,to)=>{
    const old = middle(from);
    return middle(to).map(v=>{
      let i = 1;
      while (i<old.length-1 && old[i]<v) i++;
      return [i-1,i,Math.min(1,Math.max(0,(v-old[i-1])/(old[i]-old[i-1])))];
    });
  };
  const rows = stencil(coarse.m.z,fine.m.z), rings = stencil(coarse.m.x,fine.m.x);
  const {nv,first} = fine, width = coarse.m.nr, x = new Float64Array(fine.cells*nv);
  const lerp = (a,b,w)=>a+w*(b-a);
  rows.forEach(([i0,i1,u],i)=>rings.forEach(([j0,j1,w],j)=>{
    for (let at=0;at<nv;at++) {
      // The loading spans decades. Interpolate its logarithm.
      const log = fine.spray && at===first;
      const get = (r,s)=>{
        const v = coarse.x[(r*width+s)*nv+at];
        return log ? Math.log(Math.max(v,TRACE)) : v;
      };
      const v = lerp(lerp(get(i0,j0),get(i0,j1),w),lerp(get(i1,j0),get(i1,j1),w),u);
      x[(i*fine.m.nr+j)*nv+at] = log ? Math.exp(v) : v;
    }
  }));
  if (fine.turbulent) {
    // The wall function sets the dissipation from the distance to the wall.
    fine.evaluate(x,fine.boundary());
    for (let i=0;i<fine.m.nz;i++) {
      const q = (i+1)*fine.m.nr-1;
      x[q*nv+7] = Math.log(fine.epsilon[q]);
    }
  }
  return x;
}

/**
 * Newton's method: a header, a snapshot per iteration, the last with the drop
 * paths, the adjoint sensitivities and the influence maps. Large meshes are
 * solved on coarser ones first, and restarts and warnings follow records() in
 * steady.py.
 */
function *solved(c,mesh,progressInterval,direct=DIRECT_CELLS) {
  const {storage} = new SteadyState(mesh,c);
  if (storage>FACTOR_LIMIT)
    throw Error(`its factors need ${(storage/2**30).toFixed(1)} GB on this mesh.`);
  const header = grid=>({grid:gridJson(grid),case:c,steady:true,tolerance:CONVERGED});
  let shown = mesh, offset = 0, steady = null, held = null, last = -Infinity;
  yield header(mesh);
  const frame = (state,iterations)=>{
    const record = state.frame();
    record.time = record.step = iterations;
    return record;
  };
  const attempt = function*(grid,start,patience) {
    const state = new SteadyState(grid,c);
    if (start instanceof SteadyState) start = prolong(start,state);
    try {
      for (const _ of state.iterate({start,tolerance:CONVERGED,limit:150,patience})) {
        if (grid!==shown) {
          shown = grid;
          yield header(grid);
          last = -Infinity;
        }
        if (state.residualNorm<CONVERGED || performance.now()-last<progressInterval) continue;
        yield frame(state,offset+state.iterations);
        last = performance.now();
      }
      steady = state;
      held = frame(state,offset+state.iterations);
    } finally {
      offset += state.iterations || 0;
    }
  };
  for (const grid of [...coarser(c,mesh,direct),mesh]) {
    if (held) yield held;
    held = null;
    const previous = steady;
    try {
      yield* attempt(grid,previous,previous ? PATIENCE : 0);
    } catch {
      if (previous) held = frame(previous,offset);
    }
  }
  if (!steady) {
    const dryer = new Dryer(mesh,c), count = Math.ceil(c.duration/c.dt-1e-12);
    for (let i=0;i<count;i++) {
      dryer.step(i<count-1 ? c.dt : c.duration-dryer.time);
      if (i%20===0) yield {note:`Transient start · ${dryer.time.toFixed(2)} / ${c.duration} s`};
    }
    yield* attempt(mesh,dryer,0);
  }
  const final = held, m = steady.m;
  if (m!==mesh) {
    final.warning = `No steady state on ${mesh.nr} × ${mesh.nz} cells. `+
      `Showing the one found on ${m.nr} × ${m.nz}.`;
    if (shown!==m) yield header(m);
  }
  // Fly the transient model's diagnostic drops through the steady gas.
  const dryer = new Dryer(m,c), {flow} = dryer, {nv,x,mass} = steady;
  Object.assign(flow,{
    uz:steady.uz.slice(),ur:steady.ur.slice(),angular:steady.angular.slice(),mu:steady.mu.slice()
  });
  dryer.rho = steady.rho.slice();
  dryer.gas = [
    mass.map((v,q)=>v*(1-x[q*nv+4])),mass.map((v,q)=>v*x[q*nv+4]),mass.map((v,q)=>v*x[q*nv+5])
  ];
  final.trajectories = paths(dryer);
  yield {note:"Steady state found · differentiating"};
  const outputs = [...OUTPUTS,...SENSITIVE].filter(key=>final[key]!=null);
  const fields = m.nz*m.nr<=TANGENT_CELLS;
  const {gradients,influence,tangents} = steady.sensitivities(outputs,{tangents:fields});
  final.sensitivities = {inputs:{...steady.inputs},gradients,method:"adjoint of the steady solver"};
  for (const output of outputs)
    for (const [unknown,name,size] of SOURCES)
      final.fields[`influence_${output}_${name}`] = Array.from(influence[output][unknown],v=>size*v);
  // Five digits are plenty to colour a cell and keep the record small.
  if (fields) final.tangents = Object.fromEntries(Object.entries(tangents).map(([input,found])=>
    [input,Object.fromEntries(Object.entries(found).map(([key,values])=>
      [key,values.map(v=>+v.toPrecision(5))]))]));
  final.converged = true;
  yield final;
}

/**
 * The steady stream. Newton's method first, unless method is "march". If it
 * finds no steady state, a note says why and the march starts the stream again.
 */
export function *settle(input,progressInterval=Infinity,{method="newton",direct}={}) {
  const c = readCase(input), m = buildMesh(c);
  if (method!=="march") {
    try {
      yield* solved(c,m,progressInterval,direct);
      return;
    } catch (e) {
      yield {note:"Marching in time instead of Newton's method: "+e.message};
    }
  }
  yield* marched(c,m,progressInterval);
}

/** A header, snapshots of the march, then the sensitivities one input at a time. */
function *marched(c,m,progressInterval) {
  yield {grid:gridJson(m),case:c,steady:true,tolerance:SETTLED};
  try {
    const dryer = new Dryer(m,c);
    const frame = (iteration,residual)=>({
      ...results(dryer),time:iteration,step:iteration,residual,
      fields:dryer.fields(),tracks:[],path:[],trajectories:[]
    });
    yield frame(0,1);
    let last = performance.now(), iteration = 0, residual = 1;
    for (residual of march(dryer)) {
      iteration++;
      if (residual<SETTLED) break;
      if (performance.now()-last<progressInterval) continue;
      yield frame(iteration,residual);
      last = performance.now();
    }
    const final = {...frame(iteration,residual),trajectories:paths(dryer),converged:true};
    yield final;
    yield* sensitivities(dryer,final);
  } catch (e) {
    yield {error:`Steady solve failed. ${e.message}`};
  }
}
