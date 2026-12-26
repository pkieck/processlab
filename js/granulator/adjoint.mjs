// Finite-horizon discrete adjoint, paired with granulator/adjoint.py.
import {dot,sum} from "../common/numerics.mjs";
import {backwardEulerAdjoint,reverseSegments,transposeSolve,windowWeights} from "../common/transient.mjs";
import {CL} from "../common/gas.mjs";
import {HOUR,vector} from "./model.mjs";
import {build} from "./train.mjs";

const EPS = 1e-6;
const dryKeys = ["spray","air","air_temp","humidity","solids","spray_temp","film_thickness",
  "mixing_time","overspray","dust_return","dust_integration","seed_feed","nozzle_height",
  "drop_diameter","drop_velocity","jet_voidage","diameter","wall_loss","ambient",
  "heat_capacity","nuclei_diameter","nuclei_spread"];
const outKeys = ["bed_mass","air","humidity","diameter","heat_capacity","outlet_diameter",
  "outlet_height","outlet_coefficient","max_discharge","cut_sharpness"];
const screenKeys = ["screen_lower","screen_upper","mill_diameter","mill_spread"];
const beds = run=>run.cells ?? [run];
const lastBed = run=>beds(run).at(-1);
const copyRun = b=>Object.assign(Object.create(Object.getPrototypeOf(b)),b);
const zeros = x=>new Float64Array(x.length);
const plus = (x,y,f=1)=>x.map((v,i)=>v+f*y[i]);
const times = (x,f)=>x.map(v=>v*f);
const addTo = (x,y,f=1)=>{ for (let i=0;i<x.length;i++) x[i] += f*y[i]; };
const emptySeed = b=>({count:zeros(b.count),water:zeros(b.water),energy:zeros(b.energy)});

function probe(template,b) {
  const p = copyRun(template);
  p.count = b.count;
  p.water = b.water;
  p.energy = b.energy;
  const mass = b.solids, temp = sum(b.energy)/(mass*p.case.heat_capacity+CL*sum(b.water));
  p.moments = {mass,area:b.surface,temp};
  return p;
}

// All particle classes affect the frozen gas through just three moments.
function moments(b,w,evaluate,variants,gradient,keys) {
  const p = probe(b,b);
  let [mass,area,temp] = ["mass","area","temp"].map(key=>{
    const v = p.moments[key], h = EPS*Math.max(Math.abs(v),1e-6);
    p.moments[key] = v+h;
    const high = evaluate(p);
    p.moments[key] = v-h;
    const low = evaluate(p);
    p.moments[key] = v;
    return (high-low)/(2*h);
  });
  const cp = b.case.heat_capacity, capacity = b.solids*cp+CL*sum(b.water);
  for (let i=0;i<w.water.length;i++) {
    w.energy[i] += temp/capacity;
    w.water[i] -= temp*p.temperature*CL/capacity;
  }
  mass -= temp*p.temperature*cp/capacity;
  for (let i=0;i<b.m.length;i++) w.count[i] += mass*b.m[i]+area*Math.PI*b.d[i]**2;
  for (const [name,a,c,h] of variants) {
    if (keys.includes(name) || name.includes(".") || name==="width")
      gradient[name] += (evaluate(probe(a,b))-evaluate(probe(c,b)))/(2*h);
  }
}

// Transpose the conservative flux and the active branch of the Koren limiter.
function fluxAdjoint(b,x,rate,seed) {
  const dx = zeros(x), face = zeros(b.pace), branch = zeros(face);
  let lift = 0, dr = 0;
  for (let i=0;i<face.length;i++) {
    const a = x[i]-(i ? x[i-1] : 0), u = Math.abs(a), v = Math.sign(a)*(x[i+1]-x[i]);
    const mid = (u+2*v)/3;
    if (v>0) branch[i] = 2*v<=mid && v<=u ? 1 : 2*u<=mid ? 2 : 3;
    face[i] = b.pace[i]*(x[i]+0.5*Math.sign(a)*Math.max(0,Math.min(2*v,mid,2*u)));
    lift += face[i]*(b.m[i+1]-b.m[i]);
    dr += (seed[i+1]-seed[i])*face[i];
  }
  if (lift<=0 || rate<=0) return {dx,dr:0};
  dr /= lift;
  for (let i=0;i<face.length;i++) {
    const z = rate/lift*b.pace[i]*(seed[i+1]-seed[i]-dr*(b.m[i+1]-b.m[i]));
    const da = branch[i]===2 ? z : branch[i]===3 ? z/6 : 0;
    const db = branch[i]===1 ? z : branch[i]===3 ? z/3 : 0;
    dx[i] += z+da-db;
    if (i) dx[i-1] -= da;
    dx[i+1] += db;
  }
  return {dx,dr};
}

function dryGrowth(b,dt,trace,w,variants,gradient) {
  const n = b.water.length, {rates} = b.dryingRates();
  const first = b.grow(b.count,b.deposit).change, seed = times(w.count,dt/2);
  const two = fluxAdjoint(b,plus(b.count,first,dt),b.deposit,seed);
  const one = fluxAdjoint(b,b.count,b.deposit,plus(seed,two.dx,dt));
  const downstream = w.count;
  w.count = plus(plus(downstream,one.dx),two.dx);
  const scale = vector(2*n+3,i=>i<n || i===2*n ? 1e-6 : 1);
  const end = zeros(scale);
  end.set(w.water.map((v,i)=>trace.at(-1).y[i]>0 ? v : 0));
  end.set(w.energy,n);
  if (!end.some(Boolean) && b.case.nozzle==="top") {
    w.water.fill(0);
    const source = p=>{
      const dust = p.case.overspray;
      const born = ((p.kept-p.stuck)*dust*p.spraySolids+p.seedFeed)*dt;
      return (one.dr+two.dr)*(1-dust+p.stuck*dust)*p.spraySolids+born*dot(downstream,p.nuclei);
    };
    for (const [name,a,c,h] of variants) {
      if (dryKeys.includes(name) || name.includes(".")) gradient[name] += (source(a)-source(c))/(2*h);
    }
    return;
  }
  const {weights,terms} = backwardEulerAdjoint(trace,rates,scale,end);
  w.water = weights.slice(0,n);
  w.energy = weights.slice(n,2*n);
  const out = zeros(scale);
  const evaluate = p=>{
    const local = p.dryingRates().rates;
    let value = 0;
    for (const {time,z,y} of terms) {
      local(time,y,out);
      value += dot(z,out);
    }
    const born = ((p.kept-p.stuck)*p.dust*p.spraySolids+p.seedFeed)*dt;
    return value+(one.dr+two.dr)*p.deposit+born*dot(downstream,p.nuclei);
  };
  moments(b,w,evaluate,variants,gradient,dryKeys);
}

function dischargeAdjoint(b,dt,w,product,recycle,variants,gradient) {
  const cycle = b.case.discharge==="screen-mill", selected = cycle ? b.between : b.cut;
  const removable = dot(selected.map((v,i)=>v*b.count[i]),b.m);
  if (b.solids<=b.case.bed_mass || removable<=0) return;
  const {passing} = b.outlet(b.flow()), flow = sum(passing);
  if (flow<=0) return;
  const limits = (p,r,f)=>[(p.solids-p.case.bed_mass)/r,
    p.case.max_discharge/HOUR*dt/(cycle ? p.solids : r),1,f*dt/p.solids];
  const choices = limits(b,removable,flow), share = Math.min(...choices);
  const active = choices.indexOf(share), n = b.water.length, mass = b.solids;
  const raw = passing.map(v=>v/flow*share*removable*n/mass), taken = raw.map(v=>Math.min(v,1));
  const downstream = w.count, difference = plus(plus(product,b.m,-recycle),downstream,-1);
  const direct = p=>{
    const milled = dot(downstream,p.milled);
    return (cycle ? p.between : p.cut).map((s,i)=>s*difference[i]+
      (cycle ? p.over[i]*(p.m[i]*milled-downstream[i]) : 0));
  };
  const change = direct(b);
  const dw = dot(w.water,b.water)/Math.max(sum(b.water),1e-300);
  const de = dot(w.energy,b.energy)/sum(b.energy);
  const cost = plus(times(b.water,dw),b.energy,de);
  let dmass = -dot(cost,raw.map(v=>v<1 ? v : 0))/removable;
  if (active===0 || (active===1 && !cycle)) dmass = -share*(dot(change,b.count)+recycle*mass)/removable;
  const needFlow = active===3 || cost.some(Boolean);
  const evaluate = p=>{
    const removed = dot((cycle ? p.between : p.cut).map((v,i)=>v*p.count[i]),p.m);
    const out = needFlow ? p.outlet(p.flow()).passing : passing, total = sum(out);
    const fraction = limits(p,removed,total)[active];
    const loss = out.map(v=>Math.min(v/total*fraction*removed*n/p.solids,1));
    return fraction*(dot(direct(p),p.count)+recycle*p.solids)-dot(cost,loss);
  };
  w.count = downstream.map((v,i)=>v+share*change[i]+dmass*selected[i]*b.m[i]);
  for (const [x,z,d] of [[b.water,w.water,dw],[b.energy,w.energy,de]]) {
    const ratio = dot(taken,x)/Math.max(sum(x),1e-300);
    for (let i=0;i<n;i++) z[i] = (1-ratio)*z[i]-d*(taken[i]-ratio);
  }
  moments(b,w,evaluate,variants,gradient,[...outKeys,...screenKeys,"cut_diameter"]);
}

function replay(start,end) {
  const events = [];
  start.snapshot().advance(end.time,event=>events.push(event));
  return events;
}

function passAdjoint({train:t,dt,masses},weights,product,recycle,returned,variants,gradient) {
  const cells = t.cells.map(b=>b.snapshot()), streams = [], dm = zeros(masses);
  for (const [k,m] of masses.entries()) {
    if (!m && t.case.chambers[k].weir==="overflow") continue;
    const donor = k+(m<0), b = cells[donor], before = b.snapshot();
    const top = t.case.chambers[k].weir==="overflow";
    const {count:x,water,heat} = b.withdraw(Math.abs(m),top);
    const mean = x=>sum(x)/x.length;
    let dx = product, dw = 0, de = 0;
    if (k+1<cells.length) {
      const target = weights[k+(m>=0)];
      dx = target.count;
      dw = mean(target.water);
      de = mean(target.energy);
    } else if (t.case.discharge==="screen-mill") {
      const first = weights[0], zw = mean(first.water), ze = mean(first.energy);
      const dr = returned+water*zw+heat*ze+recycle*m, back = plus(first.count,b.m,dr/m);
      const screen = p=>{
        const milled = dot(p.milled,back);
        return p.between.map((s,i)=>s*product[i]+(1-s-p.over[i])*back[i]+p.over[i]*p.m[i]*milled);
      };
      dx = screen(b);
      for (const [name,a,c,h] of variants) {
        if (screenKeys.includes(name) || name==="cut_sharpness")
          gradient[name] += dot(x,plus(screen(lastBed(a)),screen(lastBed(c)),-1))/(2*h);
      }
      const ratio = dot(x,b.between.map((v,i)=>(1-v)*b.m[i]))/m;
      dm[k] += ratio*(recycle-dr/m);
      dw = ratio*zw;
      de = ratio*ze;
      returned = 0;
    }
    streams.push({k,donor,b:before,top,dx,dw,de});
  }
  for (const {k,donor,b,top,dx,dw,de} of streams.reverse()) {
    const w = weights[donor], mass = b.solids, f = Math.abs(masses[k])/mass;
    let df = dot(plus(dx,w.count,-1),b.count);
    w.count = plus(times(w.count,1-f),dx,f);
    const n = b.water.length, j = top ? n-1 : 0, part = Math.min(f*n,1);
    for (const [x,z,d] of [[b.water,w.water,dw],[b.energy,w.energy,de]]) {
      const total = Math.max(sum(x),1e-300), removed = part*x[j]/total, avg = dot(z,x)/total;
      for (let i=0;i<n;i++) z[i] = (1-removed)*z[i]+avg*removed;
      z[j] += part*(d-avg);
      if (part<1) df += n*x[j]*(d-avg);
    }
    addTo(w.count,b.m,-df*f/mass);
    dm[k] += (masses[k]>=0 ? 1 : -1)*df/mass;
  }
  const {residual,total} = t.balance(dt), {value,slope} = residual(masses);
  if (value.some(x=>Math.abs(x)>1e-12*total)) throw Error("The weir balance did not converge");
  const z = transposeSolve(slope,times(dm,-1));
  const contract = p=>dot(z,p.balance(dt).residual(masses).value);
  const trial = copyRun(t);
  trial.cells = t.cells.slice();
  for (const [k,b] of t.cells.entries()) {
    moments(b,weights[k],p=>{ trial.cells[k] = p; return contract(trial); },[],gradient,[]);
    trial.cells[k] = b;
  }
  const varied = source=>{
    const p = copyRun(source);
    p.returned = t.returned;
    p.cells = source.cells.map((v,k)=>probe(v,t.cells[k]));
    return contract(p);
  };
  for (const [name,a,c,h] of variants) {
    if (["humidity","width","weir_coefficient","heat_capacity"].includes(name) || name.includes("."))
      gradient[name] += (varied(a)-varied(c))/(2*h);
  }
  trial.returned += EPS;
  const high = contract(trial);
  trial.returned -= 2*EPS;
  return returned+(high-contract(trial))/(2*EPS);
}

function medianSeed(b,x) {
  const value = b.quantile(x,0.5);
  if (value==null) throw Error("No product in the selected window");
  const mass = x.map((v,i)=>v*b.m[i]), target = sum(mass)/2;
  let k = 0, cumulative = 0;
  while (cumulative+mass[k]<=target) cumulative += mass[k++];
  const fraction = (value*1e-6-b.edges[k])/b.width[k];
  const seed = b.m.map((m,i)=>(0.5-(i<k ? 1 : i===k ? fraction : 0))*m*(1e6*b.width[k]/mass[k]));
  return {value,seed};
}

function observeBed(b,key) {
  const w = emptySeed(b), mass = b.solids;
  let value;
  if (key==="d50" || key==="d50_std") {
    ({value,seed:w.count} = medianSeed(b,b.count));
  } else if (key==="bed_mass") {
    value = mass;
    w.count = b.m.slice();
  } else if (key==="moisture") {
    value = sum(b.water)/mass;
    w.water.fill(1/mass);
    w.count = times(b.m,-value/mass);
  } else {
    value = b.temperature;
    const cp = b.case.heat_capacity, capacity = mass*cp+CL*sum(b.water);
    w.energy.fill(1/capacity);
    w.water.fill(-CL*value/capacity);
    w.count = times(b.m,-value*cp/capacity);
  }
  return {value,w};
}

function variations(c) {
  let keys = [...dryKeys,"bed_mass","bed_temp","seed_diameter","seed_spread"];
  if (c.chambers.length) {
    keys = keys.filter(k=>!["spray","air","air_temp","diameter"].includes(k));
    keys.push("width","weir_coefficient");
    c.chambers.forEach((_,i)=>{
      for (const k of ["velocity","air_temp","spray","weir_height","length"]) keys.push((i+1)+"."+k);
    });
  } else if (c.mode==="continuous") {
    keys.push(...outKeys);
    if (c.discharge==="classifier") keys.push("cut_diameter");
  } else keys = keys.filter(k=>k!=="seed_feed");
  if (c.mode==="continuous" && c.discharge==="screen-mill") keys.push(...screenKeys,"cut_sharpness");
  const inputs = {}, gradient = {};
  const variants = Array.from(new Set(keys),key=>{
    const fields = key.split("."), field = fields.pop(), index = Number(fields[0])-1;
    const x = (fields.length ? c.chambers[index] : c)[field], h = EPS*Math.max(Math.abs(x),0.01);
    inputs[key] = x;
    gradient[key] = 0;
    const vary = v=>build(fields.length ?
      {...c,chambers:c.chambers.map((ch,i)=>i===index ? {...ch,[field]:v} : ch)} : {...c,[field]:v});
    return [key,vary(x+h),vary(x-h),h];
  });
  return {inputs,gradient,variants};
}

function objective(points,key,window,production) {
  const b = lastBed(points.at(-1));
  const weights = windowWeights(points.map(p=>p.time),window,production);
  let product = zeros(b.count), value = 0;
  if (key==="recycle_rate") {
    for (let i=1;i<points.length;i++)
      value += weights[i]*(points[i].totals.recycled-points[i-1].totals.recycled);
    value /= b.time*window/HOUR;
  } else if (production) {
    for (let i=1;i<points.length;i++) {
      const prev = points[i-1], end = points[i];
      addTo(product,plus(end.productCount,prev.productCount,-1),weights[i]);
    }
    if (key==="product_d50") {
      ({value,seed:product} = medianSeed(b,product));
    } else {
      const factor = key==="product_rate" ? HOUR/(b.time*window) : 1;
      value = dot(product,b.m)*factor;
      product = times(b.m,factor);
    }
  } else {
    const values = points.map(p=>sum((key==="bed_mass" ? beds(p) : [lastBed(p)])
      .map(bed=>observeBed(bed,key).value)));
    value = dot(weights,values);
    if (key==="d50_std") {
      const centered = values.map(x=>x-value);
      value = Math.sqrt(dot(weights,centered.map(x=>x*x)));
      if (value<=1e-12) throw Error("No size variation in the selected window");
      for (let i=0;i<weights.length;i++) weights[i] *= centered[i]/value;
    }
  }
  return {value,weights,product};
}

export function* sensitivities(c,output="d50",window=null) {
  window ??= c.mode==="continuous" ? 0.25 : 0;
  const production = ["product","product_rate","product_d50","recycle_rate"].includes(output);
  if (!["bed_mass","bed_temp","d50","moisture","d50_std"].includes(output) && !production)
    throw Error("Unknown sensitivity output");
  if (typeof window!=="number" || !(window>=0 && window<=1) ||
      (output==="recycle_rate" && c.discharge!=="screen-mill") || (output==="d50_std" && !window) ||
      (production && (!window || c.mode!=="continuous")))
    throw Error("Choose a valid window for this output");
  const run = build(c), count = Math.ceil(c.duration/c.interval-1e-9), points = [run.snapshot()];
  for (let i=1;i<=count;i++) {
    run.advance(Math.min(i*c.interval,c.duration)*HOUR);
    points.push(run.snapshot());
    yield {progress:i/(2*count)};
  }
  const {value,weights,product} = objective(points,output,window,production);
  const {inputs,gradient,variants} = variations(c), seeds = beds(run).map(emptySeed);
  const local = seeds.map((_,k)=>variants.map(([name,a,b,h])=>[name,beds(a)[k],beds(b)[k],h])
    .filter(([,a,b])=>Object.keys(a.case).some(key=>key!=="chambers" && a.case[key]!==b.case[key])));
  const observe = i=>{
    if (production || !weights[i]) return;
    beds(points[i]).forEach((bed,k)=>{
      if (k!==seeds.length-1 && output!=="bed_mass") return;
      const {w} = observeBed(bed,output);
      for (const key of ["count","water","energy"]) addTo(seeds[k][key],w[key],weights[i]);
      if (output==="bed_temp") gradient.heat_capacity -= weights[i]*bed.solids*bed.temperature*w.energy[0];
    });
  };
  let previous = -1, returned = 0;
  for (const [i,event] of reverseSegments(points,replay)) {
    if (previous!==i) {
      observe(i);
      yield {progress:1-i/(2*count)};
      previous = i;
    }
    const recycle = output==="recycle_rate" ? weights[i]*HOUR/(run.time*window) : 0;
    if (event.train) {
      returned = passAdjoint(event,seeds,times(product,weights[i]),recycle,returned,variants,gradient);
    } else {
      const {k,before,dt,trace,grown} = event;
      if (grown) dischargeAdjoint(grown,dt,seeds[k],times(product,weights[i]),recycle,local[k],gradient);
      dryGrowth(before,dt,trace,seeds[k],local[k],gradient);
    }
  }
  observe(0);
  seeds.forEach((w,k)=>{
    for (const [name,a,b,h] of local[k])
      gradient[name] += (dot(w.count,plus(a.count,b.count,-1))+dot(w.energy,plus(a.energy,b.energy,-1)))/(2*h);
  });
  if (!Object.values(gradient).every(Number.isFinite)) throw Error("Non-finite transient gradient");
  yield {sensitivities:{inputs,gradients:{[output]:gradient},method:"transient adjoint"},value,window};
}
