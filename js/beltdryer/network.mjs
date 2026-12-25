// The plenum distributes the air within a zone. The exhaust network couples zones.
import {rounded} from "./case.mjs";
import {dot,sum} from "../common/numerics.mjs";
import {factor,vector} from "./numerics.mjs";
import {density} from "../common/gas.mjs";
import {FINE,trapezoid} from "./model.mjs";

const LOOP = 1e-5, HUMID = 1e-4, FLOW = 5e-3, SWEEPS = 30;

export function distribute(linear,quadratic,target) {
  // At the minimum and maximum pressures needed to pass the target at
  // individual stations, the zone mean brackets the target.
  let low = Infinity, high = 0;
  const flux = new Float64Array(linear.length);
  for (let i=0;i<flux.length;i++) {
    const p = linear[i]*target+quadratic[i]*target**2;
    low = Math.min(low,p);
    high = Math.max(high,p);
  }
  for (let step=0;step<80;step++) {
    const p = (low+high)/2;
    for (let i=0;i<flux.length;i++)
      flux[i] = 2*p/(linear[i]+Math.sqrt(linear[i]**2+4*quadratic[i]*p));
    const miss = trapezoid(flux)-target;
    if (Math.abs(miss)<=1e-13*target) return [p,flux];
    if (miss>0) high = p;
    else low = p;
  }
  throw Error("Could not distribute air at the requested flow");
}

/** Ratio of largest to smallest singular value of I-share. Orthogonalize
 * rows by Jacobi rotations so even a nearly closed loop can be detected. */
function condition(share) {
  const a = share.map((row,i)=>row.map((v,j)=>Number(i===j)-v));
  for (let sweep=0;sweep<30;sweep++) {
    let changed = false;
    for (let i=0;i<a.length;i++) for (let j=i+1;j<a.length;j++) {
      const x = a[i], y = a[j], u = dot(x,x), v = dot(y,y), cross = dot(x,y);
      if (Math.abs(cross)<=1e-14*Math.sqrt(u*v)) continue;
      const z = (v-u)/(2*cross);
      const t = (z<0 ? -1 : 1)/(Math.abs(z)+Math.hypot(1,z));
      const c = 1/Math.hypot(1,t), s = c*t;
      for (let k=0;k<a.length;k++) {
        const old = x[k];
        x[k] = c*old-s*y[k];
        y[k] = s*old+c*y[k];
      }
      changed = true;
    }
    if (!changed) break;
  }
  const sizes = a.map(row=>Math.sqrt(dot(row,row)));
  return Math.max(...sizes)/Math.min(...sizes);
}

export function wiring(zones) {
  const share = zones.map((zone,i)=>vector(zones.length,j=>{
    const name = zones[j].name;
    if (i===j) return zone.recirculation;
    return Object.hasOwn(zone.supply,name) ? zone.supply[name] : 0;
  }));
  if (condition(share)>1e8) throw Error("The air wiring has a closed loop without fresh air");
  return share;
}

// A link from a later zone to an earlier one ties the intervening zones
// together. Forward links alone can be solved in belt order.
export function* blocks(share) {
  let first = 0;
  while (first<share.length) {
    let last = first;
    for (let i=first;i<=last;i++)
      for (let k=last+1;k<share.length;k++) if (share[i][k]) last = k;
    yield [first,last];
    first = last+1;
  }
}

function distance(a,b) {
  let diff = 0;
  for (let i=0;i<a.length;i++) diff = Math.max(diff,Math.abs(a[i]-b[i]));
  return diff;
}

export function drawnFrom(share,air) {
  return air.map((_,j)=>sum(share.map((row,i)=>row[j]*air[i])));
}

export function solveNetwork(bed,{loop=LOOP,humid=HUMID,flow=FLOW,sweeps=SWEEPS}={}) {
  const c = bed.case, zones = c.zones, n = zones.length, classes = bed.d.length;
  const share = wiring(zones), humidity = new Float64Array(n).fill(c.ambient_humidity);
  const runs = Array(n), flux = Array(n), pressure = new Float64Array(n);
  const target = i=>zones[i].velocity*density(zones[i].air_temp,humidity[i])/(1+humidity[i]);
  let entry = Array.from({length:c.layers},()=>
    new Float64Array(2*classes).fill(c.moisture).fill(c.feed_temp,classes));

  for (const [first,last] of blocks(share)) {
    const size = last-first+1, gain = new Float64Array(size);
    const base = vector(size,k=>{
      const row = share[first+k];
      let h = (1-sum(row))*c.ambient_humidity;
      for (let j=0;j<first;j++) h += row[j]*runs[j].exhaust;
      return h;
    });
    let before, converged = false;
    for (let sweep=0;sweep<sweeps;sweep++) {
      let layers = entry, changed = false;
      for (let i=first;i<=last;i++) {
        const zone = zones[i], count = bed.stations[i];
        if (zone.turn) layers = bed.turn(layers);
        flux[i] ??= new Float64Array(count*FINE+1).fill(target(i));
        const old = runs[i];
        changed ||= !old || Math.abs(old.humidity-humidity[i])>loop/100 ||
          distance(old.flux,flux[i])>flow/20*target(i);
        if (changed) runs[i] = bed.march(zone,count,layers,humidity[i],flux[i]);
        layers = runs[i].stations.at(-1).layers;
      }

      // Estimate how evaporation responds to inlet humidity. Reject slopes
      // dominated by a changed air distribution or changed incoming solids.
      const now = humidity.slice(first,last+1);
      const air = vector(size,k=>runs[first+k].air);
      const evaporation = vector(size,k=>air[k]*(runs[first+k].exhaust-now[k]));
      if (before) for (let k=0;k<size;k++) {
        const step = now[k]-before.now[k];
        if (Math.abs(step)<=loop/10) continue;
        const slope = (evaporation[k]-before.evaporation[k])/step;
        if (slope<0 && slope> -air[k]) gain[k] = slope;
      }
      before = {now,evaporation};
      const rhs = base.slice();
      const matrix = Array.from({length:size},(_,i)=>vector(size,k=>{
        const part = share[first+i][first+k];
        rhs[i] += part*(evaporation[k]-gain[k]*now[k])/air[k];
        return Number(i===k)-part*(1+gain[k]/air[k]);
      }));
      const mixed = factor(matrix)(rhs);
      let moved = 0, shift = 0;
      for (let k=0;k<size;k++) {
        const i = first+k, goal = target(i), run = runs[i];
        moved = Math.max(moved,Math.abs(mixed[k]-now[k])/(loop+humid*now[k]));
        [pressure[i],flux[i]] = distribute(run.linear,run.quadratic,goal);
        shift = Math.max(shift,distance(flux[i],run.flux)/goal);
      }
      if (moved<1 && shift<flow) {
        converged = true;
        entry = layers;
        break;
      }
      humidity.set(mixed,first);
    }
    if (!converged)
      throw Error(`The air network did not converge from ${zones[first].name} to ${zones[last].name}`);
  }
  const air = runs.map(run=>run.air), drawn = drawnFrom(share,air);
  const kgph = rate=>rounded(rate*c.width*3600);
  for (let i=0;i<n;i++) if (drawn[i]>air[i]*(1+1e-6))
    throw Error(`${zones[i].name} gives off ${kgph(air[i])} kg/h of exhaust but `+
      `${kgph(drawn[i])} kg/h is drawn from it. Lower the shares`);
  return {share,runs,pressure};
}
