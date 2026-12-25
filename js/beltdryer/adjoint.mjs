// Discrete adjoint on the fixed belt grid. See beltdryer/adjoint.py.
import {Belt} from "./belt.mjs";
import {Bed,FINE,trapezoid} from "./model.mjs";
import {dryFeed} from "./case.mjs";
import {purchases} from "./economics.mjs";
import {density,gasEnthalpy,CL} from "../common/gas.mjs";
import {dot,sum} from "../common/numerics.mjs";
import {factor,vector} from "./numerics.mjs";
import {solveNetwork,wiring} from "./network.mjs";

const ENERGY = 1e5, DIFF = 1e-6;
const adjOutputs = ["moisture","temperature","evaporation","heater","fan","product",
  "specific_cost","specific_energy"];
const adjFields = ["feed","moisture","feed_temp","width","speed","ambient_temp","ambient_humidity",
  "particle_density","voidage","heat_capacity","shrinkage","belt_loss","critical_moisture",
  "exponent","equilibrium_moisture"];
// Prices and efficiencies behind specific_cost. They do not act on the drying.
const adjPrices = ["energy_price","electricity_price","heater_efficiency","fan_pressure",
  "fan_efficiency","other_cost"];
const rows = (n,fn)=>Array.from({length:n},(_,i)=>fn(i));
const zeros = (n,m)=>rows(n,()=>new Float64Array(m));
const maxAbs = a=>Math.max(...a.map(Math.abs));

function conserved(c,values) {
  const y = values.slice(), n = y.length/2;
  for (let i=0;i<n;i++) y[n+i] *= (c.heat_capacity+CL*y[i])/ENERGY;
  return y;
}

function physical(c,y) {
  const v = y.slice(), n = y.length/2;
  for (let i=0;i<n;i++) v[n+i] *= ENERGY/(c.heat_capacity+CL*y[i]);
  return v;
}

// During Newton, just compute the solids rates. For the reverse sweep include
// the two gas outlets and the loss at the original plenum trial flux.
function cell(bed,y,t,h,g,dt,full=false,frozen=g,belt=null) {
  const c = bed.case, n = y.length/2, v = physical(c,y);
  const out = bed.exchange(v,t,h,g,full ? "both" : false);
  const f = full ? out[2] : out;
  for (let j=0;j<n;j++) {
    f[n+j] = ((c.heat_capacity+CL*v[j])*f[n+j]+CL*v[n+j]*f[j])/ENERGY*dt;
    f[j] *= dt;
  }
  if (!full) return f;
  const [a,b] = bed.resistance(v,(t+out[0])/2,(h+out[1])/2);
  let loss = 0;
  if (belt) {
    const gas = belt==="up" ? t : out[0], humidity = belt==="up" ? h : out[1];
    loss = c.belt_loss/2*(1+humidity)**2/density(gas,humidity);
  }
  return {f,t:out[0],h:out[1],a,b,loss,drop:a*frozen+(b+loss)*frozen**2};
}

/** One conservative implicit Euler step. Backtrack across the saturation knee. */
function cellStep(bed,start,t,h,g,dt) {
  const n = start.length, y = start.slice(), jac = zeros(n,n);
  const rates = state=>cell(bed,state,t,h,g,dt);
  for (let iteration=0;iteration<45;iteration++) {
    const f = rates(y);
    for (let i=0;i<n;i++) {
      const value = y[i], step = 1e-7*Math.max(0.1,Math.abs(value));
      y[i] += step;
      const changed = rates(y);
      y[i] = value;
      for (let j=0;j<n;j++) jac[j][i] = Number(i===j)-(changed[j]-f[j])/step;
    }
    const residual = f.map((v,j)=>start[j]-y[j]+v);
    const error = maxAbs(residual);
    const change = factor(jac)(residual);
    const done = maxAbs(change)<2e-11;
    if (iteration>=3 && !done) for (let attempt=0;attempt<12;attempt++) {
      const trial = y.map((v,i)=>v+change[i]);
      const r = rates(trial).map((v,i)=>start[i]-trial[i]+v);
      if (maxAbs(r)<=error) break;
      for (let j=0;j<n;j++) change[j] *= 0.5;
    }
    for (let i=0;i<n;i++) y[i] += change[i];
    if (done) return y;
  }
  throw Error("Cell iteration did not converge. Increase the number of stations.");
}

export class Adjoint extends Belt {
  constructor(c) {
    super(c);
    const cells = (FINE*sum(this.stations)+c.zones.length)*c.layers;
    if (cells*(2*this.d.length+3)**2*8>384*1024**2)
      throw Error("Adjoint storage exceeds 384 MiB. Reduce stations, layers or classes.");
  }

  *records() {
    for (const record of super.records()) {
      if (record.summary) record.summary.sensitivities = this.sensitivities();
      yield record;
    }
  }

  influence(output="moisture") {
    const values = this.sensitivities().heat;
    if (!Object.hasOwn(values,output)) throw Error("Unknown or unavailable output "+output);
    return values[output];
  }

  march(zone,count,entry,humidity,flux) {
    this.marches++;
    const c = this.case, up = zone.direction==="up", layers = c.layers;
    const dt = zone.length/this.speed/(flux.length-1);
    const linear = new Float64Array(flux.length), quadratic = new Float64Array(flux.length);
    const states = entry.map(v=>conserved(c,v)), stations = [], cells = [];
    for (let i=0;i<flux.length;i++) {
      const g = flux[i], station = {layers:[],temp:[],humidity:[],drops:[]};
      let t = zone.air_temp, h = humidity;
      for (let j=0;j<layers;j++) {
        const k = up ? j : layers-1-j;
        const belt = k===0 ? zone.direction : null;
        if (i) states[k] = cellStep(this,states[k],t,h,g,dt);
        const y = states[k], v = cell(this,y,t,h,g,dt,true,g,belt);
        cells.push({y,t,h,g,belt});
        linear[i] += v.a;
        quadratic[i] += v.b+v.loss;
        t = v.t;
        h = v.h;
        if (i%FINE===0) {
          station.layers[k] = physical(c,y);
          station.temp[k] = t;
          station.humidity[k] = h;
          station.drops[k] = v.a*g+v.b*g**2;
        }
      }
      if (i%FINE===0) stations.push(station);
    }
    const [water0,heat0] = this.inventory(entry);
    const [water1,heat1] = this.inventory(stations.at(-1).layers);
    const air = zone.length*trapezoid(flux);
    return {
      humidity,flux,stations,linear,quadratic,air,cells,dt,
      exhaust:humidity+this.speed*(water0-water1)/air,
      enthalpy:gasEnthalpy(zone.air_temp,humidity)+this.speed*(heat0-heat1)/air
    };
  }

  solve() {
    this.solution ??= solveNetwork(this,{loop:1e-11,humid:1e-10,flow:1e-10,sweeps:80});
    return this.solution;
  }

  sensitivities() {
    this.result ??= differentiate(this);
    return this.result;
  }

  gradient(output="moisture") {
    const values = this.sensitivities().gradients;
    if (!Object.hasOwn(values,output)) throw Error("Unknown or unavailable output "+output);
    return values[output];
  }
}

function* parameters(c) {
  const fields = adjFields.slice();
  if (c.distribution!=="table") {
    fields.push("median");
    if (c.classes>1) fields.push(c.distribution==="lognormal" ? "spread" : "uniformity");
  }
  if (c.diffusivity) fields.push("diffusivity");
  for (const key of fields) yield {name:key,key,value:c[key]};
  for (const [index,z] of c.zones.entries()) {
    for (const key of ["length","air_temp","velocity","recirculation"])
      yield {name:z.name+"."+key,index,key,value:z[key]};
    for (const [source,value] of Object.entries(z.supply))
      yield {name:z.name+".supply."+source,index,key:"supply",source,value};
  }
  for (const key of adjPrices) yield {name:key,key,value:c.economics[key]};
}

function perturb(c,{key,index,source,value},delta) {
  if (adjPrices.includes(key)) return {...c,economics:{...c.economics,[key]:value+delta}};
  if (index===undefined) return {...c,[key]:value+delta};
  const zones = c.zones.slice(), z = zones[index];
  zones[index] = {...z,[key]:source ? {...z.supply,[source]:value+delta} : value+delta};
  return {...c,zones};
}

// Global outputs, mixed humidities and required mean fluxes. Solve the
// direct part of the exhaust feedback exactly before reversing the network.
// external is heat (W) given to the solids of each zone by another source.
function terminal(c,stats,specific,external=null) {
  const zones = c.zones, n = zones.length, share = wiring(zones);
  const dry = dryFeed(c), ambient = gasEnthalpy(c.ambient_temp,c.ambient_humidity);
  const inlet = new Float64Array(n), exhaust = new Float64Array(n);
  const delta = new Float64Array(n), air = new Float64Array(n), target = new Float64Array(n);
  let fan = 0, x = c.moisture, e = (c.heat_capacity+CL*x)*c.feed_temp/ENERGY;
  for (const [i,z] of zones.entries()) {
    const [moisture,energy,h,g,p] = stats[i];
    air[i] = g*z.length*c.width;
    inlet[i] = gasEnthalpy(z.air_temp,h);
    exhaust[i] = inlet[i]+((e-energy)*ENERGY*dry+(external?.[i] ?? 0))/air[i];
    delta[i] = (x-moisture)*dry/air[i];
    target[i] = z.velocity*density(z.air_temp,h)/(1+h);
    fan += p*z.velocity*z.length*c.width/1000;
    x = moisture;
    e = energy;
  }
  const heaters = [];
  let freshAir = 0;
  const rhs = vector(n,i=>{
    const fresh = 1-sum(share[i]);
    heaters.push(air[i]*(inlet[i]-fresh*ambient-dot(share[i],exhaust)));
    freshAir += air[i]*fresh;
    return fresh*c.ambient_humidity+dot(share[i],delta);
  });
  const matrix = share.map((row,i)=>row.map((v,j)=>Number(i===j)-v));
  const updated = factor(matrix)(rhs);
  const evaporation = (c.moisture-x)*dry*3600;
  const heater = sum(heaters)/1000, product = dry*3600*(1+x);
  const {cost} = purchases(c,heaters,fan*1000,freshAir);
  const values = [x,e*ENERGY/(c.heat_capacity+CL*x),evaporation,heater,fan,product,cost/product];
  if (specific) values.push(heater*3600/evaporation);
  return [...values,...updated,...target];
}

function local(bed,point,dt,frozen,belt) {
  const n = point.length-3;
  const r = cell(bed,point.subarray(0,n),point[n],point[n+1],point[n+2],dt,true,frozen,belt);
  return [...r.f,r.t,r.h,r.drop];
}

/** Precompute the local reverse map. The implicit block is transposed
 * before factorization and shared by every objective and network sweep. */
function linearize(bed,run) {
  const n = 2*bed.d.length, d = n+3;
  const blocks = new Float64Array(run.cells.length*d*d);
  const a = zeros(n,n), jac = zeros(d,d);
  for (const [index,{y,t,h,g,belt}] of run.cells.entries()) {
    const dt = index<bed.case.layers ? 0 : run.dt;
    const point = new Float64Array([...y,t,h,g]);
    for (let i=0;i<d;i++) {
      const value = point[i], step = DIFF*Math.max(0.01,Math.abs(value));
      point[i] = value+step;
      const plus = local(bed,point,dt,g,belt);
      point[i] = value-step;
      const minus = local(bed,point,dt,g,belt);
      point[i] = value;
      for (let j=0;j<d;j++) jac[i][j] = (plus[j]-minus[j])/(2*step);
      if (i<n) for (let j=0;j<n;j++) a[i][j] = Number(i===j)-jac[i][j];
    }
    const solve = factor(a);
    for (let j=0;j<d;j++) {
      const column = solve(vector(n,i=>j<n ? Number(i===j) : jac[i][j]));
      const offset = index*d*d+j;
      for (let i=0;i<n;i++) blocks[offset+i*d] = column[i];
      for (let i=n;i<d;i++) blocks[offset+i*d] = dot(column,jac[i])+(j<n ? 0 : jac[i][j]);
    }
  }
  return blocks;
}

function addScaled(target,from,scale) {
  for (let i=0;i<target.length;i++) target[i] += scale*from[i];
}

// State components carry all output derivatives side by side. Keep the
// multipliers for contracting partial input derivatives after convergence.
function reverse(run,block,zone,carry,loss) {
  const layers = carry.length, m = loss[0].length, n = carry[0].length/m, d = n+3;
  const up = zone.direction==="up";
  const inlet = zeros(2,m), flux = zeros(run.flux.length,m);
  const air = new Float64Array(2*m), pull = new Float64Array(d*m);
  const work = new Float64Array(run.cells.length*d*m);
  for (let i=run.flux.length-1;i>=0;i--) {
    air.fill(0);
    for (let j=layers-1;j>=0;j--) {
      const k = up ? j : layers-1-j, index = i*layers+j;
      const base = index*d*m;
      work.set(carry[k],base);
      work.set(air,base+n*m);
      work.set(loss[i],base+(n+2)*m);
      pull.fill(0);
      let q = index*d*d;
      for (let row=0;row<d;row++) for (let col=0;col<d;col++) {
        const value = block[q++];
        if (value) for (let o=0;o<m;o++) pull[row*m+o] += value*work[base+col*m+o];
      }
      carry[k].set(pull.subarray(0,n*m));
      work.set(carry[k],base);
      air.set(pull.subarray(n*m,(n+2)*m));
      for (let o=0;o<m;o++) flux[i][o] += pull[(n+2)*m+o];
    }
    for (let o=0;o<m;o++) {
      inlet[0][o] += air[o];
      inlet[1][o] += air[m+o];
    }
  }
  if (zone.turn) {
    const mixed = new Float64Array(n*m);
    for (const layer of carry) addScaled(mixed,layer,1/layers);
    for (const layer of carry) layer.set(mixed);
  }
  return {work,inlet,flux};
}

function layerMeans(run,layers) {
  const mean = new Float64Array(run.cells[0].y.length);
  for (let i=run.cells.length-layers;i<run.cells.length;i++)
    addScaled(mean,run.cells[i].y,1/layers);
  return mean;
}

function differentiate(bed) {
  const c = bed.case, {runs,pressure} = bed.solve(), zones = runs.length;
  const layers = c.layers, count = bed.d.length, n = count*2, d = n+3;
  const means = runs.map(run=>layerMeans(run,layers));
  const stats = runs.map((run,i)=>[dot(bed.share,means[i]),dot(bed.share,means[i].subarray(count)),
    run.humidity,trapezoid(run.flux),pressure[i]]);
  const specific = stats.at(-1)[0]<c.moisture;
  const outputs = specific ? adjOutputs : adjOutputs.slice(0,-1), m = outputs.length;
  const weights = runs.map(({flux})=>vector(flux.length,i=>
    (i===0 || i===flux.length-1 ? 0.5 : 1)/(flux.length-1)));
  const slopes = runs.map(r=>r.linear.map((a,i)=>a+2*r.quadratic[i]*r.flux[i]));
  const jac = stats.map(row=>row.map((v,j)=>{
    const step = DIFF*Math.max(Math.abs(v),0.01);
    row[j] = v+step;
    const plus = terminal(c,stats,specific);
    row[j] = v-step;
    const minus = terminal(c,stats,specific);
    row[j] = v;
    return plus.map((p,i)=>(p-minus[i])/(2*step));
  }));
  const blocks = runs.map(run=>linearize(bed,run));
  let mu = zeros(zones,m), flux = weights.map(w=>zeros(w.length,m));
  const terminalSeed = zeros(m+2*zones,m);
  for (let o=0;o<m;o++) terminalSeed[o][o] = 1;
  const sweepData = Array(zones), carry = zeros(layers,n*m);
  let residual, sweep;
  for (sweep=1;sweep<=100;sweep++) {
    // Implicit transpose of the common-pressure constraint. The derivative
    // of each local resistance includes the change in its bed and gas state.
    const losses = weights.map((w,k)=>{
      terminalSeed[m+k] = mu[k];
      const target = terminalSeed[m+zones+k], slope = slopes[k];
      target.set(jac[k][4].slice(0,m));
      let denom = 0;
      for (let i=0;i<w.length;i++) {
        addScaled(target,flux[k][i],1/slope[i]);
        denom += w[i]/slope[i];
      }
      for (let o=0;o<m;o++) target[o] /= denom;
      return rows(w.length,i=>vector(m,o=>(w[i]*target[o]-flux[k][i][o])/slope[i]));
    });
    const newMu = zeros(zones,m), newFlux = Array(zones);
    for (const layer of carry) layer.fill(0);
    residual = 0;
    const compare = (a,b)=>{
      for (let o=0;o<m;o++) residual = Math.max(residual,Math.abs(a[o]-b[o])/(1+Math.abs(b[o])));
    };
    for (let k=zones-1;k>=0;k--) {
      const seeds = jac[k].map(row=>{
        const values = new Float64Array(m);
        for (let j=0;j<row.length;j++) addScaled(values,terminalSeed[j],row[j]);
        return values;
      });
      for (const layer of carry) for (let j=0;j<n;j++)
        addScaled(layer.subarray(j*m,(j+1)*m),seeds[j<count ? 0 : 1],bed.share[j%count]/layers);
      const data = reverse(runs[k],blocks[k],c.zones[k],carry,losses[k]);
      sweepData[k] = data;
      newMu[k].set(seeds[2]);
      addScaled(newMu[k],data.inlet[1],1);
      compare(mu[k],newMu[k]);
      newFlux[k] = data.flux;
      for (let i=0;i<data.flux.length;i++) {
        addScaled(data.flux[i],seeds[3],weights[k][i]);
        compare(flux[k][i],data.flux[i]);
      }
    }
    if (residual<1e-8) break;
    mu = newMu;
    flux = newFlux;
  }
  if (!(residual<1e-8)) throw Error("Air network adjoint did not converge");

  // 1 kW delivered to one bed layer, spread over a reporting interval.
  const heat = Object.fromEntries(outputs.map(key=>[key,[Array(layers).fill(0)]]));
  for (const [k,run] of runs.entries()) {
    const up = c.zones[k].direction==="up", work = sweepData[k].work;
    // Part of it leaves with the exhaust and displaces heat in recirculated air.
    const [more,less] = [1000,-1000].map(q=>terminal(c,stats,specific,vector(zones,i=>i===k ? q : 0)));
    for (let i=1;i<run.flux.length;i+=FINE) for (const [o,key] of outputs.entries()) {
      const row = Array(layers);
      for (let j=0;j<layers;j++) {
        let v = 0;
        for (let f=0;f<FINE;f++) for (let a=count;a<n;a++)
          v += work[(((i+f)*layers+j)*d+a)*m+o];
        v *= 1000*layers/(FINE*dryFeed(c)*ENERGY);
        v += (more[o]-less[o])/2;
        row[up ? j : layers-1-j] = v;
        if (!Number.isFinite(v)) throw Error("Non-finite adjoint. Check the case and increase resolution.");
      }
      heat[key].push(row);
    }
  }

  function inputs(trial) {
    const other = new Bed(trial);
    const reduced = stats.map((row,k)=>[dot(other.share,means[k]),
      dot(other.share,means[k].subarray(count)),...row.slice(2)]);
    const feed = conserved(trial,new Float64Array(n).fill(trial.moisture).fill(trial.feed_temp,count));
    return {other,values:terminal(trial,reduced,specific),feed};
  }

  function variation(param,step,active) {
    const plus = inputs(perturb(c,param,step)), minus = inputs(perturb(c,param,-step));
    const result = new Float64Array(m);
    for (let i=0;i<plus.values.length;i++)
      addScaled(result,terminalSeed[i],plus.values[i]-minus.values[i]);
    for (const layer of carry) for (let j=0;j<n;j++)
      addScaled(result,layer.subarray(j*m,(j+1)*m),plus.feed[j]-minus.feed[j]);
    if (param.key==="air_temp") addScaled(result,sweepData[param.index].inlet[0],2*step);
    for (const k of active) {
      const run = runs[k], work = sweepData[k].work;
      const duration = bed=>bed.case.zones[k].length/bed.speed/(run.flux.length-1);
      const dp = duration(plus.other), dm = duration(minus.other);
      for (let i=0;i<run.cells.length;i++) {
        const {y,t,h,g,belt} = run.cells[i];
        const p = cell(plus.other,y,t,h,g,i<layers ? 0 : dp,true,g,belt);
        const q = cell(minus.other,y,t,h,g,i<layers ? 0 : dm,true,g,belt);
        const rhs = [...p.f,p.t,p.h,p.drop], base = [...q.f,q.t,q.h,q.drop];
        for (let j=0;j<d;j++) for (let o=0;o<m;o++)
          result[o] += (rhs[j]-base[j])*work[(i*d+j)*m+o];
      }
    }
    return result.map(v=>v/(2*step));
  }

  const gradients = Object.fromEntries(outputs.map(key=>[key,{}])), baseline = {};
  for (const param of parameters(c)) {
    const {name,index,key,value} = param;
    let step = key.endsWith("_temp") ? 1 : Math.abs(value)*0.01 || 0.01;
    if (["recirculation","supply","shrinkage","voidage"].includes(key)) step = 0.01;
    const h = 1e-4*step;
    let active = index===undefined ? [...runs.keys()] : [index];
    if (["feed_temp","ambient_temp","ambient_humidity","air_temp","velocity",
         "recirculation","supply",...adjPrices].includes(key)) active = [];
    const values = variation(param,h,active);
    if (!values.every(Number.isFinite)) throw Error("Non-finite adjoint. Check the case and increase resolution.");
    outputs.forEach((output,i)=>gradients[output][name]=values[i]);
    baseline[name] = value;
  }
  return {inputs:baseline,gradients,sweeps:sweep,residual,heat};
}
