// Steady state as one nonlinear system with adjoint gradients, ported from
// src/spraydryer/steady.py. Every cell holds the gas velocity (u_z, u_r,
// r u_theta), gauge pressure, vapour mass fraction, sensible enthalpy per kg
// gas, ln k and ln epsilon, the spray solids per volume, and the moisture,
// heat and momentum of the drops per kg of solids. Python differentiates the
// balances automatically. Here the Jacobian comes from finite differences of
// the same balances, with cells far enough apart sharing one evaluation.
import {atomizer,gasInlets,patchesOf,sprayInner} from "./case.mjs";
import {dot,sum} from "../common/numerics.mjs";
import {economics} from "./economics.mjs";
import {CA,CL,CV,GRAVITY,LATENT,density,saturationHumidity,viscosity} from "../common/gas.mjs";
import {Flow} from "./flow.mjs";
import {divergence,outgoing} from "./transport.mjs";
import {C1,C2,C_MU,FLOOR,KAPPA,strainSquared} from "./turbulence.mjs";
import {BALANCES,COLDEST,CS,RHO_SOLID,RHO_WATER,OutletMoisture} from "./dryer.mjs";
import {dragFactor,equilibriumMoisture,root,transfer} from "./dryer.mjs";

export const INLET = ["air","air_temp","humidity","intensity","length_scale"];
export const NOZZLE = ["feed","solids","feed_temp","diameter","speed","angle","critical_moisture",
  "monolayer_moisture","gab_c","gab_k"];
export const WALL = ["heat_transfer","ambient"];
// The inlet gas carries this trace of fresh feed (kg solids/m³), so that drops
// have a moisture, a temperature and a velocity in every cell the gas reaches.
export const TRACE = 1e-12;
const FAINT = 1e-3*TRACE;  // least loading that weighs the mixing of drop properties
// Moisture span (kg/kg) over which drying stops when critical equals equilibrium moisture.
const SPAN = 1e-3;
const BAND = 0.05;  // of the drying span, above critical moisture, over which the limit lifts
const REACH = 2;  // cells between an unknown and the furthest balance that reads it
const SPRAY = ["solids","moisture","drop_heat","drop_axial","drop_angular","drop_radial"];
// Sums over cells from which every output follows. See SteadyState.outputs().
const SUMS = 12;
// Relative step of the difference quotients. Upwinding and limiters put kinks in
// the balances, and a step that straddles one gives the mean of two slopes, so
// the step is as small as roundoff allows.
const STEP = 1e-7;
const THRESHOLD = 0.1;  // least pivot kept on the diagonal, as a share of the largest candidate
const KRYLOV = 60;  // GMRES iterations with old factors before new ones are made

/** Every differentiable input of a case, by '<patch name>.<field>'. */
export function readInputs(c) {
  const values = {}, nozzle = atomizer(c);
  for (const p of gasInlets(c)) {
    for (const key of INLET) values[p.name+"."+key] = p[key];
    const key = p.swirl_angle==null ? "swirl" : "swirl_angle";
    values[p.name+"."+key] = p[key];
  }
  for (const key of NOZZLE) values[nozzle.name+"."+key] = nozzle[key];
  if (nozzle.inner_angle!=null) values[nozzle.name+".inner_angle"] = nozzle.inner_angle;
  for (const p of patchesOf(c,"wall").sort((a,b)=>a.segment-b.segment))
    for (const key of WALL) values[p.name+"."+key] = p[key];
  return values;
}

/** Bird correction with a series near zero, so that it is smooth there. */
function blowing(g,e) {
  const phi = Math.min(CV*e/g,50);
  return g*(phi<1e-5 ? 1-phi/2 : phi/Math.expm1(phi));
}

/** Evaporation per unit vapour conductance from a wet surface at t. */
const wetSurface = (t,humidity)=>
  Math.log1p(Math.max(saturationHumidity(t)-humidity,0)/(1+humidity));

const positive = v=>v>0 ? v : 0;
const negative = v=>v<0 ? v : 0;

/**
 * Net outflow of a field from each cell, first-order upwind with face
 * diffusion. Boundary faces carry the cell value out and bring nothing in.
 * Boundary conductances pull towards zero.
 */
function carried(nz,nr,phi,z,r,dz,dr) {
  const n = nz*nr, net = new Float64Array(n);
  for (let i=0,k=0;i<nz;i++) for (let j=0;j<nr;j++,k++) {
    const f = k+i;
    let v = (positive(z[k+nr])-negative(z[k])+positive(r[f+1])-negative(r[f]))*phi[k];
    if (i>0) v -= positive(z[k])*phi[k-nr];
    if (i+1<nz) v += negative(z[k+nr])*phi[k+nr];
    if (j>0) v -= positive(r[f])*phi[k-1];
    if (j+1<nr) v += negative(r[f+1])*phi[k+1];
    if (dz) {
      v += (dz[k+nr]+dz[k]+dr[f+1]+dr[f])*phi[k];
      if (i>0) v -= dz[k]*phi[k-nr];
      if (i+1<nz) v -= dz[k+nr]*phi[k+nr];
      if (j>0) v -= dr[f]*phi[k-1];
      if (j+1<nr) v -= dr[f+1]*phi[k+1];
    }
    net[k] = v;
  }
  return net;
}

/**
 * LU factors of a banded matrix with row pivoting. Rows are stored
 * contiguously, so that the elimination runs over adjacent memory.
 */
export class BandLU {
  /** kl and ku are the numbers of sub- and superdiagonals. Entry (i, j) is a[i*width+j-i+kl]. */
  constructor(n,kl,ku) {
    this.n = n;
    this.kl = kl;
    this.ku = ku;
    this.width = 2*kl+ku+1;  // room for the fill that row exchanges cause
    this.a = new Float64Array(n*this.width);
    this.pivot = new Int32Array(n);
    this.last = new Int32Array(n);  // last column of each row that may be nonzero
  }

  static bytes(n,kl,ku) {
    return 8*n*(2*kl+ku+1);
  }

  factor() {
    const {n,kl,ku,width,a,pivot,last} = this;
    for (let i=0;i<n;i++) last[i] = Math.min(n-1,i+ku);
    for (let k=0;k<n;k++) {
      const end = Math.min(n-1,k+kl);
      const own = Math.abs(a[k*width+kl]);
      let p = k, most = own;
      for (let i=k+1;i<=end;i++) {
        const v = Math.abs(a[i*width+k-i+kl]);
        if (v>most) {
          most = v;
          p = i;
        }
      }
      if (!(most>0) || !Number.isFinite(most)) throw Error("The linear system is singular.");
      // An exchange widens the rows below. Keep the diagonal while it is not much smaller.
      if (own>=THRESHOLD*most) p = k;
      pivot[k] = p;
      if (p!==k) {
        const stop = Math.max(last[k],last[p]);
        let s = k*width+kl, t = p*width+k-p+kl;
        for (let c=k;c<=stop;c++,s++,t++) {
          const v = a[s];
          a[s] = a[t];
          a[t] = v;
        }
        const v = last[k];
        last[k] = last[p];
        last[p] = v;
      }
      const stop = last[k], length = stop-k, from = k*width+kl+1, inverse = 1/a[k*width+kl];
      for (let i=k+1;i<=end;i++) {
        const at = i*width+k-i+kl;
        let l = a[at];
        if (l===0) continue;
        a[at] = l *= inverse;
        if (last[i]<stop) last[i] = stop;
        const to = at+1;
        for (let t=0;t<length;t++) a[to+t] -= l*a[from+t];
      }
    }
    return this;
  }

  /** Solve A x = b in place, or A' x = b with transposed. */
  solve(b,transposed=false) {
    const {n,kl,width,a,pivot,last} = this;
    if (!transposed) {
      for (let k=0;k<n;k++) {
        const p = pivot[k], v = b[p];
        if (p!==k) {
          b[p] = b[k];
          b[k] = v;
        }
        if (v===0) continue;
        const end = Math.min(n-1,k+kl);
        for (let i=k+1;i<=end;i++) b[i] -= a[i*width+k-i+kl]*v;
      }
      for (let k=n-1;k>=0;k--) {
        const row = k*width+kl-k;
        let s = b[k];
        for (let c=k+1;c<=last[k];c++) s -= a[row+c]*b[c];
        b[k] = s/a[row+k];
      }
      return b;
    }
    for (let k=0;k<n;k++) {
      const row = k*width+kl-k, v = b[k] /= a[row+k];
      if (v===0) continue;
      for (let c=k+1;c<=last[k];c++) b[c] -= a[row+c]*v;
    }
    for (let k=n-1;k>=0;k--) {
      const end = Math.min(n-1,k+kl);
      let s = b[k];
      for (let i=k+1;i<=end;i++) s -= a[i*width+k-i+kl]*b[i];
      const p = pivot[k];
      b[k] = s;
      if (p!==k) {
        b[k] = b[p];
        b[p] = s;
      }
    }
    return b;
  }
}

/**
 * GMRES for A x = b from x = 0, preconditioned on the right. apply(v) returns
 * A v and precondition(v) an approximate inverse of A times v, both as new
 * arrays. Returns x, or null if the residual has not fallen by tolerance
 * within limit iterations.
 */
function gmres(apply,precondition,b,tolerance,limit) {
  const n = b.length;
  const size = Math.sqrt(dot(b,b));
  if (!size) return new Float64Array(n);
  const basis = [b.map(v=>v/size)], prepared = [], h = [], cos = [], sin = [], g = [size];
  for (let j=0;j<limit;j++) {
    prepared.push(precondition(basis[j]));
    const w = apply(prepared[j]), column = new Float64Array(j+2);
    for (let i=0;i<=j;i++) {
      const overlap = column[i] = dot(w,basis[i]), v = basis[i];
      for (let q=0;q<n;q++) w[q] -= overlap*v[q];
    }
    const rest = column[j+1] = Math.sqrt(dot(w,w));
    // Rotate the new column of the Hessenberg matrix to upper triangular.
    for (let i=0;i<j;i++) {
      const upper = cos[i]*column[i]+sin[i]*column[i+1];
      column[i+1] = cos[i]*column[i+1]-sin[i]*column[i];
      column[i] = upper;
    }
    const length = Math.hypot(column[j],rest);
    if (!(length>0) || !Number.isFinite(length)) return null;
    cos.push(column[j]/length);
    sin.push(rest/length);
    column[j] = length;
    g.push(-sin[j]*g[j]);
    g[j] *= cos[j];
    h.push(column);
    if (Math.abs(g[j+1])>tolerance*size) {
      basis.push(w.map(v=>v/rest));
      continue;
    }
    const x = new Float64Array(n);
    for (let i=j;i>=0;i--) {
      let y = g[i];
      for (let q=i+1;q<=j;q++) y -= h[q][i]*g[q];
      g[i] = y /= h[i][i];
      const v = prepared[i];
      for (let q=0;q<n;q++) x[q] += y*v[q];
    }
    return x;
  }
  return null;
}

/**
 * Solve a case for its steady state, then report it or differentiate it.
 * x holds the unknowns cell by cell, radius varying fastest. inputs maps
 * '<patch name>.<field>' to numbers. Edit them before iterating.
 */
export class SteadyState {
  constructor(m,c) {
    this.m = m;
    this.c = c;
    // The transient flow supplies the geometry, the stress terms and the impulsive start.
    const flow = this.flow = new Flow(m,c);
    this.g = flow.g;
    this.potential = [flow.uz.slice(),flow.ur.slice()];
    this.turbulent = c.turbulence==="k-epsilon";
    this.spray = atomizer(c).feed>0;
    this.names = ["u_z","u_r","angular","pressure","vapour","enthalpy"];
    if (this.turbulent) this.names.push("ln_k","ln_epsilon");
    this.first = this.names.length;  // of the spray densities
    if (this.spray) this.names.push(...SPRAY);
    const nv = this.nv = this.names.length, n = this.cells = m.nz*m.nr;
    this.inputs = readInputs(c);
    this.x = null;
    this.iterations = 0;
    this.residualNorm = Infinity;
    this.factors = null;
    this.factored = this.reused = 0;  // factorisations, and solves with earlier factors
    const cell = ()=>new Float64Array(n);
    Object.assign(this,{
      residual:new Float64Array(n*nv),flush:new Float64Array(n*nv),parts:new Float64Array(n*SUMS),
      uz:cell(),ur:cell(),angular:cell(),pressure:cell(),gasTemp:cell(),humidity:cell(),
      rho:cell(),mass:cell(),mu:cell(),gradZ:cell(),gradR:cell(),evaporated:cell(),
      heat:cell(),carriedHeat:cell(),weight:cell(),wall:new Float64Array(m.nz),
      // Wet-bulb temperature of each cell and the slope of its heat balance there.
      wetBulb:cell(),wetSlope:cell()
    });
    if (this.turbulent) Object.assign(this,{k:cell(),epsilon:cell(),nut:cell(),logShare:new Float64Array(m.nz)});
  }

  // Inputs and boundary values

  /** Everything fixed by the inputs: inlet profiles, feed, wall data and scales. */
  boundary(v=this.inputs,scales=null) {
    const {m,c,g} = this, {nz,nr,x} = m, b = {};
    const ring = ()=>new Float64Array(nr);
    const rate = ring(), temperature = ring(), humidity = ring(), swirl = ring();
    const intensity = ring(), length = ring();
    for (const inlet of gasInlets(c)) {
      const [start,stop] = m.inletRings.get(inlet.name), get = key=>v[inlet.name+"."+key];
      const weight = j=>(x[j+1]**2-x[j]**2)*((1-x[j]**2)+(1-x[j+1]**2));
      let total = 0, rim;
      for (let j=start;j<stop;j++) total += weight(j);
      if (inlet.swirl_angle==null) rim = get("swirl");
      else {
        const bulk = get("air")*(1+get("humidity"))
          /(density(get("air_temp"),get("humidity"))*m.areas[inlet.name]);
        rim = bulk*Math.tan(get("swirl_angle")*Math.PI/180);
      }
      for (let j=start;j<stop;j++) {
        rate[j] = get("air")*weight(j)/total;
        temperature[j] = get("air_temp");
        humidity[j] = get("humidity");
        intensity[j] = get("intensity");
        length[j] = get("length_scale");
        swirl[j] = rim*m.centers[j]/inlet.outer;
      }
    }
    b.rate = rate;
    // rate is dry air, inlet is all gas (kg/s per ring).
    b.inlet = rate.map((a,j)=>a*(1+humidity[j]));
    b.inletRho = temperature.map((t,j)=>density(t,humidity[j]));
    const total = sum(b.inlet);
    b.reference = total/sum(b.inlet.map((a,j)=>a/b.inletRho[j]));
    const speed = b.inlet.map((a,j)=>a/(b.inletRho[j]*m.caps[j]));
    b.bc = [speed,ring(),swirl.map((s,j)=>m.radius[0]*m.centers[j]*s)];
    b.inletMu = temperature.map(t=>viscosity(t));
    // Vapour and sensible enthalpy per kg of inlet gas.
    b.gas = [
      humidity.map(h=>h/(1+h)),
      humidity.map((h,j)=>(CA+CV*h)*temperature[j]/(1+h))
    ];
    const mixed = a=>sum(a.map((value,j)=>b.inlet[j]*value))/total;
    // Flow entering through the outlet has the mixed inlet composition.
    b.reservoir = b.gas.map(mixed);
    const k = speed.map((u,j)=>Math.max(1.5*(intensity[j]/100)**2*(u*u+swirl[j]**2),FLOOR));
    const epsilon = k.map((value,j)=>Math.max(C_MU**0.75*value**1.5/length[j],FLOOR));
    b.nut = k.map((value,j)=>C_MU*value*value/epsilon[j]);
    b.turbulence = [k,epsilon];
    b.turbulenceReservoir = b.turbulence.map(mixed);

    const nozzle = atomizer(c), get = key=>v[nozzle.name+"."+key];
    const s = get("solids"), volume = s/RHO_SOLID+(1-s)/RHO_WATER;
    // Solids in one drop (kg). All drops share it, so their number is not an unknown.
    b.grain = s*Math.PI*(get("diameter")*1e-6)**3/(6*volume);
    const [first,stop] = m.nozzleRings, inner = sprayInner(c), area = sum(m.nozzleAreas);
    const clip = value=>Math.min(Math.max(value,inner),nozzle.spray);
    const slope = angle=>Math.tan(angle*Math.PI/180), outer = slope(get("angle"));
    // Water, heat and momentum (axial, angular, radial) per kg of solids.
    const moisture = (1-s)/s, heat = (CS+CL*moisture)*get("feed_temp");
    const launch = (1+moisture)*get("speed");
    b.fresh = [moisture,heat];
    b.launch = [ring().fill(launch),ring(),ring()];
    b.feed = ring();
    for (let j=first;j<stop;j++) {
      let at = clip(m.centers[j]);
      if (!c.fit_nozzle) {
        const lo = clip(x[j]), hi = clip(x[j+1]);
        at = (2/3)*(lo*lo+lo*hi+hi*hi)/(lo+hi);
      }
      let radial = outer*at/nozzle.spray;
      if (nozzle.inner_angle!=null) {
        const start = slope(get("inner_angle"));
        radial = start+(at-inner)/(nozzle.spray-inner)*(outer-start);
      }
      b.launch[2][j] = launch*radial;
      b.feed[j] = get("feed")*s*m.nozzleAreas[j]/area;
    }
    // The trace of feed in the inlet gas moves with that gas.
    b.seed = b.inlet.map((a,j)=>TRACE*a/b.inletRho[j]);
    b.seeded = [0,2,1].map(component=>b.bc[component].map(u=>(1+moisture)*u));
    b.critical = get("critical_moisture");
    b.shell = Math.min(b.critical,(1-s)/s);
    b.sorption = {monolayer_moisture:get("monolayer_moisture"),gab_c:get("gab_c"),gab_k:get("gab_k")};
    b.ua = Float64Array.from({length:nz},(_,i)=>m.wallArea[i]*v[m.wallOf[i].name+".heat_transfer"]);
    b.ambient = Float64Array.from({length:nz},(_,i)=>v[m.wallOf[i].name+".ambient"]);

    // Pressure smoothing time for the face fluxes: one cell at the bulk
    // inlet speed. It plays the part of the time step in the transient model.
    const bulk = total/(b.reference*sum(m.caps.subarray(0,nr)));
    let size = 0;
    for (let i=0,q=0;i<nz;i++) for (let j=0;j<nr;j++,q++) size += g.dz[i]*g.width[q];
    b.smoothing = Math.sqrt(size/(nz*nr))/bulk;
    b.scales = scales ?? this.scales(b,bulk,get("speed"));
    return b;
  }

  /** Typical sizes of each unknown and of each balance, for conditioning and tolerances. */
  scales(b,bulk,speed) {
    const radius = this.m.radius[0], total = sum(b.inlet);
    const vapour = Math.max(Math.abs(b.reservoir[0]),1e-3);
    const enthalpy = Math.max(Math.abs(b.reservoir[1]),1e3);
    const unknown = [bulk,bulk,bulk*radius,b.reference*bulk**2,vapour,enthalpy];
    const balance = [total*bulk,total*bulk,total*bulk*radius,total,total*vapour,total*enthalpy];
    if (this.turbulent) {
      const k = Math.max(b.turbulenceReservoir[0],0.01*bulk**2);
      const epsilon = C_MU**0.75*k**1.5/(0.1*radius);
      unknown.push(1,1);
      balance.push(total*k,total*epsilon);
    }
    if (this.spray) {
      const feed = sum(b.feed), [moisture,heat] = b.fresh.map(Math.abs);
      const launch = (1+moisture)*speed;
      const sizes = [Math.max(moisture,0.01),Math.max(heat,1e3),launch,launch*radius,launch];
      unknown.push(feed*b.reference/total,...sizes);
      balance.push(feed,...sizes.map(size=>feed*size));
    }
    return {unknown:Float64Array.from(unknown),balance:Float64Array.from(balance)};
  }

  /** A first guess: the transient model's impulsive start, or the state of a run of it. */
  start(dryer=null) {
    const {m,nv,first,cells:n} = this, {nr} = m, b = this.boundary();
    const x = new Float64Array(n*nv);
    const empty = o=>{
      // The trace of fresh feed, moving with the gas.
      x[o+first] = TRACE;
      x[o+first+1] = b.fresh[0];
      x[o+first+2] = b.fresh[1];
      [0,2,1].forEach((component,at)=>{ x[o+first+3+at] = (1+b.fresh[0])*x[o+component]; });
    };
    for (let q=0,o=0;q<n;q++,o+=nv) {
      const j = q%nr;
      if (!dryer) {
        // Potential flow of the case as read, with each column full of its inlet gas.
        x[o] = this.potential[0][q];
        x[o+1] = this.potential[1][q];
        x[o+2] = b.bc[2][j];
        x[o+4] = b.gas[0][j];
        x[o+5] = b.gas[1][j];
        if (this.turbulent) {
          x[o+6] = Math.log(b.turbulence[0][j]);
          x[o+7] = Math.log(b.turbulence[1][j]);
        }
        if (this.spray) empty(o);
        continue;
      }
      const f = dryer.flow, [dry,vapour,heat] = dryer.gas, mass = dry[q]+vapour[q];
      x[o] = f.uz[q];
      x[o+1] = f.ur[q];
      x[o+2] = f.angular[q];
      x[o+3] = f.pressure[q];
      x[o+4] = vapour[q]/mass;
      x[o+5] = heat[q]/mass;
      if (this.turbulent) {
        x[o+6] = Math.log(f.turb.k[q]);
        x[o+7] = Math.log(f.turb.epsilon[q]);
      }
      if (!this.spray) continue;
      empty(o);
      const p = dryer.p, solid = p[0][q];
      if (solid>TRACE*m.volume[q]) {
        x[o+first] = solid/m.volume[q];
        [1,3,4,5,6].forEach((component,at)=>{ x[o+first+1+at] = p[component][q]/solid; });
      }
    }
    return x;
  }

  // Balances

  /**
   * Evaporation per unit vapour conductance of drops at the wet-bulb
   * temperature of cell q. gamma is the heat conductance over the vapour
   * conductance (J/(kg K)). The difference quotients need the root to
   * roundoff, so a bracketed search is followed by steps along the slope
   * of the heat balance. With settle false the search starts from the root
   * kept for this cell, which is a few steps away.
   */
  wetBulbRate(q,gasTemp,humidity,gamma,settle) {
    const balance = t=>{
      const e = wetSurface(t,humidity);
      return blowing(gamma,e)*(gasTemp-t)-e*(LATENT+(CV-CL)*t);
    };
    let t = this.wetBulb[q], slope = this.wetSlope[q], done = false;
    for (const fresh of settle ? [true] : [false,true]) {
      if (fresh) {
        t = root(balance,Math.min(gasTemp,COLDEST),gasTemp);
        slope = (balance(t+1e-4)-balance(t-1e-4))/2e-4;
      }
      if (!(slope<0)) continue;
      for (let pass=0;pass<8 && !done;pass++) {
        const change = balance(t)/slope;
        t -= change;
        done = Math.abs(change)<1e-13*(1+Math.abs(t));
      }
      if (done) break;
    }
    if (settle) {
      this.wetBulb[q] = t;
      this.wetSlope[q] = slope;
    }
    return wetSurface(t,humidity);
  }

  /**
   * Residuals of all balances (kg/s, N, W and so on per cell) into
   * this.residual, with what built them. weights holds the loading that
   * weighs the mixing of drop properties, if it is to stay as it was.
   */
  evaluate(x,b,{settle=true,weights=null}={}) {
    const {m,g,flow,nv,first,cells:n,residual,flush,parts} = this, {nz,nr,volume,caps} = m;
    const {uz,ur,angular,pressure,gasTemp,humidity,rho,mass,mu,gradZ,gradR} = this;
    const turb = flow.turb, {k,epsilon,nut,logShare} = this;
    for (let q=0,o=0;q<n;q++,o+=nv) {
      uz[q] = x[o];
      ur[q] = x[o+1];
      angular[q] = x[o+2];
      pressure[q] = x[o+3];
      const vapour = x[o+4];
      gasTemp[q] = x[o+5]/(CA*(1-vapour)+CV*vapour);
      humidity[q] = vapour/(1-vapour);
      rho[q] = density(gasTemp[q],humidity[q]);
      mass[q] = rho[q]*volume[q];
      mu[q] = viscosity(gasTemp[q]);
    }
    Object.assign(flow,{
      uz,ur,angular,rho,mass,mu,inlet:b.inlet,inletRho:b.inletRho,inletMu:b.inletMu,
      bc:b.bc,reference:b.reference
    });
    if (turb) {
      for (let q=0,o=0;q<n;q++,o+=nv) {
        k[q] = Math.exp(x[o+6]);
        epsilon[q] = Math.exp(x[o+7]);
      }
      // Wall-function dissipation in the outer cells. The transient model
      // switches between the viscous and the logarithmic value at y+ = 11.5,
      // a fourfold jump that leaves no steady root near it. Blend instead.
      for (let i=0;i<nz;i++) {
        const q = i*nr+nr-1, nu = mu[q]/rho[q], y = turb.y[i];
        const uTau = turb.uTau[i] = C_MU**0.25*Math.sqrt(k[q]);
        const yPlus = turb.yPlus[i] = uTau*y/nu;
        const share = logShare[i] = 1/(1+(11.5/yPlus)**4);
        epsilon[q] = Math.max(share*uTau**3/(KAPPA*y)+(1-share)*2*nu*k[q]/(y*y),FLOOR);
      }
      for (let q=0;q<n;q++) nut[q] = C_MU*k[q]*k[q]/epsilon[q];
      Object.assign(turb,{k,epsilon,nut,inletNut:b.nut});
    }
    flow.updateDiffusion();

    // Face mass fluxes: interpolated momentum, plus the difference between
    // the face pressure gradient and the interpolated cell gradients. That
    // difference ties each pressure to its neighbours on a collocated grid.
    const projection = flow.projection;
    projection.gradientFlux(pressure);
    const {gz,gr} = projection;
    gradR.fill(0);
    for (let i=0,q=0;i<nz;i++) for (let j=0;j<nr;j++,q++) {
      const top = i ? q : q+nr;
      gradZ[q] = 0.5*(gz[top]/caps[top]+gz[q+nr]/caps[q+nr]);
      if (j===0) continue;
      const half = 0.5*(pressure[q]-pressure[q-1])/g.rdist[q+i];
      gradR[q] += half;
      gradR[q-1] += half;
      if (j===nr-1) gradR[q] += half;
    }
    const {z,r} = g.flux(rho.map((v,q)=>v*uz[q]),rho.map((v,q)=>v*ur[q]));
    const smooth = g.flux(gradZ,gradR);
    for (let face=nr;face<z.length;face++) z[face] -= b.smoothing*(gz[face]-smooth.z[face]);
    z.set(b.inlet);
    for (let face=0;face<r.length;face++) r[face] -= b.smoothing*(gr[face]-smooth.r[face]);
    flow.z = z;
    flow.radial = r;
    this.z = z;

    const {evaporated,heat,carriedHeat} = this;
    let reaction = null;
    if (this.spray) reaction = this.sprayBalances(x,b,settle,weights);

    // Gas momentum. The transient model's explicit sources hold the inlet
    // momentum, buoyancy, swirl and the cross terms of the stress.
    const sources = flow.sources(), excess = divergence(nz,nr,z,r);
    for (let q=0;q<n;q++) excess[q] -= evaporated[q];
    [uz,ur,angular].forEach((u,component)=>{
      const net = carried(nz,nr,u,z,r,flow.dz,flow.dr), source = sources[component];
      if (component===2 && turb) {
        // The transient model treats this curvature term implicitly, and the next.
        for (let i=0,q=0;i<nz;i++) for (let j=0;j<nr;j++,q++) if (j>0) {
          const torque = flow.sideNu[q+i]*g.side[q+i]*(u[q-1]/g.r[q-1]+u[q]/g.r[q]);
          net[q-1] += torque;
          net[q] -= torque;
        }
      }
      for (let q=0,o=component;q<n;q++,o+=nv) {
        let value = net[q]-source[q]-(reaction ? reaction[component][q] : 0);
        if (component===0) value += volume[q]*gradZ[q];
        if (component===1) {
          value += volume[q]*gradR[q];
          if (turb) value += volume[q]*flow.nu[q]*u[q]/(g.r[q]*g.r[q]);
        }
        // Each gas balance leaves out the part that only reflects a mass imbalance,
        // as the transient model does. Uniform fields then stay uniform on the way.
        residual[o] = value-excess[q]*u[q];
      }
    });
    for (let q=0;q<n;q++) residual[q*nv+3] = excess[q];

    const bottom = n-nr, wall = this.wall;
    for (let i=0;i<nz;i++) wall[i] = b.ua[i]*(b.ambient[i]-gasTemp[i*nr+nr-1]);
    const column = at=>Float64Array.from({length:n},(_,q)=>x[q*nv+at]);
    const enter = (net,at,inlet,reservoir)=>{
      for (let q=0;q<n;q++) net[q] -= excess[q]*at[q];
      for (let j=0;j<nr;j++) {
        net[j] -= b.inlet[j]*inlet[j];
        net[bottom+j] += negative(z[n+j])*reservoir;
      }
    };
    const mixing = turb ? g.diffusion(rho.map((v,q)=>v*nut[q]/0.85)) : {};
    for (let s=0;s<2;s++) {
      const field = column(4+s), net = carried(nz,nr,field,z,r,mixing.z,mixing.r);
      enter(net,field,b.gas[s],b.reservoir[s]);
      for (let q=0;q<n;q++) net[q] -= s ? carriedHeat[q]-heat[q] : evaporated[q];
      if (s) for (let i=0;i<nz;i++) net[i*nr+nr-1] -= wall[i];
      for (let q=0;q<n;q++) residual[q*nv+4+s] = net[q];
    }

    let rate = null;
    if (turb) {
      const production = strainSquared(flow);
      for (let q=0;q<n;q++) production[q] *= nut[q];
      // Match production to the wall shear in the logarithmic layer.
      for (let i=0;i<nz;i++) {
        const q = i*nr+nr-1, y = turb.y[i], ut = angular[q]/g.r[q];
        const speed = Math.sqrt(uz[q]*uz[q]+ur[q]*ur[q]+ut*ut+1e-30);
        const stress = turb.wallViscosity(i,mu[q]/rho[q])*speed/y;
        production[q] = logShare[i]*stress*turb.uTau[i]/(KAPPA*y)+(1-logShare[i])*production[q];
      }
      rate = new Float64Array(n);
      for (let q=0;q<n;q++) {
        production[q] = Math.min(production[q],10*epsilon[q]);
        rate[q] = epsilon[q]/k[q];
      }
      [k,epsilon].forEach((field,s)=>{
        const sigma = s ? 1.3 : 1;
        const spread = g.diffusion(mu.map((v,q)=>v+rho[q]*nut[q]/sigma));
        const net = carried(nz,nr,field,z,r,spread.z,spread.r);
        for (let q=0;q<n;q++) net[q] += s
          ? mass[q]*(C2*rate[q]*field[q]-C1*rate[q]*production[q])
          : mass[q]*(rate[q]*field[q]-production[q]);
        enter(net,field,b.turbulence[s],b.turbulenceReservoir[s]);
        for (let q=0;q<n;q++) residual[q*nv+6+s] = net[q];
      });
      // The outer cells hold the wall-function dissipation instead.
      for (let q=nr-1;q<n;q+=nr)
        residual[q*nv+7] = (Math.exp(x[q*nv+7])-epsilon[q])*b.scales.balance[7];
    }

    // Pseudo-time weights: how fast each unknown is flushed from its cell.
    const leaving = outgoing(nz,nr,z,r);
    for (let i=0,q=0;i<nz;i++) for (let j=0;j<nr;j++,q++) {
      const o = q*nv, face = q+i;
      const turnover = leaving[q]+flow.dz[q+nr]+flow.dz[q]+flow.dr[face+1]+flow.dr[face];
      for (let s=0;s<first;s++) flush[o+s] = turnover;
      flush[o+3] = 0;
      if (turb) {
        // Also resolve the turnover of the turbulence itself.
        flush[o+6] = (turnover+10*mass[q]*rate[q])*k[q];
        flush[o+7] = (turnover+10*mass[q]*rate[q])*epsilon[q];
      }
      if (this.spray) {
        flush[o+first] = this.sprayFlush[q];
        for (let s=1;s<6;s++) flush[o+first+s] = this.sprayFlush[q]*this.weight[q];
      }
    }

    // What the outputs sum over: the outlet rings, the inlet rings, the wall and every cell.
    parts.fill(0);
    for (let j=0;j<nr;j++) {
      const q = bottom+j, o = q*nv, at = q*SUMS, out = z[n+j], leaves = positive(out);
      parts[at] = leaves;
      parts[at+1] = leaves*x[o+4];
      parts[at+2] = leaves*x[o+5];
      parts[at+3] = out;
      parts[at+4] = negative(out);
      if (this.spray) {
        const solids = this.sprayZ[n+j]*x[o+first];
        parts[at+8] = solids;
        parts[at+9] = solids*x[o+first+1];
        parts[at+10] = solids*x[o+first+2];
      }
      parts[j*SUMS+5] = (pressure[j]-0.5*g.dz[0]*gradZ[j])*caps[j];
    }
    for (let i=0;i<nz;i++) parts[(i*nr+nr-1)*SUMS+6] = wall[i];
    for (let q=0;q<n;q++) {
      parts[q*SUMS+7] = evaporated[q];
      parts[q*SUMS+11] = uz[q]<0 ? volume[q] : 0;
    }
    return residual;
  }

  /** Spray balances, written into the residual. Returns the force of the drops on the gas. */
  sprayBalances(x,b,settle,weights) {
    const {m,g,c,flow,nv,first,cells:n,residual,weight,evaporated,heat,carriedHeat} = this;
    const {nz,nr,volume} = m, {uz,ur,angular,rho,gasTemp,humidity,mu} = this, turb = flow.turb;
    const cell = ()=>new Float64Array(n);
    const slipZ = cell(), slipR = cell(), response = cell(), solids = cell();
    const specific = [cell(),cell(),cell(),cell(),cell()], source = [cell(),cell(),cell(),cell(),cell()];
    const reaction = [cell(),cell(),cell()];
    const moisture = this.moisture = cell(), dropTemp = this.dropTemp = cell();
    const diameter = this.diameter = cell(), velocity = this.velocity = [cell(),cell(),cell()];
    const grain = b.grain;
    for (let q=0,o=first;q<n;q++,o+=nv) {
      solids[q] = x[o];
      for (let s=0;s<5;s++) specific[s][q] = x[o+1+s];
      const wet = moisture[q] = Math.max(x[o+1],0), wetMass = 1+wet;
      // Velocity of the drops: axial, angular and radial.
      const vz = x[o+3]/wetMass, spin = x[o+4]/wetMass, vr = x[o+5]/wetMass;
      velocity[0][q] = vz;
      velocity[1][q] = spin;
      velocity[2][q] = vr;
      const t = dropTemp[q] = Math.min(Math.max(x[o+2]/(CS+CL*wet),COLDEST),500);
      const d = diameter[q] = Math.cbrt(
        6/Math.PI*(grain/RHO_SOLID+Math.max(wet*grain,b.shell*grain)/RHO_WATER));
      const sz = slipZ[q] = vz-uz[q], sr = slipR[q] = vr-ur[q], st = (spin-angular[q])/g.r[q];
      const slip = Math.sqrt(sz*sz+sr*sr+st*st+1e-12);
      // Everything below is for one drop until it is scaled to the cell.
      // Characteristic drying curve: below critical moisture the rate is the
      // wet-bulb rate scaled with the moisture above equilibrium. The
      // transient step lifts that limit abruptly at critical moisture, which a
      // drop warmer than the wet bulb feels as a jump. Here it lifts over BAND.
      const [conductance,vapour] = transfer(d,1,slip,rho[q],gasTemp[q],t);
      const equilibrium = Math.min(equilibriumMoisture(gasTemp[q],humidity[q],b.sorption),b.critical);
      const wetness = Math.max(wet-equilibrium,0)/(b.critical-equilibrium+SPAN);
      const free = vapour*wetSurface(t,humidity[q]);
      const slowed = vapour*wetness*this.wetBulbRate(q,gasTemp[q],humidity[q],conductance/vapour,settle);
      const rate = Math.min(free,slowed+Math.min(Math.max((wetness-1)/BAND,0),1)*free);
      const warming = blowing(conductance,rate)*(gasTemp[q]-t);
      // Drag, with the vapour leaving at the velocity of the drops.
      const friction = 3*Math.PI*mu[q]*d*dragFactor(rho[q]*slip*d/mu[q]);
      const push = [
        friction*(uz[q]-vz)-rate*vz,friction*(angular[q]-spin)-rate*spin,friction*(ur[q]-vr)-rate*vr
      ];
      // Rates of change of the unknowns per kg of solids.
      source[0][q] = -rate/grain;
      source[1][q] = (warming-rate*(LATENT+CV*t))/grain;
      source[2][q] = push[0]/grain+wetMass*GRAVITY;
      source[3][q] = push[1]/grain;
      source[4][q] = push[2]/grain+wetMass*spin*spin/g.r[q]**3;
      response[q] = grain*wetMass/(3*Math.PI*d*mu[q]);
      // The drops in the cell, once its loading is known, exchange this much.
      const held = weight[q] = weights ? weights[q] : Math.max(solids[q],FAINT);
      const drops = held*volume[q]/grain;
      evaporated[q] = drops*rate;
      heat[q] = drops*warming;
      carriedHeat[q] = CV*evaporated[q]*t;
      // On the gas: the opposite force, in the order (u_z, u_r, r u_theta).
      reaction[0][q] = -drops*push[0];
      reaction[1][q] = -drops*push[2];
      reaction[2][q] = -drops*push[1];
    }

    // Drops move with the gas volume flux plus their interpolated slip.
    // The top and the walls are closed to them, and none return at the outlet.
    const {z,r} = g.flux(slipZ,slipR), gas = flow.volumeFlux();
    for (let face=nr;face<n;face++) z[face] += gas.z[face];
    for (let face=n;face<n+nr;face++) z[face] = Math.max(z[face]+gas.z[face],0);
    for (let face=0;face<r.length;face++) r[face] += gas.r[face];
    this.sprayZ = z;
    let spread = {};
    if (turb && c.drop_diffusion)
      spread = g.diffusion(turb.dropDiffusivity(response,c.particle_schmidt));
    const row = m.nozzleRow*nr;
    const balance = carried(nz,nr,solids,z,r,spread.z,spread.r);
    for (let j=0;j<nr;j++) {
      balance[row+j] -= b.feed[j];
      balance[j] -= b.seed[j];
    }
    for (let q=0;q<n;q++) residual[q*nv+first] = balance[q];
    // The drop properties mix in proportion to the solids each stream brings.
    // This is the conservative balance of solids times property, less the
    // property times the solids balance, so it holds where there are no solids.
    const loading = carried(nz,nr,weight,z,r,spread.z,spread.r);
    specific.forEach((field,s)=>{
      const mixing = carried(nz,nr,field.map((v,q)=>v*weight[q]),z,r,spread.z,spread.r);
      for (let q=0;q<n;q++) mixing[q] -= loading[q]*field[q]+weight[q]*volume[q]*source[s][q];
      for (let j=0;j<nr;j++) {
        const launched = s<2 ? b.fresh[s] : b.launch[s-2][j];
        const seeded = s<2 ? b.fresh[s] : b.seeded[s-2][j];
        // Both lines add to the top row when the nozzle sits there.
        mixing[row+j] += b.feed[j]*(field[row+j]-launched);
        mixing[j] += b.seed[j]*(field[j]-seeded);
      }
      for (let q=0;q<n;q++) residual[q*nv+first+1+s] = mixing[q];
    });
    // Drops may stall where settling opposes the gas. Keep the gas turnover.
    const sprayFlush = this.sprayFlush = outgoing(nz,nr,z,r), turnover = outgoing(nz,nr,gas.z,gas.r);
    for (let i=0,q=0;i<nz;i++) for (let j=0;j<nr;j++,q++) {
      sprayFlush[q] += turnover[q];
      if (spread.z) {
        const face = q+i;
        sprayFlush[q] += spread.z[q+nr]+spread.z[q]+spread.r[face+1]+spread.r[face];
      }
    }
    return reaction;
  }

  /** Largest balance residual, each against the size of its balance. */
  norm(b,residual=this.residual) {
    const {nv} = this, {balance} = b.scales;
    let most = 0;
    for (let o=0;o<residual.length;o++) {
      const v = Math.abs(residual[o]/balance[o%nv]);
      if (!(v<=most)) most = v;  // keeps a NaN
    }
    return most;
  }

  // Newton's method

  /**
   * Step of the difference quotient for one unknown. The balances are linear
   * in the loading above FAINT, which spans many decades, so it takes a
   * larger step in proportion to itself.
   */
  increment(value,at,b,relative) {
    if (this.spray && at===this.first) return 1e-3*Math.max(Math.abs(value),FAINT);
    return relative*Math.max(Math.abs(value),b.scales.unknown[at]);
  }

  /**
   * Sparse derivative of all balances with respect to all unknowns, by
   * differences of the residual. Unknowns five cells apart are read by no
   * common balance, so 25 groups of cells cover them all. central takes
   * two-sided differences. lagged holds the loading in the mixing of drop
   * properties. Also returns the derivatives of the sums behind the outputs.
   */
  jacobian(x,b,{central=false,lagged=false}={}) {
    const {m,nv,cells:n} = this, {nz,nr} = m, size = n*nv, width = 2*REACH+1;
    const relative = STEP;
    this.evaluate(x,b);
    const base = this.residual.slice(), baseParts = this.parts.slice();
    const weights = lagged ? this.weight.slice() : null, options = {settle:false,weights};
    const sums = new Float64Array(SUMS*size);
    let rows = new Int32Array(64*size), columns = new Int32Array(64*size);
    let values = new Float64Array(64*size), count = 0;
    const trial = x.slice(), steps = new Float64Array(n);
    let low = null, lowParts = null;
    for (let a=0;a<width;a++) for (let c=0;c<width;c++) for (let at=0;at<nv;at++) {
      const probe = sign=>{
        for (let i=a;i<nz;i+=width) for (let j=c;j<nr;j+=width) {
          const q = i*nr+j, o = q*nv+at;
          steps[q] = this.increment(x[o],at,b,relative);
          trial[o] = x[o]+sign*steps[q];
        }
        this.evaluate(trial,b,options);
      };
      if (central) {
        probe(-1);
        low = this.residual.slice();
        lowParts = this.parts.slice();
      }
      probe(1);
      const high = this.residual, highParts = this.parts;
      for (let i=a;i<nz;i+=width) for (let j=c;j<nr;j+=width) {
        const q = i*nr+j, column = q*nv+at, h = central ? 2*steps[q] : steps[q];
        trial[column] = x[column];
        for (let u=Math.max(0,i-REACH);u<=Math.min(nz-1,i+REACH);u++)
          for (let w=Math.max(0,j-REACH);w<=Math.min(nr-1,j+REACH);w++) {
            const other = u*nr+w;
            for (let s=0,o=other*nv;s<nv;s++,o++) {
              const slope = (high[o]-(central ? low[o] : base[o]))/h;
              if (slope===0) continue;
              if (!Number.isFinite(slope)) throw Error("Non-finite derivative of the steady balances.");
              if (count===values.length) {
                const grow = old=>{
                  const longer = new old.constructor(2*old.length);
                  longer.set(old);
                  return longer;
                };
                rows = grow(rows);
                columns = grow(columns);
                values = grow(values);
              }
              rows[count] = o;
              columns[count] = column;
              values[count++] = slope;
            }
            for (let s=0,o=other*SUMS;s<SUMS;s++,o++)
              sums[s*size+column] += (highParts[o]-(central ? lowParts[o] : baseParts[o]))/h;
          }
      }
    }
    // Restore the fields of the state itself, which results read later.
    this.evaluate(x,b);
    return {
      size,sums,count,
      rows:rows.subarray(0,count),columns:columns.subarray(0,count),values:values.subarray(0,count)
    };
  }

  /** Bands that hold every derivative, with the unknowns in cell order. */
  get bandwidth() {
    return (REACH*this.m.nr+REACH)*this.nv+this.nv-1;
  }

  /** Bands without the pressures two rows away, the only unknowns read from there. */
  get compactBandwidth() {
    return (this.m.nr+REACH)*this.nv+this.nv-1;
  }

  /** Bytes of the factors that precondition the linear solves. */
  get storage() {
    return BandLU.bytes(this.cells*this.nv,this.compactBandwidth,this.compactBandwidth);
  }

  /**
   * Factors of the scaled Jacobian, plus inertia on its diagonal if given.
   * compact keeps the narrower bands, with what lies outside moved inwards.
   */
  factor(jacobian,b,inertia=null,compact=false) {
    const {nv} = this, {unknown,balance} = b.scales, {size,rows,columns,values,count} = jacobian;
    const reach = compact ? this.compactBandwidth : this.bandwidth, shift = this.m.nr*nv;
    const lu = new BandLU(size,reach,reach), {a,width,kl} = lu;
    for (let e=0;e<count;e++) {
      const row = rows[e];
      let column = columns[e];
      if (column-row>reach) column -= shift;
      else if (row-column>reach) column += shift;
      a[row*width+column-row+kl] += values[e]*unknown[column%nv]/balance[row%nv];
    }
    if (inertia) for (let o=0;o<size;o++)
      a[o*width+kl] += inertia[o]*unknown[o%nv]/balance[o%nv];
    return lu.factor();
  }

  /**
   * Solve the scaled system of a Jacobian, with inertia on its diagonal if
   * given, for the scaled right-hand side, or the transposed system.
   *
   * Factoring is what costs: as much as a hundred and more solves with
   * existing factors. Two measures keep it rare and cheap. The factors of an
   * earlier Jacobian precondition GMRES while that converges within KRYLOV
   * iterations. And new factors leave out the pressures two rows away, the
   * only entries that far from the diagonal, by adding each to the pressure
   * one row nearer. That halves the bands, and GMRES makes up the difference.
   */
  linear(jacobian,b,inertia,rhs,{transposed=false,tolerance=1e-9}={}) {
    const {nv} = this, {unknown,balance} = b.scales, {size,rows,columns,values,count} = jacobian;
    const from = transposed ? rows : columns, to = transposed ? columns : rows;
    const before = transposed ? balance : unknown, after = transposed ? unknown : balance;
    const apply = v=>{
      const scaled = v.map((value,o)=>value*(transposed ? 1/before[o%nv] : before[o%nv]));
      const out = inertia ? scaled.map((value,o)=>value*inertia[o]) : new Float64Array(size);
      for (let e=0;e<count;e++) out[to[e]] += values[e]*scaled[from[e]];
      for (let o=0;o<size;o++) out[o] *= transposed ? after[o%nv] : 1/after[o%nv];
      return out;
    };
    const prepared = v=>this.factors.solve(v.slice(),transposed);
    if (this.factors) {
      const found = gmres(apply,prepared,rhs,tolerance,KRYLOV);
      if (found) {
        this.reused++;
        return found;
      }
    }
    this.factors = null;  // release the old factors before allocating new ones
    this.factors = this.factor(jacobian,b,inertia,true);
    this.factored++;
    const found = gmres(apply,prepared,rhs,tolerance,4*KRYLOV);
    if (found) return found;
    // The narrow factors did not do. Solve directly with those of the whole matrix.
    this.factors = null;
    this.factors = this.factor(jacobian,b,inertia);
    this.factored++;
    return prepared(rhs);
  }

  /**
   * Under-relax: cap the change of each unknown in each cell for one iteration.
   * Drop properties and turbulence respond stiffly and with kinks, so a full
   * Newton step can overshoot far outside their physical range. Amounts that
   * cannot be negative stop at zero.
   */
  relax(x,step,unknown) {
    const {nv,first} = this, cap = new Float64Array(nv).fill(Infinity);
    cap[4] = 0.25*unknown[4];
    cap[5] = 0.25*unknown[5];
    if (this.turbulent) cap[6] = cap[7] = 2;
    const floor = [4];
    if (this.spray) {
      cap[first+1] = 0.25*unknown[first+1];
      cap[first+2] = 0.25*unknown[first+2];
      for (let s=first+3;s<nv;s++) cap[s] = unknown[s];
      floor.push(first,first+1);
    }
    for (let o=0;o<step.length;o++) {
      const at = o%nv;
      step[o] = Math.max(Math.min(step[o],cap[at]),-cap[at]);
      if (floor.includes(at)) step[o] = Math.max(step[o],-x[o]);
    }
    return step;
  }

  /**
   * Pseudo-transient Newton iteration from start to the steady state.
   *
   * Each iteration is one implicit step of all balances together, with a
   * local time step of cfl cell flushing times. A step is kept if it solves
   * that implicit step better than standing still, and cfl then grows. Large
   * cfl gives plain Newton steps. start is a state, a transient Dryer to
   * continue from, or null for the impulsive start. Yields after each
   * iteration, with the state so far in x, iterations, residualNorm and cfl.
   */
  *iterate({start=null,tolerance=1e-9,limit=400,cfl=1,exact=1e-3,patience=0}={}) {
    const {nv} = this, b = this.b = this.boundary(), {unknown,balance} = b.scales;
    let x = ArrayBuffer.isView(start) ? start.slice() : this.start(start);
    const size = x.length;
    this.evaluate(x,b);
    let norm = this.norm(b);
    if (!(norm<Infinity)) throw Error("The starting state has non-finite balances.");
    this.factors = null;
    const history = [];
    for (let iteration=0;iteration<=limit;iteration++) {
      Object.assign(this,{x,iterations:iteration,residualNorm:norm,cfl});
      yield this;
      if (norm<tolerance) return;
      history.push(norm);
      // Give up early if the last iterations did not halve the best residual.
      if (patience && history.length>patience
          && Math.min(...history.slice(-patience))>0.5*Math.min(...history.slice(0,-patience)))
        throw Error(`The steady iteration stopped improving at ${norm.toExponential(1)}.`);
      if (iteration===limit)
        throw Error(`No steady state after ${limit} iterations (residual ${norm.toExponential(2)}). `+
          "The flow may be unsteady. Try k-epsilon or a transient start.");
      // Start with the loading held in the mixing of drop properties,
      // and finish with the full derivative for quadratic convergence.
      const jacobian = this.jacobian(x,b,{lagged:this.spray && norm>exact});
      const old = this.residual.slice(), weights = this.flush.slice();
      let before = 0;
      for (let o=0;o<size;o++) before += (old[o]/balance[o%nv])**2;
      let step, quality, fresh;
      while (true) {
        if (cfl<1e-8)
          throw Error(`The steady iteration stalled at residual ${norm.toExponential(1)}. The flow `+
            "may be unsteady. Try a coarser mesh or the transient solver.");
        const plain = cfl>1e9, inertia = plain ? null : weights.map(v=>v/cfl);
        quality = NaN;
        try {
          step = this.linear(jacobian,b,inertia,old.map((v,o)=>-v/balance[o%nv]));
          for (let o=0;o<size;o++) step[o] *= unknown[o%nv];
          this.relax(x,step,unknown);
          const trial = x.map((v,o)=>v+step[o]);
          this.evaluate(trial,b);
          fresh = this.norm(b);
          // Residual of the implicit pseudo-time step that was attempted.
          let left = 0;
          for (let o=0;o<size;o++)
            left += ((this.residual[o]+(inertia ? inertia[o]*step[o] : 0))/balance[o%nv])**2;
          quality = Math.sqrt(left/before);
          if (quality<0.9 || (plain && fresh<tolerance)) {
            x = trial;
            break;
          }
        } catch (e) {
          // A singular or non-finite step counts as rejected.
        }
        cfl = Math.min(cfl,1e9)/3;
      }
      norm = fresh;
      cfl *= quality<0.1 ? 3 : quality<0.5 ? 1.5 : 1;
    }
  }

  // Results

  /** Scalar results from the sums over cells that evaluate() leaves in parts. */
  outputs(b,totals=this.totals()) {
    const {m} = this, {nr} = m;
    const [gasOut,vapour,heat,net,back,force,wall,evaporation,solids,water,dropHeat,reverse] = totals;
    const air = gasOut-vapour, inlet = sum(b.inlet), top = sum(m.caps.subarray(0,nr));
    const out = {
      pressure:force/top,
      gas_in:inlet,
      gas_out:net,
      gas_backflow:-back,
      temperature:heat/(CA*air+CV*vapour),
      humidity:vapour/air,
      wall_heat:wall,
      evaporation,
      reverse_volume:reverse/sum(m.volume)
    };
    // Net discharge of dry air, water, solids, drops and energy.
    const inflowWater = sum(b.inlet.map((a,j)=>a*b.gas[0][j]));
    const inflow = [
      sum(b.rate),inflowWater,0,0,sum(b.inlet.map((a,j)=>a*b.gas[1][j]))+LATENT*inflowWater+wall
    ];
    const waterOut = vapour+back*b.reservoir[0];
    const outflow = [net-waterOut,waterOut,0,0,heat+back*b.reservoir[1]+LATENT*waterOut];
    if (this.spray) {
      const feed = sum(b.feed)+sum(b.seed);
      Object.assign(out,{
        feed:feed*(1+b.fresh[0]),
        powder_out:solids+water,
        recovery:solids/feed,
        moisture:water/solids,
        powder_temperature:dropHeat/(CS*solids+CL*water)
      });
      [[2,feed,solids],[1,feed*b.fresh[0],water],[4,feed*b.fresh[1],dropHeat]].forEach(([at,a,o])=>{
        inflow[at] += a;
        outflow[at] += o;
      });
      // Every drop holds the same solids, so the count follows the solids.
      inflow[3] = feed/b.grain;
      outflow[3] = solids/b.grain;
    }
    // Energy, losses and cost, as Steady._economics() in steady.py.
    const fed = this.spray ? b.feed.map((v,j)=>v+b.seed[j]) : b.rate.map(()=>0);
    Object.assign(out,economics(this.c.economics,
      [b.rate,b.inlet.map((a,j)=>a*b.gas[0][j]),b.inlet.map((a,j)=>a*b.gas[1][j])],
      [fed,fed.map(v=>this.spray ? v*b.fresh[0] : 0),fed.map(v=>this.spray ? v*b.fresh[1] : 0)],
      [net-waterOut,waterOut,heat+back*b.reservoir[1]],
      this.spray ? [solids,water,dropHeat] : [0,0,0],wall));
    out.balance = inflow.map((a,at)=>a ? (a-outflow[at])/(Math.abs(a)+1e-300) : 0);
    return out;
  }

  /** The sums over cells behind the outputs, for the state last evaluated. */
  totals() {
    const {parts,cells:n} = this, totals = new Float64Array(SUMS);
    for (let q=0,o=0;q<n;q++) for (let s=0;s<SUMS;s++,o++) totals[s] += parts[o];
    return totals;
  }

  /** Cell fields under the names used by Dryer.fields(), for the state last evaluated. */
  fields() {
    const {g,cells:n} = this, list = fn=>Array.from({length:n},(_,q)=>fn(q));
    const fields = {
      temperature:Array.from(this.gasTemp),
      density:Array.from(this.rho),
      viscosity:Array.from(this.mu),
      humidity:Array.from(this.humidity),
      pressure:Array.from(this.pressure),
      gas_z:Array.from(this.uz),
      gas_r:Array.from(this.ur),
      gas_theta:list(q=>this.angular[q]/g.r[q])
    };
    if (this.spray) {
      const [vz,spin,vr] = this.velocity, at = this.first;
      Object.assign(fields,{
        concentration:list(q=>this.x[q*this.nv+at]*(1+this.moisture[q])),
        particle_temp:Array.from(this.dropTemp),
        diameter:list(q=>this.diameter[q]*1e6),
        moisture:Array.from(this.moisture),
        particle_z:Array.from(vz),
        particle_r:Array.from(vr),
        particle_theta:list(q=>spin[q]/g.r[q])
      });
    }
    if (this.turbulent) Object.assign(fields,{
      k:Array.from(this.k),epsilon:Array.from(this.epsilon),eddy_viscosity:Array.from(this.nut)
    });
    return fields;
  }

  /** One record in the layout of Dryer.frames(), with the iteration as its time. */
  frame() {
    const {m,nv,first,cells:n,b} = this, {nr} = m;
    this.evaluate(this.x,b);
    const {balance,...record} = this.outputs(b);
    let continuity = 0;
    for (let q=0;q<n;q++) continuity = Math.max(continuity,Math.abs(this.residual[q*nv+3]));
    // Share of the drops leaving through each outlet ring, binned by moisture.
    const outlet = new OutletMoisture(atomizer(this.c).solids);
    if (this.spray) {
      const solids = Float64Array.from({length:nr},(_,j)=>this.sprayZ[n+j]*this.x[(n-nr+j)*nv+first]);
      outlet.add([solids,solids.map((v,j)=>v*this.moisture[n-nr+j]),solids.map(v=>v/b.grain)]);
    }
    const histogram = outlet.report();
    if (histogram.cumulative_mean!=null) histogram.cumulative_mean = record.moisture;
    return {
      feed:0,powder_out:0,recovery:null,moisture:null,wall_energy:null,
      ...record,
      time:this.iterations,
      step:this.iterations,
      residual:this.residualNorm,
      continuity:continuity/sum(b.inlet),
      peak_courant:0,
      peak_spray_courant:0,
      outlet_moisture:histogram,
      errors:Object.fromEntries(BALANCES.map((name,at)=>[name,Math.abs(balance[at])])),
      fields:this.fields(),tracks:[],path:[],trajectories:[]
    };
  }

  /**
   * Derivatives of the named outputs with respect to every input, by the
   * adjoint method, and the weight of every balance in each output.
   *
   * One Jacobian and its factors serve all outputs. Each output then takes
   * one transposed solve. influence[output][unknown] is the change of the
   * output per unit source added to that balance of each cell: a balance is
   * outflow less sources, so a source enters with weight one.
   *
   * With tangents, each input also takes one forward solve for the change of
   * every cell field, as Steady.tangents() in steady.py.
   */
  sensitivities(outputs,{tangents:wanted=false}={}) {
    const {nv,x,b} = this, {unknown,balance} = b.scales;
    const jacobian = this.jacobian(x,b,{central:true}), {size,sums} = jacobian;
    const totals = this.totals(), values = this.outputs(b,totals);
    // Each output is a function of the sums. Its slope in each follows by differences.
    const sizes = Array.from(totals,(_,s)=>{
      let most = 0;
      for (let o=s*size;o<(s+1)*size;o++) most = Math.max(most,Math.abs(sums[o]*unknown[o%nv]));
      return Math.max(Math.abs(totals[s]),most);
    });
    const slopes = Object.fromEntries(outputs.map(name=>[name,new Float64Array(SUMS)]));
    for (let s=0;s<SUMS;s++) {
      const h = 1e-5*sizes[s];
      if (!h) continue;
      const side = sign=>{
        const moved = totals.slice();
        moved[s] += sign*h;
        return this.outputs(b,moved);
      };
      const high = side(1), low = side(-1);
      for (const name of outputs) slopes[name][s] = (high[name]-low[name])/(2*h);
    }
    // Solve the transposed system for the weight of each balance.
    const adjoints = {};
    for (const name of outputs) {
      const weight = new Float64Array(size);
      for (let s=0;s<SUMS;s++) {
        const slope = slopes[name][s];
        if (slope) for (let o=0,at=s*size;o<size;o++,at++) weight[o] += slope*sums[at];
      }
      for (let o=0;o<size;o++) weight[o] *= unknown[o%nv];
      const solved = this.linear(jacobian,b,null,weight,{transposed:true,tolerance:1e-12});
      adjoints[name] = solved.map((v,o)=>v/balance[o%nv]);
    }
    // The inputs move the balances and the outputs at a fixed state.
    const gradients = Object.fromEntries(outputs.map(name=>[name,{}]));
    const tangents = {};
    for (const [input,value] of Object.entries(this.inputs)) {
      const h = 1e-6*Math.max(Math.abs(value),0.01);
      const at = sign=>this.boundary({...this.inputs,[input]:value+sign*h},b.scales);
      const side = sign=>{
        const moved = at(sign);
        const residual = this.evaluate(x,moved,{settle:false}).slice();
        return [residual,this.outputs(moved)];
      };
      const [high,above] = side(1), [low,below] = side(-1);
      for (const name of outputs) {
        let implicit = 0;
        const weight = adjoints[name];
        for (let o=0;o<size;o++) implicit += weight[o]*(high[o]-low[o]);
        gradients[name][input] = (above[name]-below[name]-implicit)/(2*h);
      }
      if (!wanted) continue;
      const rhs = Float64Array.from(high,(v,o)=>-(v-low[o])/(2*h)/balance[o%nv]);
      const dx = this.linear(jacobian,b,null,rhs).map((v,o)=>v*unknown[o%nv]);
      const fields = sign=>{
        const moved = x.map((v,o)=>v+sign*h*dx[o]);
        this.evaluate(moved,at(sign),{settle:false});
        // The loading is read from the state itself.
        this.x = moved;
        const found = this.fields();
        this.x = x;
        return found;
      };
      const up = fields(1), down = fields(-1);
      tangents[input] = Object.fromEntries(Object.entries(up).map(([key,values])=>
        [key,values.map((v,q)=>(v-down[key][q])/(2*h))]));
    }
    this.evaluate(x,b);
    const influence = {};
    for (const name of outputs) influence[name] = Object.fromEntries(this.names.map((unknown,at)=>
      [unknown,Float64Array.from({length:this.cells},(_,q)=>adjoints[name][q*nv+at])]));
    return {values,gradients,influence,tangents};
  }
}
