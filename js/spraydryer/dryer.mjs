// Two-way coupled spray and gas, ported from model.py, physics.py and tracers.py.
import {economics} from "./economics.mjs";
import {atomizer,gasInlets,readCase,sprayInner,stepCount} from "./case.mjs";
import {buildMesh,gridJson,searchSorted,sum} from "./mesh.mjs";
import {Flow,GRAVITY,PRESSURE,density,viscosity} from "./flow.mjs";
import {divergence,outgoing,transport} from "./transport.mjs";

export const RHO_SOLID = 1450, RHO_WATER = 1000;
export const CA = 1005, CV = 1860, CS = 1500, CL = 4180;
export const LATENT = 2.5e6;
const PRANDTL = 0.7, SCHMIDT = 0.6;
// Bracket floor (°C), root-finding steps and tolerance (K) for the drop temperature.
export const COLDEST = -30, ITERATIONS = 64, TOLERANCE = 1e-9;
export const BALANCES = ["air","water","solids","number","energy"];

/** Zero for unpopulated cells. */
const ratio = (a,b)=>b>0 ? a/Math.max(b,1e-100) : 0;
const clamp = (v,lo,hi)=>Math.min(Math.max(v,lo),hi);
/** Drops shrink with their water until moisture falls to shell. Then the diameter stays. */
const dropDiameter = (solid,liquid,number,shell=0)=>
  Math.cbrt(6/Math.PI*ratio(solid/RHO_SOLID+Math.max(liquid,shell*solid)/RHO_WATER,number));
/** Moisture at which the outer diameter locks. Never above the feed moisture. */
const shellMoisture = nozzle=>Math.min(nozzle.critical_moisture,(1-nozzle.solids)/nozzle.solids);
/** Drag over Stokes drag, Cd Re / 24. Schiller–Naumann, then Newton above Re = 1000. */
export const dragFactor = re=>re>1000 ? 0.424/24*re : 1+re**(2/3)/6;

/** Saturation pressure of water (Pa), Antoine. */
const vapourPressure = t=>133.322*10**(8.07131-1730.63/(233.426+t));

/** Vapour per dry air over water at 1 atm. Capped just below boiling. */
export function saturationHumidity(t) {
  const vapour = Math.min(vapourPressure(t),0.999*PRESSURE);
  return 0.622*vapour/(PRESSURE-vapour);
}

/** Bound water (kg/kg dry solids) in equilibrium with the gas, GAB isotherm. */
export function equilibriumMoisture(t,humidity,nozzle) {
  const {monolayer_moisture:monolayer,gab_c:c,gab_k:k} = nozzle;
  const vapour = PRESSURE*humidity/(0.622+humidity);
  const activity = k*Math.min(vapour/vapourPressure(t),1);
  return monolayer*c*activity/((1-activity)*(1-activity+c*activity));
}

/** Water above equilibrium, and between critical and equilibrium moisture (kg). */
function bound(gasTemp,humidity,solid,liquid,nozzle) {
  const critical = nozzle.critical_moisture;
  const equilibrium = Math.min(equilibriumMoisture(gasTemp,humidity,nozzle),critical);
  return [Math.max(liquid-equilibrium*solid,0),(critical-equilibrium)*solid];
}

/** Heat (W/K) and vapour (kg/s) conductances. Ranz–Marshall with film properties. */
export function transfer(d,number,speed,rho,gasTemp,dropTemp) {
  const film = (2*dropTemp+gasTemp)/3, mu = viscosity(film);
  const root = Math.sqrt(rho*(gasTemp+273.15)/(film+273.15)*speed*d/mu);
  const shape = Math.PI*d*number*mu;
  return [
    (2+0.6*PRANDTL**(1/3)*root)*shape*CA/PRANDTL,
    (2+0.6*SCHMIDT**(1/3)*root)*shape/SCHMIDT
  ];
}

/**
 * Bracketed root of a decreasing residual. Chandrupatla's method: inverse
 * quadratic steps where they are safe, bisection otherwise.
 */
export function root(residual,x1,x2) {
  let f1 = residual(x1), f2 = residual(x2), step = 0.5;
  for (let i=0;i<ITERATIONS && Math.abs(x2-x1)>TOLERANCE && f1!==0;i++) {
    const x = x1+step*(x2-x1), f = residual(x);
    let x3 = x2, f3 = f2;
    if ((f<0)===(f1<0)) [x3,f3] = [x1,f1];
    else [x2,f2] = [x1,f1];
    [x1,f1] = [x,f];
    const xi = (x1-x2)/(x3-x2), phi = (f1-f2)/(f3-f2);
    const safe = 1-Math.sqrt(1-xi)<phi && phi<Math.sqrt(xi);
    const limit = Math.min(0.1*TOLERANCE/Math.abs(x2-x1),0.5);
    step = safe ? f1/(f1-f2)*f3/(f3-f2)-(x3-x1)/(x2-x1)*f1/(f3-f1)*f2/(f2-f3) : 0.5;
    step = Math.max(Math.min(step,1-limit),limit);
  }
  return Math.abs(f1)<Math.abs(f2) ? x1 : x2;
}

/** Bird correction: the leaving vapour thickens the thermal boundary layer. */
function blown(g,e) {
  const phi = Math.min(ratio(CV*e,g),50);
  return g*(phi>0 ? phi/Math.expm1(phi) : 1);
}

/**
 * Backward Euler step of the coupled drop heat and water balance. See dry()
 * in physics.py. Returns heat to the drops, evaporated mass and the vapour
 * temperature.
 */
function dryDrops(gasTemp,humidity,invAir,invCg,hp,cp,wet,span,g,k) {
  const dropTemp = ratio(hp,cp);
  const lo = Math.min(dropTemp,gasTemp,COLDEST), hi = Math.max(dropTemp,gasTemp);
  let a, slope, q, e;
  // Evaporation from a wet surface at t, and its slope in the humidity.
  const unhindered = t=>{
    const excess = Math.max(saturationHumidity(t)-humidity,0);
    // Stefan flow: ln(1 + B) with B = (Ys - Y) / (1 - Ys) in mass fractions.
    a = k*Math.log1p(excess/(1+humidity));
    slope = ratio(a,excess);
  };
  // Characteristic drying curve. Below critical moisture the rate is the
  // wet-bulb rate of the gas, scaled linearly with the end-of-step moisture.
  // Skip its root find where even all the heat the gas can supply, over at
  // least 1.8 MJ/kg of latent heat, leaves the drops above critical moisture.
  let falling = wet;
  if (wet>0 && wet<span+g*(gasTemp-lo)/1.8e6) {
    unhindered(root(t=>{
      unhindered(t);
      return blown(g,a)*(gasTemp-t)-a*(LATENT+(CV-CL)*t);
    },lo,gasTemp));
    const steady = a;
    if (wet<span+steady) falling = steady*ratio(wet,span+steady);
  }
  const rates = t=>{
    unhindered(t);
    // The gas humidity at the end of the step limits the driving force.
    e = Math.min(a/(1+slope*invAir),falling);
    const heat = blown(g,e);
    q = heat*(gasTemp-t)/(1+(CV*e+heat)*invCg);
  };
  // With the drying curve in control the heat balance is linear in the
  // end temperature of the drops.
  const heat = blown(g,falling), share = heat/(1+(CV*falling+heat)*invCg);
  let t = ratio(hp+share*gasTemp-falling*LATENT,share+cp+(CV-CL)*falling);
  const inside = clamp(t,lo,hi);
  rates(inside);
  // Elsewhere the surface is wet, and a bracketed root find gives the temperature.
  if (e<falling || inside!==t) {
    t = root(x=>{
      rates(x);
      return hp+q-e*(LATENT+CV*x)-(cp-CL*e)*x;
    },lo,hi);
    rates(t);
  }
  return [q,e,t];
}

/** Launch in the meridional plane with a prescribed axial speed. */
function launchRadial(nozzle,inner,x) {
  const slope = angle=>Math.tan(angle*Math.PI/180);
  if (nozzle.inner_angle===null) return nozzle.speed*slope(nozzle.angle)*x/nozzle.spray;
  const start = slope(nozzle.inner_angle), fraction = (x-inner)/(nozzle.spray-inner);
  return nozzle.speed*(start+fraction*(slope(nozzle.angle)-start));
}

function totals(gas,p) {
  const [dry,vapour,h] = gas.map(sum), [solid,liquid,n,hp] = p.slice(0,4).map(sum);
  return [dry,vapour+liquid,solid,n,h+hp+LATENT*vapour];
}

/** Count particles crossing each outlet ring at its dry-basis mean moisture. */
export class OutletMoisture {
  constructor(solids) {
    // Bin zero holds completely dry particles. The others cover (0, feed].
    this.width = (1-solids)/solids/512;
    this.limits = Float64Array.from({length:512},(_,i)=>i*this.width);
    this.current = new Float64Array(513);
    this.cumulative = new Float64Array(513);
    this.solid = this.water = 0;
  }

  add([solid,water,count]) {
    this.current.fill(0);
    for (let j=0;j<solid.length;j++) {
      const bin = searchSorted(this.limits,ratio(water[j],solid[j]));
      this.current[bin] += count[j];
      this.cumulative[bin] += count[j];
    }
    this.solid += sum(solid);
    this.water += sum(water);
  }

  report() {
    return {
      bin_width:this.width,
      step_counts:Array.from(this.current),
      cumulative_counts:Array.from(this.cumulative),
      cumulative_mean:this.solid>1e-12 ? this.water/this.solid : null
    };
  }
}

/** A diagnostic drop that follows the flow without affecting it. */
class Ray {
  constructor(x,nozzle,radius,inner,mass) {
    this.x = x;
    this.z = nozzle.depth;
    this.radius = x*radius;
    this.azimuth = 0;
    this.vz = nozzle.speed;
    this.vr = launchRadial(nozzle,inner,x);
    this.vt = 0;
    this.solid = mass*nozzle.solids;
    this.water = mass*(1-nozzle.solids);
    this.heat = this.capacity*nozzle.feed_temp;
    this.diameter = nozzle.diameter*1e-6;
    this.age = 0;
    this.nozzle = nozzle;
    this.shell = shellMoisture(nozzle);
    this.previous = null;
  }

  get capacity() {
    return CS*this.solid+CL*this.water;
  }

  /** Index of the gas cell around the drop. */
  cell(dryer) {
    const {m} = dryer;
    const row = Math.min(searchSorted(m.z,this.z,true)-1,m.nz-1);
    let ring = clamp(searchSorted(m.x,this.x)-1,0,m.nr-1);
    if (dryer.steps===dryer.c.trajectory_step)
      ring = clamp(ring,m.nozzleRings[0],m.nozzleRings[1]-1);
    return row*m.nr+ring;
  }

  advance(dryer,dt) {
    const {m,flow:f,gas} = dryer, bottom = m.z[m.nz];
    if (this.z>=bottom) return;
    const k = this.cell(dryer);

    // Integrate drag and gravity in the local Cartesian frame. The drag
    // coefficient is frozen at the slip at the start of the step.
    const onAxis = this.radius===0;
    const ur = onAxis ? 0 : f.ur[k], ut = onAxis ? 0 : f.angular[k]/f.r[k];
    const gz = this.vz-f.uz[k], sr = this.vr-ur, st = this.vt-ut;
    const speed = Math.sqrt(gz*gz+sr*sr+st*st);
    const response = (this.solid+this.water)/(3*Math.PI*f.mu[k]*this.diameter)
      /dragFactor(dryer.rho[k]*speed*this.diameter/f.mu[k]);
    const uz = f.uz[k]+GRAVITY*response, sz = this.vz-uz;
    // Clip the last residence interval to the outlet crossing, using
    // the same analytic trajectory as the velocity update.
    const left = bottom-this.z;
    const travel = t=>t*uz-response*Math.expm1(-t/response)*sz;
    const exiting = travel(dt)>=left;
    let elapsed = dt;
    if (exiting) {
      let lo = 0;
      for (let i=0;i<24;i++) {
        const mid = (lo+elapsed)/2;
        if (travel(mid)<left) lo = mid;
        else elapsed = mid;
      }
    }
    this.dry(gas[0][k],gas[1][k],gas[2][k],elapsed,speed,dryer.rho[k]);
    const decay = -Math.expm1(-elapsed/response), slide = response*decay;
    const vr = this.vr-decay*sr, vt = this.vt-decay*st;
    this.vz -= decay*sz;

    // Rotate back to the cylindrical basis after tangential travel.
    const a = this.radius+elapsed*ur+slide*sr, ds = elapsed*ut+slide*st;
    const radius = Math.hypot(a,ds), divisor = Math.max(radius,1e-15);
    if (radius>0) this.azimuth += Math.atan2(ds,a);
    this.vr = (a*vr+ds*vt)/divisor;
    this.vt = (a*vt-ds*vr)/divisor;
    this.z = exiting ? bottom : clamp(this.z+elapsed*uz+slide*sz,0,bottom);
    const i = clamp(searchSorted(m.z,this.z)-1,0,m.nz-1);
    const t = (this.z-m.z[i])/(m.z[i+1]-m.z[i]);
    const wall = m.radius[i]+t*(m.radius[i+1]-m.radius[i]);
    this.radius = Math.min(radius,wall);
    this.x = this.radius/wall;
  }

  /** Passive limit of the drop heat and water balance in a fixed gas. */
  dry(air,vapour,h,dt,speed,rho) {
    const cp = this.capacity, gasTemp = h/(CA*air+CV*vapour);
    const [heat,mass] = transfer(this.diameter,1,speed,rho,gasTemp,this.heat/cp);
    const [wet,span] = bound(gasTemp,vapour/air,this.solid,this.water,this.nozzle);
    const [q,water,t] = dryDrops(gasTemp,vapour/air,0,0,this.heat,cp,wet,span,dt*heat,dt*mass);
    this.heat += q-water*(LATENT+CV*t);
    this.water -= water;
    this.diameter = dropDiameter(this.solid,this.water,1,this.shell);
    this.age += dt;
  }

  /** Rates are averaged between saved samples. Null if nothing changed. */
  sample(dryer) {
    const k = this.cell(dryer), [air,vapour,h] = dryer.gas.map(a=>a[k]);
    const gasTemp = h/(CA*air+CV*vapour), humidity = vapour/air;
    const activity = Math.min(PRESSURE*humidity/(0.622+humidity)/vapourPressure(gasTemp),1);
    const equilibrium = Math.min(
      equilibriumMoisture(gasTemp,humidity,this.nozzle),this.nozzle.critical_moisture);
    const old = this.previous, {age,water,solid,radius,azimuth} = this;
    if (old && old.age===age) return null;
    const rate = old ? (old.water-water)/(age-old.age) : 0;
    return this.previous = {
      age,radius,azimuth,
      x:radius*Math.cos(azimuth),
      y:radius*Math.sin(azimuth),
      tangential_speed:this.vt,
      z:this.z,
      speed:Math.sqrt(this.vz**2+this.vr**2+this.vt**2),
      temperature:this.heat/this.capacity,
      gas_temperature:gasTemp,
      activity,
      equilibrium,
      diameter:this.diameter*1e6,
      water,
      moisture:water/solid,
      evaporation:rate,
      drying_rate:rate/solid
    };
  }
}

export class Dryer {
  constructor(m,c) {
    this.m = m;
    this.c = c;
    const {nr} = m, n = m.volume.length;
    const flow = this.flow = new Flow(m,c);
    this.wallHeat = this.wallEnergy = 0;
    // Gas: dry air, vapour, sensible enthalpy. Initially full of inlet gas.
    const inlet = [0,1,2].map(()=>new Float64Array(nr));
    this.inletRates = {};
    for (const p of gasInlets(c)) {
      const [start,stop] = m.inletRings.get(p.name);
      inlet[0].fill(1,start,stop);
      inlet[1].fill(p.humidity,start,stop);
      inlet[2].fill((CA+CV*p.humidity)*p.air_temp,start,stop);
      this.inletRates[p.name] = p.air*(1+p.humidity);
    }
    // Each column starts full of its own inlet gas at ambient pressure.
    const perMass = inlet.map(a=>a.map((v,j)=>v/(inlet[0][j]+inlet[1][j])));
    this.gas = perMass.map(a=>flow.mass.map((v,k)=>v*a[k%nr]));
    this.rho = flow.rho.slice();
    this.gasIn = inlet.map(a=>a.map((v,j)=>v*flow.rate[j]));
    // If flow enters through the pressure boundary, draw from a reservoir
    // with the mass-weighted inlet composition and specific enthalpy.
    this.reservoir = this.gasIn.map(a=>sum(a)/sum(flow.inlet));

    // Spray: solids, liquid, count, sensible enthalpy, axial momentum,
    // angular momentum and physical radial momentum.
    this.p = Array.from({length:7},()=>new Float64Array(n));
    this.feed = Array.from({length:7},()=>new Float64Array(nr));
    const nozzle = this.nozzle = atomizer(c), inner = sprayInner(c), s = nozzle.solids;
    const specificVolume = s/RHO_SOLID+(1-s)/RHO_WATER;
    const count = 6*specificVolume/(Math.PI*(nozzle.diameter*1e-6)**3);
    const props = [s,1-s,count,(CS*s+CL*(1-s))*nozzle.feed_temp,nozzle.speed,0];
    const area = sum(m.nozzleAreas);
    for (let j=m.nozzleRings[0];j<m.nozzleRings[1];j++) {
      let x = clamp(m.centers[j],inner,nozzle.spray);
      if (!c.fit_nozzle) {
        // Radial speed varies linearly across the annulus. Its exact
        // area average is its value at the wetted portion's mean radius.
        const a = clamp(m.x[j],inner,nozzle.spray), b = clamp(m.x[j+1],inner,nozzle.spray);
        x = (2/3)*(a*a+a*b+b*b)/(a+b);
      }
      const rate = nozzle.feed*m.nozzleAreas[j]/area;
      [...props,launchRadial(nozzle,inner,x)].forEach((v,f)=>{ this.feed[f][j] = v*rate; });
    }

    this.inflow = totals(this.gasIn,this.feed);
    this.inventory = totals(this.gas,this.p);
    this.error = [0,0,0,0,0];
    this.recovered = this.evaporated = this.time = this.evapRate = this.steps = 0;
    this.peakCourant = this.peakSprayCourant = 0;
    this.backflow = this.outletBackflow();
    this.out = perMass.map((a,f)=>{
      let total = -this.backflow[f];
      for (let j=0;j<nr;j++) total += Math.max(flow.z[n+j],0)*a[j];
      return total;
    });
    this.powder = new Float64Array(7);
    this.outletMoisture = new OutletMoisture(s);
    this.shell = shellMoisture(nozzle);
    this.feedInertia = (nozzle.diameter*1e-6)**2/(18*specificVolume);
    // Representative tracks in fractional radius and physical depth.
    const radii = nozzle.feed ? [inner,(inner+nozzle.spray)/2,nozzle.spray] : [];
    this.rays = radii.map(x=>new Ray(x,nozzle,m.radius[m.nozzleRow],inner,1/count));
  }

  outletBackflow() {
    let entering = 0;
    for (const v of this.flow.z.subarray(this.m.volume.length)) entering -= Math.min(v,0);
    return this.reservoir.map(v=>entering*v);
  }

  responseTime() {
    const [solid,liquid,n] = this.p, mu = this.flow.mu, out = new Float64Array(mu.length);
    for (let k=0;k<out.length;k++) {
      const d = dropDiameter(solid[k],liquid[k],n[k],this.shell);
      const inertia = ratio(solid[k]+liquid[k],3*Math.PI*d*n[k]);
      // Extrapolate fresh-drop properties into empty cells at the spray front.
      out[k] = (inertia>0 ? inertia : this.feedInertia)/mu[k];
    }
    return out;
  }

  dropDiffusivity() {
    if (!this.c.drop_diffusion || !this.flow.turb) return new Float64Array(this.m.volume.length);
    return this.flow.turb.dropDiffusivity(this.responseTime(),this.c.particle_schmidt);
  }

  transport(dt) {
    const {flow:f,m,p} = this, {nz,nr,volume} = m, n = nz*nr, {turb} = f;
    // The gas moves with the face mass fluxes. Each cell ends the step
    // with the mass that fits it at ambient pressure.
    const turnover = outgoing(nz,nr,f.z,f.radial), capacity = divergence(nz,nr,f.z,f.radial);
    for (let k=0;k<n;k++) {
      capacity[k] = this.gas[0][k]+this.gas[1][k]-dt*capacity[k];
      this.peakCourant = Math.max(this.peakCourant,dt*turnover[k]/capacity[k]);
    }
    let exhaust, powder = this.feed;
    [this.gas,exhaust] = transport(nz,nr,this.gas,capacity,dt,f.z,f.radial,{
      source:this.gasIn,backflow:this.reservoir,
      diffusion:turb ? f.g.diffusion(turb.nut.map((v,k)=>f.rho[k]*v/0.85)) : undefined
    });
    this.backflow = this.outletBackflow();
    if (!this.nozzle.feed) return [exhaust,powder];

    // Include the incoming momentum when predicting the face flux.
    // Otherwise a fresh spray follows the gas on its first transport step.
    for (let c=0;c<7;c++) for (let j=0;j<nr;j++) p[c][m.nozzleRow*nr+j] += dt*this.feed[c][j];
    // Interpolate slip onto the same projected faces. Empty cells use
    // zero slip. The top and walls are impermeable to dispersed material.
    const slipZ = new Float64Array(n), slipR = new Float64Array(n);
    for (let k=0;k<n;k++) if (p[0][k]>0) {
      const mass = p[0][k]+p[1][k];
      slipZ[k] = ratio(p[4][k],mass)-f.uz[k];
      slipR[k] = ratio(p[6][k],mass)-f.ur[k];
    }
    const {z,r} = f.g.flux(slipZ,slipR);
    const gasFlow = f.volumeFlux();
    for (let k=nr;k<z.length;k++) z[k] += gasFlow.z[k];
    for (let k=n;k<z.length;k++) z[k] = Math.max(z[k],0);
    for (let k=0;k<r.length;k++) r[k] += gasFlow.r[k];
    // Ignore the tiny implicit-transport tail for the diagnostic only.
    // Match the viewer's particle loading threshold (kg/m³).
    const leaving = outgoing(nz,nr,z,r);
    for (let k=0;k<n;k++) if (p[0][k]+p[1][k]>1e-10*volume[k])
      this.peakSprayCourant = Math.max(this.peakSprayCourant,dt*leaving[k]/volume[k]);
    const diffusion = turb && this.c.drop_diffusion
      ? f.g.diffusion(this.dropDiffusivity()) : undefined;
    [this.p,powder] = transport(nz,nr,p,volume,dt,z,r,{diffusion});
    return [exhaust,powder];
  }

  /** Exact frozen-capacity wall update. Positive joules enter the gas. */
  exchangeWalls(dt) {
    const {m} = this, [dry,vapour,h] = this.gas;
    let total = 0;
    for (let i=0;i<m.nz;i++) {
      const {heat_transfer,ambient} = m.wallOf[i], k = i*m.nr+m.nr-1;
      if (!heat_transfer) continue;
      const capacity = CA*dry[k]+CV*vapour[k];
      const heat = (h[k]-capacity*ambient)*Math.expm1(-dt*heat_transfer*m.wallArea[i]/capacity);
      h[k] += heat;
      total += heat;
    }
    this.wallHeat = total/dt;
    this.wallEnergy += total;
    return total;
  }

  exchange(dt) {
    const {flow:f} = this, [dry,vapour,h] = this.gas;
    const [solid,liquid,number,hp,pz,pt,pr] = this.p, n = dry.length;
    const spraying = this.nozzle.feed>0;
    const vz = new Float64Array(n), vt = new Float64Array(n), vr = new Float64Array(n);
    const evaporated = new Float64Array(n), faster = new Float64Array(n).fill(1);
    const rho = this.rho = dry.map((v,k)=>(v+vapour[k])/this.m.volume[k]);
    // Local implicit heat exchange and evaporation.
    if (spraying) for (let k=0;k<n;k++) {
      const mass = solid[k]+liquid[k];
      if (!(mass>0)) continue;
      vz[k] = pz[k]/Math.max(mass,1e-100);
      vt[k] = pt[k]/Math.max(mass,1e-100);
      vr[k] = pr[k]/Math.max(mass,1e-100);
      const cg = CA*dry[k]+CV*vapour[k], cp = CS*solid[k]+CL*liquid[k];
      // Slip at the start of the step, before drag relaxes it. The
      // transfer and drag coefficients stay frozen over the step.
      const d = dropDiameter(solid[k],liquid[k],number[k],this.shell);
      const sz = vz[k]-f.uz[k], sr = vr[k]-f.ur[k], st = (vt[k]-f.angular[k])/f.r[k];
      const slip = Math.sqrt(sz*sz+sr*sr+st*st);
      faster[k] = dragFactor(rho[k]*slip*d/f.mu[k]);
      const [heat,vapourRate] = transfer(d,number[k],slip,rho[k],h[k]/cg,ratio(hp[k],cp));
      const [wet,span] = bound(h[k]/cg,vapour[k]/dry[k],solid[k],liquid[k],this.nozzle);
      const [q,water,t] = dryDrops(
        h[k]/cg,vapour[k]/dry[k],1/dry[k],1/cg,hp[k],cp,wet,span,dt*heat,dt*vapourRate
      );
      const carried = CV*water*t;
      hp[k] += q-water*LATENT-carried;
      h[k] += carried-q;
      vapour[k] += water;
      liquid[k] -= water;
      evaporated[k] = water;
    }
    const wallHeat = this.exchangeWalls(dt);
    for (let k=0;k<n;k++) f.mu[k] = viscosity(h[k]/(CA*dry[k]+CV*vapour[k]));
    if (!spraying) return [wallHeat,null];

    // Coupled Stokes relaxation for (u_z, u_r, r u_theta). Vapour joins at
    // the particle velocity. The remaining slip decays with both phases free.
    const tau = this.responseTime();
    const gasV = [f.uz,f.ur,f.angular], dropV = [vz,vr,vt], momentum = [pz,pr,pt];
    const reaction = [0,1,2].map(()=>new Float64Array(n));
    for (let k=0;k<n;k++) {
      const mass = solid[k]+liquid[k], gasMass = dry[k]+vapour[k];
      if (!(mass>0) && !(evaporated[k]>0)) {
        momentum[0][k] = momentum[1][k] = momentum[2][k] = 0;
        continue;
      }
      const loading = mass/gasMass, share = evaporated[k]/gasMass;
      const effective = Math.max(tau[k]/faster[k],1e-10)/(1+loading), decay = -Math.expm1(-dt/effective);
      const swirl = vt[k]*vt[k]/(f.r[k]*f.r[k]*f.r[k]);
      for (let c=0;c<3;c++) {
        const acceleration = c===0 ? GRAVITY : c===1 ? swirl : 0;
        const v = dropV[c][k], entrained = share*(v-gasV[c][k]);
        const slip = v-gasV[c][k]-entrained;
        const final = slip+(acceleration*effective-slip)*decay;
        const loss = (slip+dt*acceleration-final)/(1+loading);
        momentum[c][k] = mass*(v+dt*acceleration-loss);
        reaction[c][k] = entrained+loading*loss;
      }
    }
    this.evapRate = sum(evaporated)/dt;
    this.evaporated += this.evapRate*dt;
    if (this.steps>=this.c.trajectory_step) for (const ray of this.rays) ray.advance(this,dt);
    return [wallHeat,reaction];
  }

  step(dt) {
    const [exhaust,powder] = this.transport(dt);
    const [heat,reaction] = this.exchange(dt);
    // Gas that no longer fits its cell at ambient pressure leaves during
    // the next step. This is the thermal expansion of the flow.
    const [dry,vapour,h] = this.gas, {volume} = this.m;
    const mass = dry.map((v,k)=>v+vapour[k]);
    const excess = mass.map((v,k)=>
      (v-density(h[k]/(CA*dry[k]+CV*vapour[k]),vapour[k]/dry[k])*volume[k])/dt);
    this.flow.setGas(mass,excess);
    this.flow.step(dt,reaction);

    const now = totals(this.gas,this.p), outflow = totals(exhaust,powder);
    let valid = true;
    now.forEach((total,i)=>{
      const wall = i===4 ? heat : 0, old = this.inventory[i], incoming = dt*this.inflow[i];
      const residual = total-old-incoming+outflow[i]-wall;
      const scale = Math.max(Math.abs(old)+incoming,1e-20)+Math.abs(wall);
      this.error[i] = Math.max(this.error[i],Math.abs(residual)/scale);
      valid &&= this.error[i]<1e-10;
    });
    for (const a of [...this.gas,...this.p]) valid &&= Number.isFinite(sum(a));
    for (const a of [this.gas[0],this.gas[1],this.p[0],this.p[1],this.p[2]])
      for (let k=0;k<a.length;k++) if (a[k]<0) valid = false;
    if (!valid)
      throw Error(`Inventory check failed at step ${this.steps+1}. Reduce dt or check inputs.`);
    this.inventory = now;
    this.time += dt;
    this.steps++;
    this.out = exhaust.map(a=>sum(a)/dt);
    this.powder = powder.map(a=>sum(a)/dt);
    this.outletMoisture.add(powder);
    this.recovered += sum(powder[0]);
  }

  /** Energy, losses and cost of the streams of the last step. */
  economics() {
    const {gasIn,feed,out,powder} = this;
    return economics(this.c.economics,gasIn,[feed[0],feed[1],feed[3]],out,
      [powder[0],powder[1],powder[3]],this.wallHeat);
  }

  report() {
    // Report net discharge for budgets, but sample only the exiting gas.
    const [dry,vapour,h] = this.out.map((v,f)=>v+this.backflow[f]);
    const [solid,liquid] = this.powder, {volume} = this.m;
    const injected = this.inflow[2]*this.time;
    const named = values=>Object.fromEntries(BALANCES.map((name,i)=>[name,values[i]]));
    let upward = 0;
    for (let k=0;k<volume.length;k++) if (this.flow.uz[k]<0) upward += volume[k];
    return {
      time:this.time,
      step:this.steps,
      pressure:this.flow.drop,
      continuity:this.flow.continuity,
      peak_courant:this.peakCourant,
      peak_spray_courant:this.peakSprayCourant,
      reverse_volume:upward/sum(volume),
      gas_backflow:this.backflow[0]+this.backflow[1],
      wall_heat:this.wallHeat,
      wall_energy:this.wallEnergy,
      gas_in:sum(Object.values(this.inletRates)),
      gas_inlets:this.inletRates,
      gas_out:this.out[0]+this.out[1],
      feed:this.nozzle.feed,
      powder_out:solid+liquid,
      temperature:h/(CA*dry+CV*vapour),
      humidity:vapour/dry,
      evaporation:this.evapRate,
      evaporated:this.evaporated,
      recovery:injected ? this.recovered/injected : null,
      moisture:solid>1e-12 ? liquid/solid : null,
      outlet_moisture:this.outletMoisture.report(),
      errors:named(this.error),
      inventory:named(this.inventory),
      ...this.economics()
    };
  }

  fields() {
    const {flow:f,m} = this, [dry,vapour,h] = this.gas, [solid,liquid,n,hp,pz,pt,pr] = this.p;
    const cells = fn=>Array.from(m.volume,(_,k)=>fn(k));
    const speed = a=>cells(k=>ratio(a[k],solid[k]+liquid[k]));
    const fields = {
      temperature:cells(k=>h[k]/(CA*dry[k]+CV*vapour[k])),
      density:cells(k=>(dry[k]+vapour[k])/m.volume[k]),
      viscosity:Array.from(f.mu),
      humidity:cells(k=>vapour[k]/dry[k]),
      pressure:Array.from(f.pressure),
      gas_z:Array.from(f.uz),
      gas_r:Array.from(f.ur),
      gas_theta:Array.from(f.swirlSpeed()),
      concentration:cells(k=>(solid[k]+liquid[k])/m.volume[k]),
      particle_temp:cells(k=>ratio(hp[k],CS*solid[k]+CL*liquid[k])),
      diameter:cells(k=>dropDiameter(solid[k],liquid[k],n[k],this.shell)*1e6),
      moisture:cells(k=>ratio(liquid[k],solid[k])),
      particle_z:speed(pz),
      particle_r:speed(pr),
      particle_theta:cells(k=>ratio(pt[k],solid[k]+liquid[k])/f.r[k])
    };
    if (f.turb) Object.assign(fields,{
      k:Array.from(f.turb.k),
      epsilon:Array.from(f.turb.epsilon),
      eddy_viscosity:Array.from(f.turb.nut),
      drop_diffusivity:Array.from(this.dropDiffusivity())
    });
    return fields;
  }

  /** Bound result size even for fine grids. Include initial and final states. */
  *frames(progressInterval) {
    const {c,rays} = this, steps = stepCount(c), launch = c.trajectory_step;
    const flight = steps-launch;
    const stride = Math.max(1,Math.ceil(steps/Math.min(80,320000/this.m.volume.length)));
    const positions = ()=>rays.map(ray=>[ray.x,ray.z]);
    // Tiny coordinate samples preserve the launch path between expensive fields.
    let path = [], samples = rays.map(()=>[]), last = performance.now();
    for (let i=0;i<=steps;i++) {
      if (i) this.step(i<steps ? c.dt : c.duration-this.time);
      const age = i-launch, tracking = rays.length>0 && age>=0;
      const snapshot = i%stride===0 || i===steps || (tracking && age===0);
      if (tracking && (snapshot || age<=24 || age%Math.ceil(flight/600)===0))
        rays.forEach((ray,k)=>{
          const point = ray.sample(this);
          if (point) samples[k].push({...point,time:Math.min(this.time,launch*c.dt+point.age)});
        });
      if (snapshot) {
        yield {
          ...this.report(),fields:this.fields(),tracks:tracking ? positions() : [],path,
          trajectories:tracking ? samples : []
        };
        path = [];
        samples = rays.map(()=>[]);
        last = performance.now();
      } else {
        if (tracking && (age<=24 || age%Math.ceil(flight/300)===0)) path.push(positions());
        if (performance.now()-last>=progressInterval) {
          yield {progress:this.report(),steps};
          last = performance.now();
        }
      }
    }
  }
}

/** Validated inputs and grid, as returned by the server's mesh endpoint. */
export function preview(input) {
  const c = readCase(input);
  return {grid:gridJson(buildMesh(c)),case:c};
}

/** The server's run stream: a header, snapshots and progress, or an error record. */
export function *simulate(input,progressInterval=Infinity) {
  const c = readCase(input), m = buildMesh(c);
  yield {grid:gridJson(m),case:c};
  let dryer;
  try {
    dryer = new Dryer(m,c);
    yield* dryer.frames(progressInterval);
  } catch (e) {
    const where = dryer ? `Step ${dryer.steps+1}` : "Mesh initialization";
    yield {error:`${where} failed. ${e.message}`};
  }
}
