// A bed slice crosses a zone. Each layer stores [moistures..., temperatures...].
import {bedHeight,bulkDensity,rounded} from "./case.mjs";
import {normal,sum} from "../common/numerics.mjs";
import {history,vector} from "./numerics.mjs";
import {integrate} from "./bdf.mjs";
import {CA,CL,CV,LATENT,PRANDTL,SCHMIDT,bedTransfer,density} from "../common/gas.mjs";
import {gasEnthalpy,saturationHumidity,viscosity} from "../common/gas.mjs";

export const FINE = 4;
const TAIL = 0.005, CEILING = 0.9, SOFT = 0.02, SWELL = 1.5;
const meanFactor = units=>units<1e-8 ? 1 : -Math.expm1(-units)/units;

export function sizeClasses(c) {
  let diameters, weights;
  if (c.distribution==="table") {
    const rows = c.sizes.filter(r=>r[1]>0).sort((a,b)=>a[0]-b[0]);
    diameters = rows.map(r=>r[0]*1e-6);
    weights = rows.map(r=>r[1]);
  } else if (c.classes===1) {
    return {d:[c.median*1e-6],share:[1]};
  } else {
    const log = c.distribution==="lognormal", sigma = Math.log(c.spread);
    const passing = d=>log ? normal(Math.log(d/c.median)/sigma) :
      -Math.expm1(-((d/c.median)**c.uniformity));
    // Standard normal quantile at 99.5% passing.
    const z = 2.5758293035489004;
    const low = c.median*(log ? Math.exp(-sigma*z) : (-Math.log1p(-TAIL))**(1/c.uniformity));
    const high = c.median*(log ? Math.exp(sigma*z) : (-Math.log(TAIL))**(1/c.uniformity));
    const edges = vector(c.classes+1,i=>low*(high/low)**(i/c.classes));
    diameters = Array.from({length:c.classes},(_,i)=>Math.sqrt(edges[i]*edges[i+1])*1e-6);
    weights = diameters.map((_,i)=>passing(edges[i+1])-passing(edges[i]));
  }
  const total = sum(weights);
  return {d:diameters,share:weights.map(w=>w/total)};
}

export function trapezoid(values) {
  let total = 0;
  for (let i=1;i<values.length;i++) total += values[i-1]+values[i];
  return total/(2*(values.length-1));
}

export class Bed {
  constructor(c) {
    this.case = c;
    const {d,share} = sizeClasses(c);
    this.d = d;
    this.share = share;
    this.sauter = 1/sum(share.map((s,i)=>s/d[i]));
    this.speed = c.speed/60;
    this.height = bedHeight(c);
    this.length = sum(c.zones.map(z=>z.length));
    this.stations = c.zones.map(z=>Math.max(1,rounded(c.stations*z.length/this.length)));
    this.mass = share.map(s=>bulkDensity(c)*this.height/c.layers*s);
    this.area = this.mass.map((m,i)=>m*6/(c.particle_density*d[i]));
    this.marches = 0;
    this.surface = new Float64Array(d.length);
    this.vapour = new Float64Array(d.length);
    this.heat = new Float64Array(d.length);
  }

  volume(x) {
    const c = this.case;
    return 1-c.shrinkage*(1-Math.min(SWELL,Math.max(0,x/c.moisture)));
  }

  // Ergun coefficients in terms of dry air flux. Each layer settles separately.
  resistance(y,t,humidity) {
    const c = this.case, solid = 1-c.voidage;
    let volume = 0, area = 0;
    for (let i=0;i<this.d.length;i++) {
      const v = this.volume(y[i]);
      volume += this.share[i]*v;
      area += this.share[i]*v/(this.d[i]*Math.cbrt(v));
    }
    const d = volume/area, height = this.height/c.layers*volume;
    const scale = (1+humidity)/density(t,humidity)*height;
    return [150*viscosity(t)*solid**2/(c.voidage**3*d**2)*scale,
      1.75*solid/(c.voidage**3*d)*(1+humidity)*scale];
  }

  /** All classes see the same mean gas state within a layer. During integration
   * return the state derivatives, at sample points return the outgoing gas. */
  exchange(y,gasTemp,humidity,flux,outlet=false) {
    const {case:c,d,mass,area,surface,vapour,heat} = this, n = d.length;
    const mu = viscosity(gasTemp), rho = density(gasTemp,humidity);
    const speed = flux*(1+humidity)/rho;
    const balance = Math.min(c.equilibrium_moisture,CEILING*c.critical_moisture);
    let transfer = 0, vapourSum = 0, conductance = 0, heatSum = 0;
    for (let i=0;i<n;i++) {
      const scale = c.shrinkage ? Math.cbrt(this.volume(y[i])) : 1;
      const diameter = d[i]*scale, a = area[i]*scale**2;
      const re = rho*speed*diameter/mu;
      const sh = bedTransfer(re,c.voidage,SCHMIDT), nu = bedTransfer(re,c.voidage,PRANDTL);
      heat[i] = nu*CA*mu/(PRANDTL*diameter)*a;
      surface[i] = saturationHumidity(y[n+i]);
      const blowing = (surface[i]-humidity)/(1+humidity);
      const stefan = Math.abs(blowing)<1e-6 ? 1 : Math.log1p(blowing)/blowing;
      const film = sh*mu/(SCHMIDT*diameter)*a*stefan/(1+humidity);
      const free = Math.max(y[i]-balance,0);
      const eta = Math.min(free/(c.critical_moisture-balance),1);
      let curve = (eta*eta/(eta+SOFT)*(1+SOFT))**c.exponent;
      if (c.diffusivity) {
        const inner = 60*c.diffusivity/diameter**2*free*mass[i];
        curve = Math.min(curve,inner/(film*Math.max(surface[i]-humidity,0.1*surface[i])));
      }
      vapour[i] = film*curve;
      transfer += vapour[i];
      vapourSum += vapour[i]*surface[i];
      conductance += heat[i];
      heatSum += heat[i]*y[n+i];
    }
    const level = vapourSum/Math.max(transfer,1e-300), temp = heatSum/conductance;
    const meanY = level+(humidity-level)*meanFactor(transfer/flux);
    const meanT = temp+(gasTemp-temp)*meanFactor(conductance/(flux*(CA+CV*humidity)));
    const rates = outlet===true ? null : new Float64Array(2*n);
    let water = 0, enthalpy = 0, heating = 0;
    for (let i=0;i<n;i++) {
      const t = y[n+i], evaporation = vapour[i]*(surface[i]-meanY), q = heat[i]*(meanT-t);
      if (outlet) {
        water += evaporation;
        enthalpy += evaporation*(LATENT+CV*t);
        heating += q;
      }
      if (rates) {
        rates[i] = -evaporation/mass[i];
        rates[n+i] = (q-evaporation*(LATENT+(CV-CL)*t))/(mass[i]*(c.heat_capacity+CL*y[i]));
      }
    }
    if (!outlet) return rates;
    const out = humidity+water/flux;
    const energy = gasEnthalpy(gasTemp,humidity)+(enthalpy-heating)/flux;
    const tempOut = (energy-LATENT*out)/(CA+CV*out);
    return rates ? [tempOut,out,rates] : [tempOut,out];
  }

  inventory(layers) {
    const n = this.d.length;
    let water = 0, energy = 0;
    for (const y of layers) for (let i=0;i<n;i++) {
      water += this.mass[i]*y[i];
      energy += this.mass[i]*(this.case.heat_capacity+CL*y[i])*y[n+i];
    }
    return [water,energy];
  }

  /** Mix the bed on transfer, conserving both water and enthalpy by class. */
  turn(layers) {
    const n = this.d.length, mixed = new Float64Array(2*n);
    for (let i=0;i<n;i++) {
      let capacity = 0;
      for (const y of layers) {
        const cp = this.case.heat_capacity+CL*y[i];
        mixed[i] += y[i];
        mixed[n+i] += cp*y[n+i];
        capacity += cp;
      }
      mixed[i] /= layers.length;
      mixed[n+i] /= capacity;
    }
    return layers.map(()=>mixed.slice());
  }

  march(zone,count,entry,humidity,flux) {
    this.marches++;
    const c = this.case, duration = zone.length/this.speed, samples = count*FINE+1;
    const up = zone.direction==="up";
    const gas = new Float64Array(samples).fill(zone.air_temp);
    const vapour = new Float64Array(samples).fill(humidity);
    const linear = new Float64Array(samples), quadratic = new Float64Array(samples);
    const stations = Array.from({length:count+1},()=>({
      layers:Array(c.layers),temp:Array(c.layers),humidity:Array(c.layers),drops:Array(c.layers)
    }));
    function beltLoss() {
      for (let i=0;i<samples;i++)
        quadratic[i] += c.belt_loss/2*(1+vapour[i])**2/density(gas[i],vapour[i]);
    }
    if (up) beltLoss();
    for (let j=0;j<c.layers;j++) {
      const k = up ? j : c.layers-1-j;
      const inlet = history(duration,gas,vapour,flux);
      const rates = (t,y)=>this.exchange(y,...inlet(t));
      let states;
      try {
        states = integrate(rates,entry[k],duration,samples-1);
      } catch (e) {
        throw Error(zone.name+": "+e.message);
      }
      for (let i=0;i<samples;i++) {
        const y = states[i], g = flux[i];
        const [t,h] = this.exchange(y,gas[i],vapour[i],g,true);
        const [a,b] = this.resistance(y,(gas[i]+t)/2,(vapour[i]+h)/2);
        linear[i] += a;
        quadratic[i] += b;
        gas[i] = t;
        vapour[i] = h;
        if (i%FINE===0) {
          const station = stations[i/FINE];
          station.layers[k] = y;
          station.temp[k] = t;
          station.humidity[k] = h;
          station.drops[k] = a*g+b*g**2;
        }
      }
    }
    if (!up) beltLoss();
    const [water0,heat0] = this.inventory(entry);
    const [water1,heat1] = this.inventory(stations.at(-1).layers);
    const air = this.speed*duration*trapezoid(flux);
    return {
      humidity,flux,stations,linear,quadratic,air,
      exhaust:humidity+this.speed*(water0-water1)/air,
      enthalpy:gasEnthalpy(zone.air_temp,humidity)+this.speed*(heat0-heat1)/air
    };
  }
}
