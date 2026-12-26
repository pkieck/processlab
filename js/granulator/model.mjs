// Layering population balance and bed heat and water balance, ported from model.py.
import {dot,normal,searchSorted,sum} from "../common/numerics.mjs";
import {implicit} from "./numerics.mjs";
import {CA,CL,CV,GRAVITY,LATENT,PRANDTL,SCHMIDT,bedTransfer,density} from "../common/gas.mjs";
import {relativeHumidity,saturationHumidity,viscosity} from "../common/gas.mjs";
import {PACKED_VOIDAGE,RHO_WATER,archimedes,expansion,impingement} from "./physics.mjs";
import {minimumFluidization,terminal} from "./physics.mjs";

export const HOUR = 3600;
const CFL = 0.4, STRIPS = 24, DRYING_STEP = 30;
export const vector = (length,fn)=>Float64Array.from({length},(_,i)=>fn(i));
const microns = values=>Array.from(values,x=>x*1e6);

/** Both a vessel and a chamber train accumulate the product between reports. */
export class Production {
  constructor(c) {
    this.case = c;
    this.time = 0;
    this.totals = {product:0,recycled:0,milled:0};
    this.productCount = new Float64Array(c.classes);
    this.last = {time:0,totals:{...this.totals},count:this.productCount.slice()};
  }

  /** Share the case and fixed grid, copy all values mutated by advance. */
  snapshot() {
    const run = Object.assign(Object.create(Object.getPrototypeOf(this)),this);
    run.productCount = this.productCount.slice();
    run.totals = {...this.totals};
    return run;
  }

  production(bed) {
    const {time,totals,productCount,last} = this;
    const span = (time-last.time)/HOUR;
    const rate = key=>span>0 ? (totals[key]-last.totals[key])/span : 0;
    const product = productCount.map((v,i)=>v-last.count[i]);
    this.last = {time,totals:{...totals},count:productCount.slice()};
    return {
      product:totals.product,product_rate:rate("product"),
      recycle_rate:rate("recycled"),milled_rate:rate("milled"),
      product_d50:bed.quantile(product,0.5),product_q3:bed.distribution(product)
    };
  }

  *frames() {
    const {duration,interval} = this.case;
    yield this.report();
    const count = Math.ceil(duration/interval-1e-9);
    for (let i=1;i<=count;i++) {
      this.advance(Math.min(i*interval,duration)*HOUR);
      yield this.report();
    }
  }
}

export class Granulator extends Production {
  constructor(c) {
    super(c);
    const top = c.max_diameter*1e-6, bottom = c.min_diameter*1e-6;
    const log = c.grid==="geometric", size = c.classes;
    const edges = this.edges = vector(size+1,i=>log ?
      bottom*(top/bottom)**(i/size) : i*(top/size));
    edges[size] = top;
    this.d = vector(size,i=>log ? Math.sqrt(edges[i]*edges[i+1]) : (edges[i]+edges[i+1])/2);
    this.pace = vector(size-1,i=>log ? 1/(edges[i+1]*Math.log(edges[1]/edges[0])) : 1/edges[1]);
    this.width = vector(size,i=>edges[i+1]-edges[i]);
    this.m = this.d.map(d=>c.particle_density*Math.PI/6*d**3);
    this.section = Math.PI/4*c.diameter**2;
    this.discharging = c.mode==="continuous";
    this.air = c.air/HOUR;
    this.spraySolids = c.spray*c.solids/HOUR;
    this.sprayWater = c.spray*(1-c.solids)/HOUR;
    this.seedFeed = this.discharging ? c.seed_feed/HOUR : 0;

    // Particle numbers per kg for a normal mass distribution cut to the grid.
    const particles = (mean,spread,mass=1)=>{
      const cdf = edges.map(d=>normal((d*1e6-mean)/spread));
      const total = cdf[size]-cdf[0];
      return vector(size,i=>mass*((cdf[i+1]-cdf[i])/total)/this.m[i]);
    };
    this.nuclei = particles(c.nuclei_diameter,c.nuclei_spread);
    this.milled = particles(c.mill_diameter,c.mill_spread);
    this.count = particles(c.seed_diameter,c.seed_spread,c.bed_mass);
    const coarse = cut=>this.d.map(d=>normal((d*1e6-cut)/(c.cut_sharpness*cut)));
    this.cut = coarse(c.cut_diameter);
    this.over = coarse(c.screen_upper);
    const under = coarse(c.screen_lower).map(v=>1-v);
    this.between = under.map((v,i)=>(1-this.over[i])*(1-v));

    const n = c.compartments;
    this.water = new Float64Array(n);
    this.energy = new Float64Array(n).fill(c.bed_mass*c.heat_capacity*c.bed_temp/n);
    this.dust = c.overspray;
    this.kept = c.dust_return;
    this.stuck = c.dust_return*c.dust_integration;
    this.steps = this.growthRate = this.layer = 0;
    this.start = {solids:c.bed_mass,energy:sum(this.energy)};
    Object.assign(this.totals,{
      sprayed:0,seeds:0,water_in:0,evaporated:0,product_water:0,lost_water:0,
      feed_heat:0,gas_heat:0,wall_heat:0,product_heat:0,dust_lost:0,
      moved:0,moved_water:0,moved_heat:0
    });
    this.throttled = false;
  }

  snapshot() {
    const bed = super.snapshot();
    bed.count = this.count.slice();
    bed.water = this.water.slice();
    bed.energy = this.energy.slice();
    return bed;
  }

  grid() {
    return {diameters:microns(this.d),edges:microns(this.edges),widths:microns(this.width)};
  }

  get solids() { return this.moments?.mass ?? dot(this.count,this.m); }

  get surface() {
    if (this.moments) return this.moments.area;
    let area = 0;
    for (let i=0;i<this.d.length;i++) area += Math.PI*this.count[i]*this.d[i]**2;
    return area;
  }

  get sauter() {
    return 6*this.solids/(this.case.particle_density*this.surface);
  }

  get temperature() {
    if (this.moments) return this.moments.temp;
    return sum(this.energy)/(this.solids*this.case.heat_capacity+sum(this.water)*CL);
  }

  /** Koren-limited flux towards larger sizes. Normalize by the mass gained
   * crossing the faces so deposition is conservative on either grid. */
  grow(count,rate) {
    const change = new Float64Array(count.length);
    let lift = 0, fastest = 0;
    for (let i=0;i<count.length-1;i++) {
      const delta = count[i]-(i ? count[i-1] : 0), sign = Math.sign(delta);
      const a = sign*delta, b = sign*(count[i+1]-count[i]);
      const slope = Math.max(0,Math.min(2*b,(a+2*b)/3,2*a));
      const face = this.pace[i]*(count[i]+0.5*sign*slope);
      change[i] = face;
      lift += face*(this.m[i+1]-this.m[i]);
      if (face>0) fastest = Math.max(fastest,this.pace[i]);
    }
    const speed = lift>0 && rate>0 ? rate/lift : 0;
    let previous = 0;
    for (let i=0;i<count.length;i++) {
      const flux = speed*change[i];
      change[i] = previous-flux;
      previous = flux;
    }
    return {change,speed,pace:speed*fastest};
  }

  flow() {
    const c = this.case, d = this.sauter, t = this.temperature;
    const rho = density(t,c.humidity), mu = viscosity(t);
    const speed = this.air*(1+c.humidity)/(rho*this.section);
    const ar = archimedes(d,c.particle_density,rho,mu), re = rho*speed*d/mu;
    const voidage = expansion(re,ar);
    return {
      rho,mu,speed,voidage,
      height:this.solids/(c.particle_density*(1-voidage)*this.section),
      minimum:minimumFluidization(ar)*mu/(rho*d),
      beta:bedTransfer(re,voidage,SCHMIDT)*mu/(rho*SCHMIDT*d),
      alpha:bedTransfer(re,voidage,PRANDTL)*CA*mu/(PRANDTL*d)
    };
  }

  /** Drops remaining along the jet decay exponentially. The distributor
   * catches the remainder of a top spray. A bottom spray can escape. */
  deposition(gas) {
    const c = this.case, d = this.sauter, up = c.nozzle==="bottom";
    const slip = Math.abs(c.drop_velocity+(up ? -1 : 1)*gas.speed/gas.voidage);
    const stokes = RHO_WATER*slip*(c.drop_diameter*1e-6)**2/(18*gas.mu*d);
    const efficiency = impingement(stokes,gas.rho*slip*d/gas.mu);
    const decay = 1.5*(1-c.jet_voidage)/c.jet_voidage*efficiency/d;
    const start = Math.min(c.nozzle_height,gas.height), n = c.compartments;
    const left = vector(n+1,i=>{
      const z = i===n ? gas.height : i*(gas.height/n);
      return Math.exp(-decay*Math.max(up ? z-start : start-z,0));
    });
    const spread = vector(n,i=>up ? left[i]-left[i+1] : left[i+1]-left[i]);
    if (!up) spread[0] += left[0];
    return {spread,passing:up ? left[n] : 0,decay,start};
  }

  /** Air rises through the bed. Only wetted surfaces evaporate water,
   * but the entire surface can collect condensate and take up heat.
   * Reuse the output arrays across the Newton perturbations. */
  sweep(water,energy,each,surface,gas,out) {
    const c = this.case, area = surface/c.compartments;
    const capacity = RHO_WATER*c.film_thickness*1e-6*area;
    const units = gas.beta*gas.rho/(1+c.humidity)*area/this.air;
    let airTemp = c.air_temp, vapour = c.humidity;
    for (let k=0;k<c.compartments;k++) {
      const t = energy[k]/(each*c.heat_capacity+Math.max(water[k],0)*CL);
      const wet = Math.min(1,Math.max(0,water[k]/capacity));
      const drive = saturationHumidity(t)-vapour;
      const rate = this.air*drive*-Math.expm1(-units*(drive>0 ? wet : 1));
      const cp = this.air*(CA+CV*vapour);
      const heat = cp*(airTemp-t)*-Math.expm1(-gas.alpha*area/cp);
      vapour += rate/this.air;
      airTemp = (cp*airTemp-heat+rate*CV*t)/(this.air*(CA+CV*vapour));
      out.rate[k] = rate;
      out.heat[k] = heat;
      out.solid_temp[k] = t;
      out.wetting[k] = wet;
      out.gas_temp[k] = airTemp;
      out.gas_humidity[k] = vapour;
    }
  }

  sweepArrays() {
    const n = this.case.compartments;
    return {rate:Array(n),heat:Array(n),solid_temp:Array(n),wetting:Array(n),
      gas_temp:Array(n),gas_humidity:Array(n)};
  }

  dryingRates() {
    const c = this.case, n = c.compartments, solids = this.solids, surface = this.surface;
    const gas = this.flow(), {spread} = this.deposition(gas);
    const landing = spread.map(v=>(1-c.overspray)*v);
    this.dust = 1-sum(landing);
    const waterIn = landing.map(v=>this.sprayWater*v);
    const feedHeat = landing.map((v,k)=>{
      const solidsIn = this.spraySolids*(v+this.kept*this.dust/n);
      return (solidsIn*c.heat_capacity+waterIn[k]*CL)*c.spray_temp+
        this.seedFeed/n*c.heat_capacity*c.ambient;
    });
    const gain = (this.spraySolids*(1-(1-this.kept)*this.dust)+this.seedFeed)/n;
    const mixing = n*n/c.mixing_time;
    const mix = (v,k)=>mixing*((k<n-1 ? v[k+1]-v[k] : 0)-(k ? v[k]-v[k-1] : 0));
    const sweep = this.sweepArrays();
    const rates = (t,y,out)=>{
      const water = y.subarray(0,n), energy = y.subarray(n,2*n);
      this.sweep(water,energy,solids/n+gain*t,surface,gas,sweep);
      let evaporated = 0, gasHeat = 0, wallHeat = 0;
      for (let k=0;k<n;k++) {
        const temp = sweep.solid_temp[k], rate = sweep.rate[k];
        const net = sweep.heat[k]-rate*(LATENT+CV*temp);
        const wall = c.wall_loss/n*(temp-c.ambient);
        out[k] = waterIn[k]-rate+mix(water,k);
        out[n+k] = feedHeat[k]+net-wall+mix(energy,k);
        evaporated += rate;
        gasHeat += net;
        wallHeat += wall;
      }
      out[2*n] = evaporated;
      out[2*n+1] = gasHeat;
      out[2*n+2] = wallHeat;
    };

    return {rates,feedHeat};
  }

  dry(dt,trace) {
    const n = this.case.compartments, {rates,feedHeat} = this.dryingRates();
    let y = new Float64Array(2*n+3);
    y.set(this.water);
    y.set(this.energy,n);
    const scale = vector(y.length,i=>i<n || i===2*n ? 1e-6 : 1);
    const steps = Math.ceil(dt/DRYING_STEP);
    for (let i=0;i<steps;i++) y = implicit(rates,(i+1)*dt/steps,y,dt/steps,scale,0,trace);
    let correction = 0;
    for (let k=0;k<n;k++) {
      this.water[k] = Math.max(y[k],0);
      correction += Math.min(y[k],0);
      this.energy[k] = y[n+k];
    }
    const totals = this.totals;
    totals.water_in += this.sprayWater*dt;
    totals.lost_water += this.sprayWater*this.dust*dt;
    totals.evaporated += y[2*n]+correction;
    totals.feed_heat += sum(feedHeat)*dt;
    totals.gas_heat += y[2*n+1];
    totals.wall_heat += y[2*n+2];
  }

  /** Integrate the head over the submerged strips of a circular opening. */
  outlet(gas) {
    const c = this.case, radius = c.outlet_diameter/2, step = c.outlet_diameter/STRIPS;
    const z = vector(STRIPS,i=>c.outlet_height-radius+(i+0.5)*step);
    const area = z.map(h=>2*Math.sqrt(radius**2-(h-c.outlet_height)**2)*step);
    const scale = Math.PI*radius**2/sum(area);
    const bulk = c.particle_density*(1-PACKED_VOIDAGE);
    const passing = new Float64Array(c.compartments);
    let covered = 0;
    for (let i=0;i<STRIPS;i++) {
      const depth = Math.max(gas.height-z[i],0)*(1-gas.voidage)/(1-PACKED_VOIDAGE);
      if (depth<=0) continue;
      const k = Math.min(Math.floor(z[i]/gas.height*c.compartments),c.compartments-1);
      passing[k] += c.outlet_coefficient*bulk*Math.sqrt(2*GRAVITY*depth)*area[i]*scale;
      covered += area[i];
    }
    return {passing,covered:covered/sum(area)};
  }

  /** Screen a withdrawn stream, returning fines unchanged and oversize milled. */
  screen(count,share=1) {
    const product = count.map((x,i)=>share*this.between[i]*x);
    const over = count.map((x,i)=>share*this.over[i]*x);
    const milled = dot(over,this.m);
    const back = count.map((x,i)=>share*x-product[i]-over[i]+milled*this.milled[i]);
    return {product,back,milled};
  }

  discharge(dt) {
    const c = this.case, solids = this.solids, excess = solids-c.bed_mass;
    if (excess<=0) return;
    const cycle = c.discharge==="screen-mill", selected = cycle ? this.between : this.cut;
    const removable = dot(selected.map((s,i)=>s*this.count[i]),this.m);
    if (removable<=0) return;
    const {passing} = this.outlet(this.flow()), capacity = c.max_discharge/HOUR*dt;
    const opening = sum(passing)*dt/solids;
    const wanted = Math.min(excess/removable,capacity/(cycle ? solids : removable),1);
    const share = Math.min(wanted,opening);
    this.throttled = opening<wanted;
    if (share<=0) return;
    let product;
    if (cycle) {
      const screened = this.screen(this.count,share);
      product = screened.product;
      for (let i=0;i<this.count.length;i++)
        this.count[i] += screened.back[i]-share*this.count[i];
      this.totals.milled += screened.milled;
      this.totals.recycled += share*solids-dot(product,this.m);
    } else {
      product = this.count.map((x,i)=>share*selected[i]*x);
      for (let i=0;i<this.count.length;i++) this.count[i] -= product[i];
    }
    const mass = dot(product,this.m);
    for (let i=0;i<this.count.length;i++) this.productCount[i] += product[i];
    const flow = sum(passing);
    const taken = passing.map(v=>Math.min(v/flow*mass*c.compartments/solids,1));
    const water = dot(taken,this.water), heat = dot(taken,this.energy);
    this.removeHeatAndWater(water,heat);
    this.totals.product += mass;
    this.totals.product_water += water;
    this.totals.product_heat += heat;
  }

  // Mixing refills the outlet compartment from all heights.
  removeHeatAndWater(water,heat) {
    const w = 1-water/Math.max(sum(this.water),1e-300), h = 1-heat/sum(this.energy);
    for (let k=0;k<this.water.length;k++) {
      this.water[k] *= w;
      this.energy[k] *= h;
    }
  }

  withdraw(mass,top) {
    const solids = this.solids, count = this.count.map(x=>x*mass/solids);
    const k = top ? this.water.length-1 : 0, part = Math.min(mass*this.water.length/solids,1);
    const water = part*this.water[k], heat = part*this.energy[k];
    this.removeHeatAndWater(water,heat);
    for (let i=0;i<count.length;i++) this.count[i] -= count[i];
    this.totals.moved -= mass;
    this.totals.moved_water -= water;
    this.totals.moved_heat -= heat;
    return {count,water,heat};
  }

  receive({count,water,heat}) {
    const n = this.case.compartments;
    for (let i=0;i<count.length;i++) this.count[i] += count[i];
    for (let i=0;i<n;i++) {
      this.water[i] += water/n;
      this.energy[i] += heat/n;
    }
    this.totals.moved += dot(count,this.m);
    this.totals.moved_water += water;
    this.totals.moved_heat += heat;
  }

  get deposit() {
    return (1-this.dust+this.stuck*this.dust)*this.spraySolids;
  }

  advance(until,record,k=0) {
    while (until-this.time>1e-9) {
      const {pace} = this.grow(this.count,this.deposit);
      let dt = until-this.time;
      if (pace>0) dt /= Math.ceil(dt*pace/CFL);
      if (!(this.time+dt>this.time)) throw Error("Growth time step too small");
      const event = record && {k,before:this.snapshot(),dt,trace:[]};
      this.substep(dt,event);
      if (record) record(event);
    }
  }

  substep(dt,event) {
    this.dry(dt,event?.trace);
    const first = this.grow(this.count,this.deposit);
    const second = this.grow(this.count.map((v,i)=>v+dt*first.change[i]),this.deposit);
    this.growthRate = (first.speed+second.speed)/2;
    this.layer += this.growthRate*dt/2;
    const born = ((this.kept-this.stuck)*this.dust*this.spraySolids+this.seedFeed)*dt;
    for (let i=0;i<this.count.length;i++) {
      this.count[i] += dt/2*(first.change[i]+second.change[i]);
      this.count[i] += born*this.nuclei[i];
    }
    this.totals.dust_lost += (1-this.kept)*this.dust*this.spraySolids*dt;
    this.totals.sprayed += this.spraySolids*dt;
    this.totals.seeds += this.seedFeed*dt;
    if (this.discharging) {
      if (event) event.grown = this.snapshot();
      this.discharge(dt);
    }
    this.time += dt;
    this.steps++;
  }

  quantile(count,q) {
    const cumulative = new Float64Array(count.length+1);
    for (let i=0;i<count.length;i++) cumulative[i+1] = cumulative[i]+count[i]*this.m[i];
    const total = cumulative.at(-1);
    if (total<=0) return null;
    const target = q*total, i = searchSorted(cumulative,target,true)-1;
    const fraction = (target-cumulative[i])/(cumulative[i+1]-cumulative[i]);
    return (this.edges[i]+fraction*this.width[i])*1e6;
  }

  distribution(count) {
    const total = dot(count,this.m);
    return total>0 ? Array.from(count,(v,i)=>v*this.m[i]/(total*this.width[i]*1e6)) : null;
  }

  warnings(gas,carried,wetting,maximum,passing,covered) {
    const c = this.case, warnings = [];
    if (gas.speed<gas.minimum) warnings.push("Gas velocity is below minimum fluidization");
    if (carried>0.01) warnings.push(`Gas velocity can carry out ${Math.round(carried*100)}% of the bed mass`);
    if (gas.height>c.height) warnings.push("The expanded bed is taller than the vessel");
    else if (c.nozzle==="top" && c.spray>0 && gas.height>c.nozzle_height)
      warnings.push("The bed surface is above the top-spray nozzle");
    if (wetting>=1) warnings.push("Bed surface is fully wetted. Spray exceeds the drying capacity");
    else if (maximum>=1)
      warnings.push("The spray zone is fully wetted. Particles there may stick together");
    if (passing>0.02)
      warnings.push(`${Math.round(passing*100)}% of the spray passes through the bed and leaves as dust`);
    if (this.count.at(-1)*this.m.at(-1)>1e-4*this.solids)
      warnings.push("Particles reached the largest size class. Raise max_diameter");
    if (this.discharging) {
      if (!covered) warnings.push("The bed surface is below the outlet. Nothing leaves");
      else if (this.throttled) warnings.push("The outlet opening limits the discharge. The bed grows");
      else if (this.solids>1.05*c.bed_mass)
        warnings.push("Bed mass is above its setpoint. Too little material in product range");
    }
    return warnings;
  }

  balances() {
    const t = this.totals, scale = this.start.solids+t.sprayed+t.seeds;
    const energyIn = this.start.energy+t.feed_heat+t.gas_heat;
    return {
      solids:(this.solids+t.product+t.dust_lost-t.moved-scale)/scale,
      water:(sum(this.water)+t.evaporated+t.product_water+t.lost_water-t.moved_water-t.water_in)/
        Math.max(t.water_in,Math.abs(t.moved_water),1e-12),
      energy:(sum(this.energy)+t.wall_heat+t.product_heat-t.moved_heat-energyIn)/
        Math.max(Math.abs(energyIn),Math.abs(t.gas_heat),1)
    };
  }

  report() {
    const c = this.case, n = c.compartments, solids = this.solids, surface = this.surface;
    const gas = this.flow(), {spread,passing,decay,start} = this.deposition(gas);
    const sweep = this.sweepArrays();
    this.sweep(this.water,this.energy,solids/n,surface,gas,sweep);
    const {rate,wetting,gas_temp,gas_humidity,solid_temp} = sweep;
    const mean = sum(wetting)/n, maximum = Math.max(...wetting);
    // Drops that pass through dry in the air above the bed.
    const dust = 1-(1-c.overspray)*sum(spread), lost = this.sprayWater*dust;
    const humidity = gas_humidity.at(-1)+lost/this.air;
    const outletTemp = (this.air*(CA+CV*gas_humidity.at(-1))*gas_temp.at(-1)+
      lost*(CL*c.spray_temp-LATENT))/(this.air*(CA+CV*humidity));
    let carried = 0;
    for (let i=0;i<this.d.length;i++) {
      const d = this.d[i], ar = archimedes(d,c.particle_density,gas.rho,gas.mu);
      if (terminal(ar)*gas.mu/(gas.rho*d)<gas.speed) carried += this.count[i]*this.m[i];
    }
    carried /= solids;
    const outlet = this.outlet(gas);
    return {
      time:this.time/HOUR,step:this.steps,bed_mass:solids,particles:sum(this.count),surface,
      d32:this.sauter*1e6,d10:this.quantile(this.count,0.1),d50:this.quantile(this.count,0.5),
      d90:this.quantile(this.count,0.9),growth:this.growthRate*1e6*HOUR,layer:this.layer*1e6,
      sprayed:this.totals.sprayed,...this.production(this),bed_temp:this.temperature,
      outlet_temp:outletTemp,outlet_humidity:humidity,outlet_rh:relativeHumidity(outletTemp,humidity),
      wetting:mean,wetting_max:maximum,moisture:sum(this.water)/solids,
      spray_dust:dust,dust_lost:this.totals.dust_lost,dust_rate:dust*this.spraySolids*HOUR,
      spray_passing:passing,spray_reach:3/decay,spray_start:start,
      profile:{
        height:Array.from({length:n},(_,k)=>(k+0.5)*gas.height/n),
        spray:Array.from(spread,v=>(1-c.overspray)*v),wetting,solid_temp,gas_temp,gas_humidity
      },
      evaporation:(sum(rate)+lost)*HOUR,velocity:gas.speed,minimum_fluidization:gas.minimum,
      voidage:gas.voidage,bed_height:gas.height,pressure_drop:solids*GRAVITY/this.section,
      freeboard:c.height-gas.height,outlet_capacity:sum(outlet.passing)*HOUR,
      outlet_covered:outlet.covered,carried,errors:this.balances(),
      warnings:this.warnings(gas,carried,mean,maximum,passing,outlet.covered),
      q3:this.distribution(this.count)
    };
  }
}
