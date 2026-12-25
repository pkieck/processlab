// Horizontal granulator, ported from train.py. Each chamber uses the vessel solver.
import {Granulator,HOUR,Production} from "./model.mjs";
import {density,GRAVITY} from "../common/gas.mjs";
import {PACKED_VOIDAGE} from "./physics.mjs";
import {dot,sum} from "../common/numerics.mjs";

const STEP = 60;  // longest interval between exchanges, seconds

export class Train extends Production {
  constructor(c) {
    super(c);
    const length = sum(c.chambers.map(ch=>ch.length));
    this.cells = c.chambers.map((ch,k)=>{
      const area = ch.length*c.width;
      const flux = ch.velocity*density(ch.air_temp,c.humidity)/(1+c.humidity);
      const cell = new Granulator({
        ...c,chambers:[],discharge:"screen-mill",diameter:Math.sqrt(4*area/Math.PI),
        air:flux*area*HOUR,air_temp:ch.air_temp,spray:ch.spray,
        bed_mass:c.bed_mass*ch.length/length,seed_feed:k===0 ? c.seed_feed : 0
      });
      cell.discharging = false;  // the weirs move the solids
      return cell;
    });
    this.passed = new Float64Array(this.cells.length);
  }

  grid() { return this.cells[0].grid(); }

  /** Signed mass passed in dt. Stop at the crest or equal bed weights per area. */
  weir(k,dt) {
    const c = this.case, ch = c.chambers[k], cell = this.cells[k], solids = cell.solids;
    if (ch.weir==="overflow") {
      const gas = cell.flow(), head = gas.height-ch.weir_height;
      if (head<=0) return 0;
      const bulk = c.particle_density*(1-gas.voidage);
      const rate = 2/3*c.weir_coefficient*bulk*c.width*Math.sqrt(2*GRAVITY)*head**1.5;
      return Math.min(rate*dt,solids*head/gas.height);
    }
    const next = this.cells[k+1], here = cell.section, there = next.section, beyond = next.solids;
    const gap = GRAVITY*(solids/here-beyond/there);
    const bulk = c.particle_density*(1-PACKED_VOIDAGE);
    const rate = c.weir_coefficient*c.width*ch.weir_height*Math.sqrt(2*bulk*Math.abs(gap));
    return Math.sign(gap)*Math.min(rate*dt,Math.abs(solids*there-beyond*here)/(here+there));
  }

  exchange(dt) {
    for (const [k,cell] of this.cells.entries()) {
      const mass = this.weir(k,dt), next = this.cells[k+1];
      if (!mass) continue;
      this.passed[k] += mass;
      if (mass<0) {
        cell.receive(next.withdraw(-mass,false));
        continue;
      }
      const stream = cell.withdraw(mass,this.case.chambers[k].weir==="overflow");
      if (next) {
        next.receive(stream);
        continue;
      }
      let product = stream.count;
      if (this.case.discharge==="screen-mill") {
        const screened = cell.screen(stream.count);
        product = screened.product;
        const share = dot(screened.back,cell.m)/mass;
        this.cells[0].receive({count:screened.back,water:share*stream.water,heat:share*stream.heat});
        this.totals.milled += screened.milled;
        this.totals.recycled += share*mass;
      }
      for (let i=0;i<product.length;i++) this.productCount[i] += product[i];
      this.totals.product += dot(product,cell.m);
    }
  }

  advance(until) {
    const steps = Math.ceil((until-this.time)/STEP-1e-9);
    const dt = (until-this.time)/Math.max(steps,1);
    for (let i=1;i<=steps;i++) {
      for (const cell of this.cells) cell.advance(this.time+i*dt);
      this.exchange(dt);
    }
    this.time = until;
  }

  report() {
    const span = (this.time-this.last.time)/HOUR;
    const chambers = this.cells.map((cell,k)=>{
      const {name,spray,weir,weir_height,length} = this.case.chambers[k];
      return {...cell.report(),name,air:cell.air*HOUR,spray,weir,weir_height,length,
        transfer:span>0 ? this.passed[k]/span : 0};
    });
    this.passed.fill(0);
    const total = key=>sum(chambers.map(r=>r[key]));
    const solids = total("bed_mass"), lost = total("dust_lost");
    const fed = sum(this.cells.map(cell=>cell.start.solids+cell.totals.sprayed+cell.totals.seeds));
    const errors = {};
    for (const key of ["solids","water","energy"])
      errors[key] = chambers.map(r=>r.errors[key]).reduce((a,b)=>Math.abs(a)>=Math.abs(b) ? a : b);
    errors.train = (solids+this.totals.product+lost-fed)/fed;
    return {
      ...chambers.at(-1),bed_mass:solids,sprayed:total("sprayed"),evaporation:total("evaporation"),
      dust_lost:lost,...this.production(this.cells.at(-1)),errors,
      warnings:chambers.flatMap(r=>r.warnings.map(w=>r.name+": "+w)),chambers
    };
  }
}

export function build(c) {
  return c.chambers.length ? new Train(c) : new Granulator(c);
}
