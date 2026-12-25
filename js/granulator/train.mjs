// Horizontal granulator, ported from train.py. Each chamber uses the vessel solver.
import {Granulator,HOUR,Production} from "./model.mjs";
import {density,GRAVITY} from "../common/gas.mjs";
import {PACKED_VOIDAGE} from "./physics.mjs";
import {dot,sum} from "../common/numerics.mjs";

const STEP = 60;  // longest interval between exchanges, seconds
const SHARE = 0.1;  // largest share of a chamber that one exchange passes over a weir

/** Solve a x = b by elimination with row pivoting. a and b are overwritten. */
function eliminate(a,b) {
  const n = b.length;
  for (let i=0;i<n;i++) {
    let pivot = i;
    for (let r=i+1;r<n;r++) if (Math.abs(a[r][i])>Math.abs(a[pivot][i])) pivot = r;
    [a[i],a[pivot]] = [a[pivot],a[i]];
    [b[i],b[pivot]] = [b[pivot],b[i]];
    for (let r=i+1;r<n;r++) {
      const f = a[r][i]/a[i][i];
      for (let j=i;j<n;j++) a[r][j] -= f*a[i][j];
      b[r] -= f*b[i];
    }
  }
  for (let i=n-1;i>=0;i--) {
    for (let j=i+1;j<n;j++) b[i] -= a[i][j]*b[j];
    b[i] /= a[i][i];
  }
  return b;
}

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
        bed_mass:c.bed_mass*ch.length/length,
        wall_loss:c.wall_loss*ch.length/length,seed_feed:k===0 ? c.seed_feed : 0
      });
      cell.discharging = false;  // the weirs move the solids
      return cell;
    });
    this.returned = 0;  // share of the last stream that the screens returned
    this.passed = new Float64Array(this.cells.length);
  }

  grid() { return this.cells[0].grid(); }

  /**
   * Signed mass passed by each weir in dt, all weirs solved together as in train.py.
   * Each weir passes its flow at the end of the step: Newton on the masses, with the
   * law of a gap inverted to the pressure difference.
   */
  transfers(dt) {
    const c = this.case, n = this.cells.length;
    const solids = this.cells.map(cell=>cell.solids), area = this.cells.map(cell=>cell.section);
    const total = sum(solids);
    const over = c.chambers.map(ch=>ch.weir==="overflow");
    const rise = new Float64Array(n), factor = new Float64Array(n), level = new Float64Array(n);
    for (let k=0;k<n;k++) {
      const ch = c.chambers[k];
      if (over[k]) {
        const gas = this.cells[k].flow(), bulk = c.particle_density*(1-gas.voidage);
        rise[k] = gas.height/solids[k];
        factor[k] = 2/3*c.weir_coefficient*bulk*c.width*Math.sqrt(2*GRAVITY)*dt;
      } else {
        const bulk = c.particle_density*(1-PACKED_VOIDAGE);
        const passage = c.weir_coefficient*c.width*ch.weir_height*Math.sqrt(2*bulk)*dt;
        // Scales the pressure difference to the mass that would level the beds.
        level[k] = 1/area[k]+1/area[k+1];
        factor[k] = GRAVITY*level[k]*passage**2;
      }
    }
    // after[j] = solids[j] + sum_i moves(j,i) m[i]
    const moves = (j,i)=>(i===j ? -1 : 0)+(i===j-1 ? 1 : 0)+(j===0 && i===n-1 ? this.returned : 0);
    const residual = m=>{
      const after = solids.map((v,j)=>v-m[j]+(j ? m[j-1] : this.returned*m[n-1]));
      const value = new Float64Array(n), slope = [];
      for (let k=0;k<n;k++) {
        const row = new Float64Array(n);
        if (over[k]) {
          const head = Math.max(rise[k]*after[k]-c.chambers[k].weir_height,0);
          value[k] = m[k]-factor[k]*head**1.5;
          for (let i=0;i<n;i++)
            row[i] = (i===k ? 1 : 0)-1.5*factor[k]*Math.sqrt(head)*rise[k]*moves(k,i);
        } else {
          value[k] = (after[k]/area[k]-after[k+1]/area[k+1])/level[k]-m[k]*Math.abs(m[k])/factor[k];
          for (let i=0;i<n;i++)
            row[i] = (moves(k,i)/area[k]-moves(k+1,i)/area[k+1])/level[k]
              -(i===k ? 2*Math.abs(m[k])/factor[k] : 0);
        }
        slope.push(row);
      }
      return {value,slope};
    };
    const size = v=>v.reduce((a,b)=>Math.max(a,Math.abs(b)),0);
    let m = new Float64Array(n), {value,slope} = residual(m);
    for (let iteration=0;iteration<50;iteration++) {
      const now = size(value);
      if (now<=1e-12*total) break;
      const change = eliminate(slope,value.map(v=>-v));
      let trial, next;
      for (let halving=0;halving<30;halving++) {  // halve the step until the residual falls
        next = m.map((v,i)=>v+change[i]);
        trial = residual(next);
        if (size(trial.value)<now) break;
        for (let i=0;i<n;i++) change[i] /= 2;
      }
      m = next;
      ({value,slope} = trial);
    }
    return m;
  }

  /** Split the step so that no weir passes more than SHARE of the smallest chamber at once. */
  exchange(dt) {
    const least = Math.min(...this.cells.map(cell=>cell.solids));
    const most = this.transfers(dt).reduce((a,b)=>Math.max(a,Math.abs(b)),0);
    const passes = Math.max(Math.ceil(most/(SHARE*least)),1);
    for (let i=0;i<passes;i++) this.transfer(this.transfers(dt/passes));
  }

  transfer(masses) {
    const streams = Array.from(masses,(mass,k)=>mass
      ? this.cells[k+(mass<0)].withdraw(Math.abs(mass),this.case.chambers[k].weir==="overflow")
      : null);
    for (const [k,cell] of this.cells.entries()) {
      const mass = masses[k], stream = streams[k], next = this.cells[k+1];
      if (!stream) continue;
      this.passed[k] += mass;
      if (mass<0) {  // back through the gap
        cell.receive(stream);
        continue;
      }
      if (next) {
        next.receive(stream);
        continue;
      }
      let product = stream.count;
      if (this.case.discharge==="screen-mill") {
        const screened = cell.screen(stream.count);
        product = screened.product;
        this.returned = dot(screened.back,cell.m)/mass;
        this.cells[0].receive(
          {count:screened.back,water:this.returned*stream.water,heat:this.returned*stream.heat});
        this.totals.milled += screened.milled;
        this.totals.recycled += this.returned*mass;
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
