// Dashboard records in the same units and order as Belt.records in model.py.
import {bulkDensity,dryFeed} from "./case.mjs";
import {dot,sum} from "../common/numerics.mjs";
import {CA,CL,CV,GRAVITY,LATENT,density,gasEnthalpy,relativeHumidity} from "../common/gas.mjs";
import {economics} from "./economics.mjs";
import {Bed,FINE,trapezoid} from "./model.mjs";
import {drawnFrom,solveNetwork} from "./network.mjs";

const FOG = 1.05;
const range = values=>[Math.min(...values),Math.max(...values)];

export class Belt extends Bed {
  grid() {
    return {
      length:this.length,height:this.height,layers:this.case.layers,
      diameters:this.d.map(d=>d*1e6),shares:this.share,sauter:this.sauter*1e6,
      residence:this.length/this.speed/60,dry_feed:dryFeed(this.case)*3600,
      zones:this.case.zones.map(({name,length,direction,recirculation,supply})=>
        ({name,length,direction,recirculation,supply}))
    };
  }

  frame(x,index,run,pressure,i) {
    const c = this.case, zone = c.zones[index], n = this.d.length;
    const {layers,temp,humidity,drops} = run.stations[i];
    const up = zone.direction==="up", last = up ? c.layers-1 : 0;
    const flux = run.flux[i*FINE], bed = sum(drops);
    const moisture = [], solidTemp = [], classMoisture = [], classTemp = [];
    const byClass = Array(n).fill(0);
    let above = 0, volume = 0, heat = 0, energy = 0;
    for (const y of layers) {
      let cp = 0, enthalpy = 0;
      for (let k=0;k<n;k++) {
        const part = this.share[k], capacity = part*(c.heat_capacity+CL*y[k]);
        cp += capacity;
        enthalpy += capacity*y[n+k];
        if (y[k]>c.target_moisture) above += part;
        volume += this.volume(y[k])*part;
        byClass[k] += y[k];
      }
      heat += cp;
      energy += enthalpy;
      moisture.push(dot(this.share,y));
      solidTemp.push(enthalpy/cp);
      classMoisture.push(Array.from(y.subarray(0,n)));
      classTemp.push(Array.from(y.subarray(n)));
    }
    const mid = Array(c.layers);
    let downstream = up ? 0 : pressure-bed;
    for (let j=0;j<c.layers;j++) {
      const k = up ? last-j : j;
      mid[k] = downstream+drops[k]/2;
      downstream += drops[k];
    }
    const rh = temp.map((t,k)=>relativeHumidity(t,humidity[k]));
    return {
      x,time:x/this.speed/60,zone:index,moisture:sum(moisture)/c.layers,temperature:energy/heat,
      exhaust_temp:temp[last],exhaust_humidity:humidity[last],exhaust_rh:rh[last],
      drying_rate:flux*(humidity[last]-run.humidity)*3600,above_target:above/c.layers,
      velocity:flux*(1+run.humidity)/density(zone.air_temp,run.humidity),
      bed_drop:bed,belt_drop:pressure-bed,bed_height:this.height*volume/c.layers,
      by_class:byClass.map(v=>v/c.layers),
      fields:{moisture,solid_temp:solidTemp,gas_temp:temp,gas_humidity:humidity,gas_rh:rh,pressure:mid},
      class_moisture:classMoisture,class_temp:classTemp
    };
  }

  solve() { return solveNetwork(this); }

  *records() {
    const c = this.case, {share,runs,pressure} = this.solve();
    const ambient = gasEnthalpy(c.ambient_temp,c.ambient_humidity);
    const exhausts = runs.map(run=>run.enthalpy), air = runs.map(run=>run.air*c.width);
    const drawn = drawnFrom(share,air), weight = bulkDensity(c)*this.height*GRAVITY;
    const zones = [], warnings = [];
    let start = 0, product;
    for (const [k,zone] of c.zones.entries()) {
      const {name,length,air_temp} = zone;
      const run = runs[k], {humidity,exhaust,enthalpy} = run, p = pressure[k];
      const frames = run.stations.map((_,i)=>
        this.frame(start+length*i/this.stations[k],k,run,p,i));
      // Include both endpoints in zone integrals but emit each boundary only once.
      yield* frames.slice(k ? 1 : 0);
      product = frames.at(-1);
      const evaporation = air[k]*(exhaust-humidity);
      const sampled = trapezoid(frames.map(f=>f.drying_rate/3600))*length*c.width;
      const fresh = 1-sum(share[k]), mixed = fresh*ambient+dot(share[k],exhausts);
      const heater = air[k]*(gasEnthalpy(air_temp,humidity)-mixed);
      const temp = (enthalpy-LATENT*exhaust)/(CA+CV*exhaust);
      if (zone.direction==="up" && frames.some(f=>f.bed_drop>weight*(1+f.moisture)))
        warnings.push(name+": upward air lifts the bed (pressure drop above weight)");
      if (frames.some(f=>f.exhaust_rh>FOG))
        warnings.push(name+": air saturates inside the bed. Fog is not modelled");
      if (heater< -1e-6*air[k]*Math.abs(mixed))
        warnings.push(name+": the mixed supply air is hotter than the set temperature. The heater duty is negative");
      zones.push({
        name,start,end:start+length,inlet_humidity:humidity,air:air[k]*3600,
        fresh:air[k]*fresh*3600,vent:(air[k]-drawn[k])*3600,
        exhaust_temp:temp,exhaust_humidity:exhaust,exhaust_rh:relativeHumidity(temp,exhaust),
        evaporation:evaporation*3600,heater:heater/1000,pressure_drop:p,
        bed_drop:range(frames.map(f=>f.bed_drop)),velocity:range(frames.map(f=>f.velocity)),
        fan:p*zone.velocity*length*c.width/1000,moisture_out:product.moisture,
        balance:(sampled-evaporation)*3600
      });
      start += length;
    }
    const total = key=>sum(zones.map(z=>z[key]));
    const evaporation = total("evaporation"), heater = total("heater");
    for (const z of zones) z.balance /= Math.max(evaporation,1e-12);
    const {moisture,above_target,by_class,temperature,bed_height} = product;
    const [moisture_min,moisture_max] = range(product.class_moisture.flat());
    const dry = dryFeed(c)*3600, water = dry*(c.moisture-moisture);
    if (moisture>c.target_moisture) warnings.push("Mean product water loading is above the target");
    const vented = total("vent"), fresh = total("fresh");
    const column = (key,scale=1)=>zones.map(z=>z[key]*scale);
    const costs = economics(c,{
      heaters:column("heater",1000),bedFans:total("fan")*1000,fresh:fresh/3600,
      vents:{air:column("vent",1/3600),humidity:column("exhaust_humidity"),temperature:column("exhaust_temp")},
      product:{loading:moisture,temperature}
    });
    const spent = costs.recoverable_heat+costs.unrecoverable_heat;
    yield {summary:{
      moisture,moisture_min,moisture_max,above_target,by_class,by_layer:product.fields.moisture,
      temperature,bed_height,evaporation,heater,fan:total("fan"),
      specific_energy:evaporation>0 ? heater*3600/evaporation : null,
      product:dry*(1+moisture),fresh_air:fresh,
      vent_humidity:sum(zones.map(z=>z.vent*z.exhaust_humidity))/vented,
      economics:costs,marches:this.marches,zones,warnings,
      errors:{water:(evaporation-water)/Math.max(water,1e-12),air:(vented-fresh)/vented,
        energy:(costs.heat_input-spent)/Math.max(Math.abs(costs.heat_input),1e-12)}
    }};
  }
}
