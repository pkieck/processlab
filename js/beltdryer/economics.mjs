// Energy, heat losses and process cost, ported from economics.py.
import {dryFeed} from "./case.mjs";
import {dot,sum} from "../common/numerics.mjs";
import {CA,CL,CV,LATENT,density,saturationHumidity} from "../common/gas.mjs";

/** Latent heat (J/kg) at a temperature (°C), consistent with the model's enthalpies. */
const latent = t=>LATENT+(CV-CL)*t;

/** Heat (W) that brought the wet feed from the fresh air temperature to feed_temp. */
const preheat = c=>dryFeed(c)*(c.heat_capacity+CL*c.moisture)*(c.feed_temp-c.ambient_temp);

/** Heat bought, purchased heater energy and fan power (W), energy and total cost (€/h). */
export function purchases(c,heaters,bedFans,fresh) {
  const p = c.economics;
  const bought = sum(heaters.map(q=>Math.max(q,0)))+Math.max(preheat(c),0);
  const fuel = bought/p.heater_efficiency;
  const volume = fresh*(1+c.ambient_humidity)/density(c.ambient_temp,c.ambient_humidity);
  const fan = (bedFans+volume*p.fan_pressure)/p.fan_efficiency;
  const energy = (fuel*p.energy_price+fan*p.electricity_price)/1000;
  return {bought,fuel,fan,energy,cost:energy+p.other_cost};
}

/** KPIs in SI units, costs in € per hour and per kg. See economics.py. */
export function economics(c,{heaters,bedFans,fresh,vents,product}) {
  const p = c.economics, ambient = c.ambient_temp;
  const {bought,fuel,fan,energy,cost} = purchases(c,heaters,bedFans,fresh);
  const heatInput = sum(heaters)+preheat(c);

  // The vented streams meet in one duct.
  const air = sum(vents.air), vapour = dot(vents.air,vents.humidity);
  const sensibleHeat = sum(vents.air.map((a,i)=>a*(CA+CV*vents.humidity[i])*vents.temperature[i]));
  const capacity = CA*air+CV*vapour;
  const added = vapour-fresh*c.ambient_humidity;  // water the dryer put into the air
  const exhaust = sensibleHeat-capacity*ambient+added*latent(ambient);

  // Condense down to saturation at the condenser outlet, at most the water added.
  const cold = Math.max(p.condenser_temperature,ambient);
  const condensate = Math.min(Math.max(vapour-air*saturationHumidity(cold),0),Math.max(added,0));
  const sensible = p.recovery_efficiency*Math.max(sensibleHeat-capacity*cold,0);
  const condensing = p.recovery_efficiency*condensate*latent(cold);
  const recoverable = sensible+condensing;

  const solids = dryFeed(c), mass = solids*(1+product.loading);
  const powderHeat = solids*(c.heat_capacity+CL*product.loading)*(product.temperature-ambient);
  return {
    specific_cost:cost/(3600*mass),
    specific_cost_dry:cost/(3600*solids),
    specific_energy:(fuel+fan)/mass,
    heat_per_water:added>0 ? bought/added : null,
    heat_input:heatInput,
    fuel_power:fuel,
    fan_power:fan,
    recoverable_sensible:sensible,
    recoverable_latent:condensing,
    recoverable_heat:recoverable,
    condensate:p.recovery_efficiency*condensate,
    exhaust_loss:exhaust-recoverable,
    powder_heat:powderHeat,
    unrecoverable_heat:exhaust-recoverable+powderHeat,
    energy_cost:energy,
    cost_rate:cost,
    recoverable_value:recoverable/p.heater_efficiency*p.energy_price/1000
  };
}
