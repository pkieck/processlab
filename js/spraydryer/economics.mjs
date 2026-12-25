// Energy, heat losses and process cost, ported from economics.py.
import {density,PRESSURE} from "./flow.mjs";
import {sum} from "./mesh.mjs";

// The bundle shares one scope with the other modules, so names here are distinct.
const AIR_HEAT = 1005, VAPOUR_HEAT = 1860, DRY_HEAT = 1500, WATER_HEAT = 4180, VAPORISATION = 2.5e6;
// Per-product figures need this share of the fed solids to be leaving as powder.
const PRODUCING = 0.1;
export const SENSITIVE = ["specific_cost","specific_energy","recoverable_heat"];

/** Latent heat (J/kg) at a temperature (°C), consistent with the model's enthalpies. */
const latent = t=>VAPORISATION+(VAPOUR_HEAT-WATER_HEAT)*t;

/** Vapour per dry air over water at 1 atm. Capped just below boiling. */
function saturated(t) {
  const vapour = Math.min(133.322*10**(8.07131-1730.63/(233.426+t)),0.999*PRESSURE);
  return 0.622*vapour/(PRESSURE-vapour);
}

/** KPIs in SI units, costs in € per hour and per kg. See economics.py. */
export function economics(p,inlet,feed,out,powder,wall) {
  const ambient = p.ambient_temperature;
  const [airIn,vapourIn,heatIn] = inlet, [solidsIn,waterIn,feedHeatIn] = feed;
  const [air,vapour,heat] = out, [solids,water,powderHeatOut] = powder;
  // Heat above ambient handed to each stream before it enters.
  const warming = heatIn.map((h,j)=>h-(AIR_HEAT*airIn[j]+VAPOUR_HEAT*vapourIn[j])*ambient);
  const preheat = feedHeatIn.map((h,j)=>h-(DRY_HEAT*solidsIn[j]+WATER_HEAT*waterIn[j])*ambient);
  const heatInput = sum(warming)+sum(preheat);
  // Streams colder than ambient are not billed.
  const bought = sum(warming.map(v=>Math.max(v,0)))+sum(preheat.map(v=>Math.max(v,0)));

  // Exhaust and powder above ambient.
  const capacity = AIR_HEAT*air+VAPOUR_HEAT*vapour;
  const added = vapour-sum(vapourIn);  // water the dryer put into the air
  const exhaust = heat-capacity*ambient+added*latent(ambient);
  const powderHeat = powderHeatOut-(DRY_HEAT*solids+WATER_HEAT*water)*ambient;

  // Cool the exhaust to the condenser outlet. Water condenses down to
  // saturation there, at most the amount the dryer added.
  const cold = p.condenser_temperature;
  const condensate = Math.min(Math.max(vapour-air*saturated(cold),0),Math.max(added,0));
  const sensible = p.recovery_efficiency*Math.max(heat-capacity*cold,0);
  const condensing = p.recovery_efficiency*condensate*latent(cold);
  const recoverable = sensible+condensing;
  const wallLoss = -wall, unrecoverable = exhaust-recoverable+wallLoss+powderHeat;

  // Fan power for the whole plant, at the volume of the inlet air at ambient.
  const fed = sum(airIn)+sum(vapourIn), humidity = sum(vapourIn)/sum(airIn);
  const fan = fed/density(ambient,humidity)*p.fan_pressure/p.fan_efficiency;

  const fuel = bought/p.heater_efficiency;
  const energyCost = (fuel*p.energy_price+fan*p.electricity_price)/1000;
  const cost = energyCost+p.other_cost;
  const total = sum(solidsIn), producing = total>0 && solids>PRODUCING*total;
  const product = solids+water, fedWater = PRODUCING*sum(waterIn);
  return {
    specific_cost:producing ? cost/(3600*product) : null,
    specific_cost_dry:producing ? cost/(3600*solids) : null,
    specific_energy:producing ? (fuel+fan)/product : null,
    heat_per_water:producing && added>fedWater && fedWater>0 ? bought/added : null,
    heat_input:heatInput,
    fuel_power:fuel,
    fan_power:fan,
    recoverable_sensible:sensible,
    recoverable_latent:condensing,
    recoverable_heat:recoverable,
    condensate:p.recovery_efficiency*condensate,
    exhaust_loss:exhaust-recoverable,
    wall_loss:wallLoss,
    powder_heat:powderHeat,
    unrecoverable_heat:unrecoverable,
    heat_storage:heatInput-recoverable-unrecoverable,
    energy_cost:energyCost,
    cost_rate:cost,
    recoverable_value:recoverable/p.heater_efficiency*p.energy_price/1000
  };
}
