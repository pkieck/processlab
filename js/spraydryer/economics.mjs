// Energy, heat losses and process cost, ported from economics.py.
import {purchaseEnergy,recoverHeat} from "../common/economics.mjs";
import {CA,CL,CV,density,latentHeat,saturationHumidity} from "../common/gas.mjs";
import {sum} from "../common/numerics.mjs";

const DRY_HEAT = 1500;
// Per-product figures need this share of the fed solids to be leaving as powder.
const PRODUCING = 0.1;
export const SENSITIVE = ["specific_cost","specific_energy","recoverable_heat"];

/** KPIs in SI units, costs in € per hour and per kg. See economics.py. */
export function economics(p,inlet,feed,out,powder,wall) {
  const ambient = p.ambient_temperature;
  const [airIn,vapourIn,heatIn] = inlet, [solidsIn,waterIn,feedHeatIn] = feed;
  const [air,vapour,heat] = out, [solids,water,powderHeatOut] = powder;
  // Heat above ambient handed to each stream before it enters.
  const warming = heatIn.map((h,j)=>h-(CA*airIn[j]+CV*vapourIn[j])*ambient);
  const preheat = feedHeatIn.map((h,j)=>h-(DRY_HEAT*solidsIn[j]+CL*waterIn[j])*ambient);
  const heatInput = sum(warming)+sum(preheat);
  // Streams colder than ambient are not billed.
  const bought = sum(warming.map(v=>Math.max(v,0)))+sum(preheat.map(v=>Math.max(v,0)));

  // Exhaust and powder above ambient.
  const capacity = CA*air+CV*vapour;
  const added = vapour-sum(vapourIn);  // water the dryer put into the air
  const exhaust = heat-capacity*ambient+added*latentHeat(ambient);
  const powderHeat = powderHeatOut-(DRY_HEAT*solids+CL*water)*ambient;

  // Cool the exhaust to the condenser outlet. Water condenses down to
  // saturation there, at most the amount the dryer added.
  const cold = p.condenser_temperature;
  const condensate = Math.min(Math.max(vapour-air*saturationHumidity(cold),0),Math.max(added,0));
  const {sensible,condensing,recoverable} = recoverHeat(
    p.recovery_efficiency,Math.max(heat-capacity*cold,0),condensate,cold
  );
  const wallLoss = -wall, unrecoverable = exhaust-recoverable+wallLoss+powderHeat;

  // Fan power for the whole plant, at the volume of the inlet air at ambient.
  const fed = sum(airIn)+sum(vapourIn), humidity = sum(vapourIn)/sum(airIn);
  const airPower = fed/density(ambient,humidity)*p.fan_pressure;
  const {fuel,fan,energy:energyCost,cost} = purchaseEnergy(p,bought,airPower);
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
