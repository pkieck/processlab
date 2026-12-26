// Utility purchases and exhaust heat recovery, as in processlab/common/economics.py.
import {latentHeat} from "./gas.mjs";

/** Purchased heater and fan power (W), energy and total cost (€/h). */
export function purchaseEnergy(prices,heat,airPower) {
  const fuel = heat/prices.heater_efficiency;
  const fan = airPower/prices.fan_efficiency;
  const energy = (fuel*prices.energy_price+fan*prices.electricity_price)/1000;
  return {fuel,fan,energy,cost:energy+prices.other_cost};
}

/** Sensible, latent and total heat recovered (W) at the condenser outlet. */
export function recoverHeat(efficiency,cooling,condensate,temperature) {
  const sensible = efficiency*cooling;
  const condensing = efficiency*condensate*latentHeat(temperature);
  return {sensible,condensing,recoverable:sensible+condensing};
}
