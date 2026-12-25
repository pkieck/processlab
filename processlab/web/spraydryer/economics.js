"use strict";

// Inputs, metrics and panel rows for energy, heat losses and cost. See common/economics.js.
const economicsMetrics = {
  specific_cost:["Cost per powder","€/kg",1,3],
  specific_cost_dry:["Cost per dry solids","€/kg",1,3],
  specific_energy:["Energy per powder","kWh/kg",1/3.6e6,2],
  heat_per_water:["Heat per water evaporated","MJ/kg",1e-6,2],
  cost_rate:["Process cost","€/h",1,2],
  energy_cost:["Energy cost","€/h",1,2],
  heat_input:["Heat into feed streams","kW",0.001,2],
  fuel_power:["Heater energy bought","kW",0.001,2],
  fan_power:["Fan power","kW",0.001,2],
  recoverable_heat:["Recoverable heat","kW",0.001,2],
  recoverable_sensible:["Recoverable, sensible","kW",0.001,2],
  recoverable_latent:["Recoverable, latent","kW",0.001,2],
  unrecoverable_heat:["Unrecoverable heat","kW",0.001,2],
  exhaust_loss:["Exhaust, not recovered","kW",0.001,2],
  wall_loss:["Wall loss","kW",0.001,2],
  powder_heat:["Heat in powder","kW",0.001,2],
  heat_storage:["Heat stored in chamber","kW",0.001,2],
  condensate:["Condensate recovered","g/s",1000,2],
  recoverable_value:["Value of recoverable heat","€/h",1,2]
};

const economicsLabels = {
  energy_price:"Heat source (€/kWh)", electricity_price:"Electricity (€/kWh)",
  other_cost:"Other cost (€/h)", heater_efficiency:"Heater efficiency",
  fan_pressure:"Plant pressure drop (Pa)", fan_efficiency:"Fan efficiency",
  ambient_temperature:"Ambient temperature (°C)",
  condenser_temperature:"Condenser outlet (°C)", recovery_efficiency:"Recovery efficiency"
};

// Panel rows: metric, and whether it is a part of the row above.
const economicsRows = [
  ["specific_cost"],["specific_cost_dry",1],["cost_rate"],["energy_cost",1],
  ["specific_energy"],["heat_per_water",1],["fuel_power"],["fan_power"],
  ["heat_input"],
  ["recoverable_heat",1],["recoverable_sensible",2],["recoverable_latent",2],
  ["unrecoverable_heat",1],["exhaust_loss",2],["wall_loss",2],["powder_heat",2],
  ["heat_storage",1],["condensate"],["recoverable_value"]
];
