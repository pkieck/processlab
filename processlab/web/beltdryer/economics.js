"use strict";

// Inputs, metrics and panel rows for energy, heat losses and cost. Same structure
// and keys as for the spray dryer. See common/economics.js.
const economicsMetrics = {
  specific_cost:["Cost per product","€/kg",1,4],
  specific_cost_dry:["Cost per dry solids","€/kg",1,4],
  specific_energy:["Energy per product","kWh/kg",1/3.6e6,3],
  heat_per_water:["Heat per water evaporated","MJ/kg",1e-6,2],
  cost_rate:["Process cost","€/h",1,2],
  energy_cost:["Energy cost","€/h",1,2],
  heat_input:["Heat into air and feed","kW",0.001,1],
  fuel_power:["Heater energy bought","kW",0.001,1],
  fan_power:["Fan power","kW",0.001,1],
  recoverable_heat:["Recoverable heat","kW",0.001,1],
  recoverable_sensible:["Recoverable, sensible","kW",0.001,1],
  recoverable_latent:["Recoverable, latent","kW",0.001,1],
  unrecoverable_heat:["Unrecoverable heat","kW",0.001,1],
  exhaust_loss:["Exhaust, not recovered","kW",0.001,1],
  powder_heat:["Heat in product","kW",0.001,1],
  condensate:["Condensate recovered","kg/h",3600,1],
  recoverable_value:["Value of recoverable heat","€/h",1,2]
};

const economicsLabels = {
  energy_price:"Heat source (€/kWh)", electricity_price:"Electricity (€/kWh)",
  other_cost:"Other cost (€/h)", heater_efficiency:"Heater efficiency",
  fan_pressure:"Ducts and filters (Pa)", fan_efficiency:"Fan efficiency",
  condenser_temperature:"Condenser outlet (°C)", recovery_efficiency:"Recovery efficiency"
};

// Panel rows: metric, and whether it is a part of the row above.
const economicsRows = [
  ["specific_cost"],["specific_cost_dry",1],["cost_rate"],["energy_cost",1],
  ["specific_energy"],["heat_per_water",1],["fuel_power"],["fan_power"],
  ["heat_input"],
  ["recoverable_heat",1],["recoverable_sensible",2],["recoverable_latent",2],
  ["unrecoverable_heat",1],["exhaust_loss",2],["powder_heat",2],
  ["condensate"],["recoverable_value"]
];
