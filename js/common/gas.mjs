// Humid air at 1 atm for the granulator and the belt dryer, as in processlab/gas.py.
// SI units with temperatures in °C. The spray dryer has its own in flow.mjs and dryer.mjs.
export const PRESSURE = 101325, GRAVITY = 9.81;
const GAS_CONSTANT = 287.05;  // dry air, J/(kg K)

/** Humid air density (kg/m³) at 1 atm from temperature (°C) and kg vapour/kg dry air. */
export function density(temperature,humidity) {
  return PRESSURE*(1+humidity)/(GAS_CONSTANT*(temperature+273.15)*(1+humidity/0.622));
}

/** Air dynamic viscosity (Pa s) from gas temperature (°C), Sutherland's law. */
export function viscosity(temperature) {
  const kelvin = temperature+273.15, t = kelvin/273;
  return 1.716e-5*t*Math.sqrt(t)*(273+111)/(kelvin+111);
}

/** Saturation pressure of water (Pa), Antoine. */
const vapourPressure = t=>133.322*10**(8.07131-1730.63/(233.426+t));

/** Vapour per dry air over water at 1 atm. Capped just below boiling. */
export function saturationHumidity(t) {
  const vapour = Math.min(vapourPressure(t),0.999*PRESSURE);
  return 0.622*vapour/(PRESSURE-vapour);
}

export const CA = 1005, CV = 1860, CL = 4180, LATENT = 2.5e6;
export const PRANDTL = 0.7, SCHMIDT = 0.6;

export const relativeHumidity = (t,y)=>PRESSURE*y/(0.622+y)/vapourPressure(t);

/** Nusselt or Sherwood number of a particle in a packed or expanded bed (Gnielinski). */
export function bedTransfer(reynolds,voidage,number) {
  const re = Math.max(reynolds/voidage,1e-12);
  const laminar = 0.664*Math.sqrt(re)*number**(1/3);
  const turbulent = 0.037*re**0.8*number/(1+2.443*re**-0.1*(number**(2/3)-1));
  return (1+1.5*(1-voidage))*(2+Math.hypot(laminar,turbulent));
}

export const gasEnthalpy = (t,y)=>(CA+CV*y)*t+LATENT*y;
