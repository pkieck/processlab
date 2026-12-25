// Fluidized bed closures. The gas properties are in ../common/gas.mjs.
import {GRAVITY} from "../common/gas.mjs";

export const RHO_WATER = 1000;
export const PACKED_VOIDAGE = 0.4, DILUTE_VOIDAGE = 0.95;

export const archimedes = (d,particle,rho,mu)=>GRAVITY*d**3*rho*(particle-rho)/mu**2;
export const minimumFluidization = ar=>Math.sqrt(33.7**2+0.0408*ar)-33.7;

export function terminal(ar) {
  const size = Math.cbrt(ar);
  return size/(18/size**2+0.591/Math.sqrt(size));
}

export function expansion(re,ar) {
  const voidage = ((18*re+0.36*re**2)/ar)**0.21;
  return Math.min(DILUTE_VOIDAGE,Math.max(PACKED_VOIDAGE,voidage));
}

const IMPACT = [[1,0.65,3.7],[30,1.24,1.95],[50,1.03,2.07],[90,0.506,1.84],[Infinity,0.25,2]];

export function impingement(stokes,reynolds) {
  const [,a,b] = IMPACT.find(([limit])=>reynolds<limit);
  return (stokes/(stokes+a))**b;
}
