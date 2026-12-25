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

// Ranges of the Reynolds number with a and b, table of Löffler (1988). a and b hold at the
// geometric middle of a range, and up to 1 and from 90 in the open ranges.
const IMPACT = [[0,1,0.65,3.7],[1,30,1.24,1.95],[30,50,1.03,2.07],[50,90,0.506,1.84],[90,Infinity,0.25,2]];
const IMPACT_AT = IMPACT.map(([low,high],i)=>
  Math.log(i===0 ? 1 : i===IMPACT.length-1 ? 90 : Math.sqrt(low*high)));

/** (St / (St + a))^b with a and b interpolated in log Re, so there are no jumps. */
export function impingement(stokes,reynolds) {
  const at = Math.log(Math.max(reynolds,1e-300)), last = IMPACT.length-1;
  let i = 1;
  while (i<last && at>IMPACT_AT[i]) i++;
  const w = Math.min(Math.max((at-IMPACT_AT[i-1])/(IMPACT_AT[i]-IMPACT_AT[i-1]),0),1);
  const a = IMPACT[i-1][2]+w*(IMPACT[i][2]-IMPACT[i-1][2]);
  const b = IMPACT[i-1][3]+w*(IMPACT[i][3]-IMPACT[i-1][3]);
  return (stokes/(stokes+a))**b;
}
