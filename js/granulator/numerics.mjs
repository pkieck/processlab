// Implicit time step of the granulator. Array helpers are in ../common/numerics.mjs.
import {solve} from "../common/transient.mjs";
/** Backward Euler with a finite-difference Newton solve, as in model.py.
 * The last three states integrate fluxes and never affect the rates. */
export function implicit(rates,time,start,dt,scale,depth=0,trace) {
  const n = start.length, y = start.slice();
  const a = Array.from({length:n},()=>new Float64Array(n));
  const base = new Float64Array(n), shifted = new Float64Array(n), change = new Float64Array(n);
  for (let iteration=0;iteration<12;iteration++) {
    rates(time,y,base);
    for (let j=0;j<n;j++) {
      change[j] = dt*base[j]-(y[j]-start[j]);
      if (j>=n-3) {
        for (let i=0;i<n;i++) a[i][j] = Number(i===j);
        continue;
      }
      const value = y[j], h = 1e-7*Math.max(Math.abs(value),scale[j]);
      y[j] += h;
      rates(time,y,shifted);
      y[j] = value;
      for (let i=0;i<n;i++) a[i][j] = Number(i===j)-dt*(shifted[i]-base[i])/h;
    }
    solve(a,change);
    let done = true;
    for (let i=0;i<n;i++) {
      y[i] += change[i];
      if (!(Math.abs(change[i])<=1e-10*Math.max(Math.abs(y[i]),scale[i]))) done = false;
    }
    if (done) {
      trace?.push({time,dt,y});
      return y;
    }
  }
  if (depth>20) throw Error("The bed heat and water balance did not converge");
  const half = implicit(rates,time-dt/2,start,dt/2,scale,depth+1,trace);
  return implicit(rates,time,half,dt/2,scale,depth+1,trace);
}
