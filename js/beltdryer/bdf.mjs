/* Adapted from SciPy integrate/_ivp/bdf.py and common.py.
Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above
   copyright notice, this list of conditions and the following
   disclaimer in the documentation and/or other materials provided
   with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/
import {factor} from "./numerics.mjs";

// Forward integration for a single layer. Same NDF coefficients and error
// control as solve_ivp(method="BDF") in model.py, with a small dense Jacobian.
const RTOL = 1e-4, ATOL = 1e-6, EPS = Number.EPSILON;
const KAPPA = [0,-0.185,-1/9,-0.0823,-0.0415,0];
const GAMMA = [0];
for (let q=1;q<=5;q++) GAMMA.push(GAMMA[q-1]+1/q);
const ALPHA = GAMMA.map((g,q)=>(1-KAPPA[q])*g);
const ERROR = GAMMA.map((g,q)=>KAPPA[q]*g+1/(q+1));

function norm(v,y) {
  let total = 0;
  for (let i=0;i<v.length;i++) total += (v[i]/(ATOL+RTOL*Math.abs(y[i])))**2;
  return Math.sqrt(total/v.length);
}

function initialStep(fun,y,f,end) {
  const d0 = norm(y,y), d1 = norm(f,y);
  const h = Math.min(end,Math.min(d0,d1)<1e-5 ? 1e-6 : 0.01*d0/d1);
  const slope = fun(h,y.map((v,i)=>v+h*f[i]));
  const d2 = norm(slope.map((v,i)=>v-f[i]),y)/h;
  const trial = Math.max(d1,d2)<=1e-15 ? Math.max(1e-6,h*1e-3) : Math.sqrt(0.01/Math.max(d1,d2));
  return Math.min(100*h,trial,end);
}

// A direction-sensitive finite difference per state variable. Retain the
// perturbation scales when the Newton solve asks for a fresh Jacobian.
function jacobian(fun,time,y,steps) {
  const n = y.length, base = fun(time,y);
  const matrix = Array.from({length:n},()=>new Float64Array(n));
  for (let j=0;j<n;j++) {
    const scale = (base[j]>=0 ? 1 : -1)*Math.max(ATOL,Math.abs(y[j]));
    function column(step) {
      const trial = y.slice();
      trial[j] += step*scale;
      const h = trial[j]-y[j], f = fun(time,trial);
      let diff = 0, size = Math.abs(base[0]);
      for (let i=0;i<n;i++) {
        const change = Math.abs(f[i]-base[i]);
        if (change>diff) {
          diff = change;
          size = Math.max(Math.abs(f[i]),Math.abs(base[i]));
        }
      }
      return {f,h,diff,size};
    }
    let col = column(steps[j]);
    if (col.diff<EPS**0.875*col.size) {
      const wider = column(steps[j]*10);
      if (col.diff*wider.size<wider.diff*col.size) {
        col = wider;
        steps[j] *= 10;
      }
    }
    if (col.diff<EPS**0.75*col.size) steps[j] *= 10;
    if (col.diff>EPS**0.25*col.size) steps[j] = Math.max(1000*EPS,steps[j]*0.1);
    for (let i=0;i<n;i++) matrix[i][j] = (col.f[i]-base[i])/col.h;
  }
  return matrix;
}

/** Re-express the backward differences on a grid with step multiplied by ratio.
 * Evaluate the polynomial at the new nodes, then take successive differences. */
function rescale(d,q,ratio) {
  const n = d[0].length;
  const values = [new Float64Array(n)];  // constant term cancels
  for (let j=1;j<=q;j++) {
    const at = new Float64Array(n);
    let weight = 1;
    for (let i=1;i<=q;i++) {
      weight *= (i-1-ratio*j)/i;
      for (let k=0;k<n;k++) at[k] += weight*d[i][k];
    }
    values.push(at);
  }
  for (let i=1;i<=q;i++) {
    for (let j=q;j>=i;j--)
      for (let k=0;k<n;k++) values[j][k] = values[j-1][k]-values[j][k];
    d[i] = values[i];
  }
}

function correct(fun,time,predict,c,psi,solve) {
  const y = predict.slice(), delta = new Float64Array(y.length);
  let previous;
  for (let i=0;i<4;i++) {
    const f = fun(time,y);
    for (let k=0;k<y.length;k++) f[k] = c*f[k]-psi[k]-delta[k];
    const change = solve(f), size = norm(change,predict), rate = size/previous;
    if (!Number.isFinite(size) || (i && (rate>=1 || rate**(4-i)/(1-rate)*size>0.01))) return null;
    for (let k=0;k<y.length;k++) {
      y[k] += change[k];
      delta[k] += change[k];
    }
    if (!size || (i && rate/(1-rate)*size<0.01)) return {y,delta,iterations:i+1};
    previous = size;
  }
  return null;
}

/** Return the solution at intervals+1 equally spaced times, using the accepted
 * step's polynomial for output. Integration steps are independent of reporting. */
export function integrate(fun,start,end,intervals) {
  const n = start.length, f = fun(0,start);
  const steps = new Float64Array(n).fill(Math.sqrt(EPS));
  let jac = jacobian(fun,0,start,steps), solve = null;
  let time = 0, h = initialStep(fun,start,f,end), order = 1, equal = 0;
  const d = Array.from({length:8},()=>new Float64Array(n));
  d[0].set(start);
  d[1] = f.map(v=>v*h);
  const samples = [start];
  while (time<end) {
    let fresh = false, trial, safety, error;
    while (true) {
      const next = Math.min(time+h,end);
      if (!(next>time)) throw Error("Required step size is less than spacing between numbers.");
      if (time+h>end) {
        rescale(d,order,(end-time)/h);
        equal = 0;
        solve = null;
      }
      h = next-time;
      const predict = d[0].slice(), psi = new Float64Array(n);
      for (let j=1;j<=order;j++) for (let k=0;k<n;k++) {
        predict[k] += d[j][k];
        psi[k] += d[j][k]*GAMMA[j];
      }
      for (let k=0;k<n;k++) psi[k] /= ALPHA[order];
      const c = h/ALPHA[order];
      while (true) {
        solve ??= factor(jac.map((row,i)=>row.map((v,j)=>Number(i===j)-c*v)));
        trial = correct(fun,next,predict,c,psi,solve);
        if (trial || fresh) break;
        jac = jacobian(fun,next,predict,steps);
        fresh = true;
        solve = null;
      }
      let ratio = 0.5;
      if (trial) {
        safety = 8.1/(8+trial.iterations);
        error = ERROR[order]*norm(trial.delta,trial.y);
        if (error<=1) {
          time = next;
          break;
        }
        ratio = Math.max(0.2,safety*error**(-1/(order+1)));
      } else solve = null;
      h *= ratio;
      rescale(d,order,ratio);
      equal = 0;
    }
    for (let k=0;k<n;k++) {
      d[order+2][k] = trial.delta[k]-d[order+1][k];
      d[order+1][k] = trial.delta[k];
      for (let j=order;j>=0;j--) d[j][k] += d[j+1][k];
    }
    if (++equal>=order+1) {
      // Pick the order which permits the longest next step.
      let best = 0, chosen = order;
      for (let q=Math.max(1,order-1);q<=Math.min(5,order+1);q++) {
        const estimate = q===order ? error : ERROR[q]*norm(d[q+1],trial.y);
        const growth = estimate**(-1/(q+1));
        if (growth>best) { best = growth; chosen = q; }
      }
      order = chosen;
      const ratio = Math.min(10,safety*best);
      h *= ratio;
      rescale(d,order,ratio);
      equal = 0;
      solve = null;
    }
    while (samples.length<=intervals) {
      const at = samples.length===intervals ? end : samples.length*(end/intervals);
      if (at>time) break;
      const sample = d[0].slice();
      let weight = 1;
      for (let j=1;j<=order;j++) {
        weight *= (at-time+h*(j-1))/(h*j);
        for (let k=0;k<n;k++) sample[k] += weight*d[j][k];
      }
      samples.push(sample);
    }
  }
  return samples;
}
