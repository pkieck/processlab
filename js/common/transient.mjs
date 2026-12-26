/** Solve a small dense system in place by Gaussian elimination with partial pivoting. */
export function solve(a,b) {
  const n = b.length;
  for (let k=0;k<n;k++) {
    let p = k;
    for (let i=k+1;i<n;i++) if (Math.abs(a[i][k])>Math.abs(a[p][k])) p = i;
    if (p!==k) {
      [a[k],a[p]] = [a[p],a[k]];
      [b[k],b[p]] = [b[p],b[k]];
    }
    const row = a[k];
    if (!row[k]) throw Error("The linear system is singular");
    for (let i=k+1;i<n;i++) {
      const target = a[i], factor = target[k]/row[k];
      if (!factor) continue;
      for (let j=k+1;j<n;j++) target[j] -= factor*row[j];
      b[i] -= factor*b[k];
    }
  }
  for (let i=n-1;i>=0;i--) {
    for (let j=i+1;j<n;j++) b[i] -= a[i][j]*b[j];
    b[i] /= a[i][i];
  }
}

/** Replay a single checkpoint interval at a time, in reverse order. */
export function* reverseSegments(points,replay) {
  for (let i=points.length-1;i>0;i--) {
    const events = replay(points[i-1],points[i]);
    while (events.length) yield [i,events.pop()];
  }
}

export function transposeSolve(matrix,seed) {
  const rows = matrix.map((_,j)=>Float64Array.from(matrix,row=>row[j]));
  const result = seed.slice();
  solve(rows,result);
  return result;
}

/** Differentiate the converged residual of each accepted backward Euler step. */
export function backwardEulerAdjoint(trace,rates,scale,seed) {
  const n = seed.length, terms = [];
  const high = new Float64Array(n), low = new Float64Array(n);
  let weights = seed;
  for (let k=trace.length-1;k>=0;k--) {
    const {time,dt,y} = trace[k];
    const rows = Array.from(y,(v,j)=>{
      const h = 1e-6*Math.max(Math.abs(v),scale[j]);
      y[j] = v+h;
      rates(time,y,high);
      y[j] = v-h;
      rates(time,y,low);
      y[j] = v;
      return high.map((x,i)=>Number(i===j)-dt*(x-low[i])/(2*h));
    });
    weights = weights.slice();
    solve(rows,weights);
    terms.push({time,z:weights.map(v=>dt*v),y});
  }
  return {weights,terms};
}

/** Integrate the linear interpolant or sum prorated interval totals. */
export function windowWeights(times,fraction,increments) {
  const weights = new Float64Array(times.length);
  if (!fraction) {
    weights[times.length-1] = 1;
    return weights;
  }
  const duration = (times.at(-1)-times[0])*fraction;
  for (let i=1;i<times.length;i++) {
    const dt = times[i]-times[i-1];
    const span = Math.min(dt,Math.max(0,duration-(times.at(-1)-times[i])));
    if (increments) weights[i] = span/dt;
    else {
      const left = 0.5*(span/dt)*(span/duration);
      weights[i-1] += left;
      weights[i] += span/duration-left;
    }
  }
  return weights;
}
