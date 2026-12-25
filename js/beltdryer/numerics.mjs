// Linear algebra and time series of the belt dryer. Array helpers are in ../common/numerics.mjs.
export const vector = (length,f)=>Float64Array.from({length},(_,i)=>f(i));

/** Dense LU with partial pivoting. Keep the factors for successive Newton iterations. */
export function factor(a) {
  const n = a.length, pivots = new Int32Array(n);
  for (let k=0;k<n;k++) {
    let p = k;
    for (let i=k+1;i<n;i++) if (Math.abs(a[i][k])>Math.abs(a[p][k])) p = i;
    pivots[k] = p;
    if (p!==k) [a[k],a[p]] = [a[p],a[k]];
    const row = a[k];
    if (!row[k] || !Number.isFinite(row[k])) throw Error("The linear system is singular");
    for (let i=k+1;i<n;i++) {
      const target = a[i], multiple = target[k] /= row[k];
      for (let j=k+1;j<n;j++) target[j] -= multiple*row[j];
    }
  }
  return b=>{
    for (let i=0;i<n;i++) {
      const p = pivots[i];
      if (p!==i) [b[i],b[p]] = [b[p],b[i]];
    }
    for (let i=0;i<n;i++) for (let j=0;j<i;j++) b[i] -= a[i][j]*b[j];
    for (let i=n-1;i>=0;i--) {
      for (let j=i+1;j<n;j++) b[i] -= a[i][j]*b[j];
      b[i] /= a[i][i];
    }
    return b;
  };
}

/** Shape-preserving cubic Hermite interpolation on the evenly spaced gas samples.
 * Interior tangents use harmonic means, with zero slope at a turning point. */
export function history(duration,...series) {
  const last = series[0].length-1, h = duration/last;
  const endpoint = (a,b)=>Math.sign(a)*Math.max(0,Math.min(3*Math.abs(a),Math.sign(a)*(3*a-b)/2));
  const tangents = series.map(values=>{
    const d = vector(last,i=>values[i+1]-values[i]);
    return vector(last+1,i=>{
      if (!i) return endpoint(d[0],d[1]);
      if (i===last) return endpoint(d[last-1],d[last-2]);
      const a = d[i-1], b = d[i];
      return a*b<=0 ? 0 : 2*a*b/(a+b);
    });
  });
  return time=>{
    const pos = time/h, i = Math.min(last-1,Math.floor(pos)), s = pos-i;
    return series.map((v,k)=>{
      const m = tangents[k], delta = v[i+1]-v[i];
      return v[i]+s*(m[i]+s*(3*delta-2*m[i]-m[i+1]+s*(m[i]+m[i+1]-2*delta)));
    });
  };
}
