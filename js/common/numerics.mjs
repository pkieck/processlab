// Array helpers and the normal distribution for the granulator and the belt dryer.
export const sum = a=>{
  let s = 0;
  for (let i=0;i<a.length;i++) s += a[i];
  return s;
};

export function dot(a,b) {
  let s = 0;
  for (let i=0;i<a.length;i++) s += a[i]*b[i];
  return s;
}

/** Standard normal CDF. Integrate near zero by series, use Laplace's continued
 * fraction for the Mills ratio in the tails to preserve tiny seed fractions. */
export function normal(x) {
  const z = Math.abs(x), pdf = Math.exp(-0.5*z*z)/Math.sqrt(2*Math.PI);
  if (z<2) {
    let term = x, total = x;
    for (let i=3;i<65;i+=2) {
      term *= x*x/i;
      total += term;
      if (Math.abs(term)<1e-17) break;
    }
    return 0.5+pdf*total;
  }
  let f = 0;
  for (let i=100;i>0;i--) f = i/(z+f);
  const tail = pdf/(z+f);
  return x<0 ? tail : 1-tail;
}

/** First index whose sorted value is >= v, or > v with right=true. */
export function searchSorted(a,v,right=false) {
  let lo = 0, hi = a.length;
  while (lo<hi) {
    const mid = (lo+hi)>>1;
    if (right ? a[mid]<=v : a[mid]<v) lo = mid+1;
    else hi = mid;
  }
  return lo;
}
