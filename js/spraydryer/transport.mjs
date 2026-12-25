// Finite-volume operators, ported from transport.py and native/sweep.cpp.
// Positive face flow points down or toward the wall.

const pos = v=>v>0 ? v : 0;
const neg = v=>v<0 ? v : 0;

/** Five coefficients per cell: diagonal, upstream, downstream, inward, outward. */
export class Stencil {
  constructor(nz,nr) {
    this.nz = nz;
    this.nr = nr;
    this.w = new Float64Array(5*nz*nr);
  }

  /** Eliminate the radial couplings of every row once, for all fields. */
  factor() {
    const {nz,nr,w} = this;
    const pivot = this.pivot = new Float64Array(nz*nr), upper = this.upper = new Float64Array(nz*nr);
    for (let i=0,k=0;i<nz;i++) {
      let previous = 0;
      for (let j=0;j<nr;j++,k++) {
        pivot[k] = 1/(w[5*k]-w[5*k+3]*previous);
        previous = upper[k] = w[5*k+4]*pivot[k];
      }
    }
  }

  /**
   * Line Gauss–Seidel to a relative L1 residual of 1e-14. Each radial row is
   * solved exactly, sweeping down and up in turn, as in native/sweep.cpp.
   * Nonnegative weights, right-hand sides and guesses give nonnegative results.
   */
  solve(rhs,guess) {
    const {nz,nr,w} = this, n = nz*nr;
    if (!this.pivot) this.factor();
    const {pivot,upper} = this;
    // Pad one row at each end. Boundary weights are zero, so no branches.
    const u = new Float64Array(n+2*nr);
    const y = new Float64Array(nr);
    if (guess) u.set(guess,nr);
    let scale = 0;
    for (let k=0;k<n;k++) scale += Math.abs(rhs[k]);
    for (let pass=0;pass<4096;pass++) {
      const up = pass%2===1, behind = up ? 2 : 1;
      // Rows just solved are exact until the next row changes. The coupling
      // times that change is the new residual, which costs little to track.
      let estimate = 0;
      for (let row=0;row<nz;row++) {
        const start = (up ? nz-row-1 : row)*nr, end = start+nr;
        const last = row===0 ? 0 : up ? nr : -nr;
        let v = 0;
        for (let k=start,q=5*start;k<end;k++,q+=5) {
          v = (rhs[k]+w[q+1]*u[k]+w[q+2]*u[k+2*nr]+w[q+3]*v)*pivot[k];
          y[k-start] = v;
        }
        v = 0;
        for (let j=nr-1,k=end-1;j>=0;j--,k--) {
          v = y[j]+upper[k]*v;
          // The solved neighbor couples to this row through its opposite face.
          if (last!==0) estimate += w[5*(k+last)+3-behind]*Math.abs(v-u[k+nr]);
          u[k+nr] = v;
        }
      }
      if (!(estimate<=1e-14*scale) && pass<4095) continue;
      // Accept only on the actual equation residual.
      let residual = 0;
      for (let k=0,q=0,c=nr;k<n;k++,q+=5,c++)
        residual += Math.abs(rhs[k]+w[q+1]*u[c-nr]+w[q+2]*u[c+nr]
          +w[q+3]*u[c-1]+w[q+4]*u[c+1]-w[q]*u[c]);
      if (residual<=1e-14*scale) return u.slice(nr,nr+n);
    }
    throw Error("Transport did not converge. Reduce the time step.");
  }
}

/** Net outgoing volume per second in each cell. */
export function divergence(nz,nr,z,r) {
  const out = new Float64Array(nz*nr);
  for (let i=0,k=0;i<nz;i++) for (let j=0;j<nr;j++,k++)
    out[k] = z[k+nr]-z[k]+r[k+i+1]-r[k+i];
  return out;
}

/** Total outward flow across all four faces of each cell. */
export function outgoing(nz,nr,z,r) {
  const out = new Float64Array(nz*nr);
  for (let i=0,k=0;i<nz;i++) for (let j=0;j<nr;j++,k++)
    out[k] = pos(z[k+nr])-neg(z[k])+pos(r[k+i+1])-neg(r[k+i]);
  return out;
}

/** Backward Euler upwind with optional face diffusion, for intensive fields. */
export function operator(nz,nr,volume,dt,z,r,diffusion) {
  const matrix = new Stencil(nz,nr), w = matrix.w;
  const out = outgoing(nz,nr,z,r);
  for (let i=0,k=0;i<nz;i++) for (let j=0;j<nr;j++,k++) {
    const q = 5*k, f = k+i;  // f indexes the inner radial face
    w[q] = volume[k]+dt*out[k];
    if (i>0) w[q+1] = dt*pos(z[k]);
    if (i+1<nz) w[q+2] = -dt*neg(z[k+nr]);
    if (j>0) w[q+3] = dt*pos(r[f]);
    if (j+1<nr) w[q+4] = -dt*neg(r[f+1]);
    if (!diffusion) continue;
    const {z:dz,r:dr} = diffusion;
    w[q] += dt*(dz[k+nr]+dz[k]+dr[f+1]+dr[f]);
    if (i>0) w[q+1] += dt*dz[k];
    if (i+1<nz) w[q+2] += dt*dz[k+nr];
    if (j>0) w[q+3] += dt*dr[f];
    if (j+1<nr) w[q+4] += dt*dr[f+1];
  }
  return matrix;
}

/** Transport cell inventories with one signed flux. Returns net discharge per ring. */
export function transport(nz,nr,fields,volume,dt,z,r,{source,backflow,diffusion}={}) {
  const matrix = operator(nz,nr,volume,dt,z,r,diffusion);
  const bottom = (nz-1)*nr, exit = nz*nr;
  const discharge = [];
  const next = fields.map((field,f)=>{
    const rhs = field.slice(), leaving = new Float64Array(nr);
    for (let j=0;j<nr;j++) {
      if (source) rhs[j] += dt*source[f][j];
      if (backflow) {
        const incoming = -dt*neg(z[exit+j])*backflow[f];
        rhs[bottom+j] += incoming;
        leaving[j] = -incoming;
      }
    }
    const density = matrix.solve(rhs);
    for (let j=0;j<nr;j++) leaving[j] += dt*pos(z[exit+j])*density[bottom+j];
    discharge.push(leaving);
    for (let k=0;k<density.length;k++) density[k] *= volume[k];
    return density;
  });
  return [next,discharge];
}
