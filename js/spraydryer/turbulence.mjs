// Axisymmetric k-epsilon closure, ported from turbulence.py.
import {gasInlets} from "./case.mjs";
import {sum} from "../common/numerics.mjs";
import {operator} from "./transport.mjs";

export const C_MU = 0.09, C1 = 1.44, C2 = 1.92, KAPPA = 0.41, FLOOR = 1e-12;

/** 2 S:S in cylindrical coordinates, including swirl and hoop strain. */
export function strainSquared(flow) {
  const g = flow.g, {nz,nr} = g, n = nz*nr;
  const ut = flow.swirlSpeed();
  const radial = [], axial = [];
  [flow.uz,flow.ur,ut].forEach((u,f)=>{
    const dr = new Float64Array(n), face = new Float64Array(n+nr), dz = new Float64Array(n);
    for (let i=0,k=0;i<nz;i++) {
      let left = f===0 ? u[k] : 0;
      for (let j=0;j<nr;j++,k++) {
        const right = j+1<nr ? u[k]+g.wr[j]*(u[k+1]-u[k]) : 0;
        dr[k] = (right-left)/g.width[k];
        left = right;
      }
    }
    for (let j=0;j<nr;j++) {
      const inlet = f===2 ? flow.bc[2][j]/(g.m.radius[0]*g.m.centers[j]) : flow.bc[f][j];
      face[j] = (u[j]-inlet)/g.zdist[0]-g.cellSlope[j]*dr[j];
    }
    // Subtract the actual radial shift between centers. At cone corners
    // neighboring cell slopes differ, even for rigid-body rotation.
    for (let k=nr;k<n;k++)
      face[k] = (u[k]-u[k-nr]-g.skew[k-nr]*0.5*(dr[k]+dr[k-nr]))/g.zdist[(k/nr)|0];
    for (let k=0;k<n;k++) dz[k] = 0.5*(face[k]+face[k+nr]);
    radial.push(dr);
    axial.push(dz);
  });
  const [zr,rr,tr] = radial, [zz,rz,tz] = axial, out = new Float64Array(n);
  for (let k=0;k<n;k++) {
    const hoop = flow.ur[k]/g.r[k];
    out[k] = 2*(zz[k]**2+rr[k]**2+hoop**2)+(zr[k]+rz[k])**2+(tr[k]-ut[k]/g.r[k])**2+tz[k]**2;
  }
  return out;
}

export class KEpsilon {
  constructor(flow,c,swirl) {
    const g = flow.g, {nz,nr} = g;
    this.inletK = new Float64Array(nr);
    this.inletEps = new Float64Array(nr);
    this.inletNut = new Float64Array(nr);
    for (const inlet of gasInlets(c)) {
      const [start,stop] = g.m.inletRings.get(inlet.name);
      for (let j=start;j<stop;j++) {
        const k = 1.5*(inlet.intensity/100)**2*(flow.bc[0][j]**2+swirl[j]**2);
        this.inletK[j] = Math.max(k,FLOOR);
        this.inletEps[j] = Math.max(C_MU**0.75*k**1.5/inlet.length_scale,FLOOR);
        this.inletNut[j] = C_MU*this.inletK[j]**2/this.inletEps[j];
      }
    }
    this.k = Float64Array.from(flow.mu,(_,k)=>this.inletK[k%nr]);
    this.epsilon = Float64Array.from(flow.mu,(_,k)=>this.inletEps[k%nr]);
    this.nut = new Float64Array(nz*nr);
    this.y = new Float64Array(nz);
    this.uTau = new Float64Array(nz);
    this.yPlus = new Float64Array(nz);
    for (let i=0;i<nz;i++) {
      const f = i*(nr+1)+nr;
      this.y[i] = g.rdist[f]/Math.sqrt(1+g.slope[f]**2);
    }
    this.updateWall(flow);
  }

  logLayer(i) {
    return this.yPlus[i]>11.5;
  }

  /** Smooth-wall equilibrium estimate in the first cell off the wall. */
  updateWall(flow) {
    const {nz,nr} = flow.g;
    for (let i=0;i<nz;i++) {
      const c = i*nr+nr-1, nu = flow.molecularNu(c), y = this.y[i];
      this.uTau[i] = C_MU**0.25*Math.sqrt(this.k[c]);
      this.yPlus[i] = this.uTau[i]*y/nu;
      const eps = this.logLayer(i) ? this.uTau[i]**3/(KAPPA*y) : 2*nu*this.k[c]/y**2;
      this.epsilon[c] = Math.max(eps,FLOOR);
    }
    for (let k=0;k<this.nut.length;k++) this.nut[k] = C_MU*this.k[k]**2/this.epsilon[k];
  }

  wallViscosity(i,nu) {
    return this.logLayer(i) ? nu*KAPPA*this.yPlus[i]/Math.log(9.8*this.yPlus[i]) : nu;
  }

  /** Inertial drops sample less of the eddy motion. */
  dropDiffusivity(tau,schmidt) {
    return tau.map((t,k)=>this.nut[k]/(schmidt*(1+t/(0.15*this.k[k]/this.epsilon[k]))));
  }

  advance(flow,dt) {
    // k and epsilon are per unit mass. Faces carry mass fluxes.
    const g = flow.g, {nz,nr} = g, n = nz*nr, {mass,rho} = flow, fitting = flow.capacity(dt);
    const production = strainSquared(flow);
    for (let k=0;k<n;k++) production[k] *= this.nut[k];
    // Match production to the wall shear in the logarithmic layer.
    for (let i=0;i<nz;i++) if (this.logLayer(i)) {
      const c = i*nr+nr-1, y = this.y[i];
      const speed = Math.sqrt(flow.uz[c]**2+flow.ur[c]**2+(flow.angular[c]/g.r[c])**2);
      const stress = this.wallViscosity(i,flow.molecularNu(c))*speed/y;
      production[c] = stress*this.uTau[i]/(KAPPA*y);
    }
    const rate = new Float64Array(n);
    for (let k=0;k<n;k++) {
      production[k] = Math.min(production[k],10*this.epsilon[k]);
      rate[k] = this.epsilon[k]/this.k[k];
    }

    // Implicit destruction and diffusion, lagged production and face flux.
    const solve = (old,inlet,source,sink,sigma,fixedWall)=>{
      const diffusivity = new Float64Array(n), capacity = new Float64Array(n);
      const rhs = new Float64Array(n);
      for (let k=0;k<n;k++) {
        diffusivity[k] = flow.mu[k]+rho[k]*this.nut[k]/sigma;
        capacity[k] = fitting[k]+dt*mass[k]*(sink*rate[k]);
        rhs[k] = mass[k]*(old[k]+dt*source(k));
      }
      const matrix = operator(nz,nr,capacity,dt,flow.z,flow.radial,g.diffusion(diffusivity));
      let reservoir = 0;
      for (let j=0;j<nr;j++) {
        rhs[j] += dt*flow.inlet[j]*inlet[j];
        reservoir += flow.inlet[j]*inlet[j];
      }
      reservoir /= sum(flow.inlet);
      for (let j=0;j<nr;j++) rhs[n-nr+j] -= dt*Math.min(flow.z[n+j],0)*reservoir;
      // The adjacent cell sees the lagged wall-function value.
      if (fixedWall) for (let c=nr-1;c<n;c+=nr) {
        matrix.w.fill(0,5*c,5*c+5);
        matrix.w[5*c] = mass[c];
        rhs[c] = mass[c]*old[c];
      }
      return matrix.solve(rhs).map(v=>Math.max(v,FLOOR));
    };
    const k = solve(this.k,this.inletK,c=>production[c],1,1,false);
    this.epsilon = solve(this.epsilon,this.inletEps,c=>C1*rate[c]*production[c],C2,1.3,true);
    this.k = k;
    this.updateWall(flow);
    if (!this.nut.every(Number.isFinite))
      throw Error("Non-finite eddy viscosity. Check inlet turbulence and time step.");
  }
}
