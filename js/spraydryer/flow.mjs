// Transient low-Mach axisymmetric Navier–Stokes, ported from flow.py and linear.py.
// The gas is an ideal gas at ambient pressure. Faces carry mass fluxes, so the
// pressure equation keeps constant coefficients while the density varies.
import {gasInlets} from "./case.mjs";
import {sum} from "./mesh.mjs";
import {divergence,operator} from "./transport.mjs";
import {KEpsilon} from "./turbulence.mjs";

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

class Geometry {
  constructor(m) {
    const {nz,nr,x,z,radius,midRadius} = m, n = nz*nr;
    this.m = m;
    this.nz = nz;
    this.nr = nr;
    this.dz = Float64Array.from({length:nz},(_,i)=>z[i+1]-z[i]);
    this.zdist = Float64Array.from({length:nz+1},(_,i)=>
      i===0 ? this.dz[0]/2 : i===nz ? this.dz[nz-1]/2 : (this.dz[i-1]+this.dz[i])/2);
    this.wz = Float64Array.from({length:nz-1},(_,i)=>this.dz[i]/(this.dz[i]+this.dz[i+1]));
    this.wr = Float64Array.from({length:nr-1},(_,j)=>(x[j+1]-x[j])/(x[j+2]-x[j]));
    this.r = Float64Array.from({length:n},(_,k)=>midRadius[(k/nr)|0]*m.centers[k%nr]);
    this.width = Float64Array.from({length:n},(_,k)=>midRadius[(k/nr)|0]*(x[k%nr+1]-x[k%nr]));
    this.skew = Float64Array.from({length:n-nr},(_,k)=>this.r[k+nr]-this.r[k]);
    this.slope = new Float64Array(nz*(nr+1));
    this.side = new Float64Array(nz*(nr+1));
    this.rdist = new Float64Array(nz*(nr+1));
    this.cellSlope = new Float64Array(n);
    // Constant geometric factors of the two-point conductances.
    this.capFactor = Float64Array.from(m.caps,(a,k)=>a/this.zdist[(k/nr)|0]);
    this.sideFactor = new Float64Array(nz*(nr+1));
    for (let i=0;i<nz;i++) {
      for (let j=0;j<=nr;j++) {
        const f = i*(nr+1)+j, k = i*nr+j;
        this.slope[f] = (radius[i+1]-radius[i])/this.dz[i]*x[j];
        this.side[f] = 2*Math.PI*midRadius[i]*x[j]*this.dz[i];
        this.rdist[f] = j===0 ? this.r[k] : j===nr ? midRadius[i]-this.r[k-1] : this.r[k]-this.r[k-1];
        this.sideFactor[f] = this.side[f]*(1+this.slope[f]**2)/this.rdist[f];
      }
      for (let j=0;j<nr;j++)
        this.cellSlope[i*nr+j] = 0.5*(this.slope[i*(nr+1)+j]+this.slope[i*(nr+1)+j+1]);
    }
  }

  /** Two-point scalar conductances with zero external diffusive flux. */
  diffusion(a) {
    const {nz,nr,wz,wr,capFactor,sideFactor} = this;
    const z = new Float64Array((nz+1)*nr), r = new Float64Array(nz*(nr+1));
    for (let i=0,k=0;i<nz;i++) for (let j=0;j<nr;j++,k++) {
      if (i>0) z[k] = (a[k-nr]+wz[i-1]*(a[k]-a[k-nr]))*capFactor[k];
      if (j>0) r[k+i] = (a[k-1]+wr[j-1]*(a[k]-a[k-1]))*sideFactor[k+i];
    }
    return {z,r};
  }

  /** Interpolate physical cell vectors onto oriented face area vectors. */
  flux(uz,ur) {
    const {nz,nr,wz,wr,side,slope} = this, caps = this.m.caps, n = nz*nr;
    const z = new Float64Array(n+nr), r = new Float64Array(nz*(nr+1));
    for (let i=0,k=0;i<nz;i++) for (let j=0;j<nr;j++,k++) {
      if (i>0) z[k] = (uz[k-nr]+wz[i-1]*(uz[k]-uz[k-nr]))*caps[k];
      if (j>0) {
        const f = k+i, w = wr[j-1];
        r[f] = side[f]*(ur[k-1]+w*(ur[k]-ur[k-1])-slope[f]*(uz[k-1]+w*(uz[k]-uz[k-1])));
      }
    }
    for (let k=n;k<n+nr;k++) z[k] = uz[k-nr]*caps[k];
    return {z,r};
  }
}

/**
 * Pressure Poisson solve with a fixed inlet mass flux and zero gauge outlet.
 * Uses the same banded Cholesky factor as linear.py and native/sweep.cpp.
 */
class Projection {
  constructor(g) {
    this.g = g;
    const {nz,nr} = g, n = nz*nr;
    this.gz = new Float64Array(n+nr);
    this.gr = new Float64Array(nz*(nr+1));
    this.center = new Float64Array(n);
    this.adjoint = new Float64Array(n);
    // The stencil spans three rows and five columns. Each row of L stores its
    // band contiguously, from column k-bw up to the diagonal.
    const bw = this.bw = nr+2, stride = this.stride = bw+1;
    const L = this.L = new Float64Array(n*stride);
    const p = new Float64Array(n);
    for (let a=0;a<3;a++) for (let b=0;b<5;b++) {
      for (let k=0;k<n;k++) p[k] = ((k/nr)|0)%3===a && k%nr%5===b ? 1 : 0;
      this.gradientFlux(p);
      const values = divergence(nz,nr,this.gz,this.gr);
      for (let i=0;i<nz;i++) {
        const layer = (a-i%3+4)%3-1;  // row offset -1, 0 or 1 of the probe
        if (layer===1 || i+layer<0) continue;
        for (let j=0;j<nr;j++) {
          const column = j+((b-j%5+7)%5)-2, k = i*nr+j;
          const other = (i+layer)*nr+column;
          if (column<0 || column>=nr || other>k) continue;
          L[k*stride+other-k+bw] = -values[k];
        }
      }
    }
    this.inverse = new Float64Array(n);
    for (let k=0;k<n;k++) {
      const first = Math.max(0,k-bw), row = k*stride+bw-k;
      let diagonal = L[row+k];
      for (let c=first;c<k;c++) {
        const other = c*stride+bw-c;
        let s = L[row+c];
        for (let q=first;q<c;q++) s -= L[row+q]*L[other+q];
        s *= this.inverse[c];
        L[row+c] = s;
        diagonal -= s*s;
      }
      if (!(diagonal>0)) throw Error("Pressure system is singular. Check the mesh.");
      L[row+k] = Math.sqrt(diagonal);
      this.inverse[k] = 1/L[row+k];
    }
  }

  /** Solve in place. */
  poisson(b) {
    const {L,bw,stride,inverse} = this, n = b.length;
    for (let k=0;k<n;k++) {
      const row = k*stride+bw-k;
      let s = b[k];
      for (let c=k>bw ? k-bw : 0;c<k;c++) s -= L[row+c]*b[c];
      b[k] = s*inverse[k];
    }
    for (let k=n-1;k>=0;k--) {
      const row = k*stride+bw-k, v = b[k] *= inverse[k];
      for (let c=k>bw ? k-bw : 0;c<k;c++) b[c] -= L[row+c]*v;
    }
    return b;
  }

  /**
   * Integrated pressure gradients on caps (gz) and sloping sides (gr).
   *
   * At constant fractional radius the axial pressure difference contains a
   * radial displacement. Subtract it, then use the transpose correction on
   * side faces so the pressure operator stays symmetric.
   */
  gradientFlux(p) {
    const {gz,gr,center,adjoint,g} = this, {nz,nr,rdist,skew,side,capFactor} = g, n = nz*nr;
    center.fill(0);
    adjoint.fill(0);
    for (let i=0,k=0;i<nz;i++) for (let j=0;j<nr;j++,k++) if (j>0) {
      const slope = (p[k]-p[k-1])/rdist[k+i];
      gr[k+i] = slope;
      center[k-1] += 0.5*slope;
      center[k] += 0.5*slope;
    }
    for (let k=nr;k<n;k++) {
      const up = k-nr, s = skew[up];
      gz[k] = (p[k]-p[up]-s*0.5*(center[up]+center[k]))*capFactor[k];
      const shift = s*gz[k]*0.5;
      adjoint[up] += shift;
      adjoint[k] += shift;
    }
    for (let k=n;k<n+nr;k++) gz[k] = -p[k-nr]*capFactor[k];
    for (let i=0,k=0;i<nz;i++) for (let j=0;j<nr;j++,k++) if (j>0) {
      const f = k+i;
      gr[f] = side[f]*gr[f]-0.5*(adjoint[k]+adjoint[k-1])/rdist[f];
    }
  }

  /**
   * Project cell momentum densities onto face mass fluxes. source (kg/s)
   * is the net outflow each cell must have.
   */
  project(mz,mr,inlet,dt,previousZ,previousR,source) {
    const {g,gz,gr} = this, {nz,nr,rdist} = g, caps = g.m.caps, n = nz*nr;
    const {z,r} = g.flux(mz,mr);
    if (previousZ) {
      for (let k=0;k<z.length;k++) z[k] += previousZ[k];
      for (let k=0;k<r.length;k++) r[k] += previousR[k];
    }
    z.set(inlet);
    const phi = divergence(nz,nr,z,r);
    for (let k=0;k<n;k++) phi[k] = (source ? source[k] : 0)-phi[k];
    // Potential is dt * p. The same correction is shared by
    // adjacent cells, including when a face switches flow direction.
    this.poisson(phi);
    this.gradientFlux(phi);
    for (let k=0;k<z.length;k++) z[k] -= gz[k];
    for (let k=0;k<r.length;k++) r[k] -= gr[k];
    const axial = new Float64Array(n), radial = new Float64Array(n);
    for (let k=0;k<n;k++) {
      const top = k<nr ? k+nr : k;
      axial[k] = 0.5*(gz[top]/caps[top]+gz[k+nr]/caps[k+nr]);
    }
    for (let i=0,k=0;i<nz;i++) for (let j=0;j<nr;j++,k++) if (j>0) {
      const half = 0.5*(phi[k]-phi[k-1])/rdist[k+i];
      radial[k] += half;
      radial[k-1] += half;
      if (j===nr-1) radial[k] += half;
    }
    for (let k=0;k<n;k++) phi[k] /= dt;
    return {z,r,pressure:phi,axial,radial};
  }
}

/** Cell velocities and angular momentum, with conservative face mass fluxes. */
export class Flow {
  constructor(m,c) {
    const g = this.g = new Geometry(m), {nz,nr} = g, n = nz*nr;
    this.r = g.r;
    this.projection = new Projection(g);
    // Prescribe only inlet values. Integrate the inlet parabola over each ring.
    const {x} = m;
    const weights = Float64Array.from({length:nr},(_,j)=>
      (x[j+1]**2-x[j]**2)*((1-x[j]**2)+(1-x[j+1]**2)));
    this.rate = new Float64Array(nr);
    const temperature = new Float64Array(nr), swirl = new Float64Array(nr);
    const humidity = new Float64Array(nr);
    for (const inlet of gasInlets(c)) {
      const [start,stop] = m.inletRings.get(inlet.name);
      const total = sum(weights.subarray(start,stop));
      let rim = inlet.swirl;
      if (inlet.swirl_angle!==null) {
        const rho = density(inlet.air_temp,inlet.humidity);
        const bulk = inlet.air*(1+inlet.humidity)/(rho*m.areas[inlet.name]);
        rim = bulk*Math.tan(inlet.swirl_angle*Math.PI/180);
      }
      for (let j=start;j<stop;j++) {
        temperature[j] = inlet.air_temp;
        humidity[j] = inlet.humidity;
        this.rate[j] = inlet.air*weights[j]/total;
        swirl[j] = rim*m.centers[j]/inlet.outer;
      }
    }
    // rate is dry air, inlet is all gas (kg/s per ring).
    this.inlet = this.rate.map((v,j)=>v*(1+humidity[j]));
    this.inletRho = temperature.map((t,j)=>density(t,humidity[j]));
    // Buoyancy is measured against the mixed inlet gas.
    this.reference = sum(this.inlet)/sum(this.inlet.map((v,j)=>v/this.inletRho[j]));
    this.rho = Float64Array.from({length:n},(_,k)=>this.inletRho[k%nr]);
    this.mass = this.rho.map((v,k)=>v*m.volume[k]);
    this.excess = new Float64Array(n);
    this.bc = [
      this.inlet.map((v,j)=>v/(this.inletRho[j]*m.caps[j])),
      new Float64Array(nr),
      swirl.map((v,j)=>m.radius[0]*m.centers[j]*v)
    ];

    // Impulsive start: only the inlet flux is known. Project from rest,
    // discarding the startup impulse rather than reporting it as static pressure.
    this.uz = new Float64Array(n);
    this.ur = new Float64Array(n);
    this.angular = new Float64Array(n);
    const start = this.projection.project(this.uz,this.ur,this.inlet,1);
    this.z = start.z;
    this.radial = start.r;
    this.reconstruct();
    this.gradZ = new Float64Array(n);
    this.gradR = new Float64Array(n);
    this.pressure = new Float64Array(n);
    this.drop = 0;
    this.inletMu = temperature.map(t=>viscosity(t));
    this.mu = Float64Array.from({length:n},(_,k)=>viscosity(temperature[k%nr]));
    this.nu = new Float64Array(n);
    this.dz = new Float64Array(n+nr);
    this.dr = new Float64Array(nz*(nr+1));
    this.sideNu = new Float64Array(nz*(nr+1));
    this.dnuR = new Float64Array(n);
    this.dnuZ = new Float64Array(n);
    this.turb = c.turbulence==="k-epsilon" ? new KEpsilon(this,c,swirl) : null;
  }

  molecularNu(k) {
    return this.mu[k]/this.rho[k];
  }

  swirlSpeed() {
    const out = new Float64Array(this.r.length);
    for (let k=0;k<out.length;k++) out[k] = this.angular[k]/this.r[k];
    return out;
  }

  get continuity() {
    const {nz,nr} = this.g, net = divergence(nz,nr,this.z,this.radial);
    let most = 0;
    for (let k=0;k<net.length;k++) most = Math.max(most,Math.abs(net[k]-this.excess[k]));
    return most/sum(this.inlet);
  }

  /** One shared viscosity per face, frozen over the momentum substeps. */
  updateDiffusion() {
    const {g,mu,nu,rho,turb,sideNu,dz,dr} = this, {nz,nr} = g, n = nz*nr;
    // Dynamic viscosities (Pa s), molecular plus eddy.
    for (let k=0;k<n;k++) nu[k] = mu[k]+(turb ? rho[k]*turb.nut[k] : 0);
    for (let j=0;j<nr;j++)
      dz[j] = this.inletMu[j]+(turb ? this.inletRho[j]*turb.inletNut[j] : 0);
    for (let k=nr;k<n;k++) dz[k] = nu[k-nr]+g.wz[(k/nr|0)-1]*(nu[k]-nu[k-nr]);
    for (let j=0;j<nr;j++) dz[n+j] = nu[n-nr+j];
    for (let i=0;i<nz;i++) {
      const f = i*(nr+1), k = i*nr, c = k+nr-1;
      sideNu[f] = nu[k];
      for (let j=1;j<nr;j++) sideNu[f+j] = nu[k+j-1]+g.wr[j-1]*(nu[k+j]-nu[k+j-1]);
      sideNu[f+nr] = turb ? turb.wallViscosity(i,mu[c]/rho[c])*rho[c] : mu[c];
      for (let j=0;j<nr;j++) {
        this.dnuR[k+j] = (sideNu[f+j+1]-sideNu[f+j])/g.width[k+j];
        this.dnuZ[k+j] = (dz[k+j+nr]-dz[k+j])/g.dz[i]-g.cellSlope[k+j]*this.dnuR[k+j];
      }
    }
    for (let k=0;k<n;k++) dz[k] *= g.capFactor[k];
    dz.fill(0,n);  // open outflow, zero normal viscous traction
    for (let f=0;f<dr.length;f++) dr[f] = sideNu[f]*g.sideFactor[f];
  }

  /** Take the cell gas masses (kg) and the mass each must shed (kg/s). */
  setGas(mass,excess) {
    const volume = this.g.m.volume;
    this.mass = mass;
    this.excess = excess;
    for (let k=0;k<mass.length;k++) this.rho[k] = mass[k]/volume[k];
    this.reconstruct();
  }

  /** Face volume flows (m³/s) of the gas. */
  volumeFlux() {
    const {g,rho} = this, {nz,nr,wz,wr} = g, n = nz*nr;
    const z = new Float64Array(n+nr), r = new Float64Array(nz*(nr+1));
    for (let j=0;j<nr;j++) {
      z[j] = this.z[j]/this.inletRho[j];
      z[n+j] = this.z[n+j]/rho[n-nr+j];
    }
    for (let k=nr;k<n;k++)
      z[k] = this.z[k]/(rho[k-nr]+wz[(k/nr|0)-1]*(rho[k]-rho[k-nr]));
    for (let i=0,k=0;i<nz;i++) for (let j=0;j<nr;j++,k++) if (j>0)
      r[k+i] = this.radial[k+i]/(rho[k-1]+wr[j-1]*(rho[k]-rho[k-1]));
    return {z,r};
  }

  /** Cell masses after a step of the current fluxes, for advective transport. */
  capacity(dt) {
    const {nz,nr} = this.g, out = divergence(nz,nr,this.z,this.radial);
    for (let k=0;k<out.length;k++) out[k] = this.mass[k]-dt*out[k];
    return out;
  }

  /** Cell velocities from the face mass fluxes and the cell densities. */
  reconstruct() {
    const {g,uz,ur,z,radial,rho} = this, {nz,nr,side,slope,wr} = g, caps = g.m.caps, n = nz*nr;
    const mz = new Float64Array(n);
    for (let k=0;k<n;k++) mz[k] = 0.5*(z[k]/caps[k]+z[k+nr]/caps[k+nr]);
    for (let i=0,k=0;i<nz;i++) {
      let left = 0;
      for (let j=0;j<nr;j++,k++) {
        const f = k+i+1;
        const right = j+1<nr
          ? radial[f]/side[f]+slope[f]*(mz[k]+wr[j]*(mz[k+1]-mz[k])) : 0;
        uz[k] = mz[k]/rho[k];
        ur[k] = 0.5*(left+right)/rho[k];
        left = right;
      }
    }
  }

  /** Explicit curvature, cross-diffusion and variable-viscosity terms. */
  sources() {
    const {g,nu,sideNu,dz,dnuZ,dnuR,bc} = this, {nz,nr,r,rdist,zdist,skew,side,slope} = g;
    const n = nz*nr, volume = g.m.volume, laminar = !this.turb, {mass} = this;
    const result = [new Float64Array(n),new Float64Array(n),new Float64Array(n)];
    const [sz,sr,st] = result;
    for (let k=0;k<n;k++) {
      // Cylindrical vector Laplacian and centrifugal acceleration.
      const ut = this.angular[k]/r[k];
      sz[k] = GRAVITY*(mass[k]-this.reference*volume[k]);
      sr[k] = mass[k]*ut*ut/r[k]-(laminar ? volume[k]*nu[k]*this.ur[k]/(r[k]*r[k]) : 0);
    }
    const fields = [this.uz,this.ur,this.angular];
    const gr = new Float64Array(n), gs = new Float64Array(n);
    for (let c=0;c<3;c++) {
      const u = fields[c], s = result[c];
      gr.fill(0);
      gs.fill(0);
      for (let i=0,k=0;i<nz;i++) for (let j=0;j<nr;j++,k++) {
        if (j>0) {
          const half = 0.5*(u[k]-u[k-1])/rdist[k+i];
          gr[k] += half;
          gr[k-1] += half;
        }
        if (j===nr-1) gr[k] -= 0.5*u[k]/rdist[k+i+1];
        if (i>0) {
          const half = 0.5*(u[k]-u[k-nr])/zdist[i];
          gs[k] += half;
          gs[k-nr] += half;
        }
      }
      // With variable viscosity the symmetric stress also contributes
      // (grad u)^T grad nu in the meridional momentum equations.
      if (c<2) {
        const weight = c===0 ? dnuZ : dnuR;
        for (let k=0;k<n;k++) {
          const shear = volume[k]*weight[k]*gr[k];
          sz[k] += volume[k]*weight[k]*gs[k]-g.cellSlope[k]*shear;
          sr[k] += shear;
        }
      }
      // Deferred cross derivatives on the body-fitted grid. The implicit
      // part contains the diagonal terms of the transformed Laplacian.
      for (let k=nr;k<n;k++) {
        const flux = -dz[k]*skew[k-nr]*0.5*(gr[k]+gr[k-nr]);
        s[k-nr] += flux;
        s[k] -= flux;
      }
      for (let i=0,k=0;i<nz;i++) for (let j=0;j<nr;j++,k++) if (j>0) {
        const f = k+i;
        let flux = -sideNu[f]*side[f]*slope[f]*0.5*(gs[k]+gs[k-1]);
        // Angular diffusion is div(nu (grad L - 2 L/r e_r)), L = r u_theta.
        if (laminar && c===2) flux -= 2*Math.PI*sideNu[f]*g.dz[i]*(u[k]+u[k-1]);
        s[k-1] += flux;
        s[k] -= flux;
      }
      for (let j=0;j<nr;j++) s[j] += (this.inlet[j]+dz[j])*bc[c][j];
    }
    return result;
  }

  step(dt,reaction) {
    if (this.turb) this.turb.advance(this,dt);
    this.updateDiffusion();
    // Resolve the rotation of the innermost rings and explicit curvature
    // terms even when the requested reporting step is much larger.
    let remaining = dt;
    for (let pass=0;pass<64;pass++) {
      let rate = 1e-12;
      for (let k=0;k<this.r.length;k++) {
        const r2 = this.r[k]*this.r[k];
        rate = Math.max(rate,(Math.abs(this.angular[k])+(this.turb ? 0 : this.nu[k]/this.rho[k]))/r2);
      }
      const h = Math.min(remaining,0.8/rate);
      this.advance(h,reaction,dt);
      if (!(this.continuity<=1e-9) || !Number.isFinite(sum(this.uz)+sum(this.ur)+sum(this.angular)))
        throw Error("Flow projection failed. Check mesh and time step.");
      remaining -= h;
      if (remaining<=1e-12*dt) return;
    }
    throw Error("Excessive rotation or diffusion near the axis. Reduce the time step.");
  }

  /** One transport matrix per component. Laminar components share theirs. */
  momentumMatrices(dt) {
    const {g,nu,sideNu} = this, {nz,nr,r,side} = g, volume = this.capacity(dt);
    const build = v=>operator(nz,nr,v,dt,this.z,this.radial,{z:this.dz,r:this.dr});
    const axial = build(volume);
    if (!this.turb) return [axial,axial,axial];
    // With large eddy viscosity, explicit curvature terms would require
    // substeps of order r²/nu. Include them in the two affected stencils.
    const radial = build(volume.map((v,k)=>v+dt*g.m.volume[k]*nu[k]/(r[k]*r[k])));
    const angular = build(volume), w = angular.w;
    // Face torque is proportional to r² d(L/r²)/dr. Use r_left*r_right
    // for r² so rigid rotation has zero shear, even on nonuniform rings.
    for (let i=0,k=0;i<nz;i++) for (let j=0;j<nr;j++,k++) if (j>0) {
      const area = dt*sideNu[k+i]*side[k+i], outward = area/r[k-1], inward = area/r[k];
      w[5*(k-1)] += outward;
      w[5*k+3] += outward;
      w[5*k] -= inward;
      w[5*(k-1)+4] -= inward;
    }
    return [axial,radial,angular];
  }

  advance(h,reaction,dt) {
    const {g,projection,mass,rho} = this, volume = g.m.volume, n = volume.length, nr = g.nr;
    const rhs = this.sources();
    [this.uz,this.ur,this.angular].forEach((u,c)=>{
      const s = rhs[c], force = reaction && reaction[c];
      for (let k=0;k<n;k++) s[k] = mass[k]*(u[k]+(force ? h*force[k]/dt : 0))+h*s[k];
    });
    const [axial,radial,angular] = this.momentumMatrices(h);
    // Pressure has no azimuthal gradient, so solve L only once.
    const nextAngular = angular.solve(rhs[2],this.angular);
    // Two pressure–velocity iterations at fixed advecting flux.
    const b = new Float64Array(n);
    const guess = [this.uz,this.ur];
    let next;
    for (let pass=0;pass<2;pass++) {
      const star = [axial,radial].map((matrix,c)=>{
        const grad = c===0 ? this.gradZ : this.gradR, old = c===0 ? this.uz : this.ur;
        for (let k=0;k<n;k++) b[k] = rhs[c][k]-h*volume[k]*grad[k];
        const u = matrix.solve(b,guess[c]);
        guess[c] = u.slice();
        // Remove the cell pressure correction before interpolating.
        // Apply direct face pressure differences in the projection.
        for (let k=0;k<n;k++) u[k] = rho[k]*(u[k]+h*grad[k]/rho[k]-old[k]);
        return u;
      });
      next = projection.project(star[0],star[1],this.inlet,h,this.z,this.radial,this.excess);
      for (let k=0;k<n;k++) {
        this.gradZ[k] = next.axial[k]/h;
        this.gradR[k] = next.radial[k]/h;
      }
    }
    this.z = next.z;
    this.radial = next.r;
    this.pressure = next.pressure;
    this.angular = nextAngular;
    this.reconstruct();
    let force = 0, area = 0;
    for (let j=0;j<nr;j++) {
      force += (this.pressure[j]-0.5*g.dz[0]*this.gradZ[j])*g.m.caps[j];
      area += g.m.caps[j];
    }
    this.drop = force/area;
  }
}
