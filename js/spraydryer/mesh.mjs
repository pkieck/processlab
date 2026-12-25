// Body-fitted annular finite volumes, ported from src/spraydryer/mesh.py.
// Cell arrays have nz*nr entries with radius varying fastest. Axial faces have
// (nz+1)*nr entries and radial faces nz*(nr+1).
import {atomizer,radialEdges,radiusAt,sprayInner,wallPatches} from "./case.mjs";

export const sum = a=>{
  let s = 0;
  for (let i=0;i<a.length;i++) s += a[i];
  return s;
};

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

/** n+1 points, measured from the nearer end to keep both ends exact. */
function linspace(a,b,n) {
  const h = (b-a)/n;
  return Array.from({length:n+1},(_,i)=>2*i<n+1 ? a+h*i : b-h*(n-i));
}

/** Python's round(): ties go to the even integer. */
function roundEven(v) {
  const low = Math.floor(v), rest = v-low;
  return rest===0.5 ? low+low%2 : Math.round(v);
}

/** Fit the nozzle plane and every corner while preserving wall patch indices. */
function axialGrid(c) {
  const depth = atomizer(c).depth;
  const vertices = [c.profile[0]], owners = [];
  for (let i=1;i<c.profile.length;i++) {
    if (c.profile[i-1][1]<depth && depth<c.profile[i][1]) {
      vertices.push([radiusAt(c,depth),depth]);
      owners.push(i-1);
    }
    vertices.push(c.profile[i]);
    owners.push(i-1);
  }
  const lengths = owners.map((_,i)=>vertices[i+1][1]-vertices[i][1]);
  const rows = lengths.map(()=>1);
  for (let n=rows.length;n<c.nz;n++) {
    let longest = 0;
    for (let i=1;i<rows.length;i++)
      if (lengths[i]/rows[i]>lengths[longest]/rows[longest]) longest = i;
    rows[longest]++;
  }
  const radius = [vertices[0][0]], z = [vertices[0][1]], wallRows = [];
  rows.forEach((n,i)=>{
    const [r0,z0] = vertices[i], [r1,z1] = vertices[i+1];
    for (const t of linspace(0,1,n).slice(1,-1)) {
      radius.push(r0+t*(r1-r0));
      z.push(z0+t*(z1-z0));
    }
    radius.push(r1);
    z.push(z1);
    for (let k=0;k<n;k++) wallRows.push(owners[i]);
  });
  return {radius,z,wallRows,nozzleRow:searchSorted(z,depth)};
}

export function buildMesh(c) {
  const {radius,z,wallRows,nozzleRow} = axialGrid(c);
  const edges = radialEdges(c);
  const nz = z.length-1, nr = Math.max(c.nr,edges.length-1);
  const cuts = new Map([[0,0]]), x = [0];
  for (let i=1;i<edges.length;i++) {
    const lo = edges[i-1], hi = edges[i], start = cuts.get(lo);
    const cut = Math.min(nr-(edges.length-1-i),Math.max(start+1,roundEven(nr*hi)));
    cuts.set(hi,cut);
    x.push(...linspace(lo,hi,cut-start).slice(1));
  }
  const volume = new Float64Array(nz*nr), caps = new Float64Array((nz+1)*nr);
  const wallArea = new Float64Array(nz);
  for (let i=0;i<=nz;i++) for (let j=0;j<nr;j++) {
    const ring = Math.PI*(x[j+1]**2-x[j]**2);
    caps[i*nr+j] = radius[i]**2*ring;
    if (i===nz) continue;
    const a = radius[i], b = radius[i+1];
    volume[i*nr+j] = (z[i+1]-z[i])*(a*a+a*b+b*b)/3*ring;
  }
  for (let i=0;i<nz;i++)
    wallArea[i] = Math.PI*(radius[i]+radius[i+1])*Math.hypot(z[i+1]-z[i],radius[i+1]-radius[i]);

  // Intersect the actual spray annulus with the grid, fitted or not.
  const nozzle = atomizer(c), inner = sprayInner(c);
  const clipped = x.map(v=>Math.min(Math.max(v,inner),nozzle.spray));
  const nozzleRings = [
    x.slice(1).filter(v=>v<=inner).length, x.slice(0,-1).filter(v=>v<nozzle.spray).length
  ];
  const nozzleAreas = new Float64Array(nr);
  for (let j=nozzleRings[0];j<nozzleRings[1];j++)
    nozzleAreas[j] = Math.PI*radius[nozzleRow]**2*(clipped[j+1]**2-clipped[j]**2);

  const inletRings = new Map(), areas = [];
  for (const p of c.patches) {
    let area = 0;
    if (p.kind==="gas_inlet") {
      const band = [cuts.get(p.inner),cuts.get(p.outer)];
      inletRings.set(p.name,band);
      area = sum(caps.subarray(...band));
    } else if (p.kind==="atomizer") area = sum(nozzleAreas);
    else if (p.kind==="outlet") area = sum(caps.subarray(nz*nr));
    else if (p.kind==="wall") area = sum(wallArea.filter((_,i)=>wallRows[i]===p.segment));
    areas.push([p.name,area]);
  }
  const walls = wallPatches(c);
  return {
    nz,nr,z,radius,x,volume,caps,wallArea,inletRings,nozzleRow,nozzleRings,nozzleAreas,
    wallOf:wallRows.map(segment=>walls[segment]),
    areas:Object.fromEntries(areas),
    centers:x.slice(1).map((v,j)=>(v+x[j])/2),
    midRadius:radius.slice(1).map((v,i)=>(v+radius[i])/2)
  };
}

export const gridJson = m=>({
  z:m.z,radius:m.radius,x:m.x,nz:m.nz,nr:m.nr,nozzle_row:m.nozzleRow,
  volume:sum(m.volume),areas:m.areas
});
