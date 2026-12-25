"use strict";

// All access to the solver. The standalone build replaces this file and
// common/api.js with their counterparts in js/, which need no server.
const backend = {
  defaults:api.defaults,
  jet:()=>fetch("jet.json").then(r=>r.json()),
  mesh:data=>api.post("mesh",data).then(r=>r.json()),
  run:(data,signal)=>api.stream("run?progress=1",data,signal),
  // Optional. Yields iterations as snapshots, the last with sensitivities.
  steady:(data,signal)=>api.stream("steady",data,signal),
  steadyNote:"Solves all balances together by Newton's method. It then differentiates the result: "+
    "the monitor shows the sensitivity of each output to every input, and the field list "+
    "gains maps of where added heat, vapour or force would change the outlet most. "+
    "Duration and time step apply only to the transient start used if the direct iteration fails."
};
