"use strict";

// Drop-in replacement for web/spraydryer/backend.js. Each task runs in a worker.
const backend = {
  defaults:api.defaults,
  jet:async ()=>JSON.parse(api.embedded("jet")),
  async mesh(input) {
    for await (const record of api.work("mesh",input)) {
      if (record.error) throw Error(record.error);
      return record;
    }
  },
  run:(input,signal)=>api.work("run",input,signal),
  steady:(input,signal)=>api.work("steady",input,signal),
  steadyNote:"Solves all balances together by Newton's method. It then differentiates the result: "+
    "the monitor shows the sensitivity of each output to every input, and the field list "+
    "gains maps of where added heat, vapour or force would change the outlet most. If the "+
    "iteration fails, the page marches in time to the steady state instead and raises each "+
    "input a little. Duration applies only to transient runs."
};
