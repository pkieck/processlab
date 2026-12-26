"use strict";

// Drop-in replacement for web/granulator/backend.js. Each run has its own worker.
const backend = {
  defaults:api.defaults,
  adjoint:(input,signal)=>api.work("adjoint",input,signal),
  run:(input,signal)=>api.work("run",input,signal)
};
