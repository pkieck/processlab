"use strict";

// Drop-in replacement for web/granulator/backend.js. Each run has its own worker.
const backend = {
  defaults:api.defaults,
  run:(input,signal)=>api.work("run",input,signal)
};
