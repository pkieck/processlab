"use strict";

// The standalone build substitutes js/granulator/backend.js.
const backend = {
  defaults:api.defaults,
  run:(input,signal)=>api.stream("run",input,signal)
};
