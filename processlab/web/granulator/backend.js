"use strict";

// The standalone build substitutes js/granulator/backend.js.
const backend = {
  defaults:api.defaults,
  adjoint:(input,signal)=>api.stream("adjoint",input,signal),
  run:(input,signal)=>api.stream("run",input,signal)
};
