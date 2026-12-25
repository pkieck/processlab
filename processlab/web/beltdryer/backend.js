"use strict";

// The standalone build substitutes js/beltdryer/backend.js.
const backend = {
  defaults:api.defaults,
  run:(input,signal,task="run")=>api.stream(task,input,signal)
};
