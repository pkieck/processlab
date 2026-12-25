"use strict";

// Drop-in replacement for web/beltdryer/backend.js. Each run has its own worker.
const backend = {
  defaults:api.defaults,
  run:(input,signal,task="run")=>api.work(task,input,signal)
};
