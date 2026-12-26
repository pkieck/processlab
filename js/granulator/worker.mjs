// Same records as /api/run. Null marks the end of a run.
import {readCase} from "./case.mjs";
import {build} from "./train.mjs";

import {sensitivities} from "./adjoint.mjs";

self.onmessage = ({data:{task,input,defaults}})=>{
  if (task==="adjoint") {
    try {
      if (!input || !Object.hasOwn(input,"case")) throw Error("Expected a sensitivity request with a case");
      const c = readCase(input.case,defaults);
      for (const record of sensitivities(c,input.output,input.window)) self.postMessage(record);
    } catch (e) {
      self.postMessage({error:e.message});
    }
    self.postMessage(null);
    return;
  }
  let run;
  try {
    const c = readCase(input,defaults);
    run = build(c);
    self.postMessage({grid:run.grid(),case:c});
    for (const frame of run.frames()) self.postMessage(frame);
  } catch (e) {
    const step = run?.steps ?? run?.cells[0].steps;
    self.postMessage({error:step==null ? e.message : `Step ${step+1} failed. ${e.message}`});
  }
  self.postMessage(null);
};
