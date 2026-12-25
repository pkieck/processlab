// Same records as /api/run. Null marks the end of a run.
import {readCase} from "./case.mjs";
import {build} from "./train.mjs";

self.onmessage = ({data:{input,defaults}})=>{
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
