// One run per worker, with the same record stream as /api/run.
import {readCase} from "./case.mjs";
import {Adjoint} from "./adjoint.mjs";
import {Belt} from "./belt.mjs";

self.onmessage = ({data:{input,defaults,task}})=>{
  let run;
  try {
    const c = readCase(input,defaults);
    run = task==="adjoint" ? new Adjoint(c) : new Belt(c);
    self.postMessage({grid:run.grid(),case:c});
    for (const record of run.records()) self.postMessage(record);
  } catch (e) {
    self.postMessage({error:(run ? "Solve failed. " : "")+e.message});
  }
  self.postMessage(null);
};
