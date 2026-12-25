// Run a batch of tasks from stdin with the JavaScript solver. See test_standalone.py.
import {readFileSync} from "node:fs";
import {configure} from "../../js/spraydryer/case.mjs";
import {preview,simulate} from "../../js/spraydryer/dryer.mjs";
import {settle} from "../../js/spraydryer/steady.mjs";

const {defaults,tasks} = JSON.parse(readFileSync(0,"utf8"));
configure(defaults);
const results = tasks.map(([task,input,options])=>{
  try {
    if (task==="mesh") return preview(input);
    return task==="steady" ? [...settle(input,Infinity,options)] : [...simulate(input)];
  } catch (e) {
    return {error:e.message};
  }
});
process.stdout.write(JSON.stringify(results));
