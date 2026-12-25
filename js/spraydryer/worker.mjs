// Worker entry point. A null message marks the end of a task.
import {configure} from "./case.mjs";
import {preview,simulate} from "./dryer.mjs";
import {settle} from "./steady.mjs";

const PROGRESS_INTERVAL = 300;  // milliseconds

self.onmessage = ({data:{task,input,defaults}})=>{
  try {
    configure(defaults);
    if (task==="mesh") self.postMessage(preview(input));
    else for (const record of (task==="steady" ? settle : simulate)(input,PROGRESS_INTERVAL))
      self.postMessage(record);
  } catch (e) {
    self.postMessage({error:e.message});
  }
  self.postMessage(null);
};
