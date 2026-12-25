"use strict";

// Counterpart of web/common/api.js without a server. The build embeds the
// solver source and the Python defaults in the page as inert script elements.
const api = (()=>{
  const embedded = id=>document.getElementById("embedded-"+id).textContent;
  const defaults = JSON.parse(embedded("defaults"));
  // A blob worker also runs on pages opened directly from disk.
  const source = URL.createObjectURL(new Blob([embedded("solver")],{type:"text/javascript"}));

  /** Yield the records of one task. Stopping early terminates its worker. */
  async function *work(task,input,signal) {
    signal?.throwIfAborted();
    const worker = new Worker(source);
    const queue = [];
    let wake = ()=>{}, failure = null;
    const fail = error=>{ failure = error; wake(); };
    const abort = ()=>fail(signal.reason);
    signal?.addEventListener("abort",abort);
    worker.onmessage = e=>{ queue.push(e.data); wake(); };
    worker.onerror = e=>fail(Error(e.message || "The solver could not start"));
    worker.postMessage({task,input,defaults});
    try {
      while (true) {
        if (failure) throw failure;
        if (!queue.length) {
          await new Promise(resolve=>{ wake = resolve; });
          continue;
        }
        const record = queue.shift();
        if (record===null) return;
        yield record;
      }
    } finally {
      worker.terminate();
      signal?.removeEventListener("abort",abort);
    }
  }

  return {defaults:async ()=>defaults,embedded,work};
})();
