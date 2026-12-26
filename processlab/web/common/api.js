"use strict";

// Requests to the server of the app whose page this is. Paths are relative,
// so the same code serves every app under its own prefix.
const api = (()=>{
  async function post(path,data,signal) {
    const res = await fetch("api/"+path,{
      method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data),signal
    });
    if (!res.ok) throw Error((await res.json()).error);
    return res;
  }

  /** Yield the records of one newline-delimited JSON run. */
  async function *stream(path,data,signal) {
    const res = await post(path,data,signal);
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    while (true) {
      const {done,value} = await reader.read();
      if (done) {
        if (buffer) throw Error("Incomplete stream");
        return;
      }
      const lines = (buffer+value).split("\n");
      buffer = lines.pop();
      for (const line of lines) yield JSON.parse(line);
    }
  }

  return {
    defaults:()=>fetch("api/default").then(r=>r.json()),
    post,stream
  };
})();
