"use strict";

// Keep ordinary UI edits synchronous. Large field arrays go to IndexedDB
// once per completed run, never on a slider move or a geometry edit.
// Each app keeps its own store, named by data-app on the html element.
const STORE = document.documentElement.dataset.app;

function browserWorkspace(name, warn) {
  const key = STORE+".v1."+name;
  let database;

  function open() {
    return new Promise((resolve,reject)=>{
      const request = indexedDB.open(STORE,1);
      request.onupgradeneeded = ()=>request.result.createObjectStore("results");
      request.onerror = ()=>reject(request.error);
      request.onblocked = ()=>reject(new Error("Database blocked"));
      request.onsuccess = ()=>resolve(request.result);
    });
  }

  async function results(data) {
    try {
      database ??= await open();
      return await new Promise((resolve,reject)=>{
        const tx = database.transaction("results",data ? "readwrite" : "readonly");
        const store = tx.objectStore("results");
        const request = data ? store.put(data,key) : store.get(key);
        tx.oncomplete = ()=>resolve(request.result);
        tx.onabort = ()=>reject(tx.error);
      });
    } catch {
      warn("Browser result storage unavailable. Export results to keep them.");
    }
  }

  return {
    load() {
      try {
        return JSON.parse(localStorage.getItem(key));
      } catch {
        warn("Could not read the saved browser workspace.");
      }
    },
    save(state) {
      try {
        localStorage.setItem(key,JSON.stringify(state));
      } catch {
        warn("Browser autosave unavailable. Export your case to keep it.");
      }
    },
    results
  };
}
