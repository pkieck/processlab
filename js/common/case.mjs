// Validation of decoded case objects. Model limits are supplied by Python.
export const isObject = value=>value!==null && typeof value==="object" && !Array.isArray(value);

export function check(ok,message) {
  if (!ok) throw Error(message);
}

export function checkNumber(name,value,lo,hi) {
  check(Number.isFinite(value) && value>=lo && value<=hi,`${name} must be between ${lo} and ${hi}`);
}

export function checkLimits(input,limits,prefix="") {
  for (const [key,[lo,hi]] of Object.entries(limits)) checkNumber(prefix+key,input[key],lo,hi);
}
