// Load before vendor/tfjs/tf.min.js (classic script, not a module).
// The TF.js 4.22.0 bundle runs `regeneratorRuntime = r` in strict mode; when that global does not
// exist it falls back to Function("r", "regeneratorRuntime = r"), which the extension CSP
// (script-src 'self' 'wasm-unsafe-eval') blocks. The bundle then stops half-way and leaves an
// empty `tf` object. Declaring the global first lets the plain assignment succeed.
// eslint-disable-next-line no-var, no-unused-vars
var regeneratorRuntime;
