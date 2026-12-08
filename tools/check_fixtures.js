// Compare preprocess.js with exported private fixtures. Prints errors only.
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { preprocess } from '../extension/lib/preprocess.js';

const TOL = 1e-5;
const dir = process.argv[2];
const files = readdirSync(dir).filter((f) => /^case_.*\.json$/.test(f)).sort();
let passed = 0;

for (const file of files) {
  const { raw, expected } = JSON.parse(readFileSync(join(dir, file), 'utf8'));
  const result = preprocess(raw);
  let ok = true;
  const report = [];
  for (const [name, want] of Object.entries(expected)) {
    const got = result[name];
    const sameLength = got.length === want.length;
    if (name === 'source_slots') {
      const wrong = want.filter((v, i) => v !== got[i]).length;
      ok &&= sameLength && wrong === 0;
      report.push(`slots wrong=${wrong}`);
      continue;
    }
    let maxError = 0;
    let bad = sameLength ? 0 : 1;
    want.forEach((v, i) => {
      const error = Math.abs(got[i] - v);
      maxError = Math.max(maxError, error);
      const isFlag = i % 149 >= 144;
      if (!(error <= (isFlag ? 0 : TOL + TOL * Math.abs(v)))) bad++;
    });
    ok &&= bad === 0;
    report.push(`${name}: max_err=${maxError.toExponential(2)} bad=${bad}`);
  }
  if (ok) passed++;
  console.log(file, ok ? 'PASS' : 'FAIL', '|', report.join('; '));
}
console.log(`${passed}/${files.length} cases passed`);
if (files.length === 0 || passed !== files.length) process.exitCode = 1;
