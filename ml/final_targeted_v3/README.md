# Complete final-targeted-v3 source handoff

This supersedes the incomplete 11-file source delta **for dependency completeness**.
Copy the contents of `public_source/` to the exact repository-relative destinations
in the outer `PUBLIC_SOURCE_ALLOWLIST.csv`; do not flatten the directories.
This package stages all required Python sources and relative JS sources. It does
not grant rights to model weights, calibration, learned scales or recordings.

- `dependencies.json`: complete local import graph and external runtime versions.
- `MISSING_DEPENDENCIES.md`: additional Python modules beyond the previous delta.
- `BROWSER_INTEGRATION.md`: five-lane shapes, preprocessing, routing and caveats.
- `runtime.mjs`: minimal dependency-injected browser integration example.
- `example_usage.mjs`: connect to an existing extension results callback.
- `asset_urls.template.json`: deliberately unauthorized model URL template.
- `ACCEPTANCE_CHECKLIST.md`: numerical, asynchronous, privacy and UI checks.
- `PYTHON_RUNTIME_LIMITS.md`: explicitly declared native-only asset dependencies.
- `labels/`: functional ordered label contracts; no learned model values.

The Python modules are reference/authoring code, not code to import into Chrome.
Python imports were tested from the staged root with `-I -B`, no original source
fallback, and camera/network/model/data loading blocked. This does not prove the
native webcam CLI can run on another machine without its separately declared
native artifacts. The browser example uses explicit model URLs and no dataset.

No project-local Python or JS dependency may be substituted from Member1's
workspace. Keep TensorFlow.js4.22.0 locally bundled by the existing extension;
do not fetch a remote CDN in MV3. Python reference environment:3.11.9 with exact
installed versions in dependencies.json. Nothing was installed for this handoff.

Run source-only checks from the copied repository root:
```powershell
python -I -B scripts/check_handoff_imports.py --root . --output "$env:TEMP/asl_import_check.json"
node scripts/test_recognition_task_gate.mjs
node ml/final_targeted_v3/test_runtime.mjs
python -I -B -c "import sys,unittest;sys.path.insert(0,'scripts');r=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromNames(['test_final_targeted_repair','test_compositional_captions']));sys.exit(not r.wasSuccessful())"
```
These are import/unit checks, not an accuracy test. No camera or training is needed.
Use an existing compatible interpreter; do not install into/replace the project venv.

Current performance: prior13-class owner trials9/9 raw,8/9 accepted. Continuous
sequence checks failed. Final16-class/task-policy accuracy remains unmeasured.
Existing TF.js numerical parity is preserved/reused, not a new model evaluation.
No independently verified >=90% recognition or sentence translation claim exists.

Frozen December4(60x149) artifacts remain unchanged and separate. Final word lane
uses60x471; do not feed either layout to the other model. No Git/clone changes,
new capture, training, export conversion or model transfer occurred in packaging.
