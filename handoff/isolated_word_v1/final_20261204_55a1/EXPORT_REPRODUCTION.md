# Reproducing the completed export (Member1/local only)

Do not rerun conversion for this handoff: run_20261204_84a3fd3d is already validated. This recipe records the unchanged route for a separately authorized reproduction into NEW output paths. Existing writers refuse overwrite. Full literal command history and logs remain in the owner-local export run's COMMANDS.md, convert.sh and export_environment_freeze.txt; those private paths/probes are not PR payloads.

Frozen checkpoint SHA256: ea53c031581b54d71ed8e2cc17e6f122ba62d3b8e905c9fbf3d11a6472bb9efd. Windows source runtime used Python3.11.9/TF2.21.0/Keras3.15.1/NumPy2.4.6. Isolated WSL environment used Python3.11.18/TF2.16.1/tf-keras2.16.0/Keras3.3.3/NumPy1.26.4/tensorflowjs4.22.0/TF-DF1.9.0/JAX0.4.26/JAXLIB0.4.26 and setuptools81.0.0. Runtime imports and pip check passed. The isolated setuptools pin restored TensorFlow Hub's legacy pkg_resources import; do not alter Windows .venv. The existing owner-local pinned requirements plus final pip freeze preserve the full dependency resolution.

PowerShell from the original project (not the PR clone), with actual completed original collection path and fresh output base supplied manually:

```powershell
$OriginalFixtures = Read-Host 'Complete original webcam fixture session directory'
$FreshRun = Read-Host 'NEW project-relative local export run directory'
.\.venv\Scripts\python.exe -B scripts/prepare_gru_graph_export.py stage --fixtures-dir $OriginalFixtures --output-dir "$FreshRun/stage"
```

Then in WSL Bash, with PROJECT_ROOT set to the Linux-mounted original project and RUN set to the SAME fresh project-relative directory:

```bash
set -euo pipefail
cd "$PROJECT_ROOT"
source "$HOME/.venvs/asl-tfjs-p50-20261202/bin/activate"
export TF_USE_LEGACY_KERAS=1
python -m pip check
python -c 'import tensorflow, tf_keras, numpy, tensorflowjs, tensorflow_decision_forests'
python -B scripts/prepare_gru_graph_export.py graph --stage-dir "$RUN/stage" --output-dir "$RUN/graph"
test ! -e "$RUN/tfjs" || { echo 'Output exists; stop'; exit 1; }
tensorflowjs_converter --input_format=tf_saved_model --output_format=tfjs_graph_model --signature_name=serving_default --saved_model_tags=serve "$RUN/graph/saved_model" "$RUN/tfjs"
```

The existing bridge is original-project tooling, not a self-contained public fixture collector. It transfers five trained arrays unchanged into equivalent tf_keras Masking(0), GRU64 reset_after=True, sigmoid/tanh, post-dropout0 and Dense40 softmax, with static60-step unrolling for export execution. Compare all8 original fixture vectors at atol1e-6/rtol1e-5 before and after SavedModel reload. Never change reset_after, masks, activations, weights or feature semantics to force export; never use skip_op_check or quantization as an unvalidated workaround.

Completed JS tests used the official npm @tensorflow/tfjs4.22.0 UMD bundle, Node26.13.0 and actual headless Edge158 CPU/WebGL, with localhost-only assets, batches1/8 and atol1e-4/rtol1e-4. The existing owner-local run_js_parity.cjs/parity_checks.js/browser.html and the eight private probes record the exact test. Receipt of only this public package does not confer access to those private probes/weights or authorize reproduction. Hash/signature/label/shard checks and parity results are summarized in VALIDATION_STATUS.json; no TEST data was used.
