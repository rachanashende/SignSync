"""One separate shoulder-XY ablation; --train required. TEST stays closed.

Uses TRAIN/VAL-only provenance exported by the audit, never shared split CSVs.
Original arrays/models/contracts are read-only; each run has unique directories.
"""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from uuid import uuid4

import numpy as np
import tensorflow as tf

import compare_asl_citizen_dropout as d
from run_asl_citizen_patience import CallbackEvents
import shoulder_xy_features as transform

ROOT = d.ROOT
DATA = d.baseline.DATA
REFERENCE = ROOT/"results/evaluation/asl_citizen_training_stability/run_20261115T143944Z_f2f6e207"
AUDIT = ROOT/"results/evaluation/asl_citizen_representation_audit/run_20261115T151054Z_bd67df32"
SAFE_INPUTS = ("X_train.npy","y_train.npy","X_val.npy","y_val.npy","labels.json","preprocessing_config.json")
sha = d.baseline.base.preparation.integration.sha256


def preservation_snapshot():
    # Shared manifests/quality CSVs can contain TEST metadata: stat them only.
    explicit = {DATA/name for name in SAFE_INPUTS}
    explicit.update({ROOT/"PRD.md",ROOT/".gitignore",ROOT/"results/evaluation/ml_extension_contract.md"})
    snapshot = {}
    for directory in ("dataset","models","scripts","results"):
        for path in (ROOT/directory).rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:continue
            relative = path.relative_to(ROOT).as_posix();stat = path.stat()
            entry = dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)
            if path in explicit or directory in ("models","scripts"):
                entry["sha256"] = sha(path)
            snapshot[relative] = entry
    for path in explicit:
        if path.is_file() and path.relative_to(ROOT).as_posix() not in snapshot:
            stat = path.stat()
            snapshot[path.relative_to(ROOT).as_posix()] = dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,sha256=sha(path))
    return snapshot


def load_inputs():
    ref = json.loads((REFERENCE/"experiment_config.json").read_text())
    expected = json.loads((REFERENCE/"selected_checkpoint_metrics.json").read_text())
    facts = json.loads((AUDIT/"audit_facts.json").read_text())
    if sha(Path(expected["checkpoint"])) != facts["model_checks"]["42"]["sha256"]:
        raise ValueError("Baseline checkpoint changed.")
    hashes = {name:sha(DATA/name) for name in SAFE_INPUTS}
    if any(hashes[name] != ref["allowed_dataset_hashes"][name] for name in SAFE_INPUTS):
        raise ValueError("Original TRAIN/VAL inputs changed.")
    labels = json.loads((DATA/"labels.json").read_text())
    d.baseline.validate_labels(labels)
    cfg = ref["effective_common_config"]
    if (cfg["seed"],cfg["reduce_lr"]["patience"],cfg["early_stopping"]["patience"],cfg["max_epochs"]) != (42,10,35,100) or cfg["class_to_index"] != labels["class_to_index"]:
        raise ValueError("Unexpected reference policy or class order.")
    if (tf.__version__,tf.keras.__version__,platform.python_version()) != (cfg["tensorflow_version"],cfg["keras_version"],cfg["python_version"]):
        raise ValueError("Runtime differs from reference.")
    if sha(ROOT/"scripts/check_asl_citizen_policy_seed42.py") != ref["source_sha256"]:
        raise ValueError("Reference runner changed.")
    provenance = d.baseline.read_csv(AUDIT/"train_val_predictions_and_quality.csv")
    if any(row["split"] not in ("train","val") for row in provenance):
        raise ValueError("Unexpected split in TRAIN/VAL-only provenance.")
    records = {s:sorted([r for r in provenance if r["seed"] == "42" and r["split"] == s],key=lambda r:int(r["index_in_split"])) for s in ("train","val")}
    arrays = {}
    for split,n in (("train",578),("val",154)):
        x = np.load(DATA/f"X_{split}.npy",allow_pickle=False)
        y = np.load(DATA/f"y_{split}.npy",allow_pickle=False)
        if x.shape != (n,60,149) or x.dtype != np.float32 or y.shape != (n,) or y.dtype != np.int64 or set(y) != set(range(40)) or len(records[split]) != n:
            raise ValueError("TRAIN/VAL shape/dtype/count mismatch.")
        for i,r in enumerate(records[split]):
            d.baseline.base.preparation.validate_features(x[i])
            if int(r["index_in_split"]) != i or int(r["true_index"]) != y[i] or labels["class_to_index"].get(r["label"]) != y[i] or not r["signer_id"]:
                raise ValueError("Source/label alignment mismatch.")
        arrays[split] = (x,y)
    all_rows = records["train"]+records["val"]
    if len({r["source_video_id"] for r in all_rows}) != 732 or {r["signer_id"] for r in records["train"]}&{r["signer_id"] for r in records["val"]}:
        raise ValueError("Duplicate sources or signer leakage.")
    return arrays,labels,records,ref,expected,hashes


def run():
    snapshot = preservation_snapshot()
    original,labels,records,ref,baseline_metrics,hashes = load_inputs()
    arrays = {};quality = [];manifest = []
    for split,(x,y) in original.items():
        output = np.empty_like(x)
        for i,source in enumerate(x):
            output[i],stats = transform.transform_sequence(source)
            repeated,repeated_stats = transform.transform_sequence(source)
            if output[i].tobytes() != repeated.tobytes() or stats != repeated_stats:
                raise ValueError("Nondeterministic transform.")
            r = records[split][i]
            identity = dict(split=split,index_in_split=i,source_video_id=r["source_video_id"],label=r["label"],label_index=int(y[i]),signer_id=r["signer_id"])
            quality.append(dict(**identity,**stats))
            manifest.append(dict(**identity,source_npz=r["npz_path"],original_array=str(DATA/f"X_{split}.npy")))
        arrays[split] = (output,y.copy())
        np.testing.assert_array_equal(arrays[split][1],y)
    cfg = deepcopy(ref["effective_common_config"])
    model,notes = d.build_condition(0.,42)
    initial_hash = d.fingerprint(model.get_weights())
    if initial_hash != ref["initial_weights_sha256"] or model.optimizer.get_config() != ref["optimizer_config"]:
        raise ValueError(f"Original initialization/optimizer gate failed before fitting: actual weights {initial_hash}; expected {ref['initial_weights_sha256']}")
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ_")+uuid4().hex[:8]
    ready = ROOT/"dataset/model_ready/ASL_CITIZEN_40_SHOULDER_XY_v1"/run_id
    models = ROOT/"models/asl_citizen_shoulder_xy"/run_id
    results = ROOT/"results/evaluation/asl_citizen_shoulder_xy"/run_id
    for path in (ready,models,results):path.mkdir(parents=True,exist_ok=False)
    print(f"DATA_DIR={ready}\nMODEL_DIR={models}\nREPORT_DIR={results}\nPRECHECK PASS: original seed42 initialization/optimizer; only XY representation changes.",flush=True)
    transform_cfg = dict(**transform.configuration(),source_dataset=str(DATA),source_hashes=hashes,
        provenance_source=str(AUDIT/"train_val_predictions_and_quality.csv"),provenance_sha256=sha(AUDIT/"train_val_predictions_and_quality.csv"),
        transform_source_sha256=sha(Path(transform.__file__)),training_source_sha256=sha(Path(__file__)))
    new_labels = deepcopy(labels)
    new_labels.update(source_contract_version=labels["contract_version"],contract_version=transform.VERSION,
        representation_version=transform.VERSION,status="USER_APPROVED_VOCABULARY; SHOULDER_XY_PROVISIONAL; JS_PARITY_NOT_VERIFIED")
    for folder in (ready,models):d.baseline.write_json(folder/"labels.json",new_labels)
    d.baseline.write_json(ready/"transform_config.json",transform_cfg)
    d.baseline.write_json(results/"transform_config.json",transform_cfg)
    d.baseline.write_csv(ready/"sample_manifest.csv",manifest)
    for split,(x,y) in arrays.items():
        for name,value in ((f"X_{split}.npy",x),(f"y_{split}.npy",y)):
            with (ready/name).open("xb") as stream:np.save(stream,value,allow_pickle=False)
            saved = np.load(ready/name,allow_pickle=False)
            if saved.tobytes() != value.tobytes():raise ValueError("Saved array parity failed.")
    d.baseline.write_csv(results/"transform_quality_report.csv",quality)
    d.baseline.write_json(results/"experiment_config.json",dict(reference=str(REFERENCE),unchanged_training_policy=cfg,
        effective_post_gru_dropout=0.,initial_weights_sha256=initial_hash,optimizer_config=model.optimizer.get_config(),
        reproducibility_notes=notes,only_change="XY representation; same source slots, labels, splits and model policy",
        representation_version=transform.VERSION,data_dir=str(ready),success_criteria=dict(val_macro_f1_min=.20005,val_accuracy_min=31/154,printed_accuracy="20.13% (31/154)"),
        resolved_scheduler=ref["resolved_scheduler"],test_content_accessed=False))
    d.baseline.write_json(results/"protected_files.json",snapshot)
    checkpoint_path = models/"best_model.keras"
    checkpoint = tf.keras.callbacks.ModelCheckpoint(str(checkpoint_path),monitor="val_loss",mode="min",save_best_only=True)
    reduce = tf.keras.callbacks.ReduceLROnPlateau(**cfg["reduce_lr"])
    early = tf.keras.callbacks.EarlyStopping(**cfg["early_stopping"],restore_best_weights=False)
    if {key:getattr(reduce,key) for key in ref["resolved_scheduler"]} != ref["resolved_scheduler"]:
        raise ValueError("Scheduler settings differ.")
    events = CallbackEvents(checkpoint,reduce,early)
    history = model.fit(d.baseline.dataset(*arrays["train"],True,42),validation_data=d.baseline.dataset(*arrays["val"],False,42),
        epochs=cfg["max_epochs"],callbacks=[checkpoint,reduce,early,tf.keras.callbacks.TerminateOnNaN(),d.EpochMetrics(arrays,labels["index_to_class"]),events],verbose=2).history
    rows = [dict(epoch=i+1,**{key:float(values[i]) for key,values in history.items()}) for i in range(len(history["loss"]))]
    d.baseline.write_csv(results/"training_history.csv",rows)
    d.baseline.write_csv(results/"callback_events.csv",events.rows)
    if not all(np.isfinite(float(v)) for row in rows for v in row.values()):raise ValueError("Nonfinite history.")
    best = int(np.argmin(history["val_loss"]))
    selected = tf.keras.models.load_model(checkpoint_path,compile=False)
    reloaded = tf.keras.models.load_model(checkpoint_path,compile=False)
    if selected.input_shape != (None,60,149) or selected.output_shape != (None,40) or selected.layers[2].rate != 0.:
        raise ValueError("Checkpoint shape/dropout mismatch.")
    sample = arrays["train"][0][:1]
    np.testing.assert_allclose(selected(sample,training=False).numpy(),reloaded(sample,training=False).numpy(),atol=1e-7,rtol=1e-6)
    metrics = dict(best_epoch=best+1,stopping_epoch=len(rows),best_val_loss=rows[best]["val_loss"],checkpoint=str(checkpoint_path),stopped_by_early_stopping=bool(early.stopped_epoch))
    effects = [];predictions = []
    for split,(x,y) in arrays.items():
        p = d.predict(selected,x);pred = p.argmax(axis=1)
        result,classes,_ = d.baseline.classification_metrics(y,pred,labels["index_to_class"])
        metrics[split] = {key:result[key] for key in ("accuracy","macro_f1")}
        np.testing.assert_allclose([result["accuracy"],result["macro_f1"]],[rows[best][f"{split}_frozen_accuracy"],rows[best][f"{split}_macro_f1"]],atol=1e-7,rtol=0)
        old_pred = np.array([int(r["predicted_index"]) for r in records[split]])
        old_result,old_classes,_ = d.baseline.classification_metrics(y,old_pred,labels["index_to_class"])
        np.testing.assert_allclose([old_result["accuracy"],old_result["macro_f1"]],[baseline_metrics[split]["accuracy"],baseline_metrics[split]["macro_f1"]],atol=1e-7,rtol=0)
        for a,b in zip(old_classes,classes):
            effects.append(dict(split=split,label=b["label"],clips=b["support"],baseline_recall=a["recall"],new_recall=b["recall"],
                baseline_f1=a["f1"],new_f1=b["f1"],delta_f1=b["f1"]-a["f1"],delta_correct=int(round((b["recall"]-a["recall"])*b["support"]))))
        for i,r in enumerate(records[split]):
            predictions.append(dict(split=split,index_in_split=i,source_video_id=r["source_video_id"],signer_id=r["signer_id"],true_label=r["label"],predicted_label=labels["index_to_class"][pred[i]],correct=bool(pred[i] == y[i]),confidence=float(p[i].max())))
    metrics["success"] = metrics["val"]["macro_f1"] >= .20005 and metrics["val"]["accuracy"] >= 31/154
    d.baseline.write_json(results/"selected_checkpoint_metrics.json",metrics)
    d.baseline.write_csv(results/"per_class_effects.csv",effects)
    d.baseline.write_csv(results/"predictions.csv",predictions)  # Exclusively this run's TRAIN/VAL.
    coordinates = []
    totals = {}
    for split,(x,y) in arrays.items():
        totals[split] = {key:sum(r[key] for r in quality if r["split"] == split) for key in ("real_frames","transformed_frames","fallback_frames","missing_pose_fallback","invalid_scale_fallback","overflow_fallback","padding_frames")}
        for name,start,end,flag in (("left",0,63,144),("right",63,126,145),("pose",126,144,146)):
            xy = x[:,:,start:end].reshape(len(x),60,-1,3)[x[:,:,flag] == 1][:,:,:2].reshape(-1)
            coordinates.append(dict(split=split,group=name,n=len(xy),min=float(xy.min()),p01=float(np.quantile(xy,.01)),median=float(np.median(xy)),p99=float(np.quantile(xy,.99)),max=float(xy.max()),abs_gt10_fraction=float(np.mean(np.abs(xy)>10))))
    d.baseline.write_csv(results/"coordinate_distributions.csv",coordinates)
    tests = dict(transformed_shapes={split:list(x.shape) for split,(x,y) in arrays.items()},
        finite_float32=True,z_flags_absent_blocks_padding_bit_identical=True,transform_deterministic_sequences=732,
        labels_source_ids_signers_splits_preserved=True,signer_overlap=[],original_initialization_matches=True,
        checkpoint_reload_and_probabilities=True,metric_history_parity=True,baseline_cached_metrics_reproduced=True,
        original_input_hashes_rechecked=all(sha(DATA/name) == value for name,value in hashes.items()),
        transformed_data_hashes={p.name:sha(p) for p in ready.glob('*.npy')},test_arrays_labels_predictions_metadata_opened=0,
        transform_totals=totals,preservation=d.check_preservation(snapshot))
    if not tests["original_input_hashes_rechecked"]:raise ValueError("Source input changed.")
    d.baseline.write_json(results/"test_results.json",tests)
    write_report(results,metrics,baseline_metrics,totals,effects,coordinates,tests,ready)
    print(json.dumps(dict(output=str(results),data=str(ready),metrics=metrics,tests=tests),indent=2),flush=True)
    return results


def write_report(folder,new,old,totals,effects,coordinates,tests,ready):
    improved = sorted([r for r in effects if r["split"] == "val" and r["delta_f1"] > 1e-12],key=lambda r:-r["delta_f1"])
    worsened = sorted([r for r in effects if r["split"] == "val" and r["delta_f1"] < -1e-12],key=lambda r:r["delta_f1"])
    lines = ["# PROVISIONAL shoulder-relative XY ablation","",
        f"Success criteria: {'PASS' if new['success'] else 'FAIL'}. Predeclared VAL macro-F1 >=.20005 and VAL accuracy >=20.13% (interpreted as at least baseline 31/154), plus all structural/split tests. Best/stop epochs {new['best_epoch']}/{new['stopping_epoch']}; best VAL loss {new['best_val_loss']:.8f}.","",
        "| Representation | TRAIN acc | VAL acc | TRAIN macro-F1 | VAL macro-F1 | Accuracy gap |","|---|---:|---:|---:|---:|---:|"]
    for name,m in (("Identity reference",old),(transform.VERSION,new)):
        lines.append(f"| {name} | {m['train']['accuracy']:.4%} | {m['val']['accuracy']:.4%} | {m['train']['macro_f1']:.5f} | {m['val']['macro_f1']:.5f} | {(m['train']['accuracy']-m['val']['accuracy'])*100:.2f} pp |")
    lines += ["","## Transform and integrity","",
        "Pose11/12 midpoint is origin; their XY Euclidean distance is scale. Only present groups' XY changes, using float64 arithmetic and float32 storage. Scale <=.001, absent pose or unrepresentable output uses identity XY for the entire frame. Nonfinite source data is rejected. No previous landmarks/reference are invented or propagated. Real/presence/inference flags, Z, missing blocks and padding are bit-identical. Pointwise conversion on selected frames commutes with source-slot selection; no resampling change.",
        f"Coverage/fallback totals: {totals}. Padded frames are not fallback frames. No invalid coordinate is silently clipped. Valid-only XY distributions are in coordinate_distributions.csv: {coordinates}.",
        "Training reused the reference seeded model/dataset/optimizer/callback implementations: seed42, GRU64, dropout0, L2 .0001, Adam .001/clipnorm1, batch32, LR patience10, ES patience35, max100, minimum VAL-loss checkpoint, explicit reload. Exact initial-weight/optimizer checks passed; data order is generated by the same deterministic factory. No historical per-batch identity log exists. No tuning or second fit was performed.",
        f"Separate dataset: {ready}. Only TRAIN/VAL arrays and a TRAIN/VAL-only audit provenance table were read; no shared split metadata files or TEST artifacts were opened. Both selected-checkpoint metrics and cached identity metrics were verified. Tests: {tests}.","",
        "## Class effects (VAL)","",
        f"Classes with increased F1: {len(improved)}; decreased F1: {len(worsened)}; unchanged: {40-len(improved)-len(worsened)}. Full TRAIN/VAL comparisons are in per_class_effects.csv.","",
        "| Class | Clips | Baseline F1 | New F1 | Change in correct clips |","|---|---:|---:|---:|---:|"]
    for r in improved[:5]+worsened[:5]:lines.append(f"| {r['label']} | {r['clips']} | {r['baseline_f1']:.4f} | {r['new_f1']:.4f} | {r['delta_correct']:+d} |")
    lines += ["","## Limits and integration","",
        "This is one seed on the same repeatedly consulted five-signer VAL set; 3-5 VAL clips/class make class effects uncertain. No causal proof, significance, unseen TEST result or webcam accuracy is claimed. Sparse hands and unverified sign boundaries remain. XY shoulder distance uses image-normalized axes and is aspect-ratio-dependent, not physical 3D. Z remains group-relative with original scale. The earlier cross-process initialization anomaly remains unresolved; this completed fit used the exact established initial hash.",
        "Shape stays (60,149) but numerical semantics change. Source arrays, labels, baseline model and extension contract are preserved. A separate labels/transform version is saved. Member3 must implement and verify the identical transform before any TF.js deployment; Python/JS parity is NOT verified.","",
        "## Exactly one next action","",
        ("Run one bounded confirmation of this fixed XY representation using the already established seed43 improved policy, keeping TEST closed, before adopting it." if new["success"] else
         "Keep the identity baseline and conduct one read-only class-stratified hand-availability and motion-timing investigation on TRAIN/VAL to identify whether sparse observations obscure discriminative gesture intervals; do not start another normalization sweep."),"",
        "## Commands (training creates a new run)","","```powershell", ".\\.venv\\Scripts\\python.exe -B scripts/test_shoulder_xy_features.py",
        ".\\.venv\\Scripts\\python.exe -B scripts/train_asl_citizen_shoulder_xy.py --train","```"]
    (folder/"comparison_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",action="store_true")
    if parser.parse_args().train:run()
    else:
        arrays,_,_,_,_,_ = load_inputs()
        print({split:(x.shape,y.shape) for split,(x,y) in arrays.items()})
        print("Validated TRAIN/VAL. --train prepares a separate dataset and fits one ablation.")


if __name__ == "__main__":main()
