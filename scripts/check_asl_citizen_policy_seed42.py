"""Final single seed-42 policy check. Default validates; --train fits once.

Reuse the scheduler experiment's TRAIN/VAL pipeline; no TEST access.
"""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import tensorflow as tf

import run_asl_citizen_scheduler as s

d = s.d
REFERENCE = d.ROOT / "results/evaluation/asl_citizen_training_stability/run_20261115T141405Z_01d21e6c"
OLD42 = d.SEED42_REFERENCE
INITIAL42 = d.ROOT / "models/asl_citizen_dropout/run_20261115T084411Z_2541026b/dropout_0/condition_config.json"


def configuration(original):
    if (original["seed"],original["early_stopping"]["patience"],original["reduce_lr"]["patience"],original["max_epochs"]) != (43,35,10,100):
        raise ValueError("Expected improved seed43 / ES35 / LR10 / max100 policy.")
    result = deepcopy(original)
    result["seed"] = 42
    return result


def gaps(metrics):
    return {key:metrics["train"][key]-metrics["val"][key] for key in ("accuracy","macro_f1")}


def inputs():
    arrays,labels,records,hashes,previous = s.inputs()
    reference = json.loads((REFERENCE / "experiment_config.json").read_text(encoding="utf-8"))
    sha = d.baseline.base.preparation.integration.sha256
    if (reference["effective_common_config"] != s.configuration(previous["effective_common_config"]) or
            reference["allowed_dataset_hashes"] != hashes or reference["effective_post_gru_dropout"] != 0. or
            sha(Path(s.__file__)) != reference["source_sha256"]):
        raise ValueError("Improved policy, inputs or reference source changed.")
    initial = json.loads(INITIAL42.read_text(encoding="utf-8"))
    config = configuration(reference["effective_common_config"])
    old_config = deepcopy(config)
    old_config["reduce_lr"]["patience"] = 5
    old_config["early_stopping"]["patience"] = 15
    if initial["original_common_config"] != old_config or initial["optimizer_config"] != reference["optimizer_config"]:
        raise ValueError("Established seed42 initialization has additional configuration differences.")
    return arrays,labels,records,hashes,reference,initial


def run():
    snapshot = d.preservation_snapshot()
    arrays,labels,records,hashes,reference,initial = inputs()
    config = configuration(reference["effective_common_config"])
    old_rows = d.baseline.read_csv(OLD42 / "training_history_dropout_0.csv")
    model,notes = d.build_condition(0.,42)
    initial_hash = d.fingerprint(model.get_weights())
    if initial_hash != initial["initial_weights_sha256"] or model.optimizer.get_config() != initial["optimizer_config"]:
        raise ValueError(f"Seed42 initialization/optimizer mismatch: actual weights {initial_hash}; training refused.")
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ_") + uuid4().hex[:8]
    output = d.ROOT / "results/evaluation/asl_citizen_training_stability" / run_id
    models = d.ROOT / "models/asl_citizen_training_stability" / run_id
    output.mkdir(parents=True,exist_ok=False)
    models.mkdir(parents=True,exist_ok=False)
    path = models / "best_model.keras"
    checkpoint = tf.keras.callbacks.ModelCheckpoint(str(path),monitor="val_loss",mode="min",save_best_only=True)
    reduce = tf.keras.callbacks.ReduceLROnPlateau(**config["reduce_lr"])
    early = tf.keras.callbacks.EarlyStopping(**config["early_stopping"],restore_best_weights=False)
    settings = {key:getattr(reduce,key) for key in reference["resolved_scheduler"]}
    if settings != reference["resolved_scheduler"]:
        raise ValueError("Scheduler settings differ from improved policy.")
    events = s.p.CallbackEvents(checkpoint,reduce,early)
    trajectory = s.TrajectoryCheck(old_rows[0])
    d.baseline.write_json(output / "experiment_config.json",dict(reference=str(REFERENCE),
        original_common_config=reference["effective_common_config"],effective_common_config=config,
        only_training_change="seed: 43 -> 42",effective_post_gru_dropout=0.,
        initial_weights_sha256=initial_hash,seed42_initialization_source=str(INITIAL42),
        optimizer_config=model.optimizer.get_config(),allowed_dataset_hashes=hashes,
        resolved_scheduler=settings,reproducibility_notes=notes,first_epoch_absolute_tolerance=s.TRAJECTORY_ATOL,
        batch_order="Original seeded dataset factory with seed42; no extra iterator. Historical batch IDs unavailable; first epoch/pre-divergence metrics compared with old seed42.",
        source_sha256=d.baseline.base.preparation.integration.sha256(Path(__file__)),test_contents_accessed=False))
    d.baseline.write_json(output / "protected_files.json",snapshot)
    print(f"REPORT_DIR={output}\nMODEL_DIR={models}\nPRECHECK PASS: only seed differs from improved policy; established seed42 initial weights/optimizer match.",flush=True)
    history = model.fit(d.baseline.dataset(*arrays["train"],True,42),
        validation_data=d.baseline.dataset(*arrays["val"],False,42),epochs=100,
        callbacks=[checkpoint,reduce,early,tf.keras.callbacks.TerminateOnNaN(),
                   d.EpochMetrics(arrays,labels["index_to_class"]),events,trajectory],verbose=2).history
    rows = [dict(epoch=i+1,**{key:float(values[i]) for key,values in history.items()}) for i in range(len(history["loss"]))]
    d.baseline.write_csv(output / "training_history.csv",rows)
    d.baseline.write_csv(output / "callback_events.csv",events.rows)
    if not all(np.isfinite(float(v)) for row in rows for v in row.values()):
        raise ValueError("Nonfinite history; partial artifacts retained.")
    best = int(np.argmin(history["val_loss"]))
    selected = tf.keras.models.load_model(path,compile=False)
    reloaded = tf.keras.models.load_model(path,compile=False)
    if selected.input_shape != (None,60,149) or selected.output_shape != (None,40) or selected.layers[2].rate != 0.:
        raise ValueError("Checkpoint feature/output/dropout mismatch.")
    sample = arrays["train"][0][:1]
    np.testing.assert_allclose(selected(sample,training=False).numpy(),reloaded(sample,training=False).numpy(),rtol=1e-6,atol=1e-7)
    metrics = dict(seed=42,best_epoch=best+1,stopping_epoch=len(rows),best_val_loss=rows[best]["val_loss"],
        stopped_by_early_stopping=bool(early.stopped_epoch),checkpoint=str(path))
    for split,(x,y) in arrays.items():
        probs = d.predict(selected,x)
        result,_,_ = d.baseline.classification_metrics(y,probs.argmax(axis=1),labels["index_to_class"])
        metrics[split] = {key:result[key] for key in ("accuracy","macro_f1")}
        np.testing.assert_allclose([result["accuracy"],result["macro_f1"]],
            [rows[best][f"{split}_frozen_accuracy"],rows[best][f"{split}_macro_f1"]],atol=1e-7,rtol=0)
    metrics["train_minus_val"] = gaps(metrics)
    tests = dict(only_seed_changed=True,expected_seed42_initial_weights_match=True,optimizer_matches=True,
        split_integrity_and_label_alignment=True,signer_overlap=[],
        train_signers=len({r["signer_id"] for r in records["train"]}),val_signers=len({r["signer_id"] for r in records["val"]}),
        first_epoch_matches=True,first_epoch_differences=trajectory.differences,
        first6_pre_divergence_max_differences={key:max(abs(float(a[key])-float(b[key])) for a,b in zip(rows[:6],old_rows[:6])) for key in s.HISTORY_KEYS},
        historical_batch_ids_verified=False,checkpoint_reload_and_finite_40_probabilities=True,
        selected_metrics_match_history=True,test_contents_accessed=False,preservation=d.check_preservation(snapshot))
    d.baseline.write_json(output / "selected_checkpoint_metrics.json",metrics)
    d.baseline.write_json(output / "test_results.json",tests)
    other = json.loads((REFERENCE / "selected_checkpoint_metrics.json").read_text())
    old = next(r for r in d.baseline.read_csv(OLD42 / "dropout_comparison.csv") if float(r["dropout"]) == 0.)
    old_metrics = dict(best_epoch=int(old["best_epoch"]),stopping_epoch=int(old["stopping_epoch"]),best_val_loss=float(old["best_val_loss"]),
        **{split:{key:float(old[f"{split}_{key}"]) for key in ("accuracy","macro_f1")} for split in ("train","val")})
    lines = ["# Final two-seed improved-policy check","",
        "Compared with seed43, only seed changes to42. Same original seeded build, GRU64/post-GRU dropout0/L2 .0001, Adam .001/clipnorm1, batch32, 60x149 features, LR patience10/factor.5/min_delta.0001/cooldown0/min_lr.00001, ES patience35/min_delta.0001, max100, VAL-loss checkpoint minimum and explicit reload. No architecture, preprocessing, labels, quality-flag handling or loss changes. Starts from original initialization, never a trained checkpoint.","",
        "| Condition | Best/stop | Best VAL loss | TRAIN acc | VAL acc | TRAIN F1 | VAL F1 | Accuracy gap | F1 gap |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,row in (("Seed42 improved LR10/ES35",metrics),("Seed43 improved LR10/ES35",other),("Seed42 earlier LR5/ES15",old_metrics)):
        gap = gaps(row)
        lines.append(f"| {name} | {row['best_epoch']}/{row['stopping_epoch']} | {row['best_val_loss']:.6f} | {row['train']['accuracy']:.2%} | {row['val']['accuracy']:.2%} | {row['train']['macro_f1']:.5f} | {row['val']['macro_f1']:.5f} | {gap['accuracy']*100:.2f} pp | {gap['macro_f1']:.5f} |")
    delta = metrics["val"]["accuracy"]-other["val"]["accuracy"]
    lines += ["",f"Improved-policy seed42 minus seed43: VAL accuracy {delta*100:+.2f} percentage points; VAL macro-F1 {metrics['val']['macro_f1']-other['val']['macro_f1']:+.5f}. Seed42 TRAIN loss epoch1 -> final: {rows[0]['loss']:.6f} -> {rows[-1]['loss']:.6f}.",
        "Useful learning is assessed descriptively from decreasing loss and selected accuracy relative to 40-class uniform chance (2.5%), not a predeclared deployment threshold. Only two seeds do not establish statistical significance, universal stability or unseen-signer/webcam readiness. Absolute seed differences are reported above; their population variance cannot be estimated reliably from two runs. Substantial TRAIN-VAL gaps indicate generalization remains a priority.",
        "The earlier seed42 comparison changes BOTH LR patience5->10 and ES patience15->35; it cannot isolate scheduler causality. VAL has been reused for checkpointing and policy comparison and is not an untouched evaluation set.","",
        f"Initial weights match established seed42 hash {initial_hash}; optimizer, input hashes, class/source alignment and TRAIN/VAL signer-disjointness validated. First epoch differences: {trajectory.differences} (tolerance {s.TRAJECTORY_ATOL}). Historical batch IDs unavailable; same deterministic factory reused without extra iteration. See test_results.json for first6 differences.",
        f"LR reductions (end of epoch, new LR): {[(r['epoch'],r['lr_after']) for r in events.rows if r['lr_reduced']]}. Ended via {'early stopping' if early.stopped_epoch else '100-epoch cap'}. History LR is before epoch-end callback reduction.",
        f"Checkpoint reload, finite (N,40) probabilities and metric-history parity passed. Preservation: {tests['preservation']}. TEST content and mixed evaluation content remain unopened (stat-only preservation); allowed model/code/input files additionally hashed. No other training run launched.","",
        "## One next action","",
        "Conduct one focused TRAIN/VAL representation-and-signer audit linking hand/pose coverage, padding and feature distributions to classwise validation errors and signer differences, to choose a representation improvement; keep TEST closed and stop callback tuning.","",
        "## Commands","","```powershell", ".\\.venv\\Scripts\\python.exe -B scripts/test_asl_citizen_policy_seed42.py",
        ".\\.venv\\Scripts\\python.exe -B scripts/check_asl_citizen_policy_seed42.py --train","```"]
    (output / "two_seed_policy_comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps(dict(output=str(output),metrics=metrics,tests=tests),indent=2),flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",action="store_true")
    if parser.parse_args().train:
        run()
    else:
        arrays,_,_,_,ref,_ = inputs()
        configuration(ref["effective_common_config"])
        print({key:(x.shape,y.shape) for key,(x,y) in arrays.items()})
        print("Validated; --train runs only seed42 under the improved policy. TEST closed.")


if __name__ == "__main__":
    main()
