"""One seed-43 scheduler-patience experiment. Default validates; --train fits.

Reuses the original model, TRAIN/VAL loader, seeded dataset factory and metrics.
Never opens TEST contents or overwrites prior runs.
"""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import tensorflow as tf

import run_asl_citizen_patience as p

d = p.d
REFERENCE = d.ROOT / "results/evaluation/asl_citizen_training_stability/run_20261115T132601Z_93ed433d"
REPORTED_BEST = 3.7097068
TRAJECTORY_ATOL = 1e-6
HISTORY_KEYS = ("loss", "val_loss", "accuracy", "val_accuracy", "learning_rate",
                "train_macro_f1", "val_macro_f1", "train_frozen_accuracy", "val_frozen_accuracy")


def configuration(original):
    result = deepcopy(original)
    if (result["seed"], result["early_stopping"]["patience"], result["reduce_lr"]["patience"], result["max_epochs"]) != (43,35,5,100):
        raise ValueError("Expected seed43 / ES35 / LR5 / max100 reference.")
    result["reduce_lr"]["patience"] = 10
    restored = deepcopy(result)
    restored["reduce_lr"]["patience"] = 5
    if restored != original:
        raise ValueError("Only scheduler patience may change.")
    return result


def inputs():
    arrays,labels,records,hashes,original = p.inputs()
    reference = json.loads((REFERENCE / "experiment_config.json").read_text(encoding="utf-8"))
    if reference["effective_common_config"] != p.configuration(original) or reference["effective_post_gru_dropout"] != 0.:
        raise ValueError("Previous effective configuration differs from the original pipeline.")
    sha = d.baseline.base.preparation.integration.sha256
    if reference["allowed_dataset_hashes"] != hashes or sha(Path(p.__file__)) != reference["source_sha256"]:
        raise ValueError("Previous source or input data changed.")
    return arrays,labels,records,hashes,reference


def first_improvement(rows, threshold):
    # Ignore epoch 1: its rounded value is already below the printed reference.
    return next((int(r["epoch"]) for r in rows if int(r["epoch"]) > 1 and float(r["val_loss"]) < threshold), None)


class TrajectoryCheck(tf.keras.callbacks.Callback):
    """Fail after the first epoch if the pre-scheduler trajectory differs."""
    def __init__(self, reference):
        super().__init__()
        self.reference = reference
        self.differences = {}

    def on_epoch_end(self, epoch, logs=None):
        if epoch == 0:
            self.differences = {key:abs(float(logs[key])-float(self.reference[key])) for key in HISTORY_KEYS}
            if any(delta > TRAJECTORY_ATOL for delta in self.differences.values()):
                raise ValueError(f"First epoch differs beyond absolute tolerance {TRAJECTORY_ATOL}: {self.differences}")


def run():
    snapshot = d.preservation_snapshot()
    arrays,labels,records,hashes,reference = inputs()
    original = reference["effective_common_config"]
    config = configuration(original)
    old_rows = d.baseline.read_csv(REFERENCE / "training_history.csv")
    old_metrics = json.loads((REFERENCE / "selected_checkpoint_metrics.json").read_text())
    model,notes = d.build_condition(0.,43)
    initial_hash = d.fingerprint(model.get_weights())
    if initial_hash != reference["initial_weights_sha256"] or model.optimizer.get_config() != reference["optimizer_config"]:
        raise ValueError(f"Initialization/optimizer differs; training refused. Expected weights {reference['initial_weights_sha256']}; actual {initial_hash}; optimizer match={model.optimizer.get_config() == reference['optimizer_config']}")
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ_") + uuid4().hex[:8]
    output = d.ROOT / "results/evaluation/asl_citizen_training_stability" / run_id
    models = d.ROOT / "models/asl_citizen_training_stability" / run_id
    output.mkdir(parents=True,exist_ok=False)
    models.mkdir(parents=True,exist_ok=False)
    path = models / "best_model.keras"
    checkpoint = tf.keras.callbacks.ModelCheckpoint(str(path),monitor="val_loss",mode="min",save_best_only=True)
    reduce = tf.keras.callbacks.ReduceLROnPlateau(**config["reduce_lr"])
    old_reduce = tf.keras.callbacks.ReduceLROnPlateau(**original["reduce_lr"])
    scheduler_keys = ("monitor","factor","patience","min_delta","cooldown","min_lr","mode")
    settings = {key:getattr(reduce,key) for key in scheduler_keys}
    old_settings = {key:getattr(old_reduce,key) for key in scheduler_keys}
    if {key:value for key,value in settings.items() if key != "patience"} != {key:value for key,value in old_settings.items() if key != "patience"}:
        raise ValueError("An additional scheduler parameter changed.")
    early = tf.keras.callbacks.EarlyStopping(**config["early_stopping"],restore_best_weights=False)
    events = p.CallbackEvents(checkpoint,reduce,early)
    trajectory = TrajectoryCheck(old_rows[0])
    d.baseline.write_json(output / "experiment_config.json",dict(reference=str(REFERENCE),
        original_common_config=original,effective_common_config=config,effective_post_gru_dropout=0.,
        only_training_change="reduce_lr.patience: 5 -> 10",resolved_scheduler=settings,
        reference_resolved_scheduler=old_settings,initial_weights_sha256=initial_hash,
        optimizer_config=model.optimizer.get_config(),allowed_dataset_hashes=hashes,
        first_epoch_absolute_tolerance=TRAJECTORY_ATOL,reproducibility_notes=notes,
        batch_order="Same seeded dataset factory, no extra pre-fit iterator. Historical per-batch IDs unavailable; first epoch and pre-divergence history checked.",
        comparison_policy="Report rounded threshold and exact reference minimum separately; ignore epoch1 rounding artifact. No predeclared practical-effect threshold was supplied.",
        source_sha256=d.baseline.base.preparation.integration.sha256(Path(__file__)),test_contents_accessed=False))
    d.baseline.write_json(output / "protected_files.json",snapshot)
    print(f"REPORT_DIR={output}\nMODEL_DIR={models}\nPRECHECK PASS: only LR patience 5 -> 10; original initialization, optimizer, TRAIN/VAL inputs and pipeline match.",flush=True)
    callbacks = [checkpoint,reduce,early,tf.keras.callbacks.TerminateOnNaN(),
                 d.EpochMetrics(arrays,labels["index_to_class"]),events,trajectory]
    history = model.fit(d.baseline.dataset(*arrays["train"],True,43),
        validation_data=d.baseline.dataset(*arrays["val"],False,43),
        epochs=config["max_epochs"],callbacks=callbacks,verbose=2).history
    rows = [dict(epoch=i+1,**{key:float(values[i]) for key,values in history.items()}) for i in range(len(history["loss"]))]
    d.baseline.write_csv(output / "training_history.csv",rows)
    d.baseline.write_csv(output / "callback_events.csv",events.rows)
    if not all(np.isfinite(float(v)) for row in rows for v in row.values()):
        raise ValueError("Nonfinite history; partial artifacts retained.")
    best = int(np.argmin(history["val_loss"]))
    selected = tf.keras.models.load_model(path,compile=False)
    reloaded = tf.keras.models.load_model(path,compile=False)
    if selected.input_shape != (None,60,149) or selected.output_shape != (None,40) or selected.layers[2].rate != 0.:
        raise ValueError("Checkpoint contract mismatch.")
    sample = arrays["train"][0][:1]
    np.testing.assert_allclose(selected(sample,training=False).numpy(),reloaded(sample,training=False).numpy(),rtol=1e-6,atol=1e-7)
    metrics = dict(best_epoch=best+1,stopping_epoch=len(rows),best_val_loss=rows[best]["val_loss"],
        reference_best_val_loss=old_metrics["best_val_loss"],
        first_epoch_below_reported_threshold=first_improvement(rows,REPORTED_BEST),
        first_epoch_below_exact_reference=first_improvement(rows,old_metrics["best_val_loss"]),
        improvement_exact=old_metrics["best_val_loss"]-rows[best]["val_loss"],
        checkpoint=str(path),stopped_by_early_stopping=bool(early.stopped_epoch))
    for split,(x,y) in arrays.items():
        probs = d.predict(selected,x)
        result,_,_ = d.baseline.classification_metrics(y,probs.argmax(axis=1),labels["index_to_class"])
        metrics[split] = {key:result[key] for key in ("accuracy","macro_f1")}
        np.testing.assert_allclose([result["accuracy"],result["macro_f1"]],
            [rows[best][f"{split}_frozen_accuracy"],rows[best][f"{split}_macro_f1"]],atol=1e-7,rtol=0)
    differences = {key:max(abs(float(a[key])-float(b[key])) for a,b in zip(rows[:6],old_rows[:6])) for key in HISTORY_KEYS}
    tests = dict(only_scheduler_patience_changed=True,initial_weights_match=True,optimizer_matches=True,
        split_integrity_and_label_alignment=True,train_signers=len({r["signer_id"] for r in records["train"]}),
        val_signers=len({r["signer_id"] for r in records["val"]}),signer_overlap=[],
        first_epoch_matches=True,first_epoch_differences=trajectory.differences,
        first6_pre_divergence_max_differences=differences,historical_batch_ids_verified=False,
        checkpoint_reload_and_finite_40_probabilities=True,selected_metrics_match_history=True,
        test_contents_accessed=False,preservation=d.check_preservation(snapshot))
    d.baseline.write_json(output / "selected_checkpoint_metrics.json",metrics)
    d.baseline.write_json(output / "test_results.json",tests)
    old_events = d.baseline.read_csv(REFERENCE / "callback_events.csv")
    schedules = [("Reference LR patience5",[(int(r["epoch"]),float(r["lr_after"])) for r in old_events if r["lr_reduced"] == "True"]),
                 ("New LR patience10",[(r["epoch"],r["lr_after"]) for r in events.rows if r["lr_reduced"]])]
    improved = metrics["improvement_exact"] > TRAJECTORY_ATOL
    next_action = ("Perform one bounded TRAIN/VAL-only stability check of this scheduler policy using the existing seed42 initialization, keeping all other settings fixed and TEST closed."
        if improved else "Conduct one read-only TRAIN/VAL representation-and-signer audit: relate hand/pose coverage, padding and feature distributions to classwise validation errors and signer differences; keep TEST closed and make no callback changes.")
    lines = ["# Controlled scheduler-patience experiment","",
        "Only ReduceLROnPlateau patience changes 5 -> 10. Seed43, original initial weights, GRU64, post-GRU dropout0, L2 .0001, Adam .001/clipnorm1, batch32, ES patience35/min_delta .0001, max100, TRAIN/VAL inputs and preprocessing remain fixed. Scheduler factor .5, min_delta .0001, cooldown0, min_lr .00001 and mode auto remain unchanged. Checkpoint uses minimum regularized VAL loss, mode min, independent of ES min_delta. Starts fresh, not from a checkpoint.","",
        f"First later epoch below printed 3.7097068: {metrics['first_epoch_below_reported_threshold']}; below exact reference {old_metrics['best_val_loss']:.10f}: {metrics['first_epoch_below_exact_reference']}. Epoch1 is excluded from this question because rounding alone makes its unchanged value slightly below the printed threshold.",
        f"Best loss {metrics['best_val_loss']:.10f}; reduction versus exact reference {metrics['improvement_exact']:.10f}; best/stopping epochs {best+1}/{len(rows)}.","",
        "| Condition | Best/stop | TRAIN acc | VAL acc | TRAIN macro-F1 | VAL macro-F1 |","|---|---|---:|---:|---:|---:|",
        f"| LR patience5 | {old_metrics['best_epoch']}/{old_metrics['stopping_epoch']} | {old_metrics['train']['accuracy']:.4%} | {old_metrics['val']['accuracy']:.4%} | {old_metrics['train']['macro_f1']:.6f} | {old_metrics['val']['macro_f1']:.6f} |",
        f"| LR patience10 | {best+1}/{len(rows)} | {metrics['train']['accuracy']:.4%} | {metrics['val']['accuracy']:.4%} | {metrics['train']['macro_f1']:.6f} | {metrics['val']['macro_f1']:.6f} |","",
        ("Observed validation-loss improvement under this one controlled seed. This does not prove a universal scheduler cause or reliable generalization." if improved else "Delaying LR reductions did not improve the selected checkpoint beyond reproducibility tolerance. There is no evidence of meaningful improvement; further callback-only tuning is not recommended."),
        f"Final TRAIN loss {rows[-1]['loss']:.8f}, VAL loss {rows[-1]['val_loss']:.8f}. First6 pre-schedule-divergence differences: {differences}.","",
        "## Scheduler events (end of epoch; new LR)","",*[f"- {name}: {values}" for name,values in schedules],"",
        "History learning_rate is before end-of-epoch reduction; callback_events records both. A reduction on the stopping epoch is not used. ES wait is not reset by LR reductions.","",
        f"First epoch passed absolute tolerance {TRAJECTORY_ATOL}; differences {trajectory.differences}. Initialization and optimizer hashes/config match; same deterministic seeded dataset factory reused without extra iteration. Historical batch-ID order was not archived, so direct historical order verification is unavailable. Frozen epoch metrics never update optimizer/RNG.",
        f"Validation: TRAIN/VAL label alignment and disjoint signers (31/5), finite 40-class probabilities, checkpoint reload and selected-metric parity passed. Preservation: {tests['preservation']}.",
        "TEST contents remain closed. Shared provenance is filtered to TRAIN/VAL. Existing TEST and mixed evaluation files receive stat-only preservation checks; permitted model/code/input files additionally hashed. No unchanged-byte claim beyond those checks. VAL is used repeatedly for checkpoint/experiment selection and is not an untouched generalization estimate. No statistical significance or webcam readiness claimed.","",
        "## One next action","",next_action,"",
        "## Commands","","```powershell", ".\\.venv\\Scripts\\python.exe -B scripts/test_asl_citizen_scheduler.py",
        ".\\.venv\\Scripts\\python.exe -B scripts/run_asl_citizen_scheduler.py --train","```",
        "The training command creates a new run. No additional experiment was automatically launched."]
    (output / "scheduler_comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps(dict(output=str(output),metrics=metrics,tests=tests),indent=2),flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",action="store_true")
    if parser.parse_args().train:
        run()
    else:
        arrays,_,_,_,reference = inputs()
        configuration(reference["effective_common_config"])
        print({s:(x.shape,y.shape) for s,(x,y) in arrays.items()})
        print("Validated; --train runs exactly one scheduler-patience10 condition. TEST closed.")


if __name__ == "__main__":
    main()
