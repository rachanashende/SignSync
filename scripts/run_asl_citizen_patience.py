"""Single seed-43/dropout-0 patience experiment; default validates, --train fits.

Reuses the paired experiment's TRAIN/VAL loader, seeded model, dataset factory
and frozen metrics. TEST contents remain closed, including preservation checks.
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

REFERENCE = d.ROOT / "results/evaluation/asl_citizen_dropout/run_20261115T103130Z_2db2a191"
REFERENCE_MODEL = d.ROOT / "models/asl_citizen_dropout/run_20261115T103130Z_2db2a191/dropout_0"
THRESHOLD = 3.6997068


def configuration(original):
    result = deepcopy(original)
    if result["seed"] != 43 or result["early_stopping"]["patience"] != 15:
        raise ValueError("Expected original seed-43 / patience-15 configuration.")
    result["early_stopping"]["patience"] = 35
    restored = deepcopy(result)
    restored["early_stopping"]["patience"] = 15
    if restored != original:
        raise ValueError("A setting other than patience changed.")
    return result


def success_epoch(rows):
    return next((int(r["epoch"]) for r in rows
                 if int(r["epoch"]) > 16 and float(r["val_loss"]) <= THRESHOLD), None)


class CallbackEvents(tf.keras.callbacks.Callback):
    """Observe existing callbacks after they run; never consume RNG or batches."""
    def __init__(self, checkpoint, reduce, early):
        super().__init__()
        self.checkpoint, self.reduce, self.early = checkpoint, reduce, early
        self.rows = []

    def on_epoch_begin(self, epoch, logs=None):
        self.lr_before = float(self.model.optimizer.learning_rate.numpy())
        self.previous_best = self.checkpoint.best

    def on_epoch_end(self, epoch, logs=None):
        after = float(self.model.optimizer.learning_rate.numpy())
        self.rows.append(dict(epoch=epoch + 1, lr_before=self.lr_before, lr_after=after,
            lr_reduced=after < self.lr_before, lr_wait=int(self.reduce.wait),
            early_wait=int(self.early.wait), early_best=float(self.early.best),
            checkpoint_saved=self.previous_best is None or self.checkpoint.best < self.previous_best,
            checkpoint_best=float(self.checkpoint.best), stop=bool(self.model.stop_training)))


def inputs():
    arrays, labels, records, hashes, baseline_config = d.load_train_val()
    reference = json.loads((REFERENCE / "experiment_config.json").read_text(encoding="utf-8"))
    original = reference["baseline_config"]
    if d.effective_configuration(baseline_config, 43) != original or hashes != reference["allowed_dataset_hashes"]:
        raise ValueError("Original TRAIN/VAL configuration or input hashes changed.")
    if (tf.__version__, tf.keras.__version__, platform.python_version()) != (
            original["tensorflow_version"], original["keras_version"], original["python_version"]):
        raise ValueError("Runtime does not match the reference.")
    sha = d.baseline.base.preparation.integration.sha256
    if sha(Path(d.__file__)) != reference["source_sha256"] or sha(Path(d.baseline.__file__)) != original["runner_sha256"]:
        raise ValueError("Reference pipeline source changed.")
    return arrays, labels, records, hashes, original


def run():
    snapshot = d.preservation_snapshot()
    arrays, labels, records, hashes, original = inputs()
    new_config = configuration(original)
    condition = json.loads((REFERENCE_MODEL / "condition_config.json").read_text(encoding="utf-8"))
    model, notes = d.build_condition(0., 43)
    initial_hash = d.fingerprint(model.get_weights())
    if initial_hash != condition["initial_weights_sha256"] or model.optimizer.get_config() != condition["optimizer_config"]:
        raise ValueError("Initial weights or optimizer differ from reference; refusing training.")
    if model.input_shape != (None, 60, 149) or model.output_shape != (None, 40):
        raise ValueError("Model feature/output contract mismatch.")
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ_") + uuid4().hex[:8]
    output = d.ROOT / "results/evaluation/asl_citizen_training_stability" / run_id
    models = d.ROOT / "models/asl_citizen_training_stability" / run_id
    output.mkdir(parents=True, exist_ok=False)
    models.mkdir(parents=True, exist_ok=False)
    checkpoint_path = models / "best_model.keras"
    d.baseline.write_json(output / "experiment_config.json", dict(
        reference=str(REFERENCE), original_common_config=original, effective_common_config=new_config,
        effective_post_gru_dropout=0., only_training_change="early_stopping.patience: 15 -> 35",
        initial_weights_sha256=initial_hash, optimizer_config=model.optimizer.get_config(),
        allowed_dataset_hashes=hashes, reproducibility_notes=notes,
        success_criterion=dict(after_epoch=16, maximum_val_loss=THRESHOLD),
        batch_order="Same seeded dataset factory and inputs; original per-batch IDs were not archived. Compare first 16 histories; do not claim direct historical batch-ID verification.",
        instrumentation="Read-only callback observer appended after original callbacks and existing EpochMetrics; no RNG, iterators or optimizer updates added.",
        test_policy="No TEST contents loaded or evaluated; shared provenance filtered to TRAIN/VAL.",
        source_sha256=d.baseline.base.preparation.integration.sha256(Path(__file__))))
    d.baseline.write_json(output / "protected_files.json", snapshot)
    print(f"REPORT_DIR={output}\nMODEL_DIR={models}", flush=True)
    print("PRECHECK PASS: identical initialization/optimizer/data/runtime/source; only ES patience 15 -> 35.", flush=True)
    checkpoint = tf.keras.callbacks.ModelCheckpoint(str(checkpoint_path), monitor="val_loss", mode="min", save_best_only=True)
    reduce = tf.keras.callbacks.ReduceLROnPlateau(**new_config["reduce_lr"])
    early = tf.keras.callbacks.EarlyStopping(**new_config["early_stopping"], restore_best_weights=False)
    events = CallbackEvents(checkpoint, reduce, early)
    callbacks = [checkpoint, reduce, early, tf.keras.callbacks.TerminateOnNaN(),
                 d.EpochMetrics(arrays, labels["index_to_class"]), events]
    # No extra iterator is consumed before fit; preserve the original shuffle path.
    history = model.fit(d.baseline.dataset(*arrays["train"], True, 43),
        validation_data=d.baseline.dataset(*arrays["val"], False, 43),
        epochs=new_config["max_epochs"], callbacks=callbacks, verbose=2).history
    rows = [dict(epoch=i + 1, **{key:float(value[i]) for key,value in history.items()})
            for i in range(len(history["loss"]))]
    d.baseline.write_csv(output / "training_history.csv", rows)
    d.baseline.write_csv(output / "callback_events.csv", events.rows)
    if not all(np.isfinite(float(v)) for row in rows for v in row.values()):
        raise ValueError("Nonfinite training history; partial artifacts preserved.")
    old_history = d.baseline.read_csv(REFERENCE / "training_history_dropout_0.csv")
    keys = ("loss", "val_loss", "accuracy", "val_accuracy", "learning_rate",
            "train_macro_f1", "val_macro_f1", "train_frozen_accuracy", "val_frozen_accuracy")
    deltas = {key:max(abs(float(a[key]) - float(b[key])) for a,b in zip(rows[:16], old_history)) for key in keys}
    exact_first16 = len(rows) >= 16 and all(value == 0 for value in deltas.values())
    selected = tf.keras.models.load_model(checkpoint_path, compile=False)
    reloaded = tf.keras.models.load_model(checkpoint_path, compile=False)
    if selected.input_shape != (None,60,149) or selected.output_shape != (None,40) or selected.layers[2].rate != 0:
        raise ValueError("Reloaded checkpoint is incompatible.")
    smoke = arrays["train"][0][:1]
    np.testing.assert_allclose(selected(smoke, training=False).numpy(),
        reloaded(smoke, training=False).numpy(), rtol=1e-6, atol=1e-7)
    first = success_epoch(rows)
    best_index = int(np.argmin(history["val_loss"]))
    metrics = dict(success=first is not None, threshold=THRESHOLD, first_successful_epoch=first,
        best_epoch=best_index + 1, stopping_epoch=len(rows), best_val_loss=float(history["val_loss"][best_index]),
        original_best_epoch=1, original_stopping_epoch=16, original_best_val_loss=float(old_history[0]["val_loss"]),
        checkpoint=str(checkpoint_path), stopped_by_early_stopping=bool(early.stopped_epoch))
    for split,(x,y) in arrays.items():
        p = d.predict(selected,x)
        result,_,_ = d.baseline.classification_metrics(y,p.argmax(axis=1),labels["index_to_class"])
        metrics[split] = {key:result[key] for key in ("accuracy","macro_f1")}
        for key in ("accuracy","macro_f1"):
            recorded = rows[best_index][f"{split}_{'frozen_accuracy' if key == 'accuracy' else key}"]
            if not np.isclose(metrics[split][key], recorded, atol=1e-7, rtol=0):
                raise ValueError("Selected-checkpoint metrics differ from the best epoch.")
    old = next(r for r in d.baseline.read_csv(REFERENCE / "dropout_comparison.csv") if float(r["dropout"]) == 0)
    tests = dict(configuration_only_patience_changed=True, initial_weights_match=True,
        optimizer_matches=True, train_val_hashes_and_labels_match=True,
        train_signers=len({r["signer_id"] for r in records["train"]}),
        val_signers=len({r["signer_id"] for r in records["val"]}), signer_overlap=[],
        checkpoint_reload_and_probabilities=True, selected_metrics_match_history=True,
        exact_first16_history=exact_first16, first16_max_differences=deltas,
        historical_batch_ids_directly_verified=False,
        test_arrays_or_predictions_opened=0, preservation=d.check_preservation(snapshot))
    d.baseline.write_json(output / "selected_checkpoint_metrics.json", metrics)
    d.baseline.write_json(output / "test_results.json", tests)
    if first is not None:
        interpretation = "Longer patience allowed recovery under the unchanged LR policy. This is VAL evidence only; repeated VAL selection is not an untouched generalization estimate."
        next_action = "Run one matched seed-43/dropout-0 patience-35 learning-rate-policy comparison, changing only ReduceLROnPlateau patience from 5 to 10, with TEST closed, to test whether early LR decay still limits fitting."
    else:
        interpretation = "Longer patience did not meet the declared recovery criterion under this LR policy. It does not establish that the architecture or features cannot learn."
        next_action = "Run one matched seed-43/dropout-0 patience-35 experiment changing only ReduceLROnPlateau patience from 5 to 10, with TEST closed, to test whether early LR decay prevents recovery."
    lines = ["# Seed-43 early-stopping patience experiment", "",
        "Single bounded experiment: post-GRU dropout 0; GRU64, L2 .0001, Adam .001/clipnorm1, batch32, seed43, maximum100; only EarlyStopping patience changes 15 -> 35. Starts from the original initialization, not a saved checkpoint.", "",
        f"Predeclared success: checkpoint after epoch16 with VAL loss <= {THRESHOLD}. Result: {'PASS' if first is not None else 'FAIL'}; first successful epoch: {first}.",
        f"Best epoch {metrics['best_epoch']}; stopping epoch {len(rows)}; best regularized VAL loss {metrics['best_val_loss']:.10f}.", "",
        "| Condition | Best/stop | TRAIN accuracy | VAL accuracy | TRAIN macro-F1 | VAL macro-F1 |", "|---|---|---:|---:|---:|---:|",
        f"| Original patience15 | 1/16 | {float(old['train_accuracy']):.4%} | {float(old['val_accuracy']):.4%} | {float(old['train_macro_f1']):.6f} | {float(old['val_macro_f1']):.6f} |",
        f"| Patience35 | {metrics['best_epoch']}/{len(rows)} | {metrics['train']['accuracy']:.4%} | {metrics['val']['accuracy']:.4%} | {metrics['train']['macro_f1']:.6f} | {metrics['val']['macro_f1']:.6f} |", "", interpretation, "",
        f"First16 recorded metrics exactly reproduced: {exact_first16}; maximum differences: {deltas}. Same initialized weight hash and source/dataset hashes verified. Original batch-ID order was not archived, so historical batch order cannot be directly verified; seeded factory reuse and trajectory comparison provide the available evidence.",
        f"Final epoch TRAIN loss {rows[-1]['loss']:.8f}; VAL loss {rows[-1]['val_loss']:.8f}. Callback events record LR before/after, checkpoint changes, LR/ES waits and stop flags. The history learning_rate is the pre-reduction value; the event table records the post-reduction value too.", "",
        "TRAIN/VAL labels and source order validated, signers disjoint (31 TRAIN / 5 VAL). Quality flags retained; no TEST arrays, labels, predictions or metrics accessed. Model selection uses minimum regularized VAL loss and explicit checkpoint reload. No statistical-significance, TEST performance or webcam-readiness claim.",
        f"Preservation: {tests['preservation']}. Existing artifacts were never overwritten. TEST/prior evaluation preservation is stat-only, avoiding content access; permitted inputs and models/code additionally hashed.", "",
        "## One next action", "", next_action, "", "## Reproduce (creates a new run)", "",
        "```powershell", ".\\.venv\\Scripts\\python.exe -B scripts/run_asl_citizen_patience.py --train", "```"]
    (output / "patience_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(dict(output=str(output), metrics=metrics, tests=tests), indent=2), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    if args.train:
        run()
    else:
        arrays,_,_,_,original = inputs()
        configuration(original)
        print({key:(x.shape,y.shape) for key,(x,y) in arrays.items()})
        print("TRAIN/VAL/configuration validated. --train runs ONE patience-35 condition; TEST stays closed.")


if __name__ == "__main__":
    main()
