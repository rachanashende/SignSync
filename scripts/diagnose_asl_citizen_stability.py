"""Read-only stability audit. Never fit, load a checkpoint, or open TEST data.

Replay recorded losses through installed callbacks attached to a non-neural
recording object. Its save() method records an epoch only; no model is exported.
Write diagnostics into a fresh versioned directory; preserve earlier artifacts.
"""

from copy import deepcopy
import inspect
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import tensorflow as tf

import compare_asl_citizen_dropout as experiment

ROOT=experiment.ROOT
RUNS={42:ROOT/"results/evaluation/asl_citizen_dropout/run_20261115T084411Z_2541026b",
      43:ROOT/"results/evaluation/asl_citizen_dropout/run_20261115T103130Z_2db2a191"}


class RecordingTarget:
    """Callback interface only: no network, weights, batches or gradient updates."""
    def __init__(self):
        self.optimizer=tf.keras.optimizers.Adam(learning_rate=.001,clipnorm=1.)
        self.stop_training=False
        self.built=True
        self.metrics=[]
        self.epoch=0
        self.saved_epochs=[]

    def save(self,*args,**kwargs):
        self.saved_epochs.append(self.epoch)

    def set_weights(self,*args,**kwargs):
        raise AssertionError("restore_best_weights=False must not restore weights.")


def replay(history,early_config,reduce_config):
    target=RecordingTarget()
    trace=[]
    with TemporaryDirectory() as temporary:
        checkpoint=tf.keras.callbacks.ModelCheckpoint(str(Path(temporary)/"record_only.keras"),
            monitor="val_loss",mode="min",save_best_only=True)
        reduce=tf.keras.callbacks.ReduceLROnPlateau(**reduce_config)
        early=tf.keras.callbacks.EarlyStopping(**early_config,restore_best_weights=False)
        callbacks=[checkpoint,reduce,early]
        for callback in callbacks:
            callback.set_model(target)
            callback.on_train_begin({})
        for i,row in enumerate(history):
            target.epoch=i+1
            logs={k:float(v) for k,v in row.items() if k!="epoch"}
            before=float(target.optimizer.learning_rate.numpy())
            for callback in callbacks:
                callback.on_epoch_end(i,logs)
            after=float(target.optimizer.learning_rate.numpy())
            trace.append(dict(epoch=i+1,lr_before=before,lr_after=after,lr_reduced=after<before,
                lr_wait=int(reduce.wait),early_wait=int(early.wait),early_best=float(early.best),
                checkpoint_best=float(checkpoint.best),checkpoint_epoch=target.saved_epochs[-1],
                stop=bool(target.stop_training)))
            if target.stop_training:
                break
        early.on_train_end({})
    assert int(target.optimizer.iterations.numpy())==0
    return dict(trace=trace,saved_epochs=target.saved_epochs,stop_epoch=trace[-1]["epoch"] if target.stop_training else None,
        early_best_epoch=int(early.best_epoch)+1,checkpoint_best_epoch=target.saved_epochs[-1],
        optimizer_updates=0,neural_models_created=0,weight_files_exported=0)


def synthetic_checks():
    early=dict(monitor="val_loss",patience=2,min_delta=.0001)
    reduce=dict(monitor="val_loss",factor=.5,patience=1,min_delta=.0001,min_lr=.00001)
    def rows(values):
        return [dict(epoch=i+1,loss=value,val_loss=value,accuracy=0.,val_accuracy=0.) for i,value in enumerate(values)]
    worsening=replay(rows([1.,1.1,1.2]),early,reduce)
    assert worsening["stop_epoch"]==3 and worsening["checkpoint_best_epoch"]==1
    assert worsening["trace"][1]["lr_after"]<worsening["trace"][1]["lr_before"]
    improving=replay(rows([1.,.9,.8]),early,reduce)
    assert improving["stop_epoch"] is None and improving["checkpoint_best_epoch"]==3
    marginal=replay(rows([1.,.99995,.99994]),early,reduce)
    assert marginal["stop_epoch"]==3 and marginal["early_best_epoch"]==1 and marginal["checkpoint_best_epoch"]==3
    return ["min-direction/off-by-one on worsening losses", "improvements reset patience and checkpoint", "checkpoint strict minimum versus EarlyStopping min_delta"]


def cached_prediction_audit(folder,rate,names):
    rows=[r for r in experiment.baseline.read_csv(folder/"train_val_predictions.csv") if float(r["dropout"])==rate]
    result={}
    for split,count in (("train",578),("val",154)):
        selected=[r for r in rows if r["split"]==split]
        assert len(selected)==count
        p=np.asarray([[float(r[f"probability_{j}"]) for j in range(40)] for r in selected])
        experiment.baseline.validate_probabilities(p,count)
        y=np.asarray([int(r["true_index"]) for r in selected])
        chosen=p.argmax(axis=1)
        frequencies=np.bincount(chosen,minlength=40)
        top=int(frequencies.argmax())
        stats,_,_=experiment.baseline.classification_metrics(y,chosen,names)
        result[split]=dict(**stats,predicted_classes=int((frequencies>0).sum()),
            dominant_class=names[top],dominant_count=int(frequencies[top]),dominant_fraction=float(frequencies[top]/count),
            mean_top_probability=float(p.max(axis=1).mean()),max_top_probability=float(p.max()),
            mean_entropy=float(-(p*np.log(np.clip(p,1e-12,1))).sum(axis=1).mean()),
            crossentropy=float(-np.log(np.clip(p[np.arange(count),y],1e-7,1)).mean()))
    return result


def source_reference(function):
    return f"{inspect.getsourcefile(function)}:{inspect.getsourcelines(function)[1]} ({function.__qualname__})"


def main():
    snapshot=experiment.preservation_snapshot()
    configs={seed:json.loads((folder/"experiment_config.json").read_text(encoding="utf-8")) for seed,folder in RUNS.items()}
    a=deepcopy(configs[42]["baseline_config"]); b=deepcopy(configs[43]["baseline_config"])
    assert a.pop("seed")==42 and b.pop("seed")==43 and a==b
    assert configs[42]["allowed_dataset_hashes"]==configs[43]["allowed_dataset_hashes"]
    assert tf.__version__==a["tensorflow_version"] and tf.keras.__version__==a["keras_version"]
    labels=json.loads((experiment.baseline.DATA/"labels.json").read_text(encoding="utf-8"))
    experiment.baseline.validate_labels(labels)
    preprocessing=json.loads((experiment.baseline.DATA/"preprocessing_config.json").read_text(encoding="utf-8"))
    assert preprocessing["normalization"]=="identity" and preprocessing["shape"]==[60,149]
    for filename,digest in configs[42]["allowed_dataset_hashes"].items():
        assert experiment.baseline.base.preparation.integration.sha256(experiment.baseline.DATA/filename)==digest
    quality=[r for r in experiment.baseline.read_csv(experiment.baseline.DATA/"quality_report.csv") if r["split"] in ("train","val")]
    quality_stats={}
    for split in ("train","val"):
        rows=[r for r in quality if r["split"]==split]
        frames=sum(int(r["frame_count"]) for r in rows)
        quality_stats[split]=dict(clips=len(rows),signers=len({r["signer_id"] for r in rows}),
            hand_coverage_frame_weighted=sum(float(r["either_hand_all_frames_rate"])*int(r["frame_count"]) for r in rows)/frames,
            padding_clips=sum(int(r["padding_frames"])>0 for r in rows),
            severe_padding_clips=sum(int(r["padding_frames"])>30 for r in rows),
            flagged=sum(r["quality_flagged"]=="True" for r in rows))
    synthetic=synthetic_checks()
    audits=[]
    combined=[]
    initial_hashes={}
    optimizer_configs=[]
    for seed,folder in RUNS.items():
        selected={float(r["dropout"]):r for r in experiment.baseline.read_csv(folder/"dropout_comparison.csv")}
        control=json.loads((folder/"control_validation.json").read_text(encoding="utf-8"))
        initial_hashes[seed]=control["initial_weight_hashes"]
        assert initial_hashes[seed]["0"]==initial_hashes[seed]["025"]
        for rate,tag in ((0.,"0"),(.25,"025")):
            history=experiment.baseline.read_csv(folder/f"training_history_dropout_{tag}.csv")
            assert [int(r["epoch"]) for r in history]==list(range(1,len(history)+1))
            assert all(np.isfinite(float(v)) for r in history for k,v in r.items() if k!="epoch")
            recorded=selected[rate]
            replayed=replay(history,a["early_stopping"],a["reduce_lr"])
            best=int(np.argmin([float(r["val_loss"]) for r in history]))+1
            assert best==int(recorded["best_epoch"])==replayed["checkpoint_best_epoch"]
            assert len(history)==int(recorded["stopping_epoch"])==replayed["stop_epoch"]
            for row,event in zip(history,replayed["trace"]):
                assert abs(float(row["learning_rate"])-event["lr_before"])<1e-10
                combined.append(dict(seed=seed,dropout=rate,**{k:(int(v) if k=="epoch" else float(v)) for k,v in row.items()},
                    first_16_epochs=int(row["epoch"])<=16,**{k:v for k,v in event.items() if k!="epoch"}))
            condition=json.loads((Path(recorded["checkpoint"]).parent/"condition_config.json").read_text(encoding="utf-8"))
            optimizer_configs.append(condition["optimizer_config"])
            cached=cached_prediction_audit(folder,rate,labels["index_to_class"])
            best_row=history[best-1]
            for split in ("train","val"):
                assert abs(cached[split]["accuracy"]-float(best_row[split+"_frozen_accuracy"]))<1e-6
                assert abs(cached[split]["macro_f1"]-float(best_row[split+"_macro_f1"]))<1e-6
            later_min=min(float(r["val_loss"]) for r in history[1:])
            first,last=history[0],history[-1]
            at16=history[15]
            audits.append(dict(seed=seed,dropout=rate,epochs=len(history),best_epoch=best,
                first_train_loss=float(first["loss"]),epoch16_train_loss=float(at16["loss"]),last_train_loss=float(last["loss"]),
                first_val_loss=float(first["val_loss"]),epoch16_val_loss=float(at16["val_loss"]),last_val_loss=float(last["val_loss"]),
                minimum_later_val_loss=later_min,first16_train_accuracy=[float(first["accuracy"]),float(at16["accuracy"])],
                first16_val_accuracy=[float(first["val_accuracy"]),float(at16["val_accuracy"])],
                lr_events=[r for r in replayed["trace"] if r["lr_reduced"]],
                early_best_epoch=replayed["early_best_epoch"],saved_epochs=replayed["saved_epochs"],cached_selected_predictions=cached))
    assert initial_hashes[42]["0"]!=initial_hashes[43]["0"]
    assert all(c==optimizer_configs[0] for c in optimizer_configs)
    output=ROOT/"results/evaluation/asl_citizen_training_stability"/(datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ_")+uuid4().hex[:8])
    output.mkdir(parents=True,exist_ok=False)
    experiment.baseline.write_csv(output/"epoch_comparison.csv",combined)
    preservation=experiment.check_preservation(snapshot)
    source_refs=[source_reference(f) for f in (tf.keras.callbacks.EarlyStopping.on_epoch_end,
        tf.keras.callbacks.EarlyStopping.on_train_end,tf.keras.callbacks.EarlyStopping._set_monitor_op,
        tf.keras.callbacks.ReduceLROnPlateau.on_epoch_end,tf.keras.callbacks.ModelCheckpoint._should_save_model,
        experiment.EpochMetrics.on_epoch_end,experiment.baseline.dataset)]
    experiment.baseline.write_json(output/"diagnostic_tests.json",dict(synthetic_callback_checks_passed=synthetic,
        recorded_history_replays_passed=4,epochs_replayed=len(combined),selected_checkpoint_metric_checks_passed=4,
        all_histories_finite=True,initial_hashes=initial_hashes,optimizer_configs_identical=True,
        configs_identical_except_seed=True,data_hashes_identical=True,keras_version=tf.keras.__version__,
        tensorflow_version=tf.__version__,source_references=source_refs,audits=audits,quality_metadata=quality_stats,
        preservation=preservation,neural_models_created=0,optimizer_updates=0,weight_files_exported=0,
        arrays_deserialized=0,test_contents_opened=0,training_performed=False,verified_implementation_bugs=[]))
    write_reports(output,audits,source_refs,quality_stats,preservation)
    print(json.dumps(dict(output=str(output),histories=audits,preservation=preservation),indent=2))


def write_reports(output,audits,source_refs,quality_stats,preservation):
    lines=["# ASL Citizen training stability: read-only diagnosis","",
        "Four existing TRAIN/VAL histories and cached selected-checkpoint probabilities were inspected. No model was trained, rebuilt, loaded for inference or exported; no new seed was run. TEST arrays, targets, predictions and mixed TEST evaluation files stayed closed.","",
        "## Recorded trajectories","", "| Seed | Dropout | TRAIN loss epoch 1 -> 16 | VAL loss epoch 1 -> 16 | Best / stop epoch |",
        "|---:|---:|---|---|---|"]
    for r in audits:
        lines.append(f"| {r['seed']} | {r['dropout']:.2f} | {r['first_train_loss']:.8f} -> {r['epoch16_train_loss']:.8f} | {r['first_val_loss']:.8f} -> {r['epoch16_val_loss']:.8f} | {r['best_epoch']} / {r['epochs']} |")
    lines += ["","epoch_comparison.csv includes every recorded epoch (171 rows), the original loss/accuracy/frozen metrics, and actual installed-callback replay counters/LR before and after each epoch. TRAIN loss/accuracy in history are minibatch/dropout metrics; frozen end-of-epoch TRAIN accuracy/F1 are separate columns. Comparisons must not confuse these measurements.","",
        "## Why seed 43 selected epoch 1","",
        "ModelCheckpoint minimizes scalar val_loss. For BOTH seed-43 runs, every later recorded validation loss is greater than the first value. Epoch 1 is the strict global minimum, not an indexing mistake and not merely a later improvement ignored by min_delta."]
    for r in audits:
        if r["seed"]==43:
            lines.append(f"Dropout {r['dropout']:.2f}: epoch-1 val_loss {r['first_val_loss']:.12f}; best later val_loss {r['minimum_later_val_loss']:.12f}, which is {r['minimum_later_val_loss']-r['first_val_loss']:+.12f} worse. Epoch-16 val_loss {r['epoch16_val_loss']:.12f}. TRAIN loss still fell by {r['first_train_loss']-r['epoch16_train_loss']:.8f}; training did not numerically stall or explode.")
    lines += ["","After the first best epoch, there were 15 successive epochs without a meaningful validation-loss improvement. EarlyStopping patience=15 therefore stopped at the END of epoch 16 (epochs 2-16 are those 15 misses). This stopping trigger is confirmed by replaying the installed Keras callbacks, not inferred from accuracy.",
        "Validation accuracy can improve while validation cross-entropy worsens: argmax correctness and probability-sensitive loss are different objectives. Epoch selection intentionally uses loss rather than accuracy. Low selected accuracy at epoch 1 is not itself evidence of a checkpoint bug.","",
        "## LR feedback and the longer seed-42 runs","",
        "For seed 43, ReduceLROnPlateau reduces .001 -> .0005 at the END of epoch 6 (used in epoch 7), then .0005 -> .00025 at the END of epoch 11 (used in epoch 12). It also requests .00025 -> .000125 at the END of epoch 16, just before EarlyStopping stops; that last rate is never used for a training epoch. History logs the LR before the epoch-end reduction, so the changes appear in rows 7 and 12. This logging timing is expected, not a scheduler bug.",
        "Seed 42 established later lower validation minima and reset the patience counters, permitting training until 72/67. Its dropout-0 run has already reduced TRAIN loss to about 3.116 and VAL loss to about 3.283 at epoch 16; seed 43 has not found that same learning trajectory. Seed-42 dropout .25 improves substantially later in its run. The callback audit lists every reduction/reset event; the same callback rules follow different loss-dependent paths.","",
        "## Recorded numerical health and prediction concentration","",
        f"Every saved history scalar and cached probability was finite. Uniform 40-class cross-entropy is log(40)={math.log(40):.6f}; val_loss around 3.71 includes positive kernel L2 and is not an explosive magnitude. No batch gradient norms/activations were saved in these four runs; absence of a loss spike cannot rule out unrecorded transient gradient issues. Configured clipnorm is 1.0.","",
        "| Seed | Dropout | Snapshot epoch | VAL predicted classes | Dominant class/count | Mean top probability | Mean entropy | VAL CE excluding L2 |",
        "|---:|---:|---:|---:|---|---:|---:|---:|"]
    for r in audits:
        p=r["cached_selected_predictions"]["val"]
        lines.append(f"| {r['seed']} | {r['dropout']:.2f} | {r['best_epoch']} | {p['predicted_classes']} | {p['dominant_class']} / {p['dominant_count']} of 154 | {p['mean_top_probability']:.6f} | {p['mean_entropy']:.6f} | {p['crossentropy']:.6f} |")
    lines += ["","These are selected-checkpoint snapshots: epoch 1 for seed 43 versus epochs 57/52 for seed 42, not matched-time observations. Argmax concentration with low confidence and entropy near log(40) represents weak rank bias in near-uniform outputs, not proven saturated softmax/gradient collapse. Per-epoch class probabilities were not saved, so later collapse dynamics cannot be reconstructed.","",
        "## Confirmed checks versus remaining hypotheses","",
        "Confirmed: the only inter-seed configuration change is seed; input/provenance hashes, class counts, optimizer configuration, loss, normalization and callback rules match. Initial weight hashes are equal within each dropout pair and differ between seeds, as intended. Changing the global seed also changes minibatch ordering and dropout randomness; existing artifacts cannot isolate initialization from order/mask effects. No implementation bug or unintended configuration mismatch was verified.",
        "Best-supported remaining explanation: seed-dependent early optimization/validation behavior interacts with immediate validation-driven LR decay and stopping. Training is making small loss improvements, but these do not transfer to VAL in the first 16 seed-43 epochs. The callbacks then lower the LR and end the run. This explains selection/termination, but does NOT establish why this initial trajectory is poor or prove that longer training would recover.",
        "Other plausible contributors: only five VAL signers and 154 clips give a limited, signer-shifted loss signal; class/signature-specific overfitting can worsen VAL while TRAIN loss falls. Per-signer/per-class epoch losses would distinguish composition effects, but those are not saved. Gradient/activation histories and initial-weight statistics would distinguish optimizer saturation/scale mechanisms; fingerprints alone cannot do that.",
        "Representation is a fixed background risk, not an identified seed-specific cause: missing hands use zero coordinates plus explicit masks; true padding alone is all-zero. Real frames without hands still have inference/real flags and often pose, so Masking(0) retains them. Abrupt presence/zero transitions and identity-normalized coordinates (including different hand/pose z references) could affect optimization. Whole-clip resampling includes resting/non-gesture frames. These conventions are identical across runs; no feature or preprocessing change is justified by this evidence alone.",
        "TRAIN/VAL quality metadata: "+json.dumps(quality_stats)+". Group return masks are not per-point visibility guarantees. Low hand coverage alone does not identify sign boundaries or prove a label/semantic error.","",
        "## ONE targeted follow-up (not run here)","",
        "Repeat seed 43, dropout 0 only, changing EarlyStopping patience from 15 to 35. Keep GRU64, L2 .0001, Adam .001/clipnorm 1, batch 32, seed/order, ReduceLROnPlateau settings, checkpoint val_loss criterion, all samples/features and 100-epoch maximum unchanged. Use the recorded patience-15 run as control, and verify the first 16 epochs reproduce before interpreting later behavior. Do not run another seed or open TEST.",
        "Predeclare success for this narrowly scoped stopping hypothesis: a selected best epoch AFTER 16 with val_loss at least .01 below the original 3.7097067833 (<=3.6997067833). Failure: no such post-16 improvement before stopping/budget exhaustion; conclude that more patience alone under the existing LR policy is insufficient, not that the architecture cannot learn. Record VAL accuracy/F1 as secondary outcomes; even success is not proof of practical recognition or a complete stability fix.","",
        f"## Validation and preservation\n\nFour recorded-history callback replays and three synthetic callback checks passed, plus selected-checkpoint cached metric/label/probability checks. No neural model was created and optimizer iteration counters stayed zero during callback replay. {preservation['metadata_checked']} preexisting file size/mtime signatures were unchanged; {preservation['content_hashed']} allowed content hashes matched. TEST and prior mixed evaluation content were not opened. No datasets, checkpoints, prior reports or preprocessing files were modified.",
        "Research/noncommercial restrictions remain. No training, new random seeds, extraction, model export, Git operations or semantic review occurred."]
    (output/"stability_diagnostic_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    callback=["# Callback audit (installed Keras implementation)","",
        f"TensorFlow {tf.__version__}; Keras {tf.keras.__version__}. Callback replay uses a non-neural recording target and a scalar optimizer LR only. save() records an epoch in memory; it never writes a model. No fit(), gradient step, checkpoint loading or model forward pass occurs.","",
        "| Callback | Monitor / direction | Improvement / patience | Effect |","|---|---|---|---|",
        "| ModelCheckpoint | val_loss, explicit min | strict decrease, min_delta 0 | Saves best model; never stops training |",
        "| ReduceLROnPlateau | val_loss, auto infers min for loss | min_delta .0001; patience 5; factor .5; cooldown 0; min LR .00001 | Updates LR after logging the old LR; does not set stop_training |",
        "| EarlyStopping | val_loss, auto infers min for loss | min_delta .0001; patience 15; start_from_epoch 0; baseline None | Sets stop_training after 15 non-improving monitored epochs |",
        "| TerminateOnNaN | batch loss nonfinite check | no patience | No recorded nonfinite-loss trigger in these runs |","",
        "The original order is checkpoint -> LR scheduler -> early stopping -> NaN guard -> read-only epoch metrics. A same-epoch LR reduction does not reset EarlyStopping wait. The third seed-43 reduction is therefore simultaneous with stopping and receives no training time. This is consistent callback interaction, not an accidental premature-stop bug; whether that policy is appropriate is an experimental question.",
        "restore_best_weights=False is intentional: after fit, code reloads best_model.keras and evaluates that selected checkpoint, not the final in-memory model. Cached predictions match frozen history metrics at the selected epoch for all four runs. Checkpoint selection and callbacks monitor the same validation objective (sparse CE plus GRU kernel L2), although checkpoint strict improvement and early-stop min_delta differ. The synthetic marginal-improvement test verifies that distinction.",
        "All observed val_loss values are present scalar finite numbers, so missing-metric/non-scalar fallback save behavior is not activated. Custom epoch metrics add separate frozen accuracy/macro-F1 keys and check optimizer/dropout state; they do not replace val_loss or request stopping. TRAIN minibatch loss includes dropout effects; frozen TRAIN metrics do not.","",
        "## Actual callback replay events","", "| Seed | Dropout | Saved checkpoint epochs | Early best | Stop | End-of-epoch LR reductions |",
        "|---:|---:|---|---:|---:|---|"]
    for r in audits:
        events=", ".join(f"{e['epoch']}: {e['lr_before']:.8g}->{e['lr_after']:.8g}"+(" (stops; unused)" if e['stop'] else "") for e in r["lr_events"])
        callback.append(f"| {r['seed']} | {r['dropout']:.2f} | {r['saved_epochs']} | {r['early_best_epoch']} | {r['epochs']} | {events} |")
    callback += ["","## Inspected source references","",*["- "+ref for ref in source_refs],"",
        "Original training setup: scripts/compare_asl_citizen_dropout.py run()/build_condition()/EpochMetrics; scripts/train_asl_citizen_40.py build_model()/dataset(). Layer structure, optimizer and input hashes are identical except the intended dropout/seed variations. No runner or callback source was changed by this diagnostic."]
    (output/"callback_audit.md").write_text("\n".join(callback)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
