"""Paired dropout 0/.25 experiment. TRAIN/VAL only; --train explicitly fits.

Uses the baseline model, optimizer, dataset factory and callback settings.
TEST contents are never opened: preservation uses stat-only checks for those
files and prior evaluation files; allowed TRAIN/VAL/code/model files also hash.
"""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time
from uuid import uuid4

import numpy as np
import tensorflow as tf

import train_asl_citizen_40 as baseline
import sanity_check_asl_citizen_40 as sanity

ROOT = baseline.ROOT
BASELINE = ROOT / "models/asl_citizen_40/run_20261115T061848Z_bc3688ff"
SEED42_REFERENCE = ROOT / "results/evaluation/asl_citizen_dropout/run_20261115T084411Z_2541026b"
SPLITS = ("train", "val")
ALLOWED_DATA = ("X_train.npy","y_train.npy","X_val.npy","y_val.npy","labels.json",
    "sample_manifest.csv","quality_report.csv","preprocessing_config.json")


def load_train_val():
    # Never use baseline.load_data(): it opens TEST arrays and hashes TEST bytes.
    x,y,labels,train_rows = sanity.load_training()
    original = json.loads((BASELINE/"training_config.json").read_text(encoding="utf-8"))
    hashes = {name:baseline.base.preparation.integration.sha256(baseline.DATA/name) for name in ALLOWED_DATA}
    if any(hashes[name]!=original["dataset_hashes"][name] for name in ALLOWED_DATA):
        raise ValueError("TRAIN/VAL/provenance differs from original baseline.")
    xv=np.load(baseline.DATA/"X_val.npy",allow_pickle=False)
    yv=np.load(baseline.DATA/"y_val.npy",allow_pickle=False)
    if xv.shape!=(154,60,149) or xv.dtype!=np.float32 or not np.isfinite(xv).all():
        raise ValueError("Invalid VAL inputs.")
    if yv.shape!=(154,) or yv.dtype!=np.int64 or set(yv)!=set(range(40)):
        raise ValueError("Invalid VAL labels.")
    # Shared provenance CSVs are filtered immediately; no TEST rows enter analysis.
    val_rows=sorted((r for r in baseline.read_csv(baseline.DATA/"sample_manifest.csv") if r["split"]=="val"),key=lambda r:int(r["index_in_split"]))
    val_quality={r["source_video_id"]:r for r in baseline.read_csv(baseline.DATA/"quality_report.csv") if r["split"]=="val"}
    if [int(r["index_in_split"]) for r in val_rows]!=list(range(154)):
        raise ValueError("VAL source ordering mismatch.")
    for i,row in enumerate(val_rows):
        baseline.base.preparation.validate_features(xv[i])
        if (int(row["label_index"])!=int(yv[i]) or labels["class_to_index"].get(row["label"])!=int(yv[i]) or
            labels["gloss_to_label"].get(row["exact_gloss"])!=row["label"] or not row["signer_id"] or
            any(row[k]!=val_quality[row["source_video_id"]][k] for k in ("label","signer_id","split","quality_flagged"))):
            raise ValueError("VAL label/quality/source mismatch.")
    if {r["signer_id"] for r in train_rows}&{r["signer_id"] for r in val_rows}:
        raise ValueError("TRAIN/VAL signer leakage.")
    if len({r["source_video_id"] for r in train_rows+val_rows})!=732:
        raise ValueError("Duplicate TRAIN/VAL IDs.")
    if original["class_to_index"]!=labels["class_to_index"]:
        raise ValueError("Original class order changed.")
    return {"train":(x,y),"val":(xv,yv)},labels,{"train":train_rows,"val":val_rows},hashes,original


def preservation_snapshot():
    """Stat all preexisting artifacts; hash only explicitly safe file categories."""
    explicit={baseline.DATA/name for name in ALLOWED_DATA}
    explicit.update({ROOT/"PRD.md",ROOT/".gitignore",ROOT/"results/evaluation/ml_extension_contract.md"})
    files=list(explicit)
    for directory in ("dataset","models","scripts","results"):
        files.extend(p for p in (ROOT/directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    snapshot={}
    for path in set(files):
        if not path.is_file():
            continue
        relative=path.relative_to(ROOT).as_posix()
        stat=path.stat()
        entry=dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)
        if path in explicit or relative.startswith(("models/","scripts/")):
            entry["sha256"]=baseline.base.preparation.integration.sha256(path)
        snapshot[relative]=entry
    return snapshot


def check_preservation(snapshot):
    changed=[]
    for name,old in snapshot.items():
        path=ROOT/name
        if not path.is_file():
            changed.append(name)
            continue
        stat=path.stat()
        if stat.st_size!=old["bytes"] or stat.st_mtime_ns!=old["mtime_ns"]:
            changed.append(name)
        elif "sha256" in old and baseline.base.preparation.integration.sha256(path)!=old["sha256"]:
            changed.append(name)
    if changed:
        raise ValueError("Preexisting files changed: "+", ".join(changed))
    return dict(metadata_checked=len(snapshot),content_hashed=sum("sha256" in r for r in snapshot.values()),
        changed=[],test_files_and_prior_evaluation_files="stat only; no content opened")


def build_condition(rate,seed):
    if rate not in (0.,.25):
        raise ValueError("Only dropout 0.00 and 0.25 are authorized.")
    tf.keras.backend.clear_session()
    notes=baseline.base.set_reproducibility(seed)
    model=baseline.build_model()
    dropout=model.layers[2]
    if not isinstance(dropout,tf.keras.layers.Dropout) or dropout.rate!=.25 or model.layers[1].dropout!=0 or model.layers[1].recurrent_dropout!=0:
        raise ValueError("Original post-GRU dropout placement differs.")
    # Construct .25 first in BOTH arms: changing construction can change Dense RNG seeds.
    dropout.rate=rate
    return model,notes


def fingerprint(weights):
    digest=hashlib.sha256()
    for value in weights:
        digest.update(str(value.shape).encode())
        digest.update(str(value.dtype).encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def normalized_model_config(model):
    config=deepcopy(model.get_config())
    for layer in config["layers"]:
        if layer["class_name"]=="Dropout":
            layer["config"]["rate"]="CONTROLLED_VARIABLE"
    return config


def predict(model,x,forward=None):
    forward=forward or (lambda batch:model(batch,training=False))
    p=np.concatenate([forward(x[start:start+64]).numpy() for start in range(0,len(x),64)])
    baseline.validate_probabilities(p,len(x))
    return p


class EpochMetrics(tf.keras.callbacks.Callback):
    """Extra frozen-model TRAIN/VAL metrics; no fitting or stochastic layer calls."""
    def __init__(self,arrays,names):
        super().__init__()
        self.arrays,self.names=arrays,names

    def set_model(self,model):
        super().set_model(model)
        self.forward=tf.function(lambda batch:model(batch,training=False),
            input_signature=[tf.TensorSpec((None,60,149),tf.float32)])

    def on_epoch_end(self,epoch,logs=None):
        if logs is None:
            raise ValueError("Missing epoch logs.")
        before_iteration=int(self.model.optimizer.iterations.numpy())
        dropout_state=self.model.layers[2].seed_generator.state.numpy().copy()
        for split in SPLITS:
            x,y=self.arrays[split]
            p=predict(self.model,x,self.forward)
            metrics,_,_=baseline.classification_metrics(y,p.argmax(axis=1),self.names)
            logs[f"{split}_macro_f1"]=metrics["macro_f1"]
            logs[f"{split}_frozen_accuracy"]=metrics["accuracy"]
        if int(self.model.optimizer.iterations.numpy())!=before_iteration:
            raise ValueError("Epoch diagnostic unexpectedly updated optimizer.")
        np.testing.assert_array_equal(dropout_state,self.model.layers[2].seed_generator.state.numpy())


def effective_configuration(original,seed):
    if seed not in (42,43):
        raise ValueError("Only the reference seed 42 and requested replication seed 43 are authorized.")
    result=deepcopy(original)
    result["seed"]=seed
    return result


def summarize_seeds(reference,current):
    combined=[]
    differences=[]
    fields=("train_accuracy","val_accuracy","train_macro_f1","val_macro_f1")
    for seed,rows in ((42,reference),(43,current)):
        by_rate={float(row["dropout"]):row for row in rows}
        if len(rows)!=2 or set(by_rate)!={0.,.25}:
            raise ValueError("Each seed must contain exactly the two authorized dropout conditions.")
        for rate in (0.,.25):
            row=by_rate[rate]
            combined.append(dict(seed=seed,dropout=rate,best_epoch=int(row["best_epoch"]),
                stopping_epoch=int(row["stopping_epoch"]),**{key:float(row[key]) for key in fields},
                accuracy_gap_train_minus_val=float(row["train_accuracy"])-float(row["val_accuracy"]),
                macro_f1_gap_train_minus_val=float(row["train_macro_f1"])-float(row["val_macro_f1"])))
        delta={key:float(by_rate[0.][key])-float(by_rate[.25][key]) for key in fields}
        differences.append(dict(seed=seed,**delta,val_accuracy_improved=delta["val_accuracy"]>0,
            val_macro_f1_improved=delta["val_macro_f1"]>0))
    return combined,differences


def write_seed_summary(output,current):
    reference=baseline.read_csv(SEED42_REFERENCE/"dropout_comparison.csv")
    combined,differences=summarize_seeds(reference,current)
    baseline.write_csv(output/"two_seed_comparison.csv",combined)
    baseline.write_csv(output/"per_seed_dropout_differences.csv",differences)
    consistent=all(row["val_accuracy_improved"] and row["val_macro_f1_improved"] for row in differences)
    next_action=("Run one controlled TRAIN/VAL-only learning-rate comparison (.001 versus .003), with dropout 0, seed 42 and all remaining settings fixed; keep TEST closed."
        if consistent else
        "Repeat this same matched dropout pair with one additional predeclared seed (44), keeping TEST closed, to investigate the inconsistent validation direction.")
    lines=["# Two-seed controlled dropout summary","",
        "Seed 43 repeats the seed-42 protocol, changing only the seed between pairs. Within each pair, only post-GRU Dropout.rate changes. Identical initial weights are asserted within each seed; different seeds are expected to initialize differently. TRAIN/VAL inputs, class mapping, GRU64, L2 .0001, Adam .001/clipnorm 1, batch 32, 100-epoch maximum and original validation-loss callbacks are fixed.","",
        "| Seed | Dropout | Best / stop epoch | TRAIN acc | VAL acc | TRAIN F1 | VAL F1 | Accuracy gap | F1 gap |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in combined:
        lines.append(f"| {r['seed']} | {r['dropout']:.2f} | {r['best_epoch']} / {r['stopping_epoch']} | {r['train_accuracy']:.2%} | {r['val_accuracy']:.2%} | {r['train_macro_f1']:.4f} | {r['val_macro_f1']:.4f} | {r['accuracy_gap_train_minus_val']*100:.2f} pp | {r['macro_f1_gap_train_minus_val']:.4f} |")
    lines += ["","Dropout 0 minus .25:","",
        "| Seed | TRAIN accuracy delta | VAL accuracy delta | TRAIN macro-F1 delta | VAL macro-F1 delta |",
        "|---:|---:|---:|---:|---:|"]
    for r in differences:
        lines.append(f"| {r['seed']} | {r['train_accuracy']*100:+.2f} pp | {r['val_accuracy']*100:+.2f} pp | {r['train_macro_f1']:+.4f} | {r['val_macro_f1']:+.4f} |")
    lines += ["",f"Removing dropout improved both VAL accuracy and macro-F1 in both seeds: {consistent}.",
        "These are only two paired seeds on the same TRAIN/VAL data. No statistical-significance claim, confidence interval over seeds or universal dropout-causality claim is made. VAL was used for checkpointing and model comparison, so it is not an untouched generalization estimate. Adaptive schedules/stopping follow the same rules but may take different paths as a consequence of the condition. TRAIN metrics describe fitting. TEST remained closed. No condition was retuned or replaced on failure.","",
        "Reference: "+str(SEED42_REFERENCE),"",
        "## One next action","",next_action]
    (output/"two_seed_summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    baseline.write_json(output/"two_seed_consistency.json",dict(val_accuracy_and_macro_f1_improved_in_both_seeds=consistent,
        differences=differences,statistical_significance_claimed=False,next_action=next_action))
    return next_action


def run(seed=42):
    snapshot=preservation_snapshot()
    arrays,labels,records,hashes,original=load_train_val()
    original=effective_configuration(original,seed)
    if seed==43:
        reference=json.loads((SEED42_REFERENCE/"experiment_config.json").read_text(encoding="utf-8"))
        expected=effective_configuration(reference["baseline_config"],43)
        if original!=expected or hashes!=reference["allowed_dataset_hashes"] or reference["conditions"]!=[0.,.25]:
            raise ValueError("Seed-43 common settings/data differ from the seed-42 reference beyond seed.")
    if tf.__version__!=original["tensorflow_version"] or tf.keras.__version__!=original["keras_version"] or platform.python_version()!=original["python_version"]:
        raise ValueError("Runtime differs from original baseline; document before rerunning.")
    if baseline.base.preparation.integration.sha256(Path(baseline.__file__))!=original["runner_sha256"]:
        raise ValueError("Original training code changed; cannot claim controlled reproduction.")
    run_id=datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ_")+uuid4().hex[:8]
    output=ROOT/"results/evaluation/asl_citizen_dropout"/run_id
    model_root=ROOT/"models/asl_citizen_dropout"/run_id
    output.mkdir(parents=True,exist_ok=False)
    model_root.mkdir(parents=True,exist_ok=False)
    configuration=dict(seed=seed,conditions=[0.,.25],baseline_config=original,allowed_dataset_hashes=hashes,
        seed42_reference=str(SEED42_REFERENCE),difference_from_seed42="seed only; new output paths and seed-aware reports",
        train_val_counts={s:len(y) for s,(x,y) in arrays.items()},
        dropout_location="Post-GRU final 64-dimensional output before Dense(40); GRU input/recurrent dropout remain 0.",
        only_model_change="Existing Dropout layer rate .25 versus 0; same parameter initialization and all other model/optimizer/dataset/callback settings.",
        reference_policy=("Rerun both arms; compare .25 rerun with TRAIN/VAL-only baseline history." if seed==42 else
            "Replicate both seed-42 conditions with seed 43; compare only saved TRAIN/VAL summaries, not the original mixed evaluation files."),
        documented_common_differences=["Fresh output paths","Cleared Keras session before seeded build","Compiled read-only epoch-end TRAIN/VAL inference adds macro-F1/frozen accuracy, with optimizer and dropout RNG state checks"],
        material_thresholds=dict(train_accuracy_gain_percentage_points=5,val_accuracy_gain_percentage_points=2),
        test_policy="No TEST arrays/target labels/predictions/metrics opened. Shared manifest is filtered to TRAIN/VAL; preservation of TEST files uses metadata only.",
        source_sha256=baseline.base.preparation.integration.sha256(Path(__file__)))
    baseline.write_json(output/"experiment_config.json",configuration)
    baseline.write_json(output/"protected_files.json",snapshot)
    print(f"EXPERIMENT_DIR={output}\nMODEL_DIR={model_root}",flush=True)
    comparisons=[]
    histories={}
    reference_weights=reference_config=reference_optimizer=None
    initial_hashes={}
    smokes=[]
    val_distributions=[]
    prediction_rows=[]
    for rate,tag in ((0.,"0"),(.25,"025")):
        model,notes=build_condition(rate,original["seed"])
        initial=model.get_weights()
        initial_hashes[tag]=fingerprint(initial)
        model_config=normalized_model_config(model)
        optimizer_config=model.optimizer.get_config()
        if reference_weights is None:
            reference_weights=[v.copy() for v in initial]
            reference_config,reference_optimizer=model_config,optimizer_config
        else:
            for old,new in zip(reference_weights,initial):
                np.testing.assert_array_equal(old,new)
            if model_config!=reference_config or optimizer_config!=reference_optimizer:
                raise ValueError("Confound: non-dropout model/optimizer settings differ.")
        folder=model_root/f"dropout_{tag}"
        folder.mkdir(exist_ok=False)
        checkpoint=folder/"best_model.keras"
        (folder/"labels.json").write_bytes((baseline.DATA/"labels.json").read_bytes())
        baseline.write_json(folder/"condition_config.json",dict(dropout=rate,original_common_config=original,
            initial_weights_sha256=initial_hashes[tag],optimizer_config=optimizer_config,reproducibility_notes=notes))
        stop=original["early_stopping"]
        reduce=original["reduce_lr"]
        callbacks=[tf.keras.callbacks.ModelCheckpoint(str(checkpoint),monitor="val_loss",mode="min",save_best_only=True),
            tf.keras.callbacks.ReduceLROnPlateau(**reduce),
            tf.keras.callbacks.EarlyStopping(**stop,restore_best_weights=False),tf.keras.callbacks.TerminateOnNaN(),
            EpochMetrics(arrays,labels["index_to_class"])]
        started=time.monotonic()
        print(f"CONDITION dropout={rate}; initial_weights={initial_hashes[tag]}",flush=True)
        history=model.fit(baseline.dataset(*arrays["train"],True,original["seed"]),
            validation_data=baseline.dataset(*arrays["val"],False,original["seed"]),epochs=original["max_epochs"],callbacks=callbacks,verbose=2).history
        history={key:[float(v) for v in values] for key,values in history.items()}
        histories[tag]=history
        baseline.write_csv(output/f"training_history_dropout_{tag}.csv",
            [dict(epoch=i+1,**{k:v[i] for k,v in history.items()}) for i in range(len(history["loss"]))])
        selected=tf.keras.models.load_model(checkpoint,compile=False)
        if selected.input_shape!=(None,60,149) or selected.output_shape!=(None,40) or selected.layers[2].rate!=rate:
            raise ValueError("Checkpoint shape/dropout mismatch.")
        before=selected(arrays["train"][0][:1],training=False).numpy()
        reload=tf.keras.models.load_model(checkpoint,compile=False)
        after=reload(arrays["train"][0][:1],training=False).numpy()
        baseline.validate_probabilities(before,1)
        baseline.validate_probabilities(after,1)
        np.testing.assert_allclose(before,after,rtol=1e-6,atol=1e-7)
        smokes.append(dict(dropout=rate,output_shape=list(before.shape),probability_sum=float(before.sum()),max_reload_difference=float(np.abs(before-after).max())))
        summary=dict(dropout=rate,best_epoch=int(np.argmin(history["val_loss"]))+1,stopping_epoch=len(history["loss"]),
            best_val_loss=float(min(history["val_loss"])),checkpoint=str(checkpoint),elapsed_seconds=time.monotonic()-started)
        for split in SPLITS:
            x,y=arrays[split]
            p=predict(selected,x)
            metrics,_,_=baseline.classification_metrics(y,p.argmax(axis=1),labels["index_to_class"])
            summary[f"{split}_accuracy"]=metrics["accuracy"]
            summary[f"{split}_macro_f1"]=metrics["macro_f1"]
            for i,row in enumerate(records[split]):
                prediction=dict(dropout=rate,split=split,source_video_id=row["source_video_id"],signer_id=row["signer_id"],
                    index_in_split=i,true_index=int(y[i]),true_label=row["label"],predicted_index=int(p[i].argmax()),
                    predicted_label=labels["index_to_class"][int(p[i].argmax())],correct=bool(p[i].argmax()==y[i]))
                prediction.update({f"probability_{j}":float(p[i,j]) for j in range(40)})
                prediction_rows.append(prediction)
            if split=="val":
                for index,name in enumerate(labels["index_to_class"]):
                    val_distributions.append(dict(dropout=rate,label=name,true_count=int(np.sum(y==index)),predicted_count=int(np.sum(p.argmax(axis=1)==index))))
        summary["accuracy_gap_train_minus_val"]=summary["train_accuracy"]-summary["val_accuracy"]
        summary["macro_f1_gap_train_minus_val"]=summary["train_macro_f1"]-summary["val_macro_f1"]
        comparisons.append(summary)
    baseline.write_csv(output/"dropout_comparison.csv",comparisons)
    baseline.write_csv(output/"train_val_predictions.csv",prediction_rows)
    baseline.write_csv(output/"val_prediction_distributions.csv",val_distributions)
    if seed==42:
        old_history=baseline.read_csv(BASELINE/"history.csv")  # TRAIN/VAL only; no mixed evaluation files.
        keys=("loss","accuracy","val_loss","val_accuracy","learning_rate")
        rerun=histories["025"]
        same_epochs=len(old_history)==len(rerun["loss"])
        deltas={key:max(abs(float(row[key])-rerun[key][i]) for i,row in enumerate(old_history[:len(rerun[key])])) for key in keys}
        baseline.write_json(output/"baseline_reproduction.json",dict(same_stopping_epoch=same_epochs,max_history_differences=deltas,
            exact_same_history=same_epochs and all(delta==0 for delta in deltas.values()),
            note="Original TRAIN/VAL history only; never predictions/metrics containing TEST."))
    else:
        old_control=json.loads((SEED42_REFERENCE/"control_validation.json").read_text(encoding="utf-8"))
        if initial_hashes["0"]==old_control["initial_weight_hashes"]["0"]:
            raise ValueError("Seed 43 unexpectedly reproduced seed-42 initialization; verify seed propagation.")
    baseline.write_json(output/"control_validation.json",dict(initial_weight_hashes=initial_hashes,identical_initial_weights=True,
        only_model_config_difference="Dropout.rate",identical_optimizer_configs=True,smoke_checks=smokes,
        test_arrays_loaded=0,test_predictions_or_metrics_opened=0,common_settings=original))
    protection=check_preservation(snapshot)
    baseline.write_json(output/"preservation_results.json",protection)
    next_action=write_seed_summary(output,comparisons) if seed==43 else None
    write_report(output,comparisons,labels["index_to_class"],val_distributions,seed,next_action)
    print(json.dumps(dict(output=str(output),conditions=comparisons,preservation=protection),indent=2),flush=True)
    return output


def write_report(output,comparisons,names,distributions,seed=42,next_action=None):
    zero,quarter=comparisons
    train_delta=zero["train_accuracy"]-quarter["train_accuracy"]
    val_delta=zero["val_accuracy"]-quarter["val_accuracy"]
    material=train_delta>=.05
    carries=val_delta>=.02
    next_action=next_action or ("Repeat this exact matched pair with one additional predeclared seed (43), keeping TEST closed, to check whether the observed fitting/VAL gains are stable."
        if material and carries else
        "Run one TRAIN/VAL-only learning-rate ablation (.001 versus .003), retaining original dropout .25, L2 .0001, batch 32 and all other baseline settings; keep TEST closed.")
    lines=["# Controlled ASL Citizen dropout comparison","",
        f"Only Dropout.rate differs: 0.00 versus 0.25, after the GRU final 64-vector and before Dense(40). GRU input/recurrent dropout both remain zero. Same GRU64, kernel L2 .0001, Adam .001 with clipnorm 1, batch 32, seed {seed}, fixed TRAIN/VAL arrays/order/labels, 100-epoch ceiling, VAL-loss checkpointing, early stopping patience 15/min_delta .0001, LR factor .5/patience 5/min_lr .00001, no class weights, unchanged 60x149 features.","",
        "Both arms are fresh runs using the seed-42 experiment's compiled epoch metric path. Both arms construct the original .25 layer before assigning the controlled rate, avoiding changes to Dense initialization seeds. Exact initial weight and non-dropout architecture/optimizer equality were asserted before fitting the second arm. See experiment_config.json for differences documented before execution.","",
        "| Dropout | Best epoch | Stop epoch | TRAIN acc | VAL acc | TRAIN macro-F1 | VAL macro-F1 | Accuracy gap |","|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in comparisons:
        lines.append(f"| {r['dropout']:.2f} | {r['best_epoch']} | {r['stopping_epoch']} | {r['train_accuracy']:.2%} | {r['val_accuracy']:.2%} | {r['train_macro_f1']:.6f} | {r['val_macro_f1']:.6f} | {r['accuracy_gap_train_minus_val']:.2%} |")
    lines += ["",f"Dropout 0 minus .25: TRAIN accuracy {train_delta*100:+.2f} percentage points; VAL accuracy {val_delta*100:+.2f} points. Predeclared descriptive materiality thresholds were +5 TRAIN points and +2 VAL points (not statistical tests). Material TRAIN gain: {material}; VAL carryover threshold met: {carries}.","",
        ("Removing dropout improved fitting for this paired seed." if material else "This paired seed does not show a material TRAIN fitting gain from removing dropout at the predeclared threshold."),
        "Single-seed results do not establish a universal dropout effect or explain all baseline underfitting. Schedules use the same rules but can follow different loss-driven paths; that is part of this controlled training-policy comparison. No claim of improved TEST or webcam performance is made. VAL was used for checkpoint/schedule/experiment comparison and is not an untouched generalization estimate.","",
        "## VAL prediction counts", "", "| Class | True VAL count | Predicted dropout 0 | Predicted dropout .25 |","|---|---:|---:|---:|"]
    for name in names:
        a=next(r for r in distributions if r["dropout"]==0 and r["label"]==name)
        b=next(r for r in distributions if r["dropout"]==.25 and r["label"]==name)
        lines.append(f"| {name} | {a['true_count']} | {a['predicted_count']} | {b['predicted_count']} |")
    lines += ["","## Validation and limits","",
        "All TRAIN/VAL quality flags remain included, with original signer-disjoint membership and label alignment. No TEST arrays/target labels/predictions/metrics were loaded. Shared manifests were filtered to TRAIN/VAL rows. Preservation checks compare preexisting file sizes/mtime; explicitly allowed TRAIN/VAL/provenance/code/model files also receive content hashes. TEST files and prior mixed evaluation files are stat-only, so their bytes are not opened even for preservation. This protects against ordinary accidental writes, not adversarial size/mtime spoofing.",
        "Saved best checkpoints reload with valid finite (N,40) probability vectors; smoke predictions match. Histories include minibatch/dropout training accuracy and frozen end-of-epoch TRAIN/VAL macro-F1/frozen accuracy. Final comparisons use frozen selected-checkpoint metrics. See control_validation.json and preservation_results.json; seed-43 runs also include two_seed_summary.md.",
        "Research/noncommercial restrictions apply. No downloads, extraction, semantic review, preprocessing changes, TF.js export, deployment or Git operations occurred.","",
        "## One next action", "",next_action]
    (output/"comparison_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",action="store_true")
    parser.add_argument("--seed",type=int,choices=(42,43),default=42)
    args=parser.parse_args()
    if args.train:
        run(args.seed)
    else:
        arrays,labels,records,_,_=load_train_val()
        print({s:(x.shape,y.shape) for s,(x,y) in arrays.items()})
        print("TRAIN/VAL validated; TEST closed. --train runs the paired experiment.")


if __name__=="__main__":
    main()
