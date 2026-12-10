"""TRAIN-only memorization diagnosis; --train is explicit, no held-out loaders.

At most 300 epochs per subset. Optional 20/10 follows only a successful 5/5.
An exact repeat of the five-example run checks same-environment reproducibility.
All outputs live in a fresh diagnostic directory; baseline weights stay untouched.
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import tensorflow as tf

import train_asl_citizen_40 as baseline

ROOT = baseline.ROOT
DATA = baseline.DATA
CONFIDENCE = .95
STREAK = 10
LEARNING_RATE = .003


def load_training():
    """Deserialize only TRAIN arrays; never call baseline.load_data()."""
    hashes = json.loads((baseline.PREPROCESSING / "output_checksums.json").read_text(encoding="utf-8"))
    for name in ("X_train.npy", "y_train.npy", "labels.json", "sample_manifest.csv", "quality_report.csv", "preprocessing_config.json"):
        if baseline.base.preparation.integration.sha256(DATA/name) != hashes[name]:
            raise ValueError(f"Training input/provenance checksum mismatch: {name}")
    x = np.load(DATA/"X_train.npy",allow_pickle=False)
    y = np.load(DATA/"y_train.npy",allow_pickle=False)
    labels = json.loads((DATA/"labels.json").read_text(encoding="utf-8"))
    baseline.validate_labels(labels)
    if x.shape != (578,60,149) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Invalid training features.")
    if y.shape != (578,) or y.dtype != np.int64 or set(y) != set(range(40)):
        raise ValueError("Invalid 40-class sparse training labels.")
    rows = sorted((r for r in baseline.read_csv(DATA/"sample_manifest.csv") if r["split"]=="train"),key=lambda r:int(r["index_in_split"]))
    quality = {r["source_video_id"]:r for r in baseline.read_csv(DATA/"quality_report.csv") if r["split"]=="train"}
    validate_alignment(x,y,rows,labels)
    for row in rows:
        q = quality[row["source_video_id"]]
        if any(row[key] != q[key] for key in ("label","exact_gloss","signer_id","split","either_hand_detection_rate","pose_detection_rate","quality_flagged")):
            raise ValueError("TRAIN quality/source mismatch.")
    return x,y,labels,rows


def validate_alignment(x,y,rows,labels):
    if len(rows)!=len(y) or [int(r["index_in_split"]) for r in rows]!=list(range(len(y))) or len({r["source_video_id"] for r in rows})!=len(y):
        raise ValueError("TRAIN source/row indexing mismatch.")
    for i,row in enumerate(rows):
        if (row["split"]!="train" or not row["signer_id"] or int(row["label_index"])!=int(y[i]) or
            labels["class_to_index"].get(row["label"])!=int(y[i]) or
            labels["gloss_to_label"].get(row["exact_gloss"])!=row["label"]):
            raise ValueError("TRAIN identity or original label alignment mismatch.")
        baseline.base.preparation.validate_features(x[i])


def reasonably_detectable(row):
    return (row["quality_flagged"]=="False" and float(row["either_hand_detection_rate"])>=.5 and
        float(row["pose_detection_rate"])>=.8 and int(row["padding_frames"])<=30)


def select_indices(y,rows,classes,per_class):
    candidates=[]
    for label in sorted(set(y)):
        indices=[int(i) for i in np.flatnonzero(y==label)]
        if len(indices)<per_class:
            continue
        indices.sort(key=lambda i:(not reasonably_detectable(rows[i]),-float(rows[i]["either_hand_detection_rate"]),
            -float(rows[i]["pose_detection_rate"]),int(rows[i]["padding_frames"]),rows[i]["source_video_id"]))
        good=sum(reasonably_detectable(rows[i]) for i in indices)
        candidates.append((min(good,per_class),int(label),indices[:per_class]))
    # Prefer classes with enough detectable clips, then lowest ORIGINAL class index.
    candidates.sort(key=lambda group:(-group[0],group[1]))
    if len(candidates)<classes:
        raise ValueError("Not enough TRAIN classes/examples for the requested fixed subset.")
    return np.asarray([i for _,_,indices in candidates[:classes] for i in indices],dtype=np.int64)


def build_model():
    model=tf.keras.Sequential([
        tf.keras.layers.Input(shape=(60,149)),tf.keras.layers.Masking(mask_value=0.),
        tf.keras.layers.GRU(64),tf.keras.layers.Dropout(0.),tf.keras.layers.Dense(40,activation="softmax")
    ],name="TRAIN_ONLY_CITIZEN_MEMORIZATION")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE,clipnorm=1.),
        loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    return model


def prediction_stats(p,y):
    baseline.validate_probabilities(p,len(y))
    true=p[np.arange(len(y)),y]
    return dict(accuracy=float(np.mean(p.argmax(axis=1)==y)),loss=float(-np.log(np.clip(true,1e-7,1)).mean()),
        minimum_true_probability=float(true.min()),mean_true_probability=float(true.mean()))


def train_subset(x,y,epochs,seed):
    tf.keras.backend.clear_session()
    notes=baseline.base.set_reproducibility(seed)
    model=build_model()
    real_mask=x[:,:,148]==1
    np.testing.assert_array_equal(model.layers[0].compute_mask(tf.constant(x)).numpy(),real_mask)
    initial=model.get_weights()
    tx,ty=tf.constant(x),tf.constant(y)

    @tf.function
    def step():
        with tf.GradientTape() as tape:
            p=model(tx,training=True)
            loss=tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(ty,p,from_logits=False))
        gradients=tape.gradient(loss,model.trainable_variables)
        if any(g is None for g in gradients):
            raise ValueError("Disconnected gradient.")
        for g in gradients:
            tf.debugging.assert_all_finite(g,"Nonfinite gradient")
        norm=tf.linalg.global_norm(gradients)
        model.optimizer.apply_gradients(zip(gradients,model.trainable_variables))
        return norm

    @tf.function
    def predict():
        return model(tx,training=False)

    before=predict().numpy()
    history=[dict(epoch=0,**prediction_stats(before,y),gradient_norm=None,success_streak=0)]
    first_perfect=None
    streak=0
    started=time.perf_counter()
    for epoch in range(1,epochs+1):
        norm=float(step().numpy())
        after=predict().numpy()
        stats=prediction_stats(after,y)
        if stats["accuracy"]==1 and first_perfect is None:
            first_perfect=epoch
        streak=streak+1 if stats["accuracy"]==1 and stats["minimum_true_probability"]>=CONFIDENCE else 0
        history.append(dict(epoch=epoch,**stats,gradient_norm=norm,success_streak=streak))
        if epoch==1 or epoch%25==0 or streak>=STREAK:
            print(f"  epoch {epoch}: accuracy={stats['accuracy']:.1%} loss={stats['loss']:.5f} min_true_p={stats['minimum_true_probability']:.4f} streak={streak}",flush=True)
        if streak>=STREAK:
            break
    changes=[float(np.linalg.norm(current.astype(np.float64)-old)) for current,old in zip(model.get_weights(),initial)]
    result=dict(epochs=epoch,max_epochs=epochs,first_perfect_epoch=first_perfect,high_confidence_target_met=streak>=STREAK,
        final=stats,before=history[0],elapsed_seconds=time.perf_counter()-started,
        gradient_norm_min=min(r["gradient_norm"] for r in history[1:]),
        gradient_norm_max=max(r["gradient_norm"] for r in history[1:]),weight_l2_changes=changes,
        any_weight_changed=any(change>0 for change in changes),mask_matches_real_frame_flag=True,
        parameters=model.count_params(),reproducibility_notes=notes)
    return model,result,history,before,after


def distinctness(x,y):
    flat=x.reshape(len(x),-1).astype(np.float64)
    distances=np.linalg.norm(flat[:,None]-flat[None,:],axis=2)
    pairs=np.triu_indices(len(x),1)
    duplicates=[(int(i),int(j)) for i,j in zip(*pairs) if distances[i,j]==0]
    if any(y[i]!=y[j] for i,j in duplicates):
        raise ValueError("Identical selected inputs have conflicting labels.")
    return dict(minimum_pairwise_l2=float(distances[pairs].min()),duplicate_pairs=duplicates,
        all_inputs_distinct=not duplicates,real_frames=(x[:,:,148]==1).sum(axis=1).tolist(),
        feature_sha256=[hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest() for row in x],
        xyz_min=float(x[:,:,:144].min()),xyz_max=float(x[:,:,:144].max()),
        note="Distances only check input distinction/alignment; no normalization or recognition benchmark.")


def run(epochs=300,seed=42):
    if not 1<=epochs<=300:
        raise ValueError("Maximum epoch budget is 300 per diagnostic.")
    protected=baseline.preservation.protected_hashes(ROOT)  # Byte preservation only; never deserialize held-out arrays.
    x,y,labels,rows=load_training()
    baseline_config=json.loads((ROOT/"models/asl_citizen_40/run_20261115T061848Z_bc3688ff/training_config.json").read_text(encoding="utf-8"))
    config=dict(status="TRAINING-ONLY MEMORIZATION; NOT GENERALIZATION",seed=seed,max_epochs_per_subset=epochs,
        architecture="Masking(0)->GRU(64)->Dropout(0)->Dense(40,softmax); no L2",
        learning_rate=LEARNING_RATE,batch_size="entire selected subset; one update per epoch",clipnorm=1.,
        stopping=dict(all_predictions_correct=True,minimum_true_probability=CONFIDENCE,consecutive_epochs=STREAK),
        selection="TRAIN only: classes with enough unflagged clips with hand>=.5, pose>=.8, padding<=30 first; then original class index. Within class: eligible, hand rate descending, pose descending, padding ascending, exact source filename.",
        original_labels=labels,feature_contract="unchanged (60,149) float32; no remapping/feature edits",
        changes_from_baseline="Fresh initialization; same GRU64/40-class capacity; dropout/L2 disabled, Adam .003 vs .001, full batch, TRAIN-only stopping without LR reduction. Combined diagnostic, not a one-factor ablation.",
        implementation_checks=dict(loss="sparse categorical crossentropy from_logits=False",output="40-way softmax",
            targets="original global int64 labels 0..39",accuracy="argmax versus original sparse labels",mask="all-zero padding exactly matches real-frame flag"),
        baseline_training_accuracy_reference=.09515570934256055,baseline_config=baseline_config,
        tensorflow_version=tf.__version__,keras_version=tf.keras.__version__,python_version=platform.python_version(),
        held_out_policy="No VAL/TEST arrays deserialized or predictions inspected. Byte hashing only for preservation. No baseline weights loaded.",
        reproducibility="Repeat five-example experiment with the same seed/config, bounded to its original stopping epoch. Not a hyperparameter search.")
    output=ROOT/"results/evaluation/asl_citizen_40_diagnostics"/(datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ_")+uuid4().hex[:8])
    output.mkdir(parents=True,exist_ok=False)
    baseline.write_json(output/"diagnostic_config.json",config)
    baseline.write_json(output/"protected_inputs.json",protected)
    selected_records,predictions,curves,results=[],[],[],{}
    print(f"DIAGNOSTIC_DIR={output}",flush=True)
    for name,classes,per_class in (("five",5,1),("twenty",10,2)):
        if name=="twenty" and not results["five"]["high_confidence_target_met"]:
            results["twenty"]=dict(skipped="Five-example high-confidence target not reached; no larger diagnostic started.")
            break
        indices=select_indices(y,rows,classes,per_class)
        chosen_x,chosen_y=x[indices].copy(),y[indices].copy()
        checks=distinctness(chosen_x,chosen_y)
        for index in indices:
            row=rows[int(index)]
            selected_records.append(dict(experiment=name,original_train_index=int(index),source_video_id=row["source_video_id"],
                label=row["label"],original_label_index=int(y[index]),exact_gloss=row["exact_gloss"],split="train",signer_id=row["signer_id"],
                source_path=row["source_path"],source_sha256=row["source_sha256"],hand_coverage=float(row["either_hand_detection_rate"]),
                pose_coverage=float(row["pose_detection_rate"]),padding_frames=int(row["padding_frames"]),quality_flagged=row["quality_flagged"],
                reasonably_detectable=reasonably_detectable(row),feature_sha256=hashlib.sha256(x[index].tobytes()).hexdigest()))
        print(f"{name}: indices={indices.tolist()}, original labels={chosen_y.tolist()}",flush=True)
        model,result,history,before,after=train_subset(chosen_x,chosen_y,epochs,seed)
        result["input_checks"]=checks
        results[name]=result
        curves.extend(dict(experiment=name,**h) for h in history)
        for stage,p in (("before",before),("after",after)):
            for slot,index in enumerate(indices):
                row=rows[int(index)]
                record=dict(experiment=name,stage=stage,original_train_index=int(index),source_video_id=row["source_video_id"],
                    split="train",true_label=row["label"],true_index=int(chosen_y[slot]),predicted_index=int(p[slot].argmax()),
                    predicted_label=labels["index_to_class"][int(p[slot].argmax())],correct=bool(p[slot].argmax()==chosen_y[slot]),
                    confidence=float(p[slot].max()),true_class_probability=float(p[slot,chosen_y[slot]]))
                record.update({f"probability_{j}":float(p[slot,j]) for j in range(40)})
                predictions.append(record)
        model.save(output/f"{name}_TRAIN_ONLY.keras")
        loaded=tf.keras.models.load_model(output/f"{name}_TRAIN_ONLY.keras",compile=False)
        np.testing.assert_allclose(loaded(chosen_x,training=False).numpy(),after,rtol=1e-6,atol=1e-7)
        np.testing.assert_array_equal(chosen_x,x[indices])
        if name=="five":
            _,replay,replayed,_,replay_prob=train_subset(chosen_x,chosen_y,result["epochs"],seed)
            exact=np.array_equal(after,replay_prob) and history==replayed
            baseline.write_json(output/"five_reproducibility.json",dict(exact_history_and_final_probabilities=exact,
                maximum_probability_difference=float(np.abs(after-replay_prob).max()),epochs_replayed=replay["epochs"]))
            if not exact:
                raise ValueError("Same-seed five-example diagnostic was not exactly reproducible; preserved outputs require investigation.")
    baseline.write_csv(output/"selected_train_examples.csv",selected_records)
    baseline.write_csv(output/"learning_history.csv",curves)
    baseline.write_csv(output/"predictions.csv",predictions)
    baseline.write_json(output/"results.json",results)
    baseline.preservation.check_protected(ROOT,protected)
    baseline.write_json(output/"test_results.json",dict(unit_tests="See focused test command/report",held_out_arrays_loaded=0,
        selected_examples_all_train=True,original_labels_and_features_preserved=True,
        saved_models_reload_match=True,five_exact_replay=True,protected_files_unchanged=len(protected),verified_implementation_bugs=[]))
    report(output,results,selected_records)
    print(json.dumps(dict(output=str(output),results=results,protected_files=len(protected)),indent=2),flush=True)
    return output


def report(output,results,selected):
    lines=["# TRAIN-only ASL Citizen memorization diagnostic","",
        "No VAL/TEST arrays were loaded for fitting, evaluation, selection or interpretation. Existing files were hashed only for preservation. No baseline weights were loaded or overwritten. Both experiments retain the original 40-class output indices and unchanged 60x149 feature format.","",
        "Architecture capacity matches GRU64 baseline (43,880 parameters). Dropout and L2 are disabled; Adam .003, full-batch updates, seed 42, maximum 300 epochs. Evaluate the same training examples after every update. Stop after 10 consecutive epochs with all labels correct and each true-class probability >=.95. This confidence is a stopping heuristic, not calibrated confidence or a webcam threshold.","",
        "Subset selection deliberately favors better-detected TRAIN clips and thus is not representative of the whole dataset. No selected feature is altered and no global label is remapped. Exact identities, quality metadata and feature hashes are in selected_train_examples.csv.","",
        "| Subset | Epochs | First 100% epoch | Final accuracy | Cross-entropy | Minimum true probability | Target |","|---|---:|---:|---:|---:|---:|---|"]
    for name,result in results.items():
        if "skipped" in result:
            lines.append(f"{name}: {result['skipped']}")
        else:
            f=result["final"]
            lines.append(f"| {name} | {result['epochs']} | {result['first_perfect_epoch']} | {f['accuracy']:.2%} | {f['loss']:.6f} | {f['minimum_true_probability']:.4f} | {result['high_confidence_target_met']} |")
    lines += ["","## Implementation checks and interpretation","",
        "Verified finite float32 features, global sparse int64 labels, Dense(40,softmax), sparse categorical crossentropy with from_logits=False, argmax accuracy, and a Keras padding mask exactly matching feature 148. No obvious loss/output/label/masking mismatch or verified implementation bug was found. Finite nonzero gradients and per-variable weight changes are recorded, along with distinct-input distances and before/after probabilities. Model reload predictions match. The five-example learning history and final probabilities were reproduced exactly in a second same-seed run, bounded to the original stopping epoch; the twenty-example run was not repeated."]
    five=results["five"]
    twenty=results.get("twenty",{})
    if five["final"]["accuracy"]<1:
        next_step="Run one TRAIN-only flattened-input linear/MLP identity-fitting control on these exact five examples to separate sequence-optimization limitations from input/label problems, before changing preprocessing."
        interpretation="Five examples did not reach perfect fitting within the budget. Inspect the recorded gradient/weight changes, input distinction/scale and optimization trajectory; no root cause is established."
    elif twenty.get("final",{}).get("accuracy",0)<1:
        next_step="Run one TRAIN-only full-batch learning-rate control on the fixed twenty-example subset, keeping GRU64 and all features unchanged, to test optimization sensitivity."
        interpretation="The five-example subset is trainable, but the larger subset is not fully memorized. Capacity, optimization and feature ambiguity remain hypotheses; the result alone does not distinguish them."
    else:
        next_step="Run one TRAIN/VAL-only dropout ablation (0 versus the original .25), keeping GRU64, L2 .0001, Adam .001, batch 32, seed, data and validation schedule fixed; keep TEST closed."
        interpretation="Both subsets can be memorized. This verifies basic fitting capacity and the training path on selected TRAIN examples; it does not establish fitting of all 578 examples, unseen-signer performance or webcam accuracy. The original baseline's 9.52% TRAIN accuracy remains weak. The diagnostic simultaneously changed regularization, learning rate, batch policy and stopping, so it cannot identify which change caused improvement, nor rule out low detection as a limitation on other clips."
    lines += ["",interpretation,"","## One next experiment","",next_step,"",
        "Learning curves: learning_history.csv (includes epoch 0); predictions.csv holds all 40 probabilities before/after. Diagnostic .keras files live only in this new evaluation directory and are not production candidates. No full 40-class retraining, downloads, extraction, semantic review, environment changes, TF.js export or Git operations occurred. Research/noncommercial restrictions still apply."]
    (output/"memorization_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",action="store_true")
    parser.add_argument("--epochs",type=int,choices=range(1,301),default=300)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    if args.train:
        run(args.epochs,args.seed)
    else:
        x,y,labels,rows=load_training()
        print(f"TRAIN only: {x.shape}, {y.shape}; 40 labels; five indices {select_indices(y,rows,5,1).tolist()}. No fitting; use --train.")


if __name__=="__main__":
    main()
