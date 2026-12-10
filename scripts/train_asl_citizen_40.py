"""One bounded 40-class baseline; default validates only, --train is explicit.

TRAIN fits weights, VAL selects the checkpoint, TEST gets one final forward pass.
Every run creates new model/report directories; there is no overwrite option.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time
from uuid import uuid4

import numpy as np
import tensorflow as tf

import train_gru_baseline as base
import plan_asl_citizen_vocabulary as preservation

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset/model_ready/ASL_CITIZEN_40_v1/run_20261114T183856Z_c5f70f0f"
PREPROCESSING = ROOT / "results/evaluation/asl_citizen_preprocessing" / DATA.name
COUNTS = {"train": 578, "val": 154, "test": 494}
CLASSES = 40


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def write_csv(path, rows, fields=None):
    import csv
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    import csv
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def validate_labels(labels):
    names = labels["index_to_class"]
    if (len(names) != CLASSES or len(set(names)) != CLASSES or names != sorted(names) or
        labels["class_to_index"] != {name: i for i, name in enumerate(names)} or labels["num_classes"] != CLASSES or
        len(labels["gloss_to_label"]) != CLASSES or set(labels["gloss_to_label"].values()) != set(names) or
        "DRINK2" in labels["gloss_to_label"] or labels["gloss_to_label"].get("DRINK1") != "drink" or
        labels["contract_version"] != base.preparation.integration.CONTRACT_VERSION):
        raise ValueError("Incompatible approved 40-class mapping/feature contract.")


def load_data():
    hashes = json.loads((PREPROCESSING / "output_checksums.json").read_text(encoding="utf-8"))
    for name, expected in hashes.items():
        if base.preparation.integration.sha256(DATA / name) != expected:
            raise ValueError(f"Prepared file checksum mismatch: {name}")
    labels = json.loads((DATA / "labels.json").read_text(encoding="utf-8"))
    validate_labels(labels)
    samples, quality = read_csv(DATA / "sample_manifest.csv"), read_csv(DATA / "quality_report.csv")
    if len(samples) != 1226 or len(quality) != 1226 or len({r["source_video_id"] for r in samples}) != 1226 or len({r["source_video_id"] for r in quality}) != 1226:
        raise ValueError("Sample/quality manifest counts or unique source IDs are invalid.")
    quality_by_id = {r["source_video_id"]: r for r in quality}
    if set(quality_by_id) != {r["source_video_id"] for r in samples}:
        raise ValueError("Missing quality/source identity rows.")
    arrays, grouped, signers = {}, {}, {}
    for split, count in COUNTS.items():
        x = np.load(DATA / f"X_{split}.npy", allow_pickle=False)
        y = np.load(DATA / f"y_{split}.npy", allow_pickle=False)
        if x.shape != (count,60,149) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("Expected finite float32 (N,60,149) inputs.")
        if y.shape != (count,) or y.dtype != np.int64 or np.any(y < 0) or np.any(y >= CLASSES):
            raise ValueError("Expected int64 targets in 0..39.")
        for features in x:
            base.preparation.validate_features(features)
        rows = sorted((r for r in samples if r["split"] == split), key=lambda r:int(r["index_in_split"]))
        if [int(r["index_in_split"]) for r in rows] != list(range(count)):
            raise ValueError("Manifest row ordering does not match arrays.")
        for i, row in enumerate(rows):
            q = quality_by_id[row["source_video_id"]]
            if (int(row["label_index"]) != int(y[i]) or labels["class_to_index"].get(row["label"]) != int(y[i]) or
                labels["gloss_to_label"].get(row["exact_gloss"]) != row["label"] or not row["signer_id"] or
                not Path(row["source_path"]).resolve().is_relative_to((ROOT/"dataset/asl_citizen").resolve()) or
                Path(row["source_path"]).name != row["source_video_id"] or
                any(row[k] != q[k] for k in ("exact_gloss","label","signer_id","split","source_sha256","quality_flagged","quality_warnings","either_hand_detection_rate"))):
                raise ValueError("Manifest label/signer/source/quality mismatch.")
        arrays[split] = x, y
        grouped[split] = rows
        signers[split] = {r["signer_id"] for r in rows}
    if any(signers[a] & signers[b] for a,b in (("train","val"),("train","test"),("val","test"))):
        raise ValueError("Cross-split signer leakage.")
    if sum(r["quality_flagged"] == "True" for r in samples) != 963:
        raise ValueError("Quality flags changed; no filtering authorized.")
    return arrays, labels, grouped, hashes


def validate_probabilities(p, count):
    if (p.shape != (count,CLASSES) or not np.isfinite(p).all() or np.any(p<0) or np.any(p>1) or
        not np.allclose(p.sum(axis=1),1,atol=1e-5)):
        raise ValueError("Invalid 40-class softmax probabilities.")


def classification_metrics(y, predicted, names):
    confusion = np.zeros((len(names),len(names)), dtype=np.int64)
    np.add.at(confusion, (y,predicted), 1)
    tp = confusion.diagonal().astype(float)
    support, selected = confusion.sum(axis=1), confusion.sum(axis=0)
    precision = np.divide(tp,selected,out=np.zeros_like(tp),where=selected>0)
    recall = np.divide(tp,support,out=np.zeros_like(tp),where=support>0)
    f1 = np.divide(2*precision*recall,precision+recall,out=np.zeros_like(tp),where=(precision+recall)>0)
    rows = [dict(label=name,precision=float(precision[i]),recall=float(recall[i]),f1=float(f1[i]),
        support=int(support[i]),predicted_count=int(selected[i])) for i,name in enumerate(names)]
    return dict(clips=len(y),correct=int(tp.sum()),accuracy=float(tp.sum()/len(y)),macro_f1=float(f1.mean()),
        macro_definition="All 40 approved classes; zero precision/recall denominators yield 0"), rows, confusion


def wilson(correct, count):
    if not count:
        return None, None
    z = 1.959963984540054
    p = correct/count
    scale = 1+z*z/count
    midpoint = (p+z*z/(2*count))/scale
    half = z*np.sqrt(p*(1-p)/count+z*z/(4*count*count))/scale
    return float(max(0,midpoint-half)), float(min(1,midpoint+half))


def group_result(rows, split, kind, name):
    n = len(rows)
    correct = sum(r["correct"] for r in rows)
    lower, upper = wilson(correct,n)
    return dict(split=split,group_type=kind,group=name,clips=n,correct=correct,
        signers=len({r["signer_id"] for r in rows}),accuracy=correct/n if n else None,
        wilson95_lower=lower,wilson95_upper=upper)


def coverage_band(value):
    if not 0 <= value <= 1:
        raise ValueError("Hand coverage must be a fraction in 0..1.")
    return min(3,int(value*4))


def quality_groups(predictions):
    result = []
    bands = ["[0,.25)","[.25,.50)","[.50,.75)","[.75,1]"]
    for split in COUNTS:
        selected = [r for r in predictions if r["split"] == split]
        for flagged in (True,False):
            result.append(group_result([r for r in selected if r["quality_flagged"] == flagged],split,"flag_status","flagged" if flagged else "unflagged"))
        for index, band in enumerate(bands):
            result.append(group_result([r for r in selected if coverage_band(r["hand_coverage"]) == index],split,"hand_coverage",band))
        for signer in sorted({r["signer_id"] for r in selected}):
            result.append(group_result([r for r in selected if r["signer_id"] == signer],split,"signer",signer))
    return result


def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(60,149)), tf.keras.layers.Masking(mask_value=0.),
        tf.keras.layers.GRU(64,kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
        tf.keras.layers.Dropout(.25), tf.keras.layers.Dense(CLASSES,activation="softmax")
    ],name="ASL_CITIZEN_40_EXPERIMENTAL")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001,clipnorm=1.),
        loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    return model


def dataset(x,y,training,seed):
    data = tf.data.Dataset.from_tensor_slices((x,y))
    if training:
        data = data.shuffle(len(y),seed=seed,reshuffle_each_iteration=True)
    options = tf.data.Options()
    options.experimental_deterministic = True
    options.threading.private_threadpool_size = 1
    options.threading.max_intra_op_parallelism = 1
    return data.batch(32).with_options(options)


def train(epochs=100,seed=42):
    if not 1 <= epochs <= 100:
        raise ValueError("Epoch budget must be 1..100.")
    before = preservation.protected_hashes(ROOT)
    started = time.monotonic()
    arrays, labels, records, hashes = load_data()
    notes = base.set_reproducibility(seed)
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ_")+uuid4().hex[:8]
    models = ROOT/"models/asl_citizen_40"/run_id
    reports = ROOT/"results/evaluation/asl_citizen_40"/run_id
    models.mkdir(parents=True,exist_ok=False)
    reports.mkdir(parents=True,exist_ok=False)
    write_json(reports/"protected_inputs.json",before)
    model = build_model()
    counts = np.bincount(arrays["train"][1],minlength=40)
    config = dict(seed=seed,max_epochs=epochs,batch_size=32,learning_rate=.001,clipnorm=1.,
        architecture="Masking(0) -> GRU(64,L2 kernel=1e-4) -> Dropout(.25) -> Dense(40,softmax)",
        parameters=model.count_params(),input_shape=[None,60,149],output_shape=[None,40],
        early_stopping=dict(monitor="val_loss",patience=15,min_delta=.0001),
        reduce_lr=dict(monitor="val_loss",factor=.5,patience=5,min_delta=.0001,min_lr=.00001),
        checkpoint="minimum recorded val_loss; test never used for selection",
        class_weights=None,class_weight_reason=f"Mild train imbalance: {int(counts.min())}..{int(counts.max())} per class; ratio {counts.max()/counts.min():.3f}.",
        tensorflow_version=tf.__version__,keras_version=tf.keras.__version__,python_version=platform.python_version(),
        devices=[str(d) for d in tf.config.list_physical_devices()],reproducibility_notes=notes,
        class_to_index=labels["class_to_index"],contract_version=labels["contract_version"],
        dataset=str(DATA),dataset_hashes=hashes,runner_sha256=base.preparation.integration.sha256(Path(__file__)),
        training_counts={name:int(counts[i]) for i,name in enumerate(labels["index_to_class"])},
        quality_flags_preserved=963,test_policy="One post-selection TEST probability pass; all metrics/groups reuse cached predictions.",
        license="Research/noncommercial restrictions; no deployment or redistribution authorization implied.")
    write_json(models/"training_config.json",config)
    (models/"labels.json").write_bytes((DATA/"labels.json").read_bytes())
    lines=[]
    model.summary(print_fn=lambda line,**kwargs:lines.append(line))
    (models/"model_summary.txt").write_text("\n".join(lines),encoding="utf-8")
    checkpoint = models/"best_model.keras"
    callbacks = [tf.keras.callbacks.ModelCheckpoint(str(checkpoint),monitor="val_loss",mode="min",save_best_only=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss",factor=.5,patience=5,min_delta=.0001,min_lr=.00001),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=15,min_delta=.0001,restore_best_weights=False),
        tf.keras.callbacks.TerminateOnNaN()]
    print(f"MODEL_DIR={models}\nREPORT_DIR={reports}",flush=True)
    history = model.fit(dataset(*arrays["train"],True,seed),validation_data=dataset(*arrays["val"],False,seed),
        epochs=epochs,callbacks=callbacks,verbose=2).history
    history = {k:[float(v) for v in values] for k,values in history.items()}
    write_csv(models/"history.csv",[dict(epoch=i+1,**{k:v[i] for k,v in history.items()}) for i in range(len(history["loss"]))])
    best_epoch = int(np.argmin(history["val_loss"]))+1
    write_json(reports/"selection_finalized.json",dict(best_epoch=best_epoch,val_loss=min(history["val_loss"]),
        checkpoint_sha256=base.preparation.integration.sha256(checkpoint),test_predictions_generated=False))
    selected = tf.keras.models.load_model(checkpoint,compile=False)
    if selected.input_shape != (None,60,149) or selected.output_shape != (None,40):
        raise ValueError("Saved model input/output contract mismatch.")
    smoke = selected(arrays["train"][0][:1],training=False).numpy()
    validate_probabilities(smoke,1)
    reloaded = tf.keras.models.load_model(checkpoint,compile=False)
    again = reloaded(arrays["train"][0][:1],training=False).numpy()
    validate_probabilities(again,1)
    np.testing.assert_allclose(smoke,again,atol=1e-7,rtol=1e-6)
    metrics, predictions, classes = {}, [], []
    names = labels["index_to_class"]
    for split in COUNTS:
        x,y = arrays[split]
        # Single full TEST pass, batched for bounded memory; never call evaluate(TEST).
        probabilities = np.concatenate([selected(x[start:start+64],training=False).numpy() for start in range(0,len(x),64)])
        validate_probabilities(probabilities,len(y))
        chosen = probabilities.argmax(axis=1)
        metrics[split], per_class, confusion = classification_metrics(y,chosen,names)
        metrics[split]["crossentropy"] = float(-np.log(np.clip(probabilities[np.arange(len(y)),y],1e-7,1)).mean())
        classes.extend(dict(split=split,**row) for row in per_class)
        write_csv(reports/("confusion_matrix.csv" if split=="test" else f"confusion_matrix_{split}.csv"),
            [dict(true_label=name,**{label:int(confusion[i,j]) for j,label in enumerate(names)}) for i,name in enumerate(names)])
        for i,row in enumerate(records[split]):
            result = dict(source_video_id=row["source_video_id"],exact_gloss=row["exact_gloss"],label=row["label"],
                split=split,signer_id=row["signer_id"],index_in_split=i,true_index=int(y[i]),
                predicted_index=int(chosen[i]),predicted_label=names[chosen[i]],correct=bool(chosen[i]==y[i]),
                confidence=float(probabilities[i,chosen[i]]),quality_flagged=row["quality_flagged"]=="True",
                quality_warnings=row["quality_warnings"],hand_coverage=float(row["either_hand_detection_rate"]))
            result.update({f"probability_{j}":float(probabilities[i,j]) for j in range(CLASSES)})
            predictions.append(result)
    write_csv(reports/"predictions.csv",predictions)
    write_csv(reports/"per_class_metrics.csv",classes)
    groups = quality_groups(predictions)
    write_csv(reports/"quality_groups.csv",groups)
    train_acc,val_acc=metrics["train"]["accuracy"],metrics["val"]["accuracy"]
    low = [r for r in predictions if r["split"]=="val" and r["hand_coverage"]<.5]
    high = [r for r in predictions if r["split"]=="val" and r["hand_coverage"]>=.5]
    if len(low)>=10 and len(high)>=10 and np.mean([r["correct"] for r in high])-np.mean([r["correct"] for r in low])>.1:
        next_step="Run one TRAIN/VAL-only saved-landmark overlay audit of low-hand-coverage clips to distinguish missed active hands from resting frames before changing extraction or filtering. This is a tracking audit, not another semantic approval pass."
    elif train_acc-val_acc>.15:
        next_step="Run one TRAIN/VAL-only stronger-regularization comparison against this frozen baseline; keep the TEST set closed and all source samples unchanged."
    else:
        next_step="Run a TRAIN-only tiny-subset memorization sanity check for this 40-class dataset to distinguish optimization limitations from generalization limitations before changing the data."
    result = dict(metrics=metrics,epochs_run=len(history["loss"]),best_epoch=best_epoch,
        random_choice_reference=.025,random_choice_caveat="Uniform random label reference, not a strong learned baseline.",
        model=str(checkpoint),elapsed_seconds=time.monotonic()-started,quality_groups=groups,
        next_step_based_on_train_val_only=next_step,test_evaluation_passes=1,
        test_used_for_selection=False,reload_smoke_passed=True,quality_flags_retained=963)
    write_json(reports/"metrics.json",result)
    create_reports(reports,models,result,classes,groups,counts,names)
    preservation.check_protected(ROOT,before)
    write_json(reports/"preservation_results.json",dict(unchanged=len(before),changed=[]))
    write_json(reports/"smoke_test.json",dict(model=str(checkpoint),source_split="train",index_in_split=0,
        output_shape=list(smoke.shape),probability_sum=float(smoke.sum()),probabilities=smoke[0].tolist(),
        reload_max_absolute_difference=float(np.abs(smoke-again).max()),true_label=records["train"][0]["label"],
        predicted_label=names[int(smoke.argmax())],confidence=float(smoke.max())))
    print(json.dumps(dict(metrics=metrics,epochs_run=result["epochs_run"],best_epoch=best_epoch,model=str(checkpoint),
        reports=str(reports),protected_files=len(before),next_step=next_step),indent=2),flush=True)
    return models,reports


def create_reports(reports,models,result,classes,groups,counts,names):
    lines=["# Experimental 40-word ASL Citizen baseline", "",f"Model directory: {models}",
        f"Epochs run: {result['epochs_run']}; validation-loss-selected epoch: {result['best_epoch']}; elapsed: {result['elapsed_seconds']:.2f} seconds.",
        "One fixed GRU64 baseline, maximum 100 epochs; Adam .001, batch 32, kernel L2 .0001, dropout .25, gradient clipnorm 1. Early stopping patience 15 and LR reduction patience 5 use VAL loss only. No class weighting: TRAIN counts range 13-16. All quality-flagged samples retained.","",
        "| Split | Clips | Accuracy | Macro-F1 |","|---|---:|---:|---:|"]
    for split,m in result["metrics"].items():
        lines.append(f"| {split} | {m['clips']} | {m['accuracy']:.4%} | {m['macro_f1']:.6f} |")
    lines += ["","Uniform random-choice reference: 1/40=2.5%; this is not a strong learned baseline. Macro-F1 averages all 40 labels, with zero denominators mapped to zero.",
        "TRAIN is in-sample fit; VAL is used for checkpoint/learning-rate/stopping decisions and is therefore not an untouched estimate. TEST contains unseen official signers and was forwarded once after selection; all downstream metrics/groups reuse cached predictions. No retraining or test-driven tuning was performed.","",
        "## Classwise performance", "", "| Class | Train support | Test support | Test precision | Test recall | Test F1 |","|---|---:|---:|---:|---:|---:|"]
    tests={r["label"]:r for r in classes if r["split"]=="test"}
    for i,name in enumerate(names):
        row=tests[name]
        lines.append(f"| {name} | {counts[i]} | {row['support']} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} |")
    ranked=sorted(tests.values(),key=lambda r:(-r["f1"],r["label"]))
    predictions=read_csv(reports/"predictions.csv")
    confusions=Counter((r["label"],r["predicted_label"]) for r in predictions if r["split"]=="test" and r["correct"]=="False")
    lines += ["", "Best TEST F1: "+", ".join(f"{r['label']} ({r['f1']:.3f})" for r in ranked[:5]),
        "Lowest TEST F1: "+", ".join(f"{r['label']} ({r['f1']:.3f})" for r in sorted(tests.values(),key=lambda r:(r["f1"],r["label"]))[:5]),
        "Common TEST confusions: "+", ".join(f"{a} -> {b}: {n}" for (a,b),n in confusions.most_common(10)),"",
        "## Limitations", "", "Only 31 TRAIN, five VAL and 11 TEST signers. Clip observations within a signer are correlated. Small per-class held-out counts make rankings and subgroup comparisons unstable. Signer-disjoint offline results do not establish webcam accuracy or continuous signing. Softmax confidence is not calibrated; no idle/no-sign class exists. Feature contract remains provisional and unchanged. No TF.js export, deployment, new downloads or landmark extraction occurred. Research/noncommercial licensing restrictions apply.","",
        "## One next experiment (TRAIN/VAL evidence only)","",result["next_step_based_on_train_val_only"]]
    (reports/"training_evaluation_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    q=["# Quality association analysis", "", "All 963 original flags were retained. No quality-based filtering or test-driven retraining was performed. Coverage bands were fixed at quarters before training; quality flags and hand rates come from raw source sequences, not model predictions.","",
        "Intervals are 95% Wilson intervals treating clips as binomial observations. They do NOT account for within-signer correlation, class composition or multiple comparisons, and may understate uncertainty. Empty groups are explicitly shown. Comparisons are associations, not causal effects of hand coverage; resting frames, class, signer and duration can confound them. TRAIN groups measure fitting, VAL groups share selection bias, TEST groups are post-hoc descriptive only.","",
        "| Split | Type | Group | Clips | Signers | Accuracy | Wilson 95% |","|---|---|---|---:|---:|---:|---|"]
    for row in groups:
        accuracy="NA" if row["accuracy"] is None else f"{row['accuracy']:.2%}"
        interval="NA" if row["wilson95_lower"] is None else f"[{row['wilson95_lower']:.2%}, {row['wilson95_upper']:.2%}]"
        q.append(f"| {row['split']} | {row['group_type']} | {row['group']} | {row['clips']} | {row['signers']} | {accuracy} | {interval} |")
    q += ["", "A coverage association does not establish that missing landmarks caused mistakes; a weak or reversed association does not establish that missing landmarks are harmless. Signer comparisons also differ in class composition and clip counts.","",
        "Recommended next experiment uses TRAIN/VAL only: "+result["next_step_based_on_train_val_only"]]
    (reports/"quality_impact_analysis.md").write_text("\n".join(q)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",action="store_true")
    parser.add_argument("--epochs",type=int,choices=range(1,101),default=100)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    if args.train:
        train(args.epochs,args.seed)
    else:
        arrays,labels,records,_=load_data()
        print({split:(x.shape,y.shape) for split,(x,y) in arrays.items()})
        print("40 classes; all 963 flags retained; signer-disjoint. Validation only; --train required.")


if __name__=="__main__":
    main()
