"""Focused scheduler checks: no fitting and no TEST-content access."""

from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import run_asl_citizen_scheduler as s
import diagnose_asl_citizen_stability as audit


class SchedulerTests(unittest.TestCase):
    def reference(self):
        return json.loads((s.REFERENCE / "experiment_config.json").read_text())

    def test_only_scheduler_patience_changes_and_default_cooldown_matches(self):
        original = self.reference()["effective_common_config"]
        before = deepcopy(original)
        changed = s.configuration(original)
        self.assertEqual(changed["reduce_lr"]["patience"],10)
        changed["reduce_lr"]["patience"] = 5
        self.assertEqual(changed,before)
        self.assertEqual(original,before)
        a = s.tf.keras.callbacks.ReduceLROnPlateau(**original["reduce_lr"])
        b = s.tf.keras.callbacks.ReduceLROnPlateau(**s.configuration(original)["reduce_lr"])
        for key in ("factor","min_delta","cooldown","min_lr","mode","monitor"):
            self.assertEqual(getattr(a,key),getattr(b,key))
        self.assertEqual(b.cooldown,0)

    def test_loader_opens_only_train_val_with_aligned_labels_and_disjoint_signers(self):
        load = np.load
        with patch.object(s.d.np,"load",wraps=load) as calls:
            arrays,labels,records,_,_ = s.inputs()
        self.assertEqual([Path(call.args[0]).name for call in calls.call_args_list],
                         ["X_train.npy","y_train.npy","X_val.npy","y_val.npy"])
        self.assertEqual(len(labels["index_to_class"]),40)
        self.assertFalse({r["signer_id"] for r in records["train"]}&{r["signer_id"] for r in records["val"]})
        for split,(_,y) in arrays.items():
            self.assertEqual([int(r["label_index"]) for r in records[split]],y.tolist())

    def test_initialization_optimizer_and_finite_output(self):
        ref = self.reference()
        model,_ = s.d.build_condition(0.,43)
        self.assertEqual(s.d.fingerprint(model.get_weights()),ref["initial_weights_sha256"])
        self.assertEqual(model.optimizer.get_config(),ref["optimizer_config"])
        s.d.baseline.validate_probabilities(model(np.ones((1,60,149),np.float32),training=False).numpy(),1)

    def test_scheduler_delays_reduction_without_changing_es_stop(self):
        old = self.reference()["effective_common_config"]
        new = s.configuration(old)
        rows = [dict(epoch=i+1,val_loss=1.+i*.01) for i in range(36)]
        a = audit.replay(rows,old["early_stopping"],old["reduce_lr"])
        b = audit.replay(rows,new["early_stopping"],new["reduce_lr"])
        self.assertEqual(next(r["epoch"] for r in a["trace"] if r["lr_reduced"]),6)
        self.assertEqual(next(r["epoch"] for r in b["trace"] if r["lr_reduced"]),11)
        self.assertEqual((a["stop_epoch"],b["stop_epoch"]),(36,36))

    def test_first_epoch_tolerance_and_rounded_threshold_do_not_fake_improvement(self):
        row = {key:1. for key in s.HISTORY_KEYS}
        check = s.TrajectoryCheck(row)
        check.on_epoch_end(0,dict(row))
        with self.assertRaises(ValueError):
            check.on_epoch_end(0,dict(row,val_loss=1.+2*s.TRAJECTORY_ATOL))
        self.assertIsNone(s.first_improvement([dict(epoch=1,val_loss=3.7097067832946777)],s.REPORTED_BEST))
        self.assertEqual(s.first_improvement([dict(epoch=2,val_loss=3.7)],s.REPORTED_BEST),2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
