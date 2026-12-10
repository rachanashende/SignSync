"""Focused no-training tests for the final seed42 policy check."""

from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import check_asl_citizen_policy_seed42 as p


class PolicyTests(unittest.TestCase):
    def test_only_seed_changes_and_reference_is_preserved(self):
        original = json.loads((p.REFERENCE / "experiment_config.json").read_text())["effective_common_config"]
        before = deepcopy(original)
        result = p.configuration(original)
        self.assertEqual(result["seed"],42)
        result["seed"] = 43
        self.assertEqual(result,before)
        self.assertEqual(original,before)
        invalid = deepcopy(original)
        invalid["reduce_lr"]["patience"] = 5
        with self.assertRaises(ValueError):
            p.configuration(invalid)

    def test_train_val_only_loading_and_alignment(self):
        load = np.load
        with patch.object(p.d.np,"load",wraps=load) as calls:
            arrays,labels,records,_,_,_ = p.inputs()
        self.assertEqual([Path(call.args[0]).name for call in calls.call_args_list],
                         ["X_train.npy","y_train.npy","X_val.npy","y_val.npy"])
        self.assertFalse({r["signer_id"] for r in records["train"]}&{r["signer_id"] for r in records["val"]})
        self.assertEqual(len(labels["index_to_class"]),40)
        for split,(_,y) in arrays.items():
            self.assertEqual([int(r["label_index"]) for r in records[split]],y.tolist())

    def test_expected_initial_weights_optimizer_and_probability_shape(self):
        ref = json.loads(p.INITIAL42.read_text())
        model,_ = p.d.build_condition(0.,42)
        self.assertEqual(p.d.fingerprint(model.get_weights()),ref["initial_weights_sha256"])
        self.assertEqual(model.optimizer.get_config(),ref["optimizer_config"])
        p.d.baseline.validate_probabilities(model(np.ones((1,60,149),np.float32),training=False).numpy(),1)

    def test_seed42_batch_order_is_deterministic_with_same_factory(self):
        marker = np.arange(578,dtype=np.int64)
        orders = []
        for _ in range(2):
            p.d.build_condition(0.,42)
            data = p.d.baseline.dataset(marker[:,None],marker,True,42)
            orders.append([np.concatenate([y.numpy() for _,y in data]) for _ in range(3)])
        for a,b in zip(*orders):
            np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(np.sort(a),marker)

    def test_generalization_gap_metrics(self):
        result = p.gaps(dict(train=dict(accuracy=.4,macro_f1=.3),val=dict(accuracy=.15,macro_f1=.1)))
        self.assertAlmostEqual(result["accuracy"],.25)
        self.assertAlmostEqual(result["macro_f1"],.2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
