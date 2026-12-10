# Full source closure

The previous seven-Python-file delta was incomplete. All five reported missing modules are now included.

66 Python modules are staged, including function-local imports and subprocess-launched source helpers. The closure includes authoring/acquisition/training utilities because the existing inference imports them; **do not execute those CLI actions to integrate inference**.

Additional Python source files relative to that delta:

- `scripts/acquire_asl_citizen.py`
- `scripts/acquire_phase3_samples.py`
- `scripts/analyze_landmark_quality.py`
- `scripts/asl_ctc_runtime.py`
- `scripts/asl_recording_safety.py`
- `scripts/asl_skeleton_overlay.py`
- `scripts/asl_streaming.py`
- `scripts/auto_asl_webcam.py`
- `scripts/camera_framing_readiness.py`
- `scripts/check_asl_citizen_policy_seed42.py`
- `scripts/check_handoff_imports.py`
- `scripts/collect_geometry_trials.py`
- `scripts/compare_asl_citizen_dropout.py`
- `scripts/ctc_stride2_layers.py`
- `scripts/diagnose_asl_citizen_stability.py`
- `scripts/diagnose_asl_webcam.py`
- `scripts/explore_dataset.py`
- `scripts/export_integration_samples.py`
- `scripts/extract_landmarks_batch.py`
- `scripts/five_letter_core.py`
- `scripts/focused_repair_core.py`
- `scripts/freeze_live_sprint.py`
- `scripts/guided_asl_check.py`
- `scripts/inspect_videos.py`
- `scripts/motion_contrast_repair.py`
- `scripts/owner_five_letters.py`
- `scripts/phase3_metrics.py`
- `scripts/phase4_word_ablation.py`
- `scripts/plan_asl_citizen_vocabulary.py`
- `scripts/prepare_asl_citizen_metadata.py`
- `scripts/prepare_fsboard_ctc_targets.py`
- `scripts/prepare_gru_dataset.py`
- `scripts/quick_six_core.py`
- `scripts/quick_six_mlp.py`
- `scripts/quick_six_webcam.py`
- `scripts/run_asl_citizen_patience.py`
- `scripts/run_asl_citizen_scheduler.py`
- `scripts/sanity_check_asl_citizen_40.py`
- `scripts/shoulder_xy_features.py`
- `scripts/sprint_ctc_decode.py`
- `scripts/stage_five_tfjs.py`
- `scripts/test_asl_citizen_policy_seed42.py`
- `scripts/test_asl_citizen_scheduler.py`
- `scripts/test_asl_citizen_webcam.py`
- `scripts/test_asl_webcam.py`
- `scripts/test_compositional_captions.py`
- `scripts/test_landmark_extraction.py`
- `scripts/test_shoulder_xy_features.py`
- `scripts/tm_caption_repair.py`
- `scripts/train_asl_citizen_40.py`
- `scripts/train_asl_citizen_shoulder_xy.py`
- `scripts/train_fsboard_ctc_pilot.py`
- `scripts/train_gru_baseline.py`
- `scripts/unified_six_engine.py`
- `scripts/validate_geometry_webcam.py`
- `scripts/webcam_diagnostic_metrics.py`
- `scripts/webcam_framing_gate.py`
- `scripts/word40_eval_core.py`
- `scripts/word_geometry_motion.py`

`dependencies.json` gives every edge and installed third-party version. Dynamic import in the verifier is restricted to that enumerated module list.
