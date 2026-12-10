Configuration
=============

Generate editable templates from the installed package:

.. code-block:: bash

   sylseg-config --offline
   sylseg-config --online
   sylseg-config --online --output settings/online.yaml

Use ``--force`` only to overwrite an existing file. Missing keys use defaults;
unknown keys are rejected. Paths are interpreted relative to the working
directory unless absolute. Quote dated checkpoint versions.

.. code-block:: python

   from sylseg import process_subject, OfflineConfig
   config = OfflineConfig.from_yaml("offline.yaml")
   onsets, offsets = process_subject(WAV_FOLDER="recording.wav", config=config)

.. code-block:: bash

   python -m sylseg.online_inference --config online.yaml --wav replay.wav

Explicit non-null offline legacy arguments override YAML values. Online CLI
options override corresponding YAML fields; ``--rms-threshold`` also disables
calibration and requires replay. Explicit ``--checkpoint`` wins over version
selection; explicit ``--model-version`` otherwise triggers retrieval even if
a custom checkpoint was set in YAML. Replay disables outgoing UDP.

The following tables describe all 118 settings. Advanced detector settings
should be changed cautiously and validated against annotated recordings.
The four confidence weights must sum to one.

Offline settings
----------------

.. list-table::
   :header-rows: 1
   :widths: 36 20 44

   * - Parameter
     - Default
     - Purpose
   * - ``model_version``
     - ``null``
     - Dated checkpoint version or latest; null selects the default.
   * - ``checkpoint``
     - ``null``
     - Explicit local checkpoint path; overrides retrieval.
   * - ``local_files_only``
     - ``false``
     - Restrict checkpoint and Whisper resource loading to local files.
   * - ``device``
     - ``auto``
     - Device: auto (CUDA or CPU), cpu, cuda or mps.
   * - ``cpu_threads``
     - ``null``
     - Optional process-wide PyTorch CPU thread count.
   * - ``onset_threshold``
     - ``0.5``
     - Onset probability threshold, 0 to 1.
   * - ``offset_threshold``
     - ``0.5``
     - Offset probability threshold, 0 to 1.
   * - ``merge_distance_ms``
     - ``20.0``
     - Maximum distance for merging nearby onset and offset borders, in ms.

Online settings
---------------

.. list-table::
   :header-rows: 1
   :widths: 36 20 44

   * - Parameter
     - Default
     - Purpose
   * - ``sample_rate``
     - ``16000``
     - Audio sample rate; must be 16000 Hz.
   * - ``mic_block_ms``
     - ``5.0``
     - Microphone block duration in ms.
   * - ``audio_device``
     - ``null``
     - Audio input device selection; null uses default.
   * - ``rms_threshold``
     - ``2200.0``
     - Initial RMS threshold in PCM16 units.
   * - ``calibration_peak_rms``
     - ``null``
     - Optional calibration peak RMS reference.
   * - ``rms_stream_scale_trigger``
     - ``2.0``
     - Streaming RMS scale-change trigger ratio.
   * - ``rms_stream_peak_window_ms``
     - ``400.0``
     - Window for streaming peak RMS estimation in ms.
   * - ``calibration_enabled``
     - ``true``
     - Enable startup calibration.
   * - ``calibration_wav_path``
     - ``null``
     - Optional calibration recording path.
   * - ``calibration_quiet_sec``
     - ``0.8``
     - Initial quiet calibration duration in seconds.
   * - ``calibration_end_silence_sec``
     - ``1.6``
     - Silence duration ending calibration in seconds.
   * - ``calibration_max_sec``
     - ``15.0``
     - Maximum calibration duration in seconds.
   * - ``calibration_max_attempts``
     - ``3``
     - Maximum calibration attempts.
   * - ``calibration_min_peaks``
     - ``5``
     - Minimum calibration peaks.
   * - ``calibration_peak_gap_ms``
     - ``180.0``
     - Minimum gap between calibration peaks in ms.
   * - ``calibration_valley_ratio``
     - ``0.7``
     - Calibration valley-to-peak ratio.
   * - ``calibration_noise_mult``
     - ``2.8``
     - Calibration noise gate multiplier.
   * - ``calibration_activity_min_rms``
     - ``250.0``
     - Minimum calibration activity RMS.
   * - ``calibration_peak_above_gate``
     - ``1.5``
     - Minimum peak relative to activity gate.
   * - ``calibration_peak_fraction``
     - ``0.5``
     - Fraction of calibration peak used for threshold.
   * - ``calibration_save_diagnostics``
     - ``true``
     - Save calibration diagnostic artifacts.
   * - ``calibration_save_wav``
     - ``false``
     - Save calibration WAV.
   * - ``min_segment_ms``
     - ``60.0``
     - Minimum segment duration in ms.
   * - ``required``
     - ``8``
     - Required onset/offset pairs (1–255).
   * - ``low_confidence_max``
     - ``0.25``
     - Maximum confidence considered low.
   * - ``rms_confirm_min_frames``
     - ``2``
     - Minimum frames confirming RMS crossing.
   * - ``rms_confirm_depth_fraction``
     - ``0.22``
     - Required crossing depth fraction.
   * - ``rms_confirm_min_depth``
     - ``180.0``
     - Minimum absolute crossing depth in RMS units.
   * - ``rms_candidate_max_wait_ms``
     - ``120.0``
     - Maximum wait for RMS candidate confirmation in ms.
   * - ``rms_shape_median_frames``
     - ``1``
     - RMS shape median frames; currently must be 1.
   * - ``rms_shape_drop_fraction``
     - ``0.3``
     - Required RMS shape drop fraction.
   * - ``rms_shape_rebound_fraction``
     - ``0.25``
     - Required RMS shape rebound fraction.
   * - ``rms_shape_rebound_frames``
     - ``3``
     - Frames for RMS rebound confirmation.
   * - ``model_onset_shape_match_ms``
     - ``40.0``
     - Model onset to acoustic shape matching tolerance in ms.
   * - ``model_onset_support_window_ms``
     - ``120.0``
     - Acoustic support window for model onset in ms.
   * - ``model_onset_rise_fraction``
     - ``0.2``
     - Required onset rise fraction.
   * - ``model_onset_rise_min_rms``
     - ``120.0``
     - Minimum onset rise in RMS units.
   * - ``model_onset_rise_frames``
     - ``3``
     - Frames for onset rise confirmation.
   * - ``conf_slope_scale``
     - ``1800.0``
     - Slope normalization scale for confidence.
   * - ``conf_distance_scale``
     - ``1000.0``
     - Distance normalization scale for confidence.
   * - ``vad_mode``
     - ``3``
     - WebRTC aggressiveness mode, 0–3.
   * - ``vad_frame_ms``
     - ``20``
     - WebRTC frame duration: 10, 20 or 30 ms.
   * - ``vad_confirm_frames``
     - ``3``
     - Frames confirming speech.
   * - ``vad_min_rms``
     - ``220.0``
     - Minimum RMS for VAD support.
   * - ``vad_support_window_ms``
     - ``120.0``
     - VAD speech support window in ms.
   * - ``vad_tolerance_ms``
     - ``20.0``
     - VAD boundary tolerance in ms.
   * - ``vad_min_support_frames``
     - ``3``
     - Minimum supporting VAD frames.
   * - ``vad_min_support_ratio``
     - ``0.35``
     - Minimum proportion of supporting VAD frames.
   * - ``vad_onset_lookahead_ms``
     - ``100.0``
     - Onset VAD lookahead in ms.
   * - ``vad_offset_grace_ms``
     - ``60.0``
     - Offset VAD grace period in ms.
   * - ``vad_request_recent_ms``
     - ``40.0``
     - Recency window for VAD model requests in ms.
   * - ``vad_model_result_recent_ms``
     - ``60.0``
     - Recency window for VAD model results in ms.
   * - ``activity_min_rms``
     - ``180.0``
     - Minimum weak activity RMS.
   * - ``activity_noise_mult``
     - ``2.8``
     - Weak activity noise multiplier.
   * - ``activity_noise_floor``
     - ``70.0``
     - Weak activity noise floor.
   * - ``activity_min_frames``
     - ``2``
     - Minimum frames for weak activity.
   * - ``activity_release_frames``
     - ``3``
     - Frames releasing weak activity.
   * - ``noise_alpha``
     - ``0.97``
     - Noise estimate smoothing coefficient.
   * - ``noise_update_max_mult``
     - ``1.5``
     - Maximum noise-update multiplier.
   * - ``checkpoint``
     - ``./ckp/best_syllable_ckp.pth``
     - Local checkpoint path; default sentinel triggers retrieval.
   * - ``model_device``
     - ``auto``
     - Model device: auto, cpu, cuda or mps; auto checks CUDA then MPS then CPU.
   * - ``cpu_threads``
     - ``2``
     - PyTorch CPU thread count.
   * - ``rms_cpu_core_ids``
     - ``null``
     - Optional logical CPU IDs for RMS thread (Linux).
   * - ``model_cpu_core_ids``
     - ``null``
     - Optional logical CPU IDs for model thread (Linux).
   * - ``model_probability_threshold``
     - ``0.75``
     - Model boundary probability threshold.
   * - ``model_peak_reset_ratio``
     - ``0.4``
     - Probability peak reset ratio.
   * - ``model_peak_min_distance_ms``
     - ``60.0``
     - Minimum model peak separation in ms.
   * - ``model_context_sec``
     - ``3.0``
     - Model context duration in seconds.
   * - ``model_min_context_ms``
     - ``160.0``
     - Minimum model context in ms.
   * - ``model_right_context_ms``
     - ``80.0``
     - Model right context in ms.
   * - ``model_active_refresh_ms``
     - ``220.0``
     - Active model refresh interval in ms.
   * - ``model_result_max_age_ms``
     - ``1400.0``
     - Maximum age of model result in ms.
   * - ``model_activity_support_ms``
     - ``130.0``
     - Model activity support window in ms.
   * - ``model_search_pad_ms``
     - ``170.0``
     - Model search padding in ms.
   * - ``model_finish_grace_sec``
     - ``1.1``
     - Grace period for model completion in seconds.
   * - ``low_crossing_wait_ms``
     - ``120.0``
     - Wait for low-confidence crossing arbitration in ms.
   * - ``low_crossing_match_ms``
     - ``60.0``
     - Matching tolerance for low-confidence crossing in ms.
   * - ``low_crossing_rms_recovery``
     - ``false``
     - Enable RMS recovery for low-confidence crossings.
   * - ``output_dir``
     - ``./Online_Test_Results_RMS_Parallel_Model``
     - Root output directory.
   * - ``wav``
     - ``null``
     - WAV replay path; null selects live input.
   * - ``trials``
     - ``0``
     - Trial limit; zero means unlimited live trials or one replay trial.
   * - ``inter_trial_pause_sec``
     - ``3.0``
     - Pause between trials in seconds.
   * - ``save_excel``
     - ``true``
     - Enable Excel output.
   * - ``self_test``
     - ``false``
     - Run synthetic self-test instead of inference.
   * - ``udp_ip``
     - ``127.0.0.1``
     - Outgoing UDP destination address.
   * - ``udp_port``
     - ``5005``
     - Outgoing UDP destination port.
   * - ``listen_ip``
     - ``0.0.0.0``
     - Incoming UDP bind address.
   * - ``listen_port``
     - ``5006``
     - Incoming UDP listening port.
   * - ``no_udp``
     - ``true``
     - Disable outgoing UDP; replay always disables it.
   * - ``model_version``
     - ``null``
     - Checkpoint version or latest; null uses default.
   * - ``local_files_only``
     - ``false``
     - Restrict checkpoint retrieval to local cache.
   * - ``rms_quiet_edge_frames``
     - ``2``
     - Quiet-edge RMS frame count.
   * - ``rms_onset_backtrack_frames``
     - ``2``
     - RMS onset backtracking frames.
   * - ``conf_slope_weight``
     - ``0.1``
     - Slope confidence weight.
   * - ``conf_distance_weight``
     - ``0.5``
     - Distance confidence weight.
   * - ``conf_contrast_weight``
     - ``0.1``
     - Contrast confidence weight.
   * - ``conf_persistence_weight``
     - ``0.3``
     - Persistence confidence weight.
   * - ``model_internal_wait_ms``
     - ``900.0``
     - Wait for internal model split in ms.
   * - ``model_internal_drop_fraction``
     - ``0.12``
     - Internal split drop fraction.
   * - ``model_internal_rebound_fraction``
     - ``0.08``
     - Internal split rebound fraction.
   * - ``model_internal_match_ms``
     - ``60.0``
     - Internal model boundary matching tolerance in ms.
   * - ``model_internal_head_gap_ms``
     - ``40.0``
     - Internal split head gap in ms.
   * - ``use_cuda_amp``
     - ``true``
     - Enable CUDA automatic mixed precision.
   * - ``model_fail_fast``
     - ``true``
     - Stop on model failure when enabled.
   * - ``vad_audit_rejected``
     - ``true``
     - Audit rejected VAD boundaries.
   * - ``post_trial_record_sec``
     - ``1.0``
     - Extra recording after final offset in seconds.
   * - ``rms_onset_color``
     - ``green``
     - Plot color for RMS onsets.
   * - ``rms_offset_color``
     - ``red``
     - Plot color for RMS offsets.
   * - ``model_onset_color``
     - ``blue``
     - Plot color for model onsets.
   * - ``model_offset_color``
     - ``black``
     - Plot color for model offsets.
