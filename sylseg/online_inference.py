#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov 19 15:15:20 2026
@author: vahid
"""


from __future__ import annotations
import argparse
import bisect
import csv
from collections import deque
import webrtcvad
import os
import json
import queue
import socket
import struct
import threading
import time
import wave
from dataclasses import dataclass, asdict, replace, fields
import yaml
from datetime import datetime
from pathlib import Path
import numpy as np


# Retained exact trained-model imports, without substituting another model.
# Optional only so a no-checkpoint SELF_TEST can work on a different machine.
try:
    import torch
    import torch.nn as nn
    from transformers import WhisperModel, WhisperConfig, WhisperFeatureExtractor
    _MODEL_IMPORT_ERROR = None
except (ImportError, OSError) as ex:
    _MODEL_IMPORT_ERROR = ex



# Supplied ASR-only architecture, embedded for standalone replay.
if _MODEL_IMPORT_ERROR is None:
    class GRBASPredictor(nn.Module):
        """
        Onset/Offset boundary detection model (NO class labels).
        ASR-only feature representation.

        Inputs:
          asr_mel_feature: (B, 1, 80, N) or (B, 80, N)
          wav:            (B, 1, L)        # kept for compatibility, not used as feature stream
          stft_features:  (B, 3F, T)       # kept only to preserve the original call signature and frame length

        Outputs:
          onset_logits:  (B, T)
          offset_logits: (B, T)
        """
        def __init__(
            self,
            asr_model,
            decoder_input_ids,
            ssl_out_dim,
            dropout_concat: float = 0.40,
            lstm_dropout: float = 0.40,
            local_conv_channels: int = 64,   # NEW: width of local-context CNN
            lstm_hidden: int = 64,            # CHANGED: 16 -> 64
        ):
            super().__init__()
            self.asr_model = asr_model
            self.decoder_input_ids = decoder_input_ids
            self.bottleneck_dim = 120
            self.features_out = ssl_out_dim
            self.asr_weight = nn.Parameter(torch.rand(3), requires_grad=True)

            def make_adapter():
                return nn.Sequential(
                    nn.Linear(self.features_out, self.bottleneck_dim),
                    nn.LeakyReLU(0.05),
                    nn.LayerNorm(self.bottleneck_dim),
                )

            self.adapter_10 = make_adapter()
            self.adapter_11 = make_adapter()
            self.adapter_12 = make_adapter()

            self.dropout = nn.Dropout(p=float(dropout_concat))

            # ---- local-context CNN -----------------------------------------------
            # Boundaries are local acoustic transients. A short 1D conv stack right
            # before the LSTM helps the model emphasize CHANGE in features rather
            # than steady-state speech vs silence.
            concat_dim = 120  # 120 (ASR only)
            self.local_conv = nn.Sequential(
                nn.Conv1d(concat_dim, local_conv_channels, kernel_size=5, padding=2),
                nn.GELU(),
                nn.BatchNorm1d(local_conv_channels),
                nn.Dropout(p=0.20),
                nn.Conv1d(local_conv_channels, local_conv_channels, kernel_size=3, padding=1),
                nn.GELU(),
                nn.BatchNorm1d(local_conv_channels),
            )
            # -----------------------------------------------------------------------

            self.downstream_lstm = nn.LSTM(
                input_size=local_conv_channels,            # 128
                hidden_size=lstm_hidden,                   # 64
                num_layers=1, #was 2
                bidirectional=False,
                batch_first=True,
                dropout=float(lstm_dropout),)
            
            bilstm_out_dim = lstm_hidden               # 128 it was==> 2 * lstm_hidden for bi-lstm
            self.onset_head = nn.Linear(bilstm_out_dim, 1, bias=True)
            self.offset_head = nn.Linear(bilstm_out_dim, 1, bias=True)


        @staticmethod
        def _align_time(x: torch.Tensor, T: int) -> torch.Tensor:
            B, Tsrc, D = x.shape
            if Tsrc == T:
                return x
            if Tsrc > T:
                return x[:, :T, :]
            pad_len = T - Tsrc
            last = x[:, -1:, :].repeat(1, pad_len, 1)
            return torch.cat([x, last], dim=1)

        def forward(self, asr_mel_feature, wav, stft_features):
            if asr_mel_feature.dim() == 4 and asr_mel_feature.shape[1] == 1:
                asr_in = asr_mel_feature.squeeze(1)
            else:
                asr_in = asr_mel_feature

            B = asr_in.shape[0]
            T = stft_features.shape[2]

            dec_ids = self.decoder_input_ids
            if dec_ids.shape[0] != B:
                dec_ids = dec_ids.repeat(B, 1)
            asr_out = self.asr_model(asr_in, decoder_input_ids=dec_ids, output_hidden_states=True)
            ha = asr_out.encoder_hidden_states
            asr_new = torch.stack(
                [
                    self.adapter_10(ha[-1]),
                    self.adapter_11(ha[-2]),
                    self.adapter_12(ha[-3]),
                ],
                dim=-1,
            )                                                      # (B,Tasr,120,3)
            w_asr = nn.functional.softmax(self.asr_weight, dim=0).view(3, 1)
            asr_x = torch.matmul(asr_new, w_asr).squeeze(-1)       # (B,Tasr,120)
            asr_x = self._align_time(asr_x, T)

            x = asr_x                                             # (B,T,120)
            x = self.dropout(x)

            # ---- local-context CNN expects (B,C,T) -------------------------------
            x = x.transpose(1, 2)                                  # (B,120,T)
            x = self.local_conv(x)                                 # (B,128,T)
            x = x.transpose(1, 2)                                  # (B,T,128)
            # ----------------------------------------------------------------------

            x, _ = self.downstream_lstm(x)                         # (B,T,128)
            onset_logits = self.onset_head(x).squeeze(-1)          # (B,T)
            offset_logits = self.offset_head(x).squeeze(-1)        # (B,T)
            return onset_logits, offset_logits


# ====================== EDIT ALL SETTINGS HERE ==============================
# Audio: int16 mono at 16000 Hz. Compute 25-ms RMS every 20 ms.
SAMPLE_RATE = 16000
MIC_BLOCK_MS = 5.0                   # Microphone audio callback size in ms
AUDIO_DEVICE = None                 # None: default input device; or device ID/name
RMS_WINDOW_SAMPLES = 400            # 25-ms analysis window
RMS_HOP_SAMPLES = 320               # 20-ms frame hop

# The detector is unchanged AFTER startup calibration. This value is a FALLBACK
# only if calibration is disabled or WAV replay has no calibration reference.
RMS_THRESHOLD = 2200.0

# Streaming RMS amplitude normalization ONLY when experimental peaks are much
# louder than those observed in calibration. The reference comes from the
# startup calibration; no reference means that normalization is disabled.
RMS_STREAM_SCALE_TRIGGER = 2.0         # Scale only when recent peak > 2x calibration maximum
RMS_STREAM_PEAK_WINDOW_MS = 400.0     # Causal 400-ms local peak, updated every 20-ms RMS frame

# ===================== STARTUP MICROPHONE CALIBRATION =========================
# Live calibration sequences end on UDP TRIAL_END with byte[3] == 1.
# A valid byte[3] == 1 END finishes calibration; the next trial is experimental.
# Calibration records RMS only: no model inference or border sends.
CALIBRATION_ENABLED = True
CALIBRATION_WAV_PATH = None         # Optional 16k mono PCM16 example WAV; None=live mic
CALIBRATION_QUIET_SEC = 0.80        # Initial quiet microphone baseline before 'COUNT NOW'
CALIBRATION_END_SILENCE_SEC = 1.60  # Automatically stop after this much silence
CALIBRATION_MAX_SEC = 15.0         # Maximum duration per attempt
CALIBRATION_MAX_ATTEMPTS = 3       # Inadequate peaks: ask user to repeat
CALIBRATION_MIN_TOTAL_PEAKS = 5    # At least 5 peaks, including the discarded first
CALIBRATION_PEAK_GAP_MS = 180.0    # Minimum separation between distinct RMS peaks
CALIBRATION_VALLEY_RATIO = 0.70    # Trough must fall below 70% of weaker neighboring peak
CALIBRATION_NOISE_MULT = 2.8       # Activity threshold relative to initial quiet RMS
CALIBRATION_MIN_ACTIVITY_RMS = 250.0       #was 120.0   
CALIBRATION_PEAK_ABOVE_GATE = 1.50 #was 1.20 # Reject spurious small above-noise bumps
CALIBRATION_PEAK_FRACTION = 0.50   # Pink level = quiet RMS + 0.5*(peak - quiet RMS)
CALIBRATION_SAVE_DIAGNOSTICS = True  # JSON, peak TSV and RMS+pink-level PDF
CALIBRATION_SAVE_WAV = False       # Opt in to saving the participant's example audio
MIN_SEGMENT_MS = 60.0              #was 100.0      Minimum accepted onset-to-offset duration
BORDERS_PER_TRIAL = 8               # Exactly 8 ON + 8 OFF to finish a trial

# Two-sided, multi-frame RMS CROSSING CONFIRMATION. A single threshold crossing
# is only a candidate; RMS may publish a border only when the signal moves
# meaningfully past the calibrated threshold AND remains on that side for
# enough consecutive frames. Shallow reversals go to the trained model.
RMS_CONFIRM_MIN_FRAMES = 2          # 2 x 20ms analysis frames (one extra frame of lookahead)
RMS_CONFIRM_DEPTH_FRACTION = 0.22  # Require 22% beyond the calibrated threshold
RMS_CONFIRM_MIN_DEPTH = 180.0     # Also require at least this many PCM16 RMS units
RMS_CANDIDATE_MAX_WAIT_MS = 120.0 # Slow/shallow crossings -> model after max wait
RMS_QUIET_EDGE_FRAMES = 2          # Consecutive raw-RMS frames near the noise floor
RMS_ONSET_BACKTRACK_FRAMES = 2      # Recover up to 40 ms of a rising onset after quiet

# Local peak/valley detector, including brief dips below the orange threshold.
# Local percentage checks use unsmoothed RMS; original
# 25-ms/20-ms RMS, threshold crossings, calibration, and UDP timing stay intact.
RMS_SHAPE_MEDIAN_FRAMES = 1            # Raw 25-ms RMS: do not erase narrow valleys
RMS_SHAPE_DROP_FRACTION = 0.30         # At least 30% below the immediately preceding local peak
RMS_SHAPE_REBOUND_FRACTION = 0.25      # At least 25% above the following valley
RMS_SHAPE_REBOUND_FRAMES = 3          # 3 consecutive 20ms frames of rebound

# Model ONSET acceptance requires an actual new-syllable acoustic transition.
# Verified above-threshold valleys, substantial threshold re-entry, or a
# persistent rise from low-energy speech can validate it. These guards apply
# to model onsets; high-confidence RMS borders use the existing pipeline.
MODEL_ONSET_SHAPE_MATCH_MS = 40.0      # Valley-to-model boundary alignment
MODEL_ONSET_SUPPORT_WINDOW_MS = 120.0 # Inspect local past and right context
MODEL_ONSET_RISE_FRACTION = 0.20      # At least 20% above pre-onset low RMS
MODEL_ONSET_RISE_MIN_RMS = 120.0      # Required absolute rise in PCM16 RMS
MODEL_ONSET_RISE_FRAMES = 3           # 60ms sustained rise (not a 1-frame tick)

# Score is a heuristic confidence, NOT a calibrated probability. Unlike the
# old crossing-frame-only score, this includes strongest follow-through,
# consecutive duration, crossing slope and pre-crossing contrast.
LOW_CONFIDENCE_THRESHOLD = 0.25
CONFIDENCE_SLOPE_SCALE = 1800.0
CONFIDENCE_DISTANCE_SCALE = 1000.0
CONFIDENCE_SLOPE_WEIGHT = 0.10     # Score weights sum to 1.0
CONFIDENCE_DISTANCE_WEIGHT = 0.50 # Follow-through excursion beyond threshold
CONFIDENCE_CONTRAST_WEIGHT = 0.10
CONFIDENCE_PERSISTENCE_WEIGHT = 0.30
#what parameter 
# Important: QUIET SPEECH CAN NEVER CROSS 2200. These parameters identify
# low-energy speech-like frames below 2200 and pass their regions to the model.
# This is a candidate *activity gate*, not an RMS-to-UDP border decision.
WEAK_ACTIVITY_MIN_RMS = 180.0        # Below this: never invoke model
WEAK_ACTIVITY_NOISE_MULT = 2.8      # Require RMS > estimated quiet noise * multiplier
WEAK_ACTIVITY_NOISE_FLOOR = 70.0    # Minimum reference quiet RMS for noise multiplier
WEAK_ACTIVITY_MIN_FRAMES = 2        # Consecutive 20-ms weak frames needed to trigger
WEAK_ACTIVITY_RELEASE_FRAMES = 3    # Frames without weak activity before the region ends
WEAK_NOISE_UPDATE_ALPHA = 0.97      # EMA only during apparent quiet, not speech
WEAK_NOISE_UPDATE_MAX_MULT = 1.5    # Ignore high-RMS speech when adapting noise

# REQUIRED WebRTC speech gate, shared by BOTH RMS borders and model fallback.
# WebRTC always consumes real, contiguous PCM16 mono 20-ms audio frames.
VAD_MODE = 3                       # 0 = lenient, 3 = strictest WebRTC mode
VAD_FRAME_MS = 20                 # Valid WebRTC lengths: 10, 20 or 30 milliseconds
VAD_CONFIRM_SPEECH_FRAMES = 3     # Require 60ms of sustained WebRTC speech to reject short noise clicks
VAD_MIN_RMS = 220.0               # Additional guard against steady low-level noise
VAD_SUPPORT_WINDOW_MS = 120.0    # Speech-side neighborhood for verifying a border
VAD_BOUNDARY_TOLERANCE_MS = 20.0  # Allow one VAD frame tolerance at the border
VAD_MIN_SUPPORT_FRAMES = 3        # >=60ms positive VAD near the candidate; rejects 20-40ms noise pops
VAD_MIN_SUPPORT_RATIO = 0.35     # Minimum fraction VAD-positive in checked neighborhood
VAD_ONSET_LOOKAHEAD_MS = 100.0   # How long to wait to confirm speech after onset candidate
VAD_OFFSET_GRACE_MS = 60.0       # Allow an offset shortly after last voiced VAD frame
VAD_REQUEST_RECENT_MS = 40.0     # Weak model requests must have CURRENT confirmed speech
VAD_MODEL_RESULT_RECENT_MS = 60.0 # Never emit delayed model borders deep in silence
VAD_AUDIT_REJECTED = True        # Store VAD-denied requests and borders in audit TSV

# Neural fallback: only triggered by uncertain *crossings* or quiet activity.
MODEL_CHECKPOINT = './ckp/best_syllable_ckp.pth'
#MODEL_DEVICE = 'auto'                # 'auto', 'cpu', 'mps' or 'cuda'

MODEL_DEVICE = 'auto'
MODEL_CPU_THREADS = 2               # Torch intra-op CPU threads for model (RMS remains free)
# Optional true Linux per-thread CPU affinity. Example for 4+ available CPUs:
# RMS_CPU_CORE_IDS = (0,) and MODEL_CPU_CORE_IDS = (1, 2).
# None = let the OS choose; on macOS affinity is not available here.
RMS_CPU_CORE_IDS = None             # Linux only, tuple of logical CPU IDs or None
MODEL_CPU_CORE_IDS = None           # Linux only, tuple of logical CPU IDs or None
MODEL_PROBABILITY_THRESHOLD = 0.75  # More selective model border sigmoid peak
MODEL_PEAK_RESET_RATIO = 0.40       # New prob peak after probability falls below 40% of peak
MODEL_PEAK_MIN_DISTANCE_MS = 60.0   # Suppress near-duplicate probability peaks
MODEL_CONTEXT_SEC = 3.0            # Audio passed to model (includes history)
MODEL_MIN_CONTEXT_MS = 160.0        # Wait for enough real audio before scheduling
MODEL_RIGHT_CONTEXT_MS = 80.0       # Tiny right context for uncertain onset/offset
MODEL_ACTIVE_REFRESH_MS = 220.0     # Refresh while weak acoustic activity continues
MODEL_RESULT_MAX_AGE_MS = 1400.0    # Ignore old model borders arriving too late for UDP
MODEL_ACTIVITY_SUPPORT_MS = 130.0   # Model peaks must lie near flagged weak frames
MODEL_SEARCH_PAD_MS = 170.0         # Examine peaks around uncertain low-RMS region
MODEL_WORKER_MAX_PENDING = 1        # Single replaceable slot, never unbounded FIFO
MODEL_INTERNAL_WAIT_MS = 900.0      # Bound how long later borders wait for an internal split
MODEL_INTERNAL_DROP_FRACTION = 0.12 # Minimum dip for a model request, from 120 ms of history
MODEL_INTERNAL_REBOUND_FRACTION = 0.08  # Two adjacent voiced RMS frames must recover
MODEL_INTERNAL_MATCH_MS = 60.0      # Both model heads must peak near the same RMS dip
MODEL_INTERNAL_HEAD_GAP_MS = 40.0
MODEL_FINISH_GRACE_SEC = 1.1       # At end of WAV/trial, briefly drain neural results

# LOW-CONFIDENCE ARBITRATION: model-only, NOT automatic RMS recovery.
# The clock starts at FOLLOW-THROUGH classification, not at the original raw
# crossing, so the worker receives a real opportunity to respond. Later RMS
# borders remain ordered, but this wait is bounded.
LOW_CROSSING_MODEL_WAIT_MS = 120.0
LOW_CROSSING_MODEL_MATCH_MS = 60.0
LOW_CROSSING_USE_RMS_IF_NO_MODEL = False # Crucial: NO shallow-border UDP recovery

USE_CUDA_AMP = True                # Use mixed precision if running on CUDA
MODEL_FAIL_FAST = True             # If checkpoint/model fails, raise; NEVER silently use fake model

# Output and trial sequencing.
OUTPUT_DIR = './Online_Test_Results_RMS_Parallel_Model'
WAV_PATH = None                     # None: microphone; or path to 16k/mono/PCM16 WAV for replay
TRIALS = 0                         # 0: unlimited; WAV with 0 -> one trial
INTER_TRIAL_PAUSE_SEC = 3.0
POST_TRIAL_RECORD_SEC = 1.0          # Record real audio after the last accepted offset
SAVE_EXCEL = True                   # Write xlsx latency and frame diagnostics
SELF_TEST = False                   # Set True to run synthetic tests, no checkpoint needed

# Provenance colors in trialNNNN_acoustic_plot.pdf.
RMS_ONSET_COLOR = 'green'
RMS_OFFSET_COLOR = 'red'
MODEL_ONSET_COLOR = 'blue'
MODEL_OFFSET_COLOR = 'black'

# Outgoing UDP: magic, type, syllable, trial index, uint32 classifier clock (ms).
UDP_TARGET_IP = '127.0.0.1'
UDP_TARGET_PORT = 5005
UDP_LISTEN_IP = '0.0.0.0'           # Bind locally for TRIAL_END/BLOCK_END
UDP_LISTEN_PORT = 5006
UDP_MAGIC = 0xAB
UDP_TYPE_OFFSET = 0
UDP_TYPE_ONSET = 1
UDP_SYLLABLE_UNKNOWN = 0
UDP_RESERVED = 0                     # Reserved field for incoming control packets
UDP_STRUCT_FORMAT = '<BBBBI'
DISABLE_UDP_SEND = True



WIN_LENGTH = RMS_WINDOW_SAMPLES
HOP_LENGTH = RMS_HOP_SAMPLES


@dataclass
class Settings:
    sample_rate: int = SAMPLE_RATE
    mic_block_ms: float = MIC_BLOCK_MS
    audio_device: object = AUDIO_DEVICE
    rms_threshold: float = RMS_THRESHOLD
    calibration_peak_rms: float | None = None
    rms_stream_scale_trigger: float = RMS_STREAM_SCALE_TRIGGER
    rms_stream_peak_window_ms: float = RMS_STREAM_PEAK_WINDOW_MS
    calibration_enabled: bool = CALIBRATION_ENABLED
    calibration_wav_path: str | None = CALIBRATION_WAV_PATH
    calibration_quiet_sec: float = CALIBRATION_QUIET_SEC
    calibration_end_silence_sec: float = CALIBRATION_END_SILENCE_SEC
    calibration_max_sec: float = CALIBRATION_MAX_SEC
    calibration_max_attempts: int = CALIBRATION_MAX_ATTEMPTS
    calibration_min_peaks: int = CALIBRATION_MIN_TOTAL_PEAKS
    calibration_peak_gap_ms: float = CALIBRATION_PEAK_GAP_MS
    calibration_valley_ratio: float = CALIBRATION_VALLEY_RATIO
    calibration_noise_mult: float = CALIBRATION_NOISE_MULT
    calibration_activity_min_rms: float = CALIBRATION_MIN_ACTIVITY_RMS
    calibration_peak_above_gate: float = CALIBRATION_PEAK_ABOVE_GATE
    calibration_peak_fraction: float = CALIBRATION_PEAK_FRACTION
    calibration_save_diagnostics: bool = CALIBRATION_SAVE_DIAGNOSTICS
    calibration_save_wav: bool = CALIBRATION_SAVE_WAV
    min_segment_ms: float = MIN_SEGMENT_MS
    required: int = BORDERS_PER_TRIAL
    low_confidence_max: float = LOW_CONFIDENCE_THRESHOLD
    rms_confirm_min_frames: int = RMS_CONFIRM_MIN_FRAMES
    rms_confirm_depth_fraction: float = RMS_CONFIRM_DEPTH_FRACTION
    rms_confirm_min_depth: float = RMS_CONFIRM_MIN_DEPTH
    rms_candidate_max_wait_ms: float = RMS_CANDIDATE_MAX_WAIT_MS
    rms_shape_median_frames: int = RMS_SHAPE_MEDIAN_FRAMES
    rms_shape_drop_fraction: float = RMS_SHAPE_DROP_FRACTION
    rms_shape_rebound_fraction: float = RMS_SHAPE_REBOUND_FRACTION
    rms_shape_rebound_frames: int = RMS_SHAPE_REBOUND_FRAMES
    model_onset_shape_match_ms: float = MODEL_ONSET_SHAPE_MATCH_MS
    model_onset_support_window_ms: float = MODEL_ONSET_SUPPORT_WINDOW_MS
    model_onset_rise_fraction: float = MODEL_ONSET_RISE_FRACTION
    model_onset_rise_min_rms: float = MODEL_ONSET_RISE_MIN_RMS
    model_onset_rise_frames: int = MODEL_ONSET_RISE_FRAMES
    conf_slope_scale: float = CONFIDENCE_SLOPE_SCALE
    conf_distance_scale: float = CONFIDENCE_DISTANCE_SCALE
    vad_mode: int = VAD_MODE
    vad_frame_ms: int = VAD_FRAME_MS
    vad_confirm_frames: int = VAD_CONFIRM_SPEECH_FRAMES
    vad_min_rms: float = VAD_MIN_RMS
    vad_support_window_ms: float = VAD_SUPPORT_WINDOW_MS
    vad_tolerance_ms: float = VAD_BOUNDARY_TOLERANCE_MS
    vad_min_support_frames: int = VAD_MIN_SUPPORT_FRAMES
    vad_min_support_ratio: float = VAD_MIN_SUPPORT_RATIO
    vad_onset_lookahead_ms: float = VAD_ONSET_LOOKAHEAD_MS
    vad_offset_grace_ms: float = VAD_OFFSET_GRACE_MS
    vad_request_recent_ms: float = VAD_REQUEST_RECENT_MS
    vad_model_result_recent_ms: float = VAD_MODEL_RESULT_RECENT_MS
    activity_min_rms: float = WEAK_ACTIVITY_MIN_RMS
    activity_noise_mult: float = WEAK_ACTIVITY_NOISE_MULT
    activity_noise_floor: float = WEAK_ACTIVITY_NOISE_FLOOR
    activity_min_frames: int = WEAK_ACTIVITY_MIN_FRAMES
    activity_release_frames: int = WEAK_ACTIVITY_RELEASE_FRAMES
    noise_alpha: float = WEAK_NOISE_UPDATE_ALPHA
    noise_update_max_mult: float = WEAK_NOISE_UPDATE_MAX_MULT
    checkpoint: str = MODEL_CHECKPOINT
    model_device: str = MODEL_DEVICE
    cpu_threads: int = MODEL_CPU_THREADS
    rms_cpu_core_ids: tuple | None = RMS_CPU_CORE_IDS
    model_cpu_core_ids: tuple | None = MODEL_CPU_CORE_IDS
    model_probability_threshold: float = MODEL_PROBABILITY_THRESHOLD
    model_peak_reset_ratio: float = MODEL_PEAK_RESET_RATIO
    model_peak_min_distance_ms: float = MODEL_PEAK_MIN_DISTANCE_MS
    model_context_sec: float = MODEL_CONTEXT_SEC
    model_min_context_ms: float = MODEL_MIN_CONTEXT_MS
    model_right_context_ms: float = MODEL_RIGHT_CONTEXT_MS
    model_active_refresh_ms: float = MODEL_ACTIVE_REFRESH_MS
    model_result_max_age_ms: float = MODEL_RESULT_MAX_AGE_MS
    model_activity_support_ms: float = MODEL_ACTIVITY_SUPPORT_MS
    model_search_pad_ms: float = MODEL_SEARCH_PAD_MS
    model_finish_grace_sec: float = MODEL_FINISH_GRACE_SEC
    low_crossing_wait_ms: float = LOW_CROSSING_MODEL_WAIT_MS
    low_crossing_match_ms: float = LOW_CROSSING_MODEL_MATCH_MS
    low_crossing_rms_recovery: bool = LOW_CROSSING_USE_RMS_IF_NO_MODEL
    output_dir: str = OUTPUT_DIR
    wav: str | None = WAV_PATH
    trials: int = TRIALS
    inter_trial_pause_sec: float = INTER_TRIAL_PAUSE_SEC
    save_excel: bool = SAVE_EXCEL
    self_test: bool = SELF_TEST
    udp_ip: str = UDP_TARGET_IP
    udp_port: int = UDP_TARGET_PORT
    listen_ip: str = UDP_LISTEN_IP
    listen_port: int = UDP_LISTEN_PORT
    no_udp: bool = DISABLE_UDP_SEND

    model_version: str | None = None
    local_files_only: bool = False

    rms_quiet_edge_frames: int = RMS_QUIET_EDGE_FRAMES
    rms_onset_backtrack_frames: int = RMS_ONSET_BACKTRACK_FRAMES
    conf_slope_weight: float = CONFIDENCE_SLOPE_WEIGHT
    conf_distance_weight: float = CONFIDENCE_DISTANCE_WEIGHT
    conf_contrast_weight: float = CONFIDENCE_CONTRAST_WEIGHT
    conf_persistence_weight: float = CONFIDENCE_PERSISTENCE_WEIGHT
    model_internal_wait_ms: float = MODEL_INTERNAL_WAIT_MS
    model_internal_drop_fraction: float = MODEL_INTERNAL_DROP_FRACTION
    model_internal_rebound_fraction: float = MODEL_INTERNAL_REBOUND_FRACTION
    model_internal_match_ms: float = MODEL_INTERNAL_MATCH_MS
    model_internal_head_gap_ms: float = MODEL_INTERNAL_HEAD_GAP_MS
    use_cuda_amp: bool = USE_CUDA_AMP
    model_fail_fast: bool = MODEL_FAIL_FAST
    vad_audit_rejected: bool = VAD_AUDIT_REJECTED
    post_trial_record_sec: float = POST_TRIAL_RECORD_SEC
    rms_onset_color: str = RMS_ONSET_COLOR
    rms_offset_color: str = RMS_OFFSET_COLOR
    model_onset_color: str = MODEL_ONSET_COLOR
    model_offset_color: str = MODEL_OFFSET_COLOR

    @classmethod
    def from_yaml(cls, path):
        with Path(path).open(encoding="utf-8") as stream:
            data = yaml.safe_load(stream)

        if data is None:
            data = {}

        if not isinstance(data, dict):
            raise ValueError("Online YAML must contain a mapping")

        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown online settings: {unknown}")

        defaults = cls()

        for name, value in data.items():
            default = getattr(defaults, name)

            if isinstance(default, bool):
                if type(value) is not bool:
                    raise ValueError(f"{name} must be boolean")

            elif isinstance(default, int):
                if type(value) is not int:
                    raise ValueError(f"{name} must be an integer")

            elif isinstance(default, float):
                if type(value) not in (int, float) or not np.isfinite(value):
                    raise ValueError(f"{name} must be a finite number")

            elif isinstance(default, str):
                if not isinstance(value, str):
                    raise ValueError(f"{name} must be a string")

        for name in ("rms_cpu_core_ids", "model_cpu_core_ids"):
            if data.get(name) is not None:
                value = data[name]
                if not isinstance(value, (list, tuple)):
                    raise ValueError(f"{name} must be a list or null")
                if any(type(x) is not int or x < 0 for x in value):
                    raise ValueError(f"Invalid CPU IDs in {name}")
                data[name] = tuple(value)

        for name in ("model_version", "wav", "calibration_wav_path"):
            value = data.get(name)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{name} must be a string or null")

        return validate_settings(cls(**data))

    def to_yaml(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            yaml.safe_dump(
                asdict(self),
                stream,
                sort_keys=False,
                default_flow_style=False,
            )



def validate_settings(p):
    if p.sample_rate != 16000 or WIN_LENGTH != 400 or HOP_LENGTH != 320:
        raise ValueError('The original model requires 16kHz with 400/320 STFT frame geometry')
    if not np.isfinite(p.rms_threshold) or p.rms_threshold <= 0 or p.model_context_sec <= 0 or not 1 <= p.required <= 255:
        raise ValueError('Invalid RMS threshold, model context or border count')
    if p.rms_stream_scale_trigger <= 1 or p.rms_stream_peak_window_ms <= 0:
        raise ValueError('Invalid streaming RMS normalization settings')
    if not (0 < p.calibration_peak_fraction < 1):
        raise ValueError('calibration_peak_fraction must be in (0, 1)')
    if not (0 < p.calibration_valley_ratio < 1):
        raise ValueError('calibration_valley_ratio must be in (0, 1)')
    if (p.calibration_quiet_sec < .2 or p.calibration_end_silence_sec <= 0 or
            p.calibration_max_sec < p.calibration_quiet_sec+p.calibration_end_silence_sec or
            p.calibration_peak_gap_ms <= 0 or p.calibration_min_peaks < 2 or
            p.calibration_max_attempts < 1 or p.calibration_noise_mult <= 1 or
            p.calibration_activity_min_rms <= 0 or p.calibration_peak_above_gate <= 1):
        raise ValueError('Invalid startup RMS calibration settings')
    if not 0 <= p.low_confidence_max <= 1 or not 0 <= p.model_probability_threshold <= 1:
        raise ValueError('Probabilities/confidence must be within 0..1')
    if p.vad_frame_ms not in (10, 20, 30) or not 0 <= p.vad_mode <= 3 or p.vad_confirm_frames < 1:
        raise ValueError('Invalid WebRTC VAD parameters')
    if not 0 <= p.vad_min_support_ratio <= 1 or p.vad_min_support_frames < 1:
        raise ValueError('Invalid WebRTC speech-side support parameters')
    if p.low_crossing_wait_ms < 0 or p.low_crossing_match_ms < 0:
        raise ValueError('Low-confidence crossing arbitration delays must be >= 0')
    if not (1 <= p.rms_confirm_min_frames <= 10 and
            0.0 < p.rms_confirm_depth_fraction <= 1.0 and
            p.rms_confirm_min_depth > 0 and p.rms_candidate_max_wait_ms > 0):
        raise ValueError('Invalid follow-through crossing confirmation settings')
    if (p.rms_shape_median_frames != 1 or
            not 0 < p.rms_shape_drop_fraction < 1 or
            not 0 < p.rms_shape_rebound_fraction < 1 or
            p.rms_shape_rebound_frames < 2 or
            p.model_onset_shape_match_ms <= 0 or
            p.model_onset_support_window_ms < 60 or
            p.model_onset_rise_fraction <= 0 or
            p.model_onset_rise_min_rms <= 0 or
            p.model_onset_rise_frames < 2):
        raise ValueError('Invalid RMS shape/onset acoustic validation parameters')
    if p.activity_min_frames < 1 or p.activity_release_frames < 1:
        raise ValueError('Invalid activity gate frame counts')
    weights = (p.conf_slope_weight, p.conf_distance_weight, p.conf_contrast_weight, p.conf_persistence_weight)
    if any(not np.isfinite(w) or w < 0 for w in weights):
        raise ValueError('Confidence weights must be finite and nonnegative')
    if p.rms_quiet_edge_frames < 1 or p.rms_onset_backtrack_frames < 0:
        raise ValueError('Invalid RMS quiet-edge settings')
    if any(not np.isfinite(v) or v < 0 for v in (p.model_internal_wait_ms, p.model_internal_match_ms, p.model_internal_head_gap_ms, p.post_trial_record_sec)):
        raise ValueError('Invalid timing settings')
    if not 0 < p.model_internal_drop_fraction < 1 or not 0 < p.model_internal_rebound_fraction < 1:
        raise ValueError('Invalid internal split fractions')
    if p.cpu_threads < 1 or p.model_device not in ('auto', 'cpu', 'cuda', 'mps'):
        raise ValueError('Invalid model device or CPU thread count')
    if abs(p.conf_slope_weight + p.conf_distance_weight +
           p.conf_contrast_weight + p.conf_persistence_weight - 1.) > 1e-6:
        raise ValueError('Confidence weights must sum to 1')
    if p.wav is not None and p.trials == 0:
        p.trials = 1
    return p


def optionally_pin_this_thread(cpu_ids, label):
    """On Linux only, pin exactly this *thread* to selected logical CPUs."""
    if cpu_ids is None:
        return
    if not hasattr(os, 'sched_setaffinity') or not hasattr(threading, 'get_native_id'):
        print(f'[CPU] {label}: thread affinity unavailable on this OS; using OS scheduler', flush=True)
        return
    try:
        os.sched_setaffinity(threading.get_native_id(), set(cpu_ids))
        print(f'[CPU] {label}: pinned to logical CPUs {cpu_ids}', flush=True)
    except (OSError, ValueError) as exc:
        print(f'[CPU] {label}: could not set CPU affinity: {exc}', flush=True)


class BlockEnd(Exception): pass
class TrialEnd(Exception): pass


class RemoteListener:
    def __init__(self, ip, port):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((ip, port))
        self.sock.setblocking(False)
        self.pending = {}
        self.block_end = None
        self.calibration_ends = deque()
        self.seen_trial_ends = set()

    def poll(self, trial_no, accept=True):
        while True:
            try:
                data, _ = self.sock.recvfrom(65535)
            except BlockingIOError:
                break
            if len(data) != struct.calcsize(UDP_STRUCT_FORMAT):
                continue
            magic, kind, reason, reserved, number = struct.unpack(UDP_STRUCT_FORMAT, data)
            if magic != UDP_MAGIC:
                continue
            if (kind == 2 and reserved not in (0, 1)) or (kind != 2 and reserved != UDP_RESERVED):
                continue
            if kind == 3 and reason in (0, 1):
                self.block_end = (number, reason)
            if kind == 2 and reason in (0, 1, 2, 3) and number >= trial_no:
                self.pending.setdefault(number, reason)
                if number not in self.seen_trial_ends:
                    self.seen_trial_ends.add(number)
                    self.calibration_ends.append((number, reason, reserved))
        self.pending = {n: r for n, r in self.pending.items() if n >= trial_no}
        if self.block_end is not None:
            raise BlockEnd(f'BLOCK_END block={self.block_end[0]}, reason={self.block_end[1]}')
        if accept:
            return self.pending.pop(trial_no, None)
        self.pending.pop(trial_no, None)
        return None

    def pause(self, trial_no, deadline):
        while time.perf_counter() < deadline:
            self.poll(trial_no, accept=False)
            time.sleep(min(0.010, max(0, deadline - time.perf_counter())))

    def close(self):
        self.sock.close()


def make_udp_packet(kind, syllable_index):
    if kind not in ('onset', 'offset'):
        raise ValueError('UDP border must be onset or offset')
    return struct.pack(UDP_STRUCT_FORMAT, UDP_MAGIC,
                       UDP_TYPE_ONSET if kind == 'onset' else UDP_TYPE_OFFSET,
                       UDP_SYLLABLE_UNKNOWN, syllable_index,
                       int(round(time.time()*1000)) & 0xffffffff)


class AudioSource:
    """Callback -> queue -> append-only recording thread; RMS reads copies."""
    def __init__(self):
        self.queue = queue.SimpleQueue()
        self.cv = threading.Condition()
        self.audio = np.empty(SAMPLE_RATE * 30, dtype=np.int16)
        self.n = 0
        self.records = []
        self.record_ends = []
        self.enabled = threading.Event()
        self.closed = False
        self.error = None
        self.thread = threading.Thread(target=self.ingest, daemon=True, name='audio-ingest')
        self.thread.start()

    def callback(self, indata, frames, clock, status):
        if not self.enabled.is_set():
            return
        try:
            entered = time.perf_counter()
            adc = float(clock.inputBufferAdcTime)
            current = float(clock.currentTime)
            adc_start = entered + adc - current if (np.isfinite(adc) and np.isfinite(current) and adc > 0 and current >= adc) else np.nan
            copied = indata[:, 0].copy()
            queued = time.perf_counter()
            self.queue.put((copied, entered, queued, adc_start, bool(status)))
        except Exception as ex:
            self.queue.put(('error', str(ex)))

    def ingest(self):
        try:
            while True:
                item = self.queue.get()
                got = time.perf_counter()
                if item is None:
                    break
                if isinstance(item[0], str):
                    raise RuntimeError(item[1])
                x, callback, put, adc, bad = item
                if bad:
                    raise RuntimeError('PortAudio reports an audio discontinuity')
                with self.cv:
                    a, b = self.n, self.n + len(x)
                    if b > len(self.audio):
                        new = np.empty(max(b, 2*len(self.audio)), dtype=np.int16)
                        new[:a] = self.audio[:a]
                        self.audio = new
                    self.audio[a:b] = x
                    self.n = b
                    self.records.append(dict(start_sample=a, end_sample=b, callback=callback,
                                             put=put, get=got, adc_start=adc,
                                             ingest_end=time.perf_counter()))
                    self.record_ends.append(b)
                    self.cv.notify_all()
        except Exception as ex:
            self.error = str(ex)
        finally:
            with self.cv:
                self.closed = True
                self.cv.notify_all()

    def frame(self, index, timeout=0.020):
        start = index * HOP_LENGTH
        end = start + WIN_LENGTH
        with self.cv:
            if self.n < end and not self.closed and not self.error:
                self.cv.wait(timeout=timeout)
            if self.error:
                raise RuntimeError(self.error)
            if self.n < end:
                return None
            idx = bisect.bisect_left(self.record_ends, end)
            rec = dict(self.records[min(idx, len(self.records)-1)])
            return self.audio[start:end].copy(), rec

    def latest_audio(self):
        with self.cv:
            return self.audio[:self.n].copy()

    def locate(self, sample):
        with self.cv:
            if not self.records:
                return None
            i = bisect.bisect_right(self.record_ends, sample)
            return dict(self.records[min(i, len(self.records)-1)])

    def stop(self):
        self.enabled.clear()
        self.queue.put(None)
        self.thread.join()


class WavReplay:
    def __init__(self, path, source, block):
        with wave.open(path, 'rb') as f:
            if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                raise ValueError('WAV replay requires 16kHz mono PCM16')
            self.audio = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').copy()
        self.source = source
        self.block = block
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        base = time.perf_counter()
        try:
            for a in range(0, len(self.audio), self.block):
                b = min(a+self.block, len(self.audio))
                if self.stop_event.wait(max(0., base + b / SAMPLE_RATE - time.perf_counter())):
                    break
                now = time.perf_counter()
                self.source.queue.put((self.audio[a:b].copy(), now, now,
                                       base + a / SAMPLE_RATE, False))
        finally:
            self.source.queue.put(None)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join()


# ====================== PRE-TRIAL RMS CALIBRATION =============================
def pcm16_rms_frames(audio):
    """Same PCM16 RMS geometry as AcousticDetector: 25ms / 20ms, center=False."""
    audio = np.asarray(audio, dtype=np.int16)
    if len(audio) < WIN_LENGTH:
        return np.empty(0, dtype=np.float64)
    count = 1 + (len(audio) - WIN_LENGTH) // HOP_LENGTH
    result = np.empty(count, dtype=np.float64)
    for i in range(count):
        x = audio[i*HOP_LENGTH:i*HOP_LENGTH+WIN_LENGTH].astype(np.float64)
        result[i] = np.sqrt(np.mean(x*x))
    return result


def calibration_activity_gate(quiet_rms, cfg):
    """Independent speech/noise gate for calibration ONLY (not the trial gate)."""
    return max(float(cfg.calibration_activity_min_rms),
               float(quiet_rms)*cfg.calibration_noise_mult,
               float(quiet_rms)+80.0)


def analyze_rms_calibration(audio, cfg, include_all_peaks=False):
    """Return a threshold computed from separate, prominent peaks (first ignored).

    Each magenta line is the halfway level between its peak and the initial
    quiet-microphone baseline. The trial threshold is the arithmetic average
    of these levels, excluding the first peak and any isolated noise bumps.
    """
    rms = pcm16_rms_frames(audio)
    quiet_frames = max(1, round(cfg.calibration_quiet_sec*SAMPLE_RATE/HOP_LENGTH))
    if len(rms) < quiet_frames + 5:
        raise ValueError('Calibration recording too short')
    quiet_rms = float(np.median(rms[:quiet_frames]))
    gate = calibration_activity_gate(quiet_rms, cfg)
    peak_floor = max(gate*cfg.calibration_peak_above_gate, quiet_rms+100.0)

    # Suppress single-frame fluctuations but keep 20ms RMS temporal precision.
    smooth = rms.copy()
    if len(rms) > 2:
        smooth[1:-1] = np.median(np.stack((rms[:-2], rms[1:-1], rms[2:])), axis=0)
    # A candidate is the final frame at the top of a local plateau. Start
    # after the baseline period, so early noises never become the first peak.
    possible = []
    for i in range(quiet_frames, len(smooth)-1):
        if (smooth[i] >= peak_floor and smooth[i] >= smooth[i-1] and
                smooth[i] > smooth[i+1]):
            possible.append(i)
    if len(smooth) and smooth[-1] >= peak_floor and smooth[-1] > smooth[-2]:
        possible.append(len(smooth)-1)

    # Join ripples of the same word; create a new peak only if separated in
    # time AND the intervening RMS valley is sufficiently deep. This avoids
    # spuriously treating multiple local maxima on one sustained vowel as 1..5.
    min_gap = max(1, round(cfg.calibration_peak_gap_ms*SAMPLE_RATE/(1000*HOP_LENGTH)))
    separate = []
    for i in possible:
        if not separate:
            separate.append(i)
            continue
        previous = separate[-1]
        trough = float(np.min(smooth[previous:i+1]))
        can_split = (i-previous >= min_gap and
                     trough <= cfg.calibration_valley_ratio*min(smooth[previous], smooth[i]))
        if can_split:
            separate.append(i)
        elif smooth[i] > smooth[previous]:
            separate[-1] = i

    records = []
    for j, i in enumerate(separate):
        # Local maxima remain raw PCM16 RMS; median filter is used for peak
        # selection only. This matches the blue curve and pink dots in plots.
        center = min(len(rms)-1, i)
        lo, hi = max(0, center-1), min(len(rms), center+2)
        peak_index = int(lo + np.argmax(rms[lo:hi]))
        peak_rms = float(rms[peak_index])
        level = float(quiet_rms + cfg.calibration_peak_fraction*(peak_rms-quiet_rms))
        # Horizontal magenta segment spans the corresponding level-crossing
        # portion of this peak, bounded by midpoint to adjacent selected peaks.
        left_limit = (separate[j-1]+i)//2 if j else quiet_frames
        right_limit = (separate[j+1]+i)//2 if j+1 < len(separate) else len(rms)-1
        a = i
        b = i
        while a > left_limit and smooth[a-1] >= level:
            a -= 1
        while b < right_limit and smooth[b+1] >= level:
            b += 1
        records.append(dict(peak_number=j+1, time_sec=float((peak_index*HOP_LENGTH+WIN_LENGTH/2)/SAMPLE_RATE),
                            peak_rms=peak_rms, pink_level=level,
                            excluded_first=(j == 0 and not include_all_peaks),
                            line_start_sec=float((a*HOP_LENGTH+WIN_LENGTH/2)/SAMPLE_RATE),
                            line_end_sec=float((b*HOP_LENGTH+WIN_LENGTH/2)/SAMPLE_RATE)))
    minimum = 1 if include_all_peaks else cfg.calibration_min_peaks
    if len(records) < minimum:
        raise ValueError(f'Only {len(records)} distinct RMS peaks detected; need at least {minimum}.')
    kept = [record['pink_level'] for record in records if not record['excluded_first']]
    threshold = float(np.mean(kept))
    if not np.isfinite(threshold) or threshold <= gate:
        raise ValueError(f'Calculated threshold {threshold:.0f} is too close to noise '
                         f'(activity gate {gate:.0f}); repeat in a quieter place or speak more clearly.')
    return dict(threshold=threshold, quiet_rms=quiet_rms, activity_gate=gate,
                peak_floor=peak_floor, peaks=records,
                included_count=len(kept),
                rms_time_sec=((np.arange(len(rms))*HOP_LENGTH+WIN_LENGTH/2)/SAMPLE_RATE),
                rms=rms)


def record_microphone_calibration(cfg):
    """Record BEFORE any Trial/ModelWorker/UDP socket is constructed.

    Calibration receives microphone audio but NEVER invokes normal detection,
    and never creates a UDP sender; no packets or detected borders can escape.
    """
    import sounddevice as sd
    src = AudioSource()
    print(f'[CALIBRATION] Keep quiet for {cfg.calibration_quiet_sec:.1f} s to measure background noise.',
          flush=True)
    stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='int16',
                blocksize=max(1,round(cfg.mic_block_ms*SAMPLE_RATE/1000)),
                latency='low', device=cfg.audio_device, callback=src.callback)
    rms_values = []
    index = 0
    spoke_prompt = False
    quiet_frames = max(1,round(cfg.calibration_quiet_sec*SAMPLE_RATE/HOP_LENGTH))
    activity_gate = None
    had_speech = False
    active_run = 0
    last_active_frame = None
    start_frame = None
    max_frames = round(cfg.calibration_max_sec*SAMPLE_RATE/HOP_LENGTH)
    silence_frames = round(cfg.calibration_end_silence_sec*SAMPLE_RATE/HOP_LENGTH)
    deadline = time.perf_counter() + cfg.calibration_max_sec + 2.0
    try:
        src.enabled.set()
        with stream:
            while index < max_frames and time.perf_counter() < deadline:
                received = src.frame(index, timeout=0.05)
                if received is None:
                    if src.closed:
                        raise RuntimeError('Microphone stopped during calibration')
                    continue
                x, _ = received
                rms = float(np.sqrt(np.mean(x.astype(np.float64)**2)))
                rms_values.append(rms)
                if not spoke_prompt and len(rms_values) >= quiet_frames:
                    baseline = float(np.median(rms_values[:quiet_frames]))
                    activity_gate = calibration_activity_gate(baseline,cfg)
                    print('[CALIBRATION] COUNT NOW: 1, 2, 3, 4, 5. '
                          'Speak naturally, with a small pause between numbers.', flush=True)
                    spoke_prompt = True
                if spoke_prompt:
                    active = rms >= activity_gate
                    if active:
                        active_run += 1
                        last_active_frame = index
                        if active_run >= 2 and not had_speech:
                            had_speech = True
                            start_frame = index
                    else:
                        active_run = 0
                    # Do not stop between numbers: wait for a full silence gap.
                    if (had_speech and last_active_frame is not None and
                            index-last_active_frame >= silence_frames and
                            index-start_frame >= round(.8*SAMPLE_RATE/HOP_LENGTH)):
                        break
                index += 1
    finally:
        src.stop()
    audio = src.latest_audio()
    if not had_speech:
        raise ValueError('No speech detected in calibration (check the microphone or speak louder)')
    print(f'[CALIBRATION] Speech finished; captured {len(audio)/SAMPLE_RATE:.2f}s.', flush=True)
    return audio


def load_calibration_wav(path):
    with wave.open(str(path), 'rb') as f:
        if (f.getframerate(),f.getnchannels(),f.getsampwidth()) != (SAMPLE_RATE,1,2):
            raise ValueError('Calibration WAV must be 16 kHz, mono, PCM16')
        return np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').copy()


def save_rms_calibration(root, audio, info, cfg, attempt):
    """Diagnostic artifacts are separate from trials and contain NO UDP events."""
    folder = Path(root)/'rms_calibration'
    folder.mkdir(parents=True,exist_ok=True)
    serial = {k:v for k,v in info.items() if k not in ('rms','rms_time_sec')}
    serial.update(dict(attempt=attempt,
                       formula=f'quiet_rms + {cfg.calibration_peak_fraction:g}*(peak_rms-quiet_rms); ' +
                               ('arithmetic mean of all peaks' if not any(r['excluded_first'] for r in info['peaks'])
                                else 'arithmetic mean excluding first peak'),
                       udp_packets_during_calibration=0))
    (folder/'calibration.json').write_text(json.dumps(serial,indent=2),encoding='utf-8')
    with (folder/'calibration_peaks.tsv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(info['peaks'][0]),delimiter='\t')
        writer.writeheader()
        writer.writerows(info['peaks'])
    if cfg.calibration_save_wav:
        with wave.open(str(folder/'calibration.wav'),'wb') as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(SAMPLE_RATE)
            f.writeframes(np.asarray(audio,dtype='<i2').tobytes())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(13,5))
    ax.plot(info['rms_time_sec'],info['rms'],color='#1479c5',lw=1.2,label='Calibration RMS')
    ax.axhline(info['activity_gate'],ls=':',color='gray',label='Noise-based activity gate')
    ax.axhline(info['threshold'],color='#ef9b20',lw=2,
               label=f'Final calibrated RMS_THRESHOLD = {info["threshold"]:.1f}')
    for row in info['peaks']:
        color='gray' if row['excluded_first'] else 'magenta'
        ax.scatter([row['time_sec']],[row['peak_rms']],color=color,s=36,zorder=5)
        if row['excluded_first']:
            ax.annotate('First peak excluded', (row['time_sec'],row['peak_rms']),
                        xytext=(5,8),textcoords='offset points',fontsize=8)
        else:
            ax.plot([row['line_start_sec'],row['line_end_sec']],
                    [row['pink_level'],row['pink_level']],color='magenta',lw=3)
    ax.set(xlabel='Time (s)',ylabel='PCM16 RMS',title='RMS calibration: pink midpoint levels')
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(folder/'calibration_rms_plot.pdf')
    plt.close(fig)
    print(f'[CALIBRATION] Diagnostics: {folder}',flush=True)


def perform_udp_rms_calibration(cfg, root, listener):
    """Capture full sequences; only UDP trial-end flags delimit calibration.

    Wire layout <BBBBI>: magic, type, reason, calibration flag, trial number.
    One valid flag-1 END completes calibration; the NEXT trial is experimental.
    """
    import sounddevice as sd
    summaries = []
    trial_no = 1
    while True:
        chunks = []
        lock = threading.Lock()
        def callback(indata, frames, clock, status):
            if status:
                errors.append(str(status))
            with lock:
                chunks.append(indata[:, 0].copy())
        errors = []
        print(f'[CALIBRATION] Sequence {trial_no}: keep quiet for '
              f'{cfg.calibration_quiet_sec:.2f}s, then speak any length sequence. '
              'Waiting for UDP TRIAL_END (byte[3]: 1=calibration, 0=experiment).', flush=True)
        packet = None
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='int16',
                blocksize=max(1, round(cfg.mic_block_ms*SAMPLE_RATE/1000)),
                latency='low', device=cfg.audio_device, callback=callback):
            while packet is None:
                listener.poll(trial_no, accept=False)
                while listener.calibration_ends:
                    candidate = listener.calibration_ends.popleft()
                    if candidate[0] >= trial_no:
                        packet = candidate
                        break
                if packet is None:
                    time.sleep(.005)
        number, reason, calibration = packet
        if calibration == 0:
            raise RuntimeError('Received normal-trial END before valid calibration. '
                               'The calibration TRIAL_END must have byte[3]=1.')
        if reason == 3:
            print(f'[CALIBRATION] Trial {number} aborted; sequence excluded.', flush=True)
        else:
            with lock:
                audio = np.concatenate(chunks) if chunks else np.empty(0, np.int16)
            try:
                if errors:
                    raise ValueError('Audio discontinuity: '+errors[0])
                info = analyze_rms_calibration(audio, cfg, include_all_peaks=True)
                summaries.append(info)
                cfg.rms_threshold = float(np.mean([r['pink_level'] for i in summaries for r in i['peaks']]))
                cfg.calibration_peak_rms = max(r['peak_rms'] for i in summaries for r in i['peaks'])
                print(f'[CALIBRATION] Trial {number}: {info["included_count"]} peaks; '
                      f'sequence threshold={info["threshold"]:.2f}', flush=True)
                if cfg.calibration_save_diagnostics:
                    save_rms_calibration(Path(root)/f'calibration_trial{number:04d}',
                                         audio, info, cfg, len(summaries))
                # This END packet closes the single calibration trial. Do not
                # record another sequence or wait for a flag-0 experimental END.
                print(f'[CALIBRATION] Complete. RMS_THRESHOLD={cfg.rms_threshold:.2f}; '
                      f'next trial {number+1} is experimental.', flush=True)
                listener.pause(number, time.perf_counter()+cfg.inter_trial_pause_sec)
                return number+1
            except ValueError as ex:
                print(f'[CALIBRATION] Trial {number} excluded: {ex}', flush=True)
        listener.pause(number, time.perf_counter()+cfg.inter_trial_pause_sec)
        trial_no = number+1


def perform_startup_rms_calibration(cfg,root):
    """Never silently use the old RMS_THRESHOLD after a failed calibration."""
    if not cfg.calibration_enabled:
        print(f'[CALIBRATION] Disabled; using RMS_THRESHOLD={cfg.rms_threshold:.1f}',flush=True)
        return None
    if cfg.wav and cfg.calibration_wav_path is None:
        print(f'[CALIBRATION] WAV replay mode without calibration reference: '
              f'using RMS_THRESHOLD={cfg.rms_threshold:.1f}. '
              'Set CALIBRATION_WAV_PATH to calibrate a replay.', flush=True)
        return None
    for attempt in range(1,cfg.calibration_max_attempts+1):
        print(f'\n[CALIBRATION] Attempt {attempt}/{cfg.calibration_max_attempts}. '
              'No UDP sender/listener, no trial detection, no model inference.',flush=True)
        try:
            audio = (load_calibration_wav(cfg.calibration_wav_path) if cfg.calibration_wav_path
                     else record_microphone_calibration(cfg))
            info=analyze_rms_calibration(audio,cfg)
            cfg.rms_threshold=info['threshold']
            # Keep the original threshold and calibration intact. Only supply
            # the calibration RMS amplitude reference for streaming normalization.
            cfg.calibration_peak_rms=max(float(r['peak_rms']) for r in info['peaks'])
            global RMS_THRESHOLD
            RMS_THRESHOLD=cfg.rms_threshold
            print('[CALIBRATION] Peak PCM16 RMS: ' +
                  ', '.join(f'{r["peak_rms"]:.0f}' for r in info['peaks']),flush=True)
            print('[CALIBRATION] First peak excluded. Pink midpoint values: ' +
                  ', '.join(f'{r["pink_level"]:.0f}' for r in info['peaks'][1:]),flush=True)
            print(f'[CALIBRATION] RMS_THRESHOLD = mean(pink midpoint values) = '
                  f'{cfg.rms_threshold:.2f}',flush=True)
            if cfg.calibration_save_diagnostics:
                save_rms_calibration(root,audio,info,cfg,attempt)
            print(f'\n[READY] Calibration successful. RMS_THRESHOLD={cfg.rms_threshold:.2f}. '
                  'Normal detection/UDP is enabled for upcoming trials.\n',flush=True)
            return info
        except (ValueError, RuntimeError) as err:
            print(f'[CALIBRATION] Attempt failed: {err}',flush=True)
            if cfg.calibration_wav_path:
                break
    raise RuntimeError('Startup RMS calibration failed; the experiment will NOT start '
                       'with an uncalibrated threshold.')


# ================== ORIGINAL TRAINED-MODEL PIPELINE ==========================
# The following functions preserve the preprocessing and three-input inference
# from the supplied original neural code (same WhisperConfig and GRBASPredictor).

def torch_load_safe(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:
        return torch.load(path, map_location='cpu')


def get_state_dict_from_checkpoint(ckpt):
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt and isinstance(ckpt['model_state_dict'], dict):
        return ckpt['model_state_dict']
    if isinstance(ckpt, dict) and any(isinstance(v, torch.Tensor) for v in ckpt.values()):
        return ckpt
    raise RuntimeError('Checkpoint format not recognized')


def create_model_for_test(device, checkpoint=MODEL_CHECKPOINT):
    ckpt = torch_load_safe(checkpoint)
    state = get_state_dict_from_checkpoint(ckpt)
    config = WhisperConfig(d_model=384, encoder_layers=4, decoder_layers=4,
        encoder_attention_heads=6, decoder_attention_heads=6,
        encoder_ffn_dim=1536, decoder_ffn_dim=1536, vocab_size=51865,
        decoder_start_token_id=50258, bos_token_id=50257, eos_token_id=50257,
        pad_token_id=50257)
    config._attn_implementation = 'sdpa'
    asr_model = WhisperModel(config)
    dec_ids = torch.full((1, 2), config.decoder_start_token_id,
                         dtype=torch.long, device=device)
    model = GRBASPredictor(asr_model=asr_model, decoder_input_ids=dec_ids,
        ssl_out_dim=384, dropout_concat=0.40, lstm_dropout=0.35,
        local_conv_channels=int(state['local_conv.0.weight'].shape[0]),
        lstm_hidden=int(state['onset_head.weight'].shape[1])).to(device)
    model.load_state_dict(state, strict=True)
    return model.eval()


def int16_to_test_style_float(audio_int16):
    if audio_int16 is None or len(audio_int16) == 0:
        return np.array([], dtype=np.float32)
    return np.asarray(audio_int16, dtype=np.float32) / 32768.0


def infer_exact_trained_model(audio_int16, device, model, feature_extractor, use_cuda_amp=USE_CUDA_AMP):
    """Exact three-input model forward from provided script; returns frame probabilities."""
    started = time.perf_counter()
    wav_float_np = int16_to_test_style_float(audio_int16)
    wav_1d = torch.from_numpy(wav_float_np).float().contiguous()
    wav = wav_1d.unsqueeze(0)
    with torch.inference_mode():
        # The ASR-only checkpoint uses the third input only for its frame count.
        frame_count = 1 + (len(audio_int16) - WIN_LENGTH) // HOP_LENGTH
        frame_reference = torch.empty((1, 1, frame_count), device=device)
        asr_feat = feature_extractor(wav_1d.cpu().numpy().copy(),
                                     return_tensors='pt', sampling_rate=SAMPLE_RATE).input_features
        asr_in = asr_feat.unsqueeze(0).to(device)
        wav_in = wav.unsqueeze(0).to(device)
        if device.type == 'cuda' and use_cuda_amp:
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                onset_logits, offset_logits = model(asr_in, wav_in, frame_reference)
        else:
            onset_logits, offset_logits = model(asr_in, wav_in, frame_reference)
        onset_probs = torch.sigmoid(onset_logits).squeeze(0).detach().cpu().numpy()
        offset_probs = torch.sigmoid(offset_logits).squeeze(0).detach().cpu().numpy()
    on = np.asarray(onset_probs, dtype=np.float32).reshape(-1)
    off = np.asarray(offset_probs, dtype=np.float32).reshape(-1)
    expected = 1 + (len(audio_int16)-WIN_LENGTH) // HOP_LENGTH
    if len(on) != expected or len(off) != expected:
        raise RuntimeError('Model probability/time grid mismatch: '
                           f'expected {expected}, got onset={len(on)} offset={len(off)}')
    if not np.all(np.isfinite(on)) or not np.all(np.isfinite(off)):
        raise RuntimeError('Nonfinite model probabilities')
    return on, off, (time.perf_counter()-started)*1000.


def probability_peak_frames(prob, threshold, reset_ratio, minimum_separation_frames):
    """Find separate probability bumps, rather than emitting every above-threshold frame."""
    prob = np.asarray(prob, dtype=float)
    if len(prob) == 0:
        return []
    peaks = []
    last_peak = -1000000
    armed = True
    best_i = -1
    best_p = -1.
    reset_level = threshold * reset_ratio
    for i, val in enumerate(prob):
        if armed:
            if val >= threshold:
                armed = False
                best_i, best_p = i, val
        else:
            if val > best_p:
                best_i, best_p = i, val
            if val < reset_level:
                if best_i-last_peak >= minimum_separation_frames:
                    peaks.append((best_i, float(best_p)))
                    last_peak = best_i
                elif peaks and best_p > peaks[-1][1]:
                    peaks[-1] = (best_i, float(best_p))
                    last_peak = best_i
                armed = True
                best_i = -1
                best_p = -1.
    if not armed and best_i-last_peak >= minimum_separation_frames:
        peaks.append((best_i, float(best_p)))
    return peaks


class LatestMailbox:
    """Only the newest waiting snapshot survives; avoids neural FIFO/queue latency."""
    def __init__(self):
        self.cv = threading.Condition()
        self.item = None
        self.closed = False
        self.coalesced = 0

    def put(self, item):
        with self.cv:
            if self.closed:
                return False
            if self.item is not None and item['trial'] == self.item['trial']:
                self.coalesced += 1
                # Keep uncertain activity from the superseded request within
                # the latest window; do not silently forget the older region.
                item['scope_lo'] = max(item['start_sample'] + WIN_LENGTH//2,
                                       min(item['scope_lo'], self.item['scope_lo']))
                item['scope_hi'] = max(item['scope_hi'], self.item['scope_hi'])
            self.item = item
            self.cv.notify()
            return True

    def get(self):
        with self.cv:
            self.cv.wait_for(lambda: self.closed or self.item is not None)
            if self.closed:
                return None
            result, self.item = self.item, None
            return result

    def close(self):
        with self.cv:
            self.closed = True
            self.item = None
            self.cv.notify_all()


class ModelWorker:
    """One model, one dedicated inference thread, shared across trials.

    Torch numerical operations can run independently of the RMS Python thread;
    MODEL_CPU_THREADS limits CPU contention. This does not promise exclusive
    physical-core affinity on every OS.
    """
    def __init__(self, cfg, inference_override=None):
        self.cfg = cfg
        self.mailbox = LatestMailbox()
        self.results = queue.SimpleQueue()
        self.stop_requested = threading.Event()
        self.ready = threading.Event()
        self.error = None
        self.inference_override = inference_override
        self.model = self.extractor = self.device = None
        self.busy = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True, name='trained-model-worker')
        self.thread.start()
        self.ready.wait()
        if self.error:
            raise RuntimeError(f'Model worker initialization failed: {self.error}')

    def initialize(self):
        optionally_pin_this_thread(self.cfg.model_cpu_core_ids, 'trained model')
        if self.inference_override is not None:
            return
        if _MODEL_IMPORT_ERROR is not None:
            raise RuntimeError(f'Missing trained-model dependency: {_MODEL_IMPORT_ERROR}')
        if not Path(self.cfg.checkpoint).is_file():
            raise FileNotFoundError(f'Trained checkpoint not found: {self.cfg.checkpoint}')
        mode = self.cfg.model_device.lower()
        if mode == 'auto':
            mode = ('cuda' if torch.cuda.is_available() else
                    'mps' if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
                    else 'cpu')
        self.device = torch.device(mode)
        if self.device.type == 'cpu' and self.cfg.cpu_threads > 0:
            torch.set_num_threads(self.cfg.cpu_threads)
        self.model = create_model_for_test(self.device, self.cfg.checkpoint)
        self.extractor = WhisperFeatureExtractor(feature_size=80, sampling_rate=16000,
                  hop_length=160, n_fft=400, chunk_length=30)
        print(f'[MODEL] GRBASPredictor loaded once, device={self.device}, '
              f'CPU threads={self.cfg.cpu_threads}', flush=True)

    def run(self):
        try:
            self.initialize()
        except Exception as ex:
            self.error = f'{type(ex).__name__}: {ex}'
            self.ready.set()
            return
        self.ready.set()
        while True:
            req = self.mailbox.get()
            if req is None:
                break
            if self.stop_requested.is_set():
                break
            self.busy.set()
            try:
                if self.inference_override is None:
                    onset, offset, runtime = infer_exact_trained_model(
                        req['audio'], self.device, self.model, self.extractor, self.cfg.use_cuda_amp)
                else:
                    onset, offset, runtime = self.inference_override(req)
                min_frames = max(1, round(self.cfg.model_peak_min_distance_ms * SAMPLE_RATE / (1000 * HOP_LENGTH)))
                peak_list = []
                for kind, probs in (('onset', onset), ('offset', offset)):
                    peaks = probability_peak_frames(probs, self.cfg.model_probability_threshold,
                                                    self.cfg.model_peak_reset_ratio, min_frames)
                    for f, prob in peaks:
                        sample = req['start_sample'] + f*HOP_LENGTH + WIN_LENGTH//2
                        if req['scope_lo'] <= sample <= req['scope_hi']:
                            peak_list.append(dict(kind=kind, sample=int(sample),
                                                  probability=float(prob)))
                peak_list.sort(key=lambda e: (e['sample'], 0 if e['kind']=='onset' else 1))
                self.results.put(dict(request_id=req['id'], trial=req['trial'],
                                      submitted=req['submitted'], finished=time.perf_counter(),
                                      inference_ms=runtime, peaks=peak_list,
                                      count_on=int(len(onset)), count_off=int(len(offset)),
                                      error='', scope_lo=req['scope_lo'], scope_hi=req['scope_hi']))
            except Exception as ex:
                self.error = f'{type(ex).__name__}: {ex}'
                self.results.put(dict(request_id=req['id'], trial=req['trial'],
                                      submitted=req['submitted'], finished=time.perf_counter(),
                                      inference_ms=np.nan, peaks=[],
                                      error=self.error, scope_lo=req['scope_lo'], scope_hi=req['scope_hi']))
                print(f'[MODEL ERROR] {self.error}', flush=True)
                if self.cfg.model_fail_fast:
                    self.busy.clear()
                    break
            self.busy.clear()

    def submit(self, request):
        return self.mailbox.put(request)

    def drain(self):
        result = []
        while True:
            try:
                result.append(self.results.get_nowait())
            except queue.Empty:
                break
        return result

    def close(self):
        self.stop_requested.set()
        self.mailbox.close()
        self.thread.join()


class WebRTCSpeechGate:
    """Chronological WebRTC VAD on *real* 20-ms PCM16 audio (one pass).

    Follows the user's original WebRTCSpeechGate. Gate decisions are local to
    each border's acoustic timestamp. No overlapping/padded artificial input.
    Speech confidence comes from WebRTC, not from the model sigmoid.
    """
    def __init__(self, cfg, vad=None):
        self.cfg = cfg
        self.vad = vad if vad is not None else webrtcvad.Vad(cfg.vad_mode)
        self.frame_samples = int(SAMPLE_RATE * cfg.vad_frame_ms / 1000)
        self.processed_samples = 0
        self.flags = []
        self.frame_rms = []
        self.confirmed = []
        self.consecutive = 0
        self.last_speech_end_sample = None
        self.current_audio_end = 0

    def update_from_source(self, source, upto_sample):
        """No prefix copies: consume each raw VAD frame once, in order."""
        with source.cv:
            upto_sample = min(int(upto_sample), source.n)
            while self.processed_samples + self.frame_samples <= upto_sample:
                a = self.processed_samples
                x = source.audio[a:a+self.frame_samples]
                data = np.asarray(x, dtype='<i2')
                rms = float(np.sqrt(np.mean(data.astype(np.float64)**2)))
                # WebRTC is the primary gate; the extra energy floor prevents
                # low-energy stationary microphone noise being treated as speech.
                raw_speech = bool(self.vad.is_speech(data.tobytes(), SAMPLE_RATE))
                speech = raw_speech and rms >= self.cfg.vad_min_rms
                self.flags.append(bool(speech))
                self.frame_rms.append(rms)
                if speech:
                    self.consecutive += 1
                    self.last_speech_end_sample = a+self.frame_samples
                else:
                    self.consecutive = 0
                self.confirmed.append(self.consecutive >= self.cfg.vad_confirm_frames)
                self.processed_samples += self.frame_samples
        self.current_audio_end = max(self.current_audio_end, upto_sample)

    @property
    def currently_confirmed(self):
        """True only during recently confirmed actual speech, not background noise."""
        if self.last_speech_end_sample is None:
            return False
        recent = self.current_audio_end-self.last_speech_end_sample
        recent_limit = int(self.cfg.vad_request_recent_ms*SAMPLE_RATE/1000)
        # Do not rely on a single speech flag: require a confirmed two-frame run
        first = max(0, len(self.flags)-max(self.cfg.vad_confirm_frames + 4, 6))
        return bool(any(self.confirmed[first:]) and recent <= recent_limit)

    def model_result_recent(self):
        if self.last_speech_end_sample is None:
            return False
        return (self.current_audio_end-self.last_speech_end_sample <=
                self.cfg.vad_model_result_recent_ms*SAMPLE_RATE/1000 and
                any(self.confirmed[max(0,len(self.confirmed)-8):]))

    def _interval(self, lo, hi):
        a = max(0, int(np.floor(lo/self.frame_samples)))
        b = min(len(self.flags), int(np.ceil(hi/self.frame_samples)))
        return [(i,self.flags[i]) for i in range(a, max(a,b))]

    def _confirmed_group(self, entries):
        """Count actual consecutive VAD-positive frames in the local window."""
        run = 0
        for i, flag in entries:
            if flag:
                run += 1
                if run >= self.cfg.vad_confirm_frames:
                    return True
            else:
                run = 0
        return False

    def border_decision(self, kind, sample, now_sample, source, *, local_only=False):
        """Return (allowed, wait_for_more_audio, reason, support_fraction).

        The VAD checks both an appropriate speech-side window and *recent*
        WebRTC evidence. A candidate is never accepted just because a model
        assigns it a large sigmoid probability.
        """
        if kind not in ('onset','offset'):
            return False, False, 'invalid_kind', 0.
        sample, now_sample = int(sample), int(now_sample)
        tol = int(self.cfg.vad_tolerance_ms*SAMPLE_RATE/1000)
        window = int(self.cfg.vad_support_window_ms*SAMPLE_RATE/1000)
        if kind == 'onset':
            lo = max(0,sample-tol)
            hi = sample+window
        else:
            lo = max(0,sample-window)
            hi = sample+tol
        # Only examine frames actually available. Insufficient look-ahead can
        # remain pending for a bounded time on ONSET.
        entries = self._interval(lo, min(hi, self.processed_samples))
        positive = [(i,flag) for i,flag in entries if flag]
        ratio = len(positive)/len(entries) if entries else 0.
        has_run = self._confirmed_group(entries)
        enough = (len(positive) >= self.cfg.vad_min_support_frames and
                  ratio >= self.cfg.vad_min_support_ratio and has_run)
        if not enough:
            if (kind == 'onset' and self.processed_samples < hi and
                    now_sample-sample <= self.cfg.vad_onset_lookahead_ms*SAMPLE_RATE/1000):
                return False, True, 'vad_waiting_speech_confirmation', ratio
            return False, False, 'vad_no_speech_near_border', ratio
        # At least one actual VAD voiced frame must be within one or two 20ms
        # chunks of candidate border, else an old/remote voiced frame could
        # accidentally permit an event deep in a silent interval.
        close = any(max(i*self.frame_samples, sample-tol) <
                    min((i+1)*self.frame_samples, sample+tol +
                        int(self.cfg.vad_offset_grace_ms*SAMPLE_RATE/1000 if kind=='offset' else window))
                    for i, flag in positive)
        if not close:
            return False, False, 'vad_speech_too_far_from_border', ratio
        if local_only:
            return True, False, 'vad_passed_at_boundary', ratio
        if kind == 'onset':
            # During active speech, RMS can detect internal syllable onsets.
            # During silence, none are allowed.
            if not self.currently_confirmed:
                return False, False, 'vad_not_currently_speaking', ratio
        else:
            # Permit offsets at the true trailing edge, bounded by short grace.
            if self.last_speech_end_sample is None:
                return False, False, 'vad_no_speech', ratio
            if (now_sample-self.last_speech_end_sample >
                    self.cfg.vad_offset_grace_ms*SAMPLE_RATE/1000):
                return False, False, 'vad_offset_after_silence_grace', ratio
        if source == 'model_fallback' and not self.model_result_recent():
            return False, False, 'vad_model_result_during_silence', ratio
        return True, False, 'vad_passed', ratio

    def intervals(self):
        result=[]
        start=None
        for i, flag in enumerate(self.flags+[False]):
            if flag and start is None:
                start=i*self.frame_samples/SAMPLE_RATE
            elif not flag and start is not None:
                result.append((start,i*self.frame_samples/SAMPLE_RATE))
                start=None
        return result


class AcousticDetector:
    """Always-on RMS scanner (no model waits, no model side effects)."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.previous_above = False
        self.last_rms = None
        self.noise_floor = cfg.activity_noise_floor
        self.weak_run_frames = 0
        self.weak_release_frames = 0
        self.weak_region_start = None
        self.weak_last_active = None
        self.last_weak_request_sample = -10**10
        self.crossing_requests = []
        self.evidence = []
        self.low_activity_samples = []
        self.uncertain_crossing_samples = []
        self.contiguous_weak_frames = 0
        self.rms_frames_processed = 0
        self.pending_crossing = None
        self.crossing_decisions = []
        # Smoothed model-request-only shape detector. Never changes RMS borders.
        self.shape_recent_rms = deque(maxlen=cfg.rms_shape_median_frames)
        self.shape_smoothed_rms = np.nan
        self.shape_rebound_run = 0
        self.shape_peak_rms = None
        self.shape_valley_rms = None
        self.shape_valley_sample = None
        self.shape_model_requests = []
        self.shape_boundary_samples = []
        self.shape_valleys = []  # Includes rejected/pending troughs: prevents borrowing another dip.
        self.shape_last = None
        self.shape_last_sample = None
        self.shape_direction = 0
        self.shape_peak_sample = None
        self.shape_active_valley = None
        self.shape_quiet_run = 0
        # Monotonic deque holding the maximum *raw* RMS within the latest
        # causal window (no lookahead and no full-trial amplitude knowledge).
        self.rms_recent_peaks = deque()
        self.rms_peak_window_frames = max(1, int(round(
            cfg.rms_stream_peak_window_ms * SAMPLE_RATE / (1000 * HOP_LENGTH))))

    def scale_streaming_rms(self, raw_rms, index):
        """Map unusually loud RMS frames into the original calibration range.

        Use only the current/past raw frames, never future audio. Normalization
        is inactive until the *recent maximum* exceeds 2x the calibration max.
        A local peak reference lets loudness changes update automatically, while
        preserving the original calibrated threshold and crossing algorithm.
        """
        reference = self.cfg.calibration_peak_rms
        if reference is None or not np.isfinite(reference) or reference <= 0:
            return raw_rms, 1.0
        while self.rms_recent_peaks and self.rms_recent_peaks[-1][1] <= raw_rms:
            self.rms_recent_peaks.pop()
        self.rms_recent_peaks.append((index, raw_rms))
        oldest = index - self.rms_peak_window_frames + 1
        while self.rms_recent_peaks and self.rms_recent_peaks[0][0] < oldest:
            self.rms_recent_peaks.popleft()
        recent_peak = self.rms_recent_peaks[0][1]
        gain = (reference / recent_peak if
                recent_peak > self.cfg.rms_stream_scale_trigger * reference else 1.0)
        return raw_rms * gain, gain

    def reset_shape_tracking(self):
        """Reset the local peak at a gap or accepted boundary; keep audit records."""
        self.shape_peak_rms = None
        self.shape_peak_sample = None
        self.shape_last = None
        self.shape_last_sample = None
        self.shape_direction = 0
        self.shape_active_valley = None
        self.shape_rebound_run = 0
        self.shape_recent_rms.clear()
        self.shape_quiet_run = 0

    def track_above_threshold_valley(self, rms, sample):
        """Track immediate local peaks/troughs on the actual plotted RMS.

        Every trough is recorded, including shallow/failed ones. A model peak
        must own its nearest trough, never a different older/deeper trough.
        Confirmation uses only already arrived frames. Three qualifying frames
        mean three 20-ms analysis hops (not 60 ms of additional lookahead).
        """
        self.shape_model_requests = []
        self.shape_recent_rms.append(float(rms))
        smoothed = float(np.median(self.shape_recent_rms))
        self.shape_smoothed_rms = smoothed
        # The orange threshold is NOT a reset boundary. Keep the preceding
        # peak across a threshold crossing such as 3000->1350->2200.
        # Reset on sustained activity-level quiet or a committed border.
        lower = max(self.cfg.activity_min_rms,
                    self.noise_floor*self.cfg.activity_noise_mult)
        self.shape_quiet_run = self.shape_quiet_run+1 if rms <= lower else 0
        if self.shape_quiet_run >= self.cfg.activity_release_frames:
            self.reset_shape_tracking()
            return
        # Do not start a new shape history in quiet/subthreshold audio.
        if self.shape_last is None and (rms < self.cfg.rms_threshold or
                                       smoothed < self.cfg.rms_threshold):
            return
        at = int(sample - (HOP_LENGTH if len(self.shape_recent_rms) == 3 else 0))
        if self.shape_last is None:
            self.shape_peak_rms = self.shape_last = smoothed
            self.shape_peak_sample = self.shape_last_sample = at
            return
        delta = smoothed - self.shape_last
        if delta < 0:
            if self.shape_direction >= 0:
                # A fresh falling edge uses the most recent peak, not an old maximum.
                self.shape_peak_rms = self.shape_last
                self.shape_peak_sample = self.shape_last_sample
                active = self.shape_active_valley
                if (active is None or active['confirmed_at_sample'] is not None or
                        smoothed < active['valley_rms']*(1.+self.cfg.rms_shape_rebound_fraction)):
                    self.shape_active_valley = None
            self.shape_direction = -1
            if self.shape_active_valley is None:
                self.shape_rebound_run = 0
        elif delta > 0:
            if self.shape_direction == -1:
                valley = self.shape_last
                record = dict(id=len(self.shape_valleys),
                    peak_sample=int(self.shape_peak_sample), peak_rms=float(self.shape_peak_rms),
                    sample=int(self.shape_last_sample), valley_rms=float(valley),
                    drop_fraction=float((self.shape_peak_rms-valley)/self.shape_peak_rms),
                    rebound_fraction=0., rebound_frames=0, confirmed_at_sample=None,
                    used=False, threshold=float(self.cfg.rms_threshold))
                self.shape_valleys.append(record)
                self.shape_active_valley = record
            self.shape_direction = 1
        record = self.shape_active_valley
        if record is not None and record['confirmed_at_sample'] is None:
            record['rebound_fraction'] = float((smoothed-record['valley_rms'])/max(record['valley_rms'],1.))
            if (record['drop_fraction'] + 1e-12 >= self.cfg.rms_shape_drop_fraction and
                    record['rebound_fraction'] + 1e-12 >= self.cfg.rms_shape_rebound_fraction
                    and rms >= self.cfg.rms_threshold
                    and smoothed >= self.cfg.rms_threshold):
                self.shape_rebound_run += 1
            else:
                self.shape_rebound_run = 0
            record['rebound_frames'] = self.shape_rebound_run
            if self.shape_rebound_run >= self.cfg.rms_shape_rebound_frames:
                record['confirmed_at_sample'] = int(sample + WIN_LENGTH//2)
                v = record['sample']
                self.shape_model_requests.append(v)
                self.shape_boundary_samples.append(v)
                bisect.insort(self.uncertain_crossing_samples, v)
        self.shape_last = smoothed
        self.shape_last_sample = at

    def confirmation_depth(self):
        """Use the PER-PARTICIPANT calibrated threshold to scale excursion."""
        return max(self.cfg.rms_confirm_min_depth,
                   self.cfg.rms_threshold * self.cfg.rms_confirm_depth_fraction)

    def score_crossing(self, previous, current, kind, extreme=None, frames=1):
        """A score evaluated AFTER some follow-through, not on one threshold tick.

        Initial slope alone is unreliable for gradual speech. The best value
        reached on the NEW side of the threshold and its persistence dominate.
        The hard depth+duration gates below are required regardless of score.
        """
        t = self.cfg.rms_threshold
        if extreme is None:
            extreme = current
        change = abs(float(current) - float(previous))
        slope = float(np.clip(change / max(1., self.cfg.conf_slope_scale), 0., 1.))
        depth = max(0., (float(extreme)-t if kind == 'onset' else t-float(extreme)))
        # A moderately deep excursion reaches confidence saturation.
        depth_scale = max(2.*self.confirmation_depth(), .45*t)
        distance = float(np.clip(depth / max(1., depth_scale), 0., 1.))
        contrast = float(np.clip(abs(previous-t) / max(1.,self.cfg.conf_distance_scale), 0., 1.))
        persistence = float(np.clip(frames / max(1.,self.cfg.rms_confirm_min_frames + 1), 0., 1.))
        return float(self.cfg.conf_slope_weight*slope +
                     self.cfg.conf_distance_weight*distance +
                     self.cfg.conf_contrast_weight*contrast +
                     self.cfg.conf_persistence_weight*persistence)

    def _finish_crossing(self, frame_index, why):
        """Classify a candidate as strong-RMS or weak-MODEL after new-side evidence."""
        p = self.pending_crossing
        if p is None:
            return None, None
        self.pending_crossing = None
        depth = max(0., (p['extreme']-self.cfg.rms_threshold if p['kind']=='onset'
                          else self.cfg.rms_threshold-p['extreme']))
        raw_confidence = self.score_crossing(p['previous'], p['initial'], p['kind'],
                                             p['extreme'], p['frames'])
        has_followthrough = (p['frames'] >= self.cfg.rms_confirm_min_frames and
                             depth >= self.confirmation_depth())
        # A high raw slope/contrast score must NEVER disguise a shallow tick as
        # high-confidence speech. A missing hard requirement caps confidence.
        conf = (raw_confidence if has_followthrough else
                min(raw_confidence, self.cfg.low_confidence_max * .80))
        strong_enough = has_followthrough and conf > self.cfg.low_confidence_max
        item = dict(kind=p['kind'], sample=p['sample'], frame=p['frame'],
                    rms=p['initial'], acoustic_confidence=conf,
                    pre_confirmation_score=raw_confidence,
                    crossing_depth=depth, crossing_followthrough_frames=p['frames'],
                    crossing_peak_rms=p['extreme'], confirmation_delay_ms=(
                        frame_index - p['frame'])*HOP_LENGTH*1000/SAMPLE_RATE,
                    classified_at_sample=int(frame_index*HOP_LENGTH + WIN_LENGTH//2),
                    crossing_decision='strong_rms' if strong_enough else 'model_only',
                    crossing_reason=why)
        self.crossing_decisions.append(dict(**item))
        if strong_enough:
            return item, None
        bisect.insort(self.uncertain_crossing_samples, p['sample'])
        return None, item

    def frame(self, audio, index):
        raw_rms = float(np.sqrt(np.mean(audio.astype(np.float64)**2)))
        rms, rms_scale_gain = self.scale_streaming_rms(raw_rms, index)
        sample = index * HOP_LENGTH + WIN_LENGTH//2
        frame_end = index * HOP_LENGTH + WIN_LENGTH
        self.track_above_threshold_valley(rms, sample)
        above = rms >= self.cfg.rms_threshold
        crossing = ('onset' if above and not self.previous_above else
                    'offset' if not above and self.previous_above else None)
        conf = self.score_crossing(self.last_rms, rms, crossing) if (
            crossing and self.last_rms is not None) else np.nan
        strong = []
        weak_crossings = []
        classified = []

        # On reversal, finalize the prior candidate FIRST. A 1- or 2-frame
        # barely crossing dip cannot become a published RMS onset or offset.
        if crossing and self.pending_crossing is not None:
            high, low = self._finish_crossing(index, 'reversed_before_confirmation')
            if high is not None:
                strong.append(high)
                classified.append(high)
            if low is not None:
                weak_crossings.append(low)
                classified.append(low)

        if crossing and self.last_rms is not None:
            self.pending_crossing = dict(kind=crossing, sample=int(sample),
                frame=int(index), previous=float(self.last_rms), initial=rms,
                extreme=rms, frames=1)
        elif self.pending_crossing is not None:
            p = self.pending_crossing
            p['frames'] += 1
            if p['kind']=='onset':
                p['extreme'] = max(p['extreme'],rms)
            else:
                p['extreme'] = min(p['extreme'],rms)

        if self.pending_crossing is not None:
            p = self.pending_crossing
            depth = max(0., (p['extreme']-self.cfg.rms_threshold if p['kind']=='onset'
                              else self.cfg.rms_threshold-p['extreme']))
            enough_evidence = (p['frames'] >= self.cfg.rms_confirm_min_frames and
                               depth >= self.confirmation_depth())
            too_old = (index-p['frame'])*HOP_LENGTH*1000/SAMPLE_RATE >= self.cfg.rms_candidate_max_wait_ms
            if enough_evidence or too_old:
                high, low = self._finish_crossing(index, 'confirmed_depth_and_duration'
                                                   if enough_evidence else 'insufficient_excursion_timeout')
                if high is not None:
                    strong.append(high)
                    classified.append(high)
                if low is not None:
                    weak_crossings.append(low)
                    classified.append(low)

        # A low-confidence crossing is model-only: it is NEVER automatically
        # sent as an RMS event. Weak subthreshold speech can also reach model.
        quiet_reference = max(self.cfg.activity_noise_floor, self.noise_floor)
        activity_gate = max(self.cfg.activity_min_rms,
                            self.cfg.activity_noise_mult*quiet_reference)
        weak_activity = activity_gate <= rms < self.cfg.rms_threshold
        if weak_activity:
            self.low_activity_samples.append(sample)
            self.contiguous_weak_frames += 1
            self.weak_run_frames += 1
            self.weak_release_frames = 0
            if self.weak_region_start is None:
                self.weak_region_start = sample
            self.weak_last_active = sample
        elif self.weak_region_start is not None:
            self.contiguous_weak_frames = 0
            self.weak_release_frames += 1
        if rms < self.cfg.noise_update_max_mult*quiet_reference and not weak_activity:
            self.noise_floor = (self.cfg.noise_alpha*self.noise_floor +
                                (1-self.cfg.noise_alpha)*rms)

        ready_activity = False
        # Only submit after at least two truly active low-RMS frames.
        if (weak_activity and self.contiguous_weak_frames >= self.cfg.activity_min_frames and
                (sample - self.weak_region_start >= self.cfg.model_right_context_ms*SAMPLE_RATE/1000) and
                sample - self.last_weak_request_sample >= self.cfg.model_active_refresh_ms*SAMPLE_RATE/1000):
            ready_activity = True
        # Always get a final result with modest trailing context after a quiet burst.
        if (self.weak_region_start is not None and not weak_activity and
                self.weak_release_frames >= self.cfg.activity_release_frames):
            if (self.weak_run_frames >= self.cfg.activity_min_frames and
                    sample-self.last_weak_request_sample >= self.cfg.model_right_context_ms*SAMPLE_RATE/1000):
                ready_activity = True
            if not ready_activity:
                self.weak_region_start = None
                self.weak_run_frames = 0
                self.contiguous_weak_frames = 0
                self.weak_release_frames = 0

        # At noncrossing weak acoustic frames the detector has low border
        # confidence (not 1.0 merely because there was no threshold crossing).
        acoustic_confidence = (conf if crossing else 0.0 if weak_activity else np.nan)
        crossing_result = classified[-1] if classified else None
        self.evidence.append(dict(frame=index, time_sec=sample/SAMPLE_RATE,
            rms=rms, raw_rms=raw_rms, rms_scale_gain=rms_scale_gain,
            rms_shape_smoothed=self.shape_smoothed_rms,
            rms_shape_rebound_frames=self.shape_rebound_run,
            entry_threshold=self.cfg.rms_threshold,
            rms_confirmation_upper=self.cfg.rms_threshold+self.confirmation_depth(),
            rms_confirmation_lower=max(0.,self.cfg.rms_threshold-self.confirmation_depth()),
            noise_floor=self.noise_floor, activity_gate=activity_gate,
            weak_activity=int(weak_activity), acoustic_confidence=acoustic_confidence,
            rms_crossing=crossing or '', crossing_confidence=conf,
            crossing_decision=(crossing_result or {}).get('crossing_decision',''),
            crossing_finalized_kind=(crossing_result or {}).get('kind',''),
            followthrough_confidence=(crossing_result or {}).get('acoustic_confidence',np.nan),
            followthrough_depth=(crossing_result or {}).get('crossing_depth',np.nan),
            followthrough_frames=(crossing_result or {}).get('crossing_followthrough_frames',np.nan),
            crossing_pending_kind=(self.pending_crossing or {}).get('kind',''),
            delegated_crossing=int(bool(weak_crossings)),
            delegated_weak_region=int(ready_activity)))
        self.previous_above = above
        self.last_rms = rms
        self.rms_frames_processed += 1
        # Callers must submit snapshots without blocking this frame scanner.
        weak_lo = int(self.weak_region_start) if self.weak_region_start is not None else None
        if ready_activity and not weak_activity:
            self.weak_region_start = None
            self.weak_run_frames = 0
            self.contiguous_weak_frames = 0
            self.weak_release_frames = 0
        return strong, weak_crossings, ready_activity, weak_lo, int(frame_end)

    def has_nearby_weak_support(self, sample):
        """Only accept model peaks close to flagged weak audio OR a weak crossing."""
        margin = int(self.cfg.model_activity_support_ms * SAMPLE_RATE / 1000)
        for series in (self.low_activity_samples, self.uncertain_crossing_samples):
            if not series:
                continue
            i = bisect.bisect_left(series, sample)
            if any(abs(series[j]-sample) <= margin for j in (i-1, i)
                   if 0 <= j < len(series)):
                return True
        return False


class BorderArbiter:
    """Single UDP publisher; alternating ON/OFF with explicit shared boundaries."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.expected = 'onset'
        self.last_sample = -1
        self.last_onset = None
        self.onsets = []
        self.offsets = []
        self.accepted = []
        self.rejected = []
        self.pending_short_offset = None

    @property
    def complete(self):
        return len(self.onsets) == self.cfg.required and len(self.offsets) == self.cfg.required

    def propose(self, item, now_sample, rms_above=False):
        kind, sample = item['kind'], int(item['sample'])
        if self.complete:
            return False, 'trial_complete'
        if kind != self.expected:
            return False, f'expecting_{self.expected}'
        shared_onset = (
            kind == 'onset' and sample == self.last_sample and
            item.get('shared_boundary_sample') == sample and
            bool(self.accepted) and self.accepted[-1]['kind'] == 'offset' and
            self.accepted[-1].get('shared_boundary_sample') == sample)
        if sample < self.last_sample or (sample == self.last_sample and not shared_onset):
            return False, 'out_of_order_model_result'
        if item['source'] == 'model_fallback':
            age = (now_sample - sample)*1000/SAMPLE_RATE
            if age > self.cfg.model_result_max_age_ms:
                return False, f'stale_model_age_{age:.0f}ms'
        if kind == 'offset' and self.last_onset is not None:
            if sample-self.last_onset < self.cfg.min_segment_ms*SAMPLE_RATE/1000:
                if item['source'] == 'acoustic_rms':
                    self.pending_short_offset = item
                    return False, 'pending_min_segment'
                return False, 'minimum_segment_length'
        self.pending_short_offset = None
        self.last_sample = sample
        if kind == 'onset':
            self.last_onset = sample
            self.onsets.append(sample/SAMPLE_RATE)
        else:
            self.offsets.append(sample/SAMPLE_RATE)
        self.expected = 'offset' if kind == 'onset' else 'onset'
        self.accepted.append(item)
        return True, 'accepted'

    def release_pending_offset(self, now_sample, rms_above):
        p = self.pending_short_offset
        if p is None:
            return None
        if rms_above:
            self.pending_short_offset = None
            return None
        if now_sample - self.last_onset >= self.cfg.min_segment_ms * SAMPLE_RATE/1000:
            self.pending_short_offset = None
            return {**p, 'sample': now_sample, 'delayed_from': p['sample']}
        return None


class Trial:
    def __init__(self, number, cfg, worker):
        self.number = number
        # Keep threshold changes local to this trial; the next trial starts
        # again with the original calibrated threshold.
        cfg = replace(cfg)
        self.original_rms_threshold = cfg.rms_threshold
        self.cfg = cfg
        self.worker = worker
        self.source = AudioSource()
        self.scanner = AcousticDetector(cfg)
        self.vad = WebRTCSpeechGate(cfg)
        self.pending_vad_borders = []
        self.pending_vad_model_crossings = []
        self.vad_denied_requests = 0
        self.vad_denied_borders = 0
        self.arbiter = BorderArbiter(cfg)
        self.events = []
        self.audit = []
        self.model_requests = []
        self.status = ''
        self.remote_reason = None
        self.ended_at = None
        self.seq = 0
        self.last_model_submit = -10**10
        self.last_low_scope = None
        self.stream_latency = None
        self.current_sample = 0
        self.sent_count = 0
        self.latest_processed_frame = -1
        # Classified RMS crossings are retained in acoustic-time order. A
        # shallow transition is MODEL-ONLY while stronger transitions wait
        # (boundedly) to avoid scrambled onset/offset arbitration.
        self.pending_rms_crossings = []
        self.pending_unmatched_model = []
        self.rms_recovered_low_crossings = 0
        self.high_rms_waited_for_low_crossing = 0

    def check_remote(self, listener):
        if listener is None:
            return
        reason = listener.poll(self.number)
        if reason is not None:
            self.remote_reason = reason
            # Stop detection immediately, but leave the active microphone recording
            # until the recording-only tail has been collected.
            raise TrialEnd(f'TRIAL_END reason={reason}')

    def dispatch_model(self, scope_start, scope_end, audio_end, reason, *, local_speech=False):
        """Snapshot only, never wait for model. Worker coalesces pending requests."""
        # Internal splits can carry speech support checked on both sides
        # of the recorded dip. Other requests require current VAD support.
        if not local_speech and not self.vad.currently_confirmed:
            self.vad_denied_requests += 1
            if self.cfg.vad_audit_rejected:
                self.audit.append(dict(source='vad', kind='', sample=scope_start,
                                       reason='vad_no_speech_model_request', accepted=0))
            return False
        src = self.source
        with src.cv:
            n = min(src.n, audio_end)
            if n < max(WIN_LENGTH, int(self.cfg.model_min_context_ms*SAMPLE_RATE/1000)):
                return False
            left = max(0, n - round(self.cfg.model_context_sec*SAMPLE_RATE))
            left = left // HOP_LENGTH * HOP_LENGTH
            snapshot = src.audio[left:n].copy()
        pad = round(self.cfg.model_search_pad_ms*SAMPLE_RATE/1000)
        scope_lo = max(left + WIN_LENGTH//2, scope_start - pad)
        scope_hi = min(n-WIN_LENGTH//2, scope_end+pad)
        if scope_lo > scope_hi:
            return False
        self.seq += 1
        req = dict(id=self.seq, trial=self.number, audio=snapshot, start_sample=left,
                   scope_lo=int(scope_lo), scope_hi=int(scope_hi),
                   reason=reason, submitted=time.perf_counter())
        submitted = self.worker.submit(req)
        if submitted:
            self.model_requests.append(dict(RequestID=req['id'], Reason=reason,
                 TimeStart_sec=scope_lo/SAMPLE_RATE, TimeEnd_sec=scope_hi/SAMPLE_RATE,
                 AudioContext_ms=1000*len(snapshot)/SAMPLE_RATE,
                 SubmittedPerf=req['submitted']))
        return submitted

    def onset_rebound_passes_confirmation(self, item):
        """A below-offset-level dip needs its OWN rebound above the upper line.

        Stop at the end of that rebound, so a later syllable cannot validate
        an earlier shallow bump. Above-threshold shared valleys are unchanged.
        """
        if item['kind'] != 'onset' or not self.arbiter.accepted:
            return True
        previous = self.arbiter.accepted[-1]
        if previous['kind'] != 'offset':
            return True
        evidence = self.scanner.evidence
        if not evidence:
            return True
        upper = self.cfg.rms_threshold + self.scanner.confirmation_depth()
        lower = max(0., self.cfg.rms_threshold-self.scanner.confirmation_depth())
        start = max(0, int(round((previous['sample']-WIN_LENGTH//2)/HOP_LENGTH)))
        at = max(0, int(round((item['sample']-WIN_LENGTH//2)/HOP_LENGTH)))
        at = min(at, len(evidence)-1)
        # Only constrain recovery from a genuine deep threshold dip. A
        # shared offset/onset whose valley stays above threshold is exempt.
        dipped = any(e['rms'] <= lower for e in evidence[start:at+1])
        if not dipped:
            return True
        rose_above_lower = False
        for e in evidence[at:]:
            value = e['rms']
            if value > upper:
                return True
            if value > lower:
                rose_above_lower = True
            elif rose_above_lower:
                return False
        return False

    def model_onset_has_acoustic_evidence(self, item):
        """Reject model-only false ONs in a continuously loud syllable.

        A new model ON (after a previous OFF) must be tied to one of:
        (1) a robust confirmed within-speech valley, (2) a genuine strong
        RMS threshold re-entry, or (3) a sustained onset after low-energy
        audio. RMS-originated borders and the first ON are unchanged.
        """
        if item['kind'] != 'onset' or item.get('source') != 'model_fallback':
            return True
        if not self.arbiter.accepted:
            return True  # First syllable retains original VAD/model safeguards
        previous = self.arbiter.accepted[-1]
        if previous['kind'] != 'offset':
            return True  # The original alternation arbiter rejects this case
        sample = int(item['sample'])
        shape_tol = HOP_LENGTH  # Threshold re-entry must be local to this model timestamp.
        evidence = self.scanner.evidence
        if not evidence:
            return False
        # Examine a bounded local window around the model timestamp; the
        # right-context samples must already have arrived for confirmation.
        look = int(self.cfg.model_onset_support_window_ms*SAMPLE_RATE/1000)
        preceding = [e for e in evidence if sample-look <=
                     int(e['frame']*HOP_LENGTH+WIN_LENGTH//2) < sample]
        following = [e for e in evidence if sample <=
                     int(e['frame']*HOP_LENGTH+WIN_LENGTH//2) <= sample+look]
        if not preceding or len(following) < self.cfg.model_onset_rise_frames:
            return False
        # Above-threshold threshold re-entry needs evidence beyond the upper
        # confirmation line; simple orange-line flickers don't qualify.
        threshold_reentry = any(
            e.get('rms_crossing') == 'onset' and
            abs(int(e['frame']*HOP_LENGTH+WIN_LENGTH//2)-sample) <= shape_tol
            for e in evidence)
        if threshold_reentry:
            upper = following[0]['rms_confirmation_upper']
            if any(all(f['rms'] >= upper for f in following[i:i+self.cfg.model_onset_rise_frames])
                   for i in range(len(following)-self.cfg.model_onset_rise_frames+1)):
                return True
        baseline = min(e['rms'] for e in preceding)
        threshold = preceding[-1]['entry_threshold']
        # Do not treat minor ripples within a continuous high-energy vowel as
        # fresh syllable onsets. For quiet speech, require an actual rise.
        if baseline >= 0.90*threshold:
            return False
        needed = max(baseline*(1.0+self.cfg.model_onset_rise_fraction),
                     baseline+self.cfg.model_onset_rise_min_rms)
        return any(all(f['rms'] >= needed and f['rms'] >= f['activity_gate']
                       for f in following[i:i+self.cfg.model_onset_rise_frames])
                   for i in range(len(following)-self.cfg.model_onset_rise_frames+1))

    def resolve_model_boundary(self, item, latest_sample):
        """Return (resolved item, reason), without mutating accepted state.

        Internal model borders above the lower confirmation level require an unused,
        confirmed local trough. Silence/quiet boundaries retain their original
        checks; terminal loud offsets require a local uninterrupted fall into
        the lower confirmation region. Reject ambiguous/missing evidence.
        """
        if item.get('source') != 'model_fallback' and not item.get('rms_valley_direct'):
            return item, 'rms_boundary'
        sample = int(item['sample'])
        previous = self.arbiter.accepted[-1] if self.arbiter.accepted else None
        # Only the immediate linked onset may reuse its already committed valley.
        if (previous and previous['kind'] == 'offset' and item['kind'] == 'onset'
                and sample == previous['sample']
                and item.get('valley_id') is not None
                and item.get('valley_id') == previous.get('valley_id')
                and item.get('shared_boundary_sample') == sample
                and previous.get('shared_boundary_sample') == sample):
            return item, 'linked_valley_onset'
        if item.get('internal_model_split'):
            return item, 'model_confirmed_internal_split'
        if not previous:
            return item, 'first_model_border'
        evidence = self.scanner.evidence
        idx = int(round((sample-WIN_LENGTH//2)/HOP_LENGTH))
        if not 0 <= idx < len(evidence):
            return None, 'model_boundary_missing_rms_evidence'
        center = evidence[idx]
        # The band between lower confirmation and orange threshold belongs
        # to the SAME internal-valley gate. It must not bypass valley checks.
        if (not item.get('rms_valley_direct') and
                center['rms'] <= center['rms_confirmation_lower']):
            return item, 'below_threshold_model_boundary'
        # Above-threshold re-entry/terminal fall are allowed only at the edge,
        # never by searching the full 120-ms window for a different transition.
        if item['kind'] == 'onset' and previous['kind'] == 'offset':
            for j in range(max(0, idx-1), min(len(evidence), idx+2)):
                e = evidence[j]
                edge = int(e['frame']*HOP_LENGTH+WIN_LENGTH//2)
                if (e.get('rms_crossing') == 'onset' and edge > previous['sample']
                        and all(f['rms'] >= f['entry_threshold']
                                for f in evidence[j:idx+1])):
                    return item, 'local_threshold_reentry'
        if item['kind'] == 'offset' and not item.get('rms_valley_direct'):
            limit = max(1, int(round(self.cfg.model_onset_support_window_ms*SAMPLE_RATE/(1000*HOP_LENGTH))))
            trajectory = evidence[idx:min(len(evidence), idx+limit+1)]
            for j, e in enumerate(trajectory):
                if e['rms'] <= e['rms_confirmation_lower']:
                    return item, 'terminal_fall_to_quiet'
                if j and e['rms'] > trajectory[j-1]['rms'] * 1.02:
                    break  # A rebound separates this candidate from later silence.
        tol = int(round(self.cfg.model_onset_shape_match_ms*SAMPLE_RATE/1000))
        # Nearest trough is selected BEFORE eligibility checks; failed or used
        # nearer troughs cannot be bypassed by an older valid trough.
        records = [v for v in self.scanner.shape_valleys if abs(v['sample']-sample) <= tol]
        if not records:
            return None, 'internal_model_border_without_local_valley'
        v = min(records, key=lambda r: (abs(r['sample']-sample), -r['sample']))
        if v['used']:
            return None, 'internal_model_valley_already_used'
        if (v['confirmed_at_sample'] is None or v['confirmed_at_sample'] > latest_sample
                or v['drop_fraction'] + 1e-12 < self.cfg.rms_shape_drop_fraction
                or v['rebound_fraction'] + 1e-12 < self.cfg.rms_shape_rebound_fraction
                or v['rebound_frames'] < self.cfg.rms_shape_rebound_frames):
            return None, 'internal_model_valley_failed_drop_rebound_or_duration'
        # Both the peak and valley must belong to the currently open segment.
        if (self.arbiter.last_onset is None or
                v['peak_sample'] < self.arbiter.last_onset or
                v['sample'] <= self.arbiter.last_onset):
            return None, 'internal_model_valley_outside_current_segment'
        if self.arbiter.expected != 'offset':
            return None, 'internal_model_valley_without_open_segment'
        lo = max(0, int(round((min(sample,v['sample'])-WIN_LENGTH//2)/HOP_LENGTH)))
        hi = min(len(evidence), int(round((max(sample,v['sample'])-WIN_LENGTH//2)/HOP_LENGTH))+1)
        if not evidence[lo:hi]:
            return None, 'internal_model_valley_missing_bridge_evidence'
        quiet_run = 0
        for e in evidence[lo:hi]:
            quiet_run = quiet_run+1 if e['rms'] <= e['activity_gate'] else 0
            if quiet_run >= self.cfg.activity_release_frames:
                return None, 'internal_model_valley_separated_by_confirmed_quiet'
        # A model ON or OFF verifies the same internal split. Commit the OFF
        # first and its explicitly linked ON second at the actual trough.
        return {**item, 'kind':'offset', 'sample':v['sample'],
                'model_original_sample':sample, 'model_original_kind':item['kind'],
                'shared_boundary_sample':v['sample'], 'valley_id':v['id'],
                'valley_drop_fraction':v['drop_fraction'],
                'valley_rebound_fraction':v['rebound_fraction'],
                'rms':v['valley_rms'],
                'resolution':'model_confirmed_owned_valley'}, 'validated_internal_valley'

    def commit(self, item, sock, latest_sample):
        original = item
        item, boundary_reason = self.resolve_model_boundary(item, latest_sample)
        if item is None:
            self.audit.append(dict(kind=original['kind'], sample=original['sample'],
                source=original.get('source'), accepted=0, reason=boundary_reason))
            return False
        if item.get('rms_valley_direct'):
            item = {**item, 'source':'acoustic_rms'}
        valley_verified = boundary_reason in ('validated_internal_valley', 'linked_valley_onset',
                                             'model_confirmed_internal_split')
        if not valley_verified and not self.model_onset_has_acoustic_evidence(item):
            self.audit.append(dict(kind=item['kind'], sample=item['sample'],
                source=item['source'], probability=item.get('model_probability',np.nan),
                accepted=0, reason='model_onset_without_sustained_new_syllable_evidence'))
            return False
        if not valley_verified and not self.onset_rebound_passes_confirmation(item):
            self.audit.append(dict(kind=item['kind'], sample=item['sample'],
                source=item['source'], accepted=0,
                reason='deep_dip_rebound_did_not_pass_RMS_onset_confirmation_level'))
            return False
        # A linked onset is the second half of the immediately preceding,
        # VAD-validated shared boundary, not an independent model prediction.
        previous = self.arbiter.accepted[-1] if self.arbiter.accepted else None
        linked_onset = (item['kind'] == 'onset' and previous is not None and
                        previous['kind'] == 'offset' and
                        int(item['sample']) == int(previous['sample']) and
                        item.get('shared_boundary_sample') == int(item['sample']) and
                        previous.get('shared_boundary_sample') == int(item['sample']))
        if linked_onset:
            allowed, pending, why, ratio = (True, False, 'validated_shared_boundary',
                                           previous.get('vad_support_ratio', 0.))
        elif item.get('rms_edge_vad_ratio') is not None and 'delayed_from' not in item:
            # Strong crossings carry speech support checked on their original
            # edge, before an older model request can make the VAD window stale.
            allowed, pending, why, ratio = (
                True, False, 'validated_rms_edge', item['rms_edge_vad_ratio'])
        else:
            allowed, pending, why, ratio = self.vad.border_decision(
                item['kind'], item['sample'], latest_sample, item['source'])
        if not allowed:
            if pending:
                return False
            self.vad_denied_borders += 1
            if self.cfg.vad_audit_rejected:
                self.audit.append(dict(kind=item['kind'], sample=item['sample'],
                                       source=item['source'], probability=item.get('model_probability',np.nan),
                                       confidence=item.get('acoustic_confidence',np.nan),
                                       vad_support_ratio=ratio, accepted=0, reason=why))
            return False
        shared_offset = item['kind'] == 'offset' and boundary_reason in (
            'validated_internal_valley', 'model_confirmed_internal_split')
        item = {**item,'vad_support_ratio':ratio}
        accepted, reason = self.arbiter.propose(item, latest_sample)
        if not accepted:
            self.audit.append(dict(kind=item['kind'], sample=item['sample'],
                                   source=item['source'], probability=item.get('model_probability', np.nan),
                                   confidence=item.get('acoustic_confidence', np.nan),
                                   accepted=0, reason=reason))
            return False
        if shared_offset and item.get('valley_id') is not None:
            self.scanner.shape_valleys[item['valley_id']]['used'] = True
        # Future local peaks cannot inherit an already segmented syllable.
        self.scanner.reset_shape_tracking()
        if item['kind'] == 'onset' and len(self.arbiter.onsets) == 9 < self.cfg.required:
            self.cfg.rms_threshold = self.original_rms_threshold * 0.70
        sample = int(item['sample'])
        now = time.perf_counter()
        udp_start = now
        error = ''
        if sock is not None:
            try:
                # The accepted onset count is this syllable's index for both borders.
                sock.sendto(make_udp_packet(item['kind'], len(self.arbiter.onsets)),
                            (self.cfg.udp_ip, self.cfg.udp_port))
            except Exception as ex:
                error = str(ex)
        else:
            error = 'UDP disabled'
        send_end = time.perf_counter()
        rec = self.source.locate(sample)
        if rec is None:
            rec = {}
        adc = float(rec.get('adc_start', np.nan))
        adc += (sample - float(rec.get('start_sample', sample)))/SAMPLE_RATE
        elapsed = (send_end - adc)*1000 if np.isfinite(adc) else np.nan
        self.events.append(dict(Trial=self.number, Event=item['kind'],
            BorderTime_sec=sample/SAMPLE_RATE,
            BorderFrame=int(round((sample-WIN_LENGTH/2)/HOP_LENGTH)),
            BoundarySource=item['source'],
            AcousticConfidence=item.get('acoustic_confidence', np.nan),
            ModelProbability=item.get('model_probability', np.nan),
            ModelInference_ms=item.get('model_inference_ms', np.nan),
            ModelRequestID=item.get('model_request_id', np.nan),
            BorderRMS=item.get('rms', np.nan),
            Resolution=item.get('resolution', 'direct'),
            DeferredByArbitration_ms=item.get('arbitration_wait_ms', 0.),
            VADSupportRatio=item.get('vad_support_ratio', np.nan),
            Mic_Input_to_Output_ms=(float(rec.get('put', np.nan))-adc)*1000,
            Audio_Queue_Input_to_Output_ms=(float(rec.get('get', np.nan))-float(rec.get('put', np.nan)))*1000,
            TOTAL_Mic_to_UDP_ms=elapsed,
            UDP_Send_ms=(send_end-udp_start)*1000,
            Over80ms=bool(np.isfinite(elapsed) and elapsed>80),
            UDPError=error, LocalSendSucceeded=(sock is not None and not error)))
        self.audit.append(dict(kind=item['kind'], sample=sample,
                               source=item['source'], probability=item.get('model_probability', np.nan),
                               confidence=item.get('acoustic_confidence', np.nan),
                               accepted=1, reason=boundary_reason,
                               model_original_sample=item.get('model_original_sample'),
                               valley_id=item.get('valley_id'),
                               drop_fraction=item.get('valley_drop_fraction'),
                               rebound_fraction=item.get('valley_rebound_fraction')))
        self.sent_count += 1
        print(f'[TRIAL {self.number}] {item["kind"].upper():6s} '
              f'[{item["source"]}] time={sample/SAMPLE_RATE:.3f}s '
              f'confidence={item.get("acoustic_confidence", np.nan):.2f} '
              f'model_prob={item.get("model_probability", np.nan):.2f} '
              f'latency={elapsed:.1f}ms', flush=True)
        if shared_offset and not self.arbiter.complete:
            # commit above has already emitted OFFSET. Only this explicitly
            # linked ONSET may share its timestamp; all other order, duration,
            # trial-count checks remain in force. The linked onset inherits
            # the validated shared boundary's VAD evidence.
            self.commit({**item, 'kind':'onset',
                         'resolution':'shared_valley_onset_after_model_offset'},
                        sock, latest_sample)
        return True

    def queue_internal_model_split(self, end_sample):
        """Look for sustained speech on both sides of a shallow RMS trough."""
        evidence = self.scanner.evidence
        right_frames = max(4, round(self.cfg.model_right_context_ms / 20))
        left_frames = 6
        i = len(evidence) - right_frames - 1
        if i < left_frames:
            return
        center = evidence[i]
        valley = center['rms']
        sample = i * HOP_LENGTH + WIN_LENGTH//2
        if sample <= self.arbiter.last_sample or valley <= center['activity_gate']:
            return
        min_duration = self.cfg.min_segment_ms * SAMPLE_RATE / 1000
        if any(abs(item['sample']-sample) < min_duration
               for item in self.pending_rms_crossings
               if not item['low_confidence'] and
               (item['kind'] == 'offset' or item['sample'] <= sample)):
            return  # An already classified RMS edge owns this neighborhood.
        if (self.arbiter.last_onset is not None and
                sample-self.arbiter.last_onset < min_duration):
            return
        before = evidence[i-left_frames:i]
        after = evidence[i+1:i+1+right_frames]
        if (valley >= min(f['rms'] for f in before[-2:]) or
                valley > min(f['rms'] for f in after[:2])):
            return
        peak = max(f['rms'] for f in before)
        if peak < max(center['entry_threshold'], center['activity_gate'] * 2):
            return
        if valley > peak * (1 - self.cfg.model_internal_drop_fraction):
            return
        rebound = max(valley * (1 + self.cfg.model_internal_rebound_fraction), valley + 80)
        if not any(min(a['rms'], b['rms']) >= rebound for a, b in zip(after, after[1:])):
            return
        # A gap near the noise floor is the responsibility of the ordinary
        # onset/offset paths. This request is for a missed split in voiced audio.
        if any(f['rms'] <= f['activity_gate'] for f in evidence[i-2:i+3]):
            return
        speech = [self.vad.border_decision(kind, sample, end_sample, 'model_fallback',
                                           local_only=True)
                  for kind in ('offset', 'onset')]
        if not all(result[0] for result in speech):
            return
        for item in self.pending_rms_crossings:
            if item.get('internal_split') and abs(item['sample']-sample) <= 3*HOP_LENGTH:
                return
        if self.dispatch_model(sample, sample, end_sample, 'internal_voiced_rms_dip',
                               local_speech=True):
            self.pending_rms_crossings.append(dict(
                kind='offset', sample=sample, frame=i, rms=valley, low_confidence=True,
                acoustic_confidence=0., internal_split=True, classified_at_sample=end_sample,
                local_vad_ratio=min(result[3] for result in speech),
                request_id=self.seq))
            self.pending_rms_crossings.sort(key=lambda item: item['sample'])

    def match_internal_model_splits(self, result):
        """Require paired neural peaks for the weaker, RMS-ambiguous split."""
        radius = round(self.cfg.model_internal_match_ms * SAMPLE_RATE/1000)
        max_gap = round(self.cfg.model_internal_head_gap_ms * SAMPLE_RATE/1000)
        assigned = set()
        for item in self.pending_rms_crossings:
            if not item.get('internal_split'):
                continue
            boundary = item['sample']
            peaks = [pk for pk in result['peaks'] if abs(pk['sample']-boundary) <= radius]
            for pk in peaks:
                assigned.add((pk['kind'], pk['sample']))
            # Earlier snapshots can lack the required right context.
            if result['request_id'] < item['request_id']:
                continue
            pairs = [(on, off) for on in peaks if on['kind'] == 'onset'
                     for off in peaks if off['kind'] == 'offset'
                     and abs(on['sample']-off['sample']) <= max_gap]
            if not pairs:
                # If coalescing could not retain this scope, give it the
                # bounded deadline instead of treating it as a negative result.
                item['model_checked'] = (result['scope_lo'] <= boundary-radius and
                                         result['scope_hi'] >= boundary+radius)
                continue
            on, off = max(pairs, key=lambda pair: min(pk['probability'] for pk in pair))
            sample = int(off['sample'])
            item['model_candidate'] = dict(
                kind='offset', sample=sample, source='model_fallback',
                internal_model_split=True, shared_boundary_sample=sample,
                rms_edge_vad_ratio=item['local_vad_ratio'], rms=item['rms'],
                model_probability=min(on['probability'], off['probability']),
                model_inference_ms=result['inference_ms'], model_request_id=result['request_id'],
                model_original_sample=sample, acoustic_confidence=0.,
                resolution='paired_model_peaks_at_rms_dip')
        return assigned

    def resolve_internal_split(self, item, sock, latest_sample):
        candidate = item.get('model_candidate')
        if candidate is None:
            self.audit.append(dict(kind='offset', sample=item['sample'],
                                   source='model_fallback', accepted=0,
                                   reason='internal_split_no_paired_model_confirmation'))
            return
        following = self.pending_rms_crossings[0]['sample'] if self.pending_rms_crossings else float('inf')
        previous = self.arbiter.last_onset
        if (self.arbiter.expected != 'offset' or previous is None or
                candidate['sample'] >= following or
                candidate['sample'] - previous < self.cfg.min_segment_ms * SAMPLE_RATE/1000):
            return
        self.commit(candidate, sock, latest_sample)

    def collect_model_results(self, sock):
        """Collect async inference; match uncertain crossings BEFORE arbitration.

        A delayed model prediction must not leapfrog an older unresolved RMS
        crossing. The background model never blocks RMS frame processing.
        """
        for result in self.worker.drain():
            if result['trial'] != self.number:
                continue
            if result['error']:
                self.audit.append(dict(source='model_fallback', reason=result['error'],
                                       accepted=0, sample=np.nan))
                if self.cfg.model_fail_fast:
                    raise RuntimeError(result['error'])
                continue
            paired_peaks = self.match_internal_model_splits(result)
            for pk in result['peaks']:
                if (pk['kind'], pk['sample']) in paired_peaks:
                    continue
                sample = int(pk['sample'])
                if not self.scanner.has_nearby_weak_support(sample):
                    self.audit.append(dict(kind=pk['kind'], sample=sample,
                                           source='model_fallback', accepted=0,
                                           reason='no_low_confidence_activity_support'))
                    continue
                index = int(round((sample-WIN_LENGTH/2)/HOP_LENGTH))
                rms = (self.scanner.evidence[index]['rms']
                       if 0 <= index < len(self.scanner.evidence) else np.nan)
                confidence = (self.scanner.evidence[index]['acoustic_confidence']
                       if 0 <= index < len(self.scanner.evidence) else np.nan)
                candidate = dict(kind=pk['kind'], sample=sample, source='model_fallback',
                            acoustic_confidence=confidence, model_probability=pk['probability'],
                            model_inference_ms=result['inference_ms'],
                            model_request_id=result['request_id'], rms=rms,
                            resolution='model_confirmed_low_rms_or_weak_activity')
                # Match an already observed low-confidence threshold crossing,
                # allowing the MODEL's timestamp/probability to win if available.
                tol = int(round(self.cfg.low_crossing_match_ms*SAMPLE_RATE/1000))
                match = None
                for pending in self.pending_rms_crossings:
                    if (pending['low_confidence'] and not pending.get('internal_split') and pending['kind'] == pk['kind'] and
                            abs(pending['sample']-sample) <= tol):
                        if match is None or abs(pending['sample']-sample) < abs(match['sample']-sample):
                            match = pending
                if match is not None:
                    best = match.get('model_candidate')
                    if best is None or pk['probability'] > best['model_probability']:
                        match['model_candidate'] = candidate
                    self.audit.append(dict(kind=pk['kind'], sample=sample,
                                           source='model_fallback', probability=pk['probability'],
                                           accepted=0, reason='model_matched_pending_low_rms_crossing'))
                    continue
                # Model-only borders for genuinely subthreshold speech remain
                # possible, but cannot skip an older unresolved RMS crossing.
                if (self.pending_rms_crossings and
                        self.pending_rms_crossings[0]['sample'] <= sample):
                    self.pending_unmatched_model.append(candidate)
                else:
                    self._commit_or_defer_model(candidate, sock)

    def _commit_or_defer_model(self, candidate, sock):
        allowed, need_more, _, _ = self.vad.border_decision(
            candidate['kind'], candidate['sample'], self.current_sample, 'model_fallback')
        if need_more:
            self.pending_vad_borders.append(candidate)
        else:
            self.commit(candidate, sock, self.current_sample)

    def _drain_pending_model_borders(self, sock):
        """Do not publish a later model border ahead of an older RMS crossing."""
        keep = []
        for item in sorted(self.pending_unmatched_model, key=lambda x:x['sample']):
            if (self.pending_rms_crossings and
                    self.pending_rms_crossings[0]['sample'] <= item['sample']):
                keep.append(item)
            else:
                self._commit_or_defer_model(item, sock)
        self.pending_unmatched_model = keep

    def _prioritize_quiet_offset(self):
        """A strong fall into real quiet can retire earlier unresolved dips."""
        if self.arbiter.expected != 'offset':
            return
        for i, item in enumerate(self.pending_rms_crossings):
            if item.get('internal_split'):
                return  # A later quiet edge cannot retire an earlier in-flight split.
            if item['low_confidence']:
                if item.get('model_candidate') is not None:
                    return  # Keep the existing arbitration for a matched prediction.
                continue
            if (i == 0 or item['kind'] != 'offset' or
                    item.get('rms_edge_vad_ratio') is None):
                return
            # Own the quiet run: it must follow this crossing within the RMS
            # confirmation window and continue through the current frame.
            evidence = self.scanner.evidence
            edge = item['frame']
            max_frames = round(self.cfg.rms_candidate_max_wait_ms * SAMPLE_RATE /
                               (1000 * HOP_LENGTH))
            if len(evidence) - edge > max_frames + self.cfg.rms_quiet_edge_frames:
                return
            # A prior quiet gap could belong to another syllable. Only retire
            # shallow crossings that occurred within the still-audible tail.
            first = self.pending_rms_crossings[0]['frame']
            prior_quiet = 0
            for frame in evidence[first:edge]:
                prior_quiet = (prior_quiet + 1 if frame['raw_rms'] <= frame['activity_gate']
                               else 0)
                if prior_quiet >= self.cfg.rms_quiet_edge_frames:
                    return
            quiet_start = len(evidence)
            while (quiet_start > edge and
                   evidence[quiet_start-1]['raw_rms'] <= evidence[quiet_start-1]['activity_gate']):
                quiet_start -= 1
            if len(evidence) - quiet_start < self.cfg.rms_quiet_edge_frames:
                return
            border = quiet_start * HOP_LENGTH + WIN_LENGTH//2
            if border - self.arbiter.last_onset < self.cfg.min_segment_ms * SAMPLE_RATE/1000:
                return
            retired = self.pending_rms_crossings[:i]
            retired_samples = {c['sample'] for c in retired}
            self.pending_vad_model_crossings = [
                c for c in self.pending_vad_model_crossings if c['sample'] not in retired_samples]
            for c in retired:
                self.audit.append(dict(kind=c['kind'], sample=c['sample'],
                    source='acoustic_rms', accepted=0, reason='superseded_by_confirmed_quiet_offset'))
            del self.pending_rms_crossings[:i]
            item.update(sample=border, rms=evidence[quiet_start]['rms'],
                        resolution='confirmed_drop_to_quiet')
            return

    def _rms_onset_after_quiet(self, item):
        """Locate the start of a confirmed rise within two hops of its crossing."""
        evidence = self.scanner.evidence
        edge = item['frame']
        start = edge
        while start > max(0, edge-self.cfg.rms_onset_backtrack_frames):
            previous, current = evidence[start-1], evidence[start]
            if not previous['activity_gate'] < previous['raw_rms'] < current['raw_rms']:
                break
            start -= 1
        if start == edge or start < self.cfg.rms_quiet_edge_frames:
            return item
        quiet = evidence[start-self.cfg.rms_quiet_edge_frames:start]
        sample = start * HOP_LENGTH + WIN_LENGTH//2
        if (sample <= self.arbiter.last_sample or
                not all(f['raw_rms'] <= f['activity_gate'] for f in quiet)):
            return item
        return {**item, 'sample': sample, 'rms': evidence[start]['rms'],
                'resolution': 'confirmed_rise_from_quiet'}

    def _resolve_rms_crossings(self, sock, latest_sample):
        """Bounded, chronological decision arbitration for RMS transitions.

        LOW confidence is NOT permission to send RMS. The neural model must
        confirm that border: otherwise discard the weak crossing and do not
        send UDP. Later events wait behind it at most the bounded arbitration
        interval measured from crossing CLASSIFICATION (after lookahead).
        """
        wait_samples = round(self.cfg.low_crossing_wait_ms*SAMPLE_RATE/1000)
        # Capture local support while real frames arrive, including onset
        # lookahead. The model queue and the EOF drain cannot age out this proof.
        for item in self.pending_rms_crossings:
            if not item['low_confidence'] and item.get('rms_edge_vad_ratio') is None:
                allowed, _, _, ratio = self.vad.border_decision(
                    item['kind'], item['sample'], self.current_sample, 'acoustic_rms')
                if allowed:
                    item['rms_edge_vad_ratio'] = ratio
        self._prioritize_quiet_offset()
        while self.pending_rms_crossings and not self.arbiter.complete:
            item = self.pending_rms_crossings[0]
            sample = int(item['sample'])
            model = item.get('model_candidate')
            age = latest_sample-sample
            if item.get('internal_split'):
                waiting = (model is None and not item.get('model_checked') and
                           latest_sample-item['classified_at_sample'] <
                           self.cfg.model_internal_wait_ms*SAMPLE_RATE/1000)
                if waiting and sample > self.arbiter.last_sample:
                    break
                self.pending_rms_crossings.pop(0)
                self.resolve_internal_split(item, sock, latest_sample)
                continue
            # Wait for a neural confirmation only for weak/shallow transitions.
            # The original raw crossing time is preserved for matching, but
            # the arbitration timeout begins when lookahead finished.
            if (item['low_confidence'] and model is None and
                    latest_sample - item.get('classified_at_sample',sample) < wait_samples):
                break
            if item.get('rms_edge_vad_ratio') is None:
                allowed, waiting_for_vad, reason, _ = self.vad.border_decision(
                    item['kind'], sample, latest_sample, 'acoustic_rms')
            else:
                allowed, waiting_for_vad, reason = True, False, 'validated_rms_edge'
            if waiting_for_vad:
                # WebRTC still needs its bounded speech-side lookahead.
                break
            self.pending_rms_crossings.pop(0)
            if not allowed:
                self.vad_denied_borders += 1
                self.audit.append(dict(kind=item['kind'], sample=sample,
                                       source='acoustic_rms', accepted=0,
                                       confidence=item['acoustic_confidence'],
                                       reason='rms_arbitration_'+reason))
                continue
            # Prefer a compatible model result. Rejected model borders never
            # authorize emitting a LOW-confidence RMS border.
            if model is not None:
                model_allowed, _, model_reason, _ = self.vad.border_decision(
                    model['kind'], model['sample'], latest_sample, 'model_fallback')
                # A slightly shifted model border may replace the uncertain
                # timestamp only before the next queued RMS event.
                next_crossing = (self.pending_rms_crossings[0]['sample']
                                 if self.pending_rms_crossings else float('inf'))
                if model_allowed and self.arbiter.last_sample < model['sample'] < next_crossing:
                    model['arbitration_wait_ms'] = max(0., age*1000/SAMPLE_RATE)
                    if self.commit(model, sock, latest_sample):
                        continue
                self.audit.append(dict(kind=model['kind'], sample=model['sample'],
                                       source='model_fallback', accepted=0,
                                       probability=model.get('model_probability', np.nan),
                                       reason='model_not_used_in_arbitration_'+model_reason))
            if item['low_confidence']:
                # ENFORCE model-only behavior even if a configuration value
                # accidentally enables the old RMS-recovery switch.
                self.audit.append(dict(kind=item['kind'], sample=sample,
                                       source='acoustic_rms', accepted=0,
                                       confidence=item['acoustic_confidence'],
                                       crossing_depth=item.get('crossing_depth',np.nan),
                                       crossing_frames=item.get('crossing_followthrough_frames',np.nan),
                                       reason='shallow_crossing_no_model_confirmation_NO_UDP'))
                continue
            proposed = {**item, 'source':'acoustic_rms',
                        'resolution':item.get('resolution', 'confirmed_followthrough_rms'),
                        'arbitration_wait_ms':max(0., age*1000/SAMPLE_RATE)}
            if item['kind'] == 'onset' and item.get('rms_edge_vad_ratio') is not None:
                proposed = self._rms_onset_after_quiet(proposed)
            self.commit(proposed, sock, latest_sample)
            # Only deep, sustained crossings can reach this direct RMS path.
            # Once any earlier candidate is resolved, later strong candidates
            # can proceed while preserving chronological ordering.
        self._drain_pending_model_borders(sock)

    def _flush_vad_pending(self, sock, end_sample):
        """Resolve candidates once real WebRTC frames confirm/deny speech."""
        remaining=[]
        for item in self.pending_vad_borders:
            # Model decisions waiting on WebRTC must also respect acoustic-time
            # ordering: never leapfrog an unresolved earlier RMS crossing.
            if (item.get('source') == 'model_fallback' and self.pending_rms_crossings
                    and self.pending_rms_crossings[0]['sample'] <= item['sample']):
                remaining.append(item)
                continue
            allowed, wait, why, ratio = self.vad.border_decision(
                item['kind'], item['sample'], end_sample, item['source'])
            if wait:
                remaining.append(item)
            else:
                self.commit(item, sock, end_sample)
        self.pending_vad_borders=remaining
        # Low confidence threshold crossing can invoke the model ONLY after VAD
        # confirmation, or is dropped when the speech-side lookahead expires.
        remaining=[]
        for item in self.pending_vad_model_crossings:
            allowed, wait, why, ratio = self.vad.border_decision(
                item['kind'], item['sample'], end_sample, 'acoustic_rms')
            if allowed:
                self.dispatch_model(item['sample'], item['sample'], end_sample,
                                    f'low_confidence_{item["kind"]}_crossing')
            elif wait:
                remaining.append(item)
            else:
                self.vad_denied_requests += 1
                if self.cfg.vad_audit_rejected:
                    self.audit.append(dict(kind=item['kind'], sample=item['sample'],
                               source='vad', accepted=0, reason='model_request_'+why))
        self.pending_vad_model_crossings=remaining

    def emit_confirmed_rms_valleys(self, sock, latest_sample):
        """Direct acoustic path: a verified RMS valley does not need a neural peak.

        Retry while VAD/right context or older crossing arbitration is pending.
        commit() applies the same ownership, duration, age, VAD and single-use
        checks as model-verified valleys. The record is used only after success.
        """
        for v in self.scanner.shape_valleys:
            if v['used'] or v['confirmed_at_sample'] is None:
                continue
            if self.arbiter.complete:
                break
            if self.arbiter.expected != 'offset' or self.arbiter.last_onset is None:
                continue
            if v['sample'] <= self.arbiter.last_onset:
                continue
            if latest_sample-v['sample'] > self.cfg.model_result_max_age_ms*SAMPLE_RATE/1000:
                continue
            if any(c['sample'] < v['sample'] and
                   (not c.get('internal_split') or
                    v['sample']-c['sample'] > HOP_LENGTH)
                   for c in self.pending_rms_crossings):
                continue
            self.commit(dict(kind='offset', sample=v['sample'], source='model_fallback',
                rms_valley_direct=True, acoustic_confidence=1., rms=v['valley_rms'],
                resolution='direct_confirmed_RMS_valley'), sock, latest_sample)

    def process_rms_frame(self, frame, frame_index, sock):
        """Never block the continuous RMS scanner on trained-model inference."""
        frame_end = frame_index*HOP_LENGTH+WIN_LENGTH
        self.vad.update_from_source(self.source, frame_end)
        strong, weak_crossings, weak_request, weak_start, end_sample = self.scanner.frame(frame, frame_index)
        self.current_sample = end_sample
        self.latest_processed_frame = frame_index

        # Only FOLLOW-THROUGH-CLASSIFIED crossings enter the arbiter. A weak
        # shallow event is model-only (never direct RMS->UDP). The original
        # crossing time is preserved even after waiting for 20-120ms of audio.
        for crossing in sorted(strong+weak_crossings, key=lambda x:x['sample']):
            low = any(crossing is w for w in weak_crossings)
            self.pending_rms_crossings.append({**crossing,
                    'rms':crossing.get('rms',self.scanner.evidence[-1]['rms']),
                    'low_confidence':bool(low)})
            if not low and any(p['low_confidence'] for p in self.pending_rms_crossings[:-1]):
                self.high_rms_waited_for_low_crossing += 1

        self.queue_internal_model_split(end_sample)
        self.collect_model_results(sock)
        self._flush_vad_pending(sock, end_sample)
        # Low-confidence shallow/reversed crossings go to the real trained
        # model, after WebRTC confirms speech-side evidence.
        for crossing in weak_crossings:
            allow, wait, reason, ratio = self.vad.border_decision(
                crossing['kind'], crossing['sample'], end_sample, 'acoustic_rms')
            if allow:
                self.dispatch_model(crossing['sample'], crossing['sample'], end_sample,
                                    f'low_confidence_{crossing["kind"]}_crossing')
            elif wait:
                self.pending_vad_model_crossings.append(crossing)
            else:
                self.vad_denied_requests += 1
                if self.cfg.vad_audit_rejected:
                    self.audit.append(dict(kind=crossing['kind'],sample=crossing['sample'],
                        source='vad',accepted=0,reason='model_request_'+reason))

        # Subthreshold weak speech can ALSO receive model inference, but only
        # with confirmed WebRTC speech. This never bypasses WebRTC validation.
        if weak_request and self.vad.currently_confirmed:
            if self.dispatch_model(weak_start if weak_start is not None else end_sample,
                                   end_sample, end_sample, 'vad_confirmed_subthreshold_speech'):
                self.scanner.last_weak_request_sample = end_sample

        # Resolve confirmed RMS transitions and model-only weak crossings in
        # chronological order; NEVER recover an unconfirmed shallow RMS border.
        self.emit_confirmed_rms_valleys(sock, end_sample)
        self._resolve_rms_crossings(sock, end_sample)
        self.emit_confirmed_rms_valleys(sock, end_sample)
        if not self.pending_rms_crossings:
            pending = self.arbiter.release_pending_offset(
                now_sample=frame_index*HOP_LENGTH+WIN_LENGTH//2,
                rms_above=self.scanner.previous_above)
            if pending is not None:
                self.commit(pending, sock, end_sample)

        self.scanner.evidence[-1].update(
            webrtc_vad_speech=int(bool(self.vad.flags and self.vad.flags[-1])),
            webrtc_vad_confirmed=int(self.vad.currently_confirmed),
            webrtc_consecutive_speech_frames=int(self.vad.consecutive),
            pending_rms_crossings=len(self.pending_rms_crossings))

    def record_post_offset_tail(self):
        """Capture real PCM samples only; never process RMS/VAD/model or send UDP.

        Use the accepted offset's audio-sample position, not UDP send time.
        Existing lookahead already recorded counts toward the one-second tail.
        """
        if not self.arbiter.offsets or self.cfg.post_trial_record_sec <= 0:
            return
        src = self.source
        last_offset_sample = round(self.arbiter.offsets[-1] * SAMPLE_RATE)
        tail_samples = round(self.cfg.post_trial_record_sec * SAMPLE_RATE)
        target = last_offset_sample + tail_samples
        # Guard against a stalled device, without adding artificial silence.
        deadline = time.perf_counter() + self.cfg.post_trial_record_sec + 2.0
        with src.cv:
            while src.n < target and not src.closed and not src.error:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                src.cv.wait(timeout=min(0.05, remaining))
            recorded = src.n
            error = src.error
        if error:
            raise RuntimeError(error)
        if recorded < target:
            message = (f'Post-offset audio incomplete: {max(0, recorded-last_offset_sample)/SAMPLE_RATE:.3f}s '
                       f'of {self.cfg.post_trial_record_sec:.3f}s available')
            if self.cfg.wav:
                # A replay cannot contain audio beyond the source file's EOF.
                print(f'[WARNING] {message} (WAV EOF or timeout)', flush=True)
            else:
                raise RuntimeError(message)
        else:
            print(f'[RECORD] Last offset + {self.cfg.post_trial_record_sec:.1f}s captured; '
                  'no additional detection or UDP.', flush=True)

    def run(self, sock, listener):
        optionally_pin_this_thread(self.cfg.rms_cpu_core_ids, 'RMS scanner')
        src = self.source
        if self.cfg.wav:
            stream = WavReplay(self.cfg.wav, src,
                               max(1, round(self.cfg.mic_block_ms*SAMPLE_RATE/1000)))
        else:
            import sounddevice as sd
            stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='int16',
                     blocksize=max(1, round(self.cfg.mic_block_ms*SAMPLE_RATE/1000)),
                     latency='low', device=self.cfg.audio_device, callback=src.callback)
        try:
            self.check_remote(listener)
            src.enabled.set()
            with stream:
                self.stream_latency = getattr(stream, 'latency', None)
                frame_index = 0
                try:
                    while not self.arbiter.complete:
                        self.check_remote(listener)
                        # Update WebRTC from the next audio frame BEFORE draining neural
                        # results, preventing a stale speech/silence classification.
                        got = src.frame(frame_index)
                        if got is None:
                            if src.closed:
                                break
                            continue
                        frame, _ = got
                        self.process_rms_frame(frame, frame_index, sock)
                        frame_index += 1
                    # Let a final outstanding neural response return, without waiting
                    # for it during any normal RMS analysis frame.
                    # On WAV end, do not lose the final crossing because its model
                    # confirmation was still pending. A bounded wait is handled
                    # below; no old model result can reorder an already sent UDP.
                    if not self.arbiter.complete and src.closed and self.cfg.model_finish_grace_sec > 0:
                        finish_started = time.perf_counter()
                        deadline = finish_started+self.cfg.model_finish_grace_sec
                        while time.perf_counter() < deadline and not self.arbiter.complete:
                            self.check_remote(listener)
                            self.collect_model_results(sock)
                            # The recorded timeline has ended; allow the configured
                            # arbitration deadline to expire on the wall clock.
                            elapsed_since_end_ms = (time.perf_counter()-finish_started)*1000
                            end_virtual = self.current_sample + int(max(0.,elapsed_since_end_ms)*SAMPLE_RATE/1000)
                            self._resolve_rms_crossings(sock, end_virtual)
                            if not self.worker.busy.is_set() and self.worker.mailbox.item is None and not self.pending_rms_crossings:
                                break
                            time.sleep(.005)
                except TrialEnd as ex:
                    print(ex, flush=True)
                # Detection has ended exactly as in Code A. Keep the existing
                # stream open only to record the remaining post-offset samples.
                # Preserve the inter-trial pause anchor at detection completion.
                self.ended_at = time.perf_counter()
                self.record_post_offset_tail()
        except TrialEnd as ex:
            print(ex, flush=True)
        finally:
            if self.ended_at is None:
                self.ended_at = time.perf_counter()
            src.stop()
        return self.arbiter.complete

    def save(self, root):
        import pandas as pd
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        folder = root/f'trial{self.number:04d}_{datetime.now():%Y%m%d_%H%M%S_%f}'
        folder.mkdir(parents=True, exist_ok=True)
        stem = f'trial{self.number:04d}'
        audio = self.source.latest_audio()
        duration = len(audio)/SAMPLE_RATE
        with wave.open(str(folder/(stem+'.wav')), 'wb') as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(SAMPLE_RATE)
            f.writeframes(audio.astype('<i2', copy=False).tobytes())
        intervals = []
        cursor = 0.0
        for a, b in zip(self.arbiter.onsets, self.arbiter.offsets):
            a, b = max(cursor, a), min(duration, b)
            if a > cursor:
                intervals.append((cursor, a, 'silent'))
            if b > a:
                intervals.append((a, b, 'syll'))
            cursor = max(cursor, b)
        if len(self.arbiter.onsets) > len(self.arbiter.offsets):
            a = max(cursor, self.arbiter.onsets[-1])
            if a > cursor:
                intervals.append((cursor, a, 'silent'))
            if duration > a:
                intervals.append((a, duration, 'unclosed'))
        elif duration > cursor:
            intervals.append((cursor, duration, 'silent'))
        write_textgrid(folder/(stem+'.TextGrid'), intervals, duration)
        write_textgrid(folder/(stem+'_speech_only.TextGrid'),
                       [(a, b, '' if label=='silent' else label) for a, b, label in intervals],
                       duration)
        evidence = pd.DataFrame(self.scanner.evidence)
        announced = pd.DataFrame(self.events)
        audit = pd.DataFrame(self.audit)
        reqs = pd.DataFrame(self.model_requests)
        evidence.to_csv(folder/'acoustic_evidence.tsv', sep='\t', index=False)
        pd.DataFrame(self.scanner.crossing_decisions).to_csv(
            folder/'rms_crossing_decisions.tsv', sep='\t', index=False)
        announced.to_csv(folder/'online_latency_announced_borders.tsv', sep='\t', index=False)
        audit.to_csv(folder/'model_fallback_decisions.tsv', sep='\t', index=False)
        pd.DataFrame(self.scanner.shape_valleys).to_csv(folder/'valley_decisions.tsv', sep='\t', index=False)
        reqs.to_csv(folder/'model_requests.tsv', sep='\t', index=False)
        pd.DataFrame([dict(kind=p['kind'], sample=p['sample'],
                          confidence=p.get('acoustic_confidence'),
                          model_attached=bool(p.get('model_candidate')))
                      for p in self.pending_rms_crossings]).to_csv(
                          folder/'unresolved_rms_crossings.tsv', sep='\t', index=False)
        pd.DataFrame([dict(vad_frame=i, start_sec=i*self.vad.frame_samples/SAMPLE_RATE,
              speech=int(flag), rms=self.vad.frame_rms[i],
              confirmed=int(self.vad.confirmed[i])) for i,flag in enumerate(self.vad.flags)]).to_csv(
              folder/'webrtc_vad_frames.tsv',sep='\t',index=False)
        pd.DataFrame(self.source.records).to_csv(folder/'mic_chunks.tsv', sep='\t', index=False)
        if self.cfg.save_excel:
            with pd.ExcelWriter(folder/'latency_trace.xlsx') as writer:
                announced.to_excel(writer, sheet_name='AnnouncedBorders', index=False)
                evidence.to_excel(writer, sheet_name='AllRMSFrames', index=False)
                audit.to_excel(writer, sheet_name='ModelDecisions', index=False)
                reqs.to_excel(writer, sheet_name='ModelRequests', index=False)
        fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
        axes[0].plot(np.arange(len(audio))/SAMPLE_RATE, audio/32768., lw=.45)
        axes[0].set_ylabel('Amplitude')
        if not evidence.empty:
            axes[1].plot(evidence['time_sec'], evidence['rms'], lw=1, label='RMS (stream-normalized if loud)')
            if 'webrtc_vad_confirmed' in evidence.columns:
                # Near-bottom horizontal markers show when WebRTC permitted speech.
                speech = evidence['webrtc_vad_confirmed'].astype(bool).to_numpy()
                axes[1].fill_between(evidence['time_sec'], 0,
                    self.cfg.rms_threshold*0.07, where=speech,
                    color='limegreen', alpha=0.22, step='mid',
                    label='WebRTC confirmed speech')
            # Draw the threshold and confirmation levels actually used by
            # each RMS frame, including the reduction after accepted onset 9.
            axes[1].step(evidence['time_sec'], evidence['entry_threshold'],
                            where='post', color='orange', lw=1.6,
                            label='RMS threshold (30% lower after onset 9)')
            axes[1].step(evidence['time_sec'], evidence['rms_confirmation_upper'],
                            where='post', color='darkorange', lw=.7, ls=':', alpha=.8,
                            label='RMS onset confirmation level')
            axes[1].step(evidence['time_sec'], evidence['rms_confirmation_lower'],
                            where='post', color='darkorange', lw=.7, ls='-.', alpha=.8,
                            label='RMS offset confirmation level')
            axes[1].plot(evidence['time_sec'], evidence['noise_floor'],
                         color='gray', lw=.8, alpha=.7, label='Estimated quiet noise')
            axes[1].plot(evidence['time_sec'], evidence['activity_gate'],
                         color='purple', lw=.8, alpha=.6, label='Weak activity gate')
        colors = {
            ('onset', 'acoustic_rms'):(self.cfg.rms_onset_color, 'RMS onset'),
            ('offset', 'acoustic_rms'):(self.cfg.rms_offset_color, 'RMS offset'),
            ('onset', 'model_fallback'):(self.cfg.model_onset_color, 'Model onset'),
            ('offset', 'model_fallback'):(self.cfg.model_offset_color, 'Model offset'),
        }
        used = set()
        for row in self.events:
            color, label = colors[(row['Event'], row['BoundarySource'])]
            for ax in axes:
                ax.axvline(row['BorderTime_sec'], color=color, ls='--', lw=1.4,
                           alpha=.95, label=(label if ax is axes[1] and label not in used else None))
            used.add(label)
        axes[1].set_ylabel('PCM16 RMS')
        axes[1].set_xlabel('Time (s)')
        axes[1].legend(loc='upper right')
        axes[0].set_title(f'Trial {self.number}: {len(self.arbiter.onsets)} onsets / '
                          f'{len(self.arbiter.offsets)} offsets (RMS continuous + async trained model)')
        fig.tight_layout()
        fig.savefig(folder/(stem+'_acoustic_plot.pdf'))
        plt.close(fig)
        lat = [r['TOTAL_Mic_to_UDP_ms'] for r in self.events
               if np.isfinite(r['TOTAL_Mic_to_UDP_ms'])]
        summary = dict(Trial=self.number, Complete=self.arbiter.complete,
                       NumOnsets=len(self.arbiter.onsets), NumOffsets=len(self.arbiter.offsets),
                       RMSBorders=sum(r['BoundarySource']=='acoustic_rms' for r in self.events),
                       ModelBorders=sum(r['BoundarySource']=='model_fallback' for r in self.events),
                       RMSFramesProcessed=self.scanner.rms_frames_processed,
                       ModelRequests=len(self.model_requests),
                       LowConfidenceRMSRecovered=self.rms_recovered_low_crossings,
                       ShallowCrossingsDelegated=sum(r['crossing_decision']=='model_only' for r in self.scanner.crossing_decisions),
                       FollowthroughRMSCrossings=sum(r['crossing_decision']=='strong_rms' for r in self.scanner.crossing_decisions),
                       HighRMSEventsDeferred=self.high_rms_waited_for_low_crossing,
                       VADConfirmedFrames=sum(self.vad.confirmed),
                       VADSpeechFrames=sum(self.vad.flags),
                       VADDeniedModelRequests=self.vad_denied_requests,
                       VADDeniedBorders=self.vad_denied_borders,
                       WorkerMailboxCoalesced=self.worker.mailbox.coalesced,
                       ModelWorkerError=self.worker.error or '',
                       RemoteTrialEndReason=self.remote_reason, Error=self.status,
                       P95_ms=float(np.percentile(lat, 95)) if lat else None,
                       Max_ms=float(max(lat)) if lat else None,
                       Over80ms=sum(r['Over80ms'] for r in self.events), Folder=str(folder))
        (folder/'metadata.json').write_text(json.dumps(dict(summary=summary,
                               settings=asdict(self.cfg)), indent=2, default=str))
        old_path = root/'trial_summary.xlsx'
        if self.cfg.save_excel:
            old = pd.read_excel(old_path) if old_path.exists() else pd.DataFrame()
            pd.concat([old, pd.DataFrame([summary])], ignore_index=True).to_excel(old_path, index=False)
        print(f'[SAVE] {folder} - RMS {summary["RMSBorders"]}, '
              f'model {summary["ModelBorders"]}, '
              f'frames processed {summary["RMSFramesProcessed"]}', flush=True)
        return folder


def write_textgrid(path, intervals, duration):
    with open(path, 'w', encoding='utf-8') as f:
        f.write('File type = "ooTextFile"\nObject class = "TextGrid"\n\n')
        f.write(f'xmin = 0\nxmax = {duration:.8f}\ntiers? <exists>\nsize = 1\nitem []:\n')
        f.write('    item [1]:\n        class = "IntervalTier"\n        name = "syll"\n')
        f.write(f'        xmin = 0\n        xmax = {duration:.8f}\n        intervals: size = {len(intervals)}\n')
        for i, (a, b, label) in enumerate(intervals, 1):
            f.write(f'        intervals [{i}]:\n            xmin = {a:.8f}\n'
                    f'            xmax = {b:.8f}\n            text = "{label}"\n')


def boundary_regression_tests():
    """Deterministic regression cases; no microphone, checkpoint or UDP sends."""
    cfg = replace(Settings(), rms_threshold=1200., min_segment_ms=60.)
    def fixture(levels):
        t = Trial.__new__(Trial)
        t.number = 1
        t.cfg = replace(cfg)
        t.original_rms_threshold = cfg.rms_threshold
        t.scanner = AcousticDetector(t.cfg)
        requests = []
        for i, level in enumerate(levels):
            t.scanner.frame(np.full(WIN_LENGTH, level, np.int16), i)
            requests.extend(t.scanner.shape_model_requests)
        t.current_sample = (len(levels)-1)*HOP_LENGTH+WIN_LENGTH
        t.arbiter = BorderArbiter(t.cfg)
        start = 3*HOP_LENGTH+WIN_LENGTH//2
        t.arbiter.propose(dict(kind='onset', source='acoustic_rms', sample=start), t.current_sample)
        return t, requests
    def candidate(sample, kind='onset'):
        return dict(kind=kind, sample=sample, source='model_fallback', model_probability=.95)
    def at(frame):
        return frame*HOP_LENGTH+WIN_LENGTH//2
    cases = 0
    # User's good rebound survives and snaps model jitter to its actual trough.
    t, req = fixture([80]*3+[3800]*8+[1700]*4+[2800]*8)
    assert len(req) == 1
    for kind in ('onset', 'offset'):
        result, reason = t.resolve_model_boundary(candidate(req[0]+HOP_LENGTH,kind), t.current_sample)
        assert result and result['sample'] == req[0] and result['kind'] == 'offset', reason
        assert result['model_original_sample'] == req[0]+HOP_LENGTH
        cases += 1
    # A shallow 17% high-energy dip cannot pass via any model kind.
    for levels in ([7200]*8+[6000]*4+[7000]*8,
                   [2900]*8+[2050]*4+[2350]*8,
                   [2750]*8+[2200]*4+[2750]*8):
        t, req = fixture([80]*3+levels)
        assert not req
        v = t.scanner.shape_valleys[-1]
        for kind in ('onset','offset'):
            result, reason = t.resolve_model_boundary(candidate(v['sample'],kind), t.current_sample)
            assert result is None, (kind, reason)
            cases += 1
    # A minor rebound resets the local peak: an old 8000 cannot justify 5200->4000.
    t, req = fixture([80]*3+[8000]*6+[5000]*4+[5200]*4+[4000]*4+[6000]*7)
    assert not req
    v = t.scanner.shape_valleys[-1]
    assert abs(v['peak_rms']-5200.) < 1e-6
    assert t.resolve_model_boundary(candidate(v['sample']),t.current_sample)[0] is None
    cases += 1
    # Deep drop but insufficient or interrupted rebound must fail.
    for rebound in ([2000]*8, [2800]*2+[1900]*3+[2800]*2):
        t, req = fixture([80]*3+[3800]*8+[1700]*4+rebound)
        assert not req, req
        assert t.resolve_model_boundary(candidate(t.scanner.shape_valleys[0]['sample']),t.current_sample)[0] is None
        cases += 1
    # Confirmation cannot use not-yet-arrived right context.
    t, req = fixture([80]*3+[3800]*8+[1700]*4+[2800]*8)
    v = t.scanner.shape_valleys[0]
    assert t.resolve_model_boundary(candidate(v['sample']),v['confirmed_at_sample']-1)[0] is None
    cases += 1
    # A consumed valley cannot validate another model prediction.
    v['used'] = True
    for kind in ('onset','offset'):
        assert t.resolve_model_boundary(candidate(v['sample'],kind),t.current_sample)[0] is None
        cases += 1
    # A nearer failed trough blocks a different confirmed trough even in tolerance.
    v['used'] = False
    t.scanner.shape_valleys.append(dict(v, id=1, sample=v['sample']+HOP_LENGTH,
        drop_fraction=.10, confirmed_at_sample=None))
    assert t.resolve_model_boundary(candidate(v['sample']+HOP_LENGTH),t.current_sample)[0] is None
    cases += 1
    # A trough from before the currently open segment cannot be borrowed.
    t.scanner.shape_valleys.pop()
    t.arbiter.last_onset = v['sample']+1
    assert t.resolve_model_boundary(candidate(v['sample']),t.current_sample)[0] is None
    cases += 1
    # Loud terminal offsets still pass when they fall directly into quiet.
    t, req = fixture([80]*3+[3800]*8+[3000,1800,700,80,80,80])
    result, reason = t.resolve_model_boundary(candidate(at(11),'offset'),t.current_sample)
    assert result and reason == 'terminal_fall_to_quiet', reason
    # But a rebound in between must not borrow that eventual quiet.
    t, req = fixture([80]*3+[3800]*8+[3000,3400,3300,700,80,80])
    assert t.resolve_model_boundary(candidate(at(11),'offset'),t.current_sample)[0] is None
    cases += 2
    # True below-threshold quiet boundaries keep their independent safeguards.
    result, reason = t.resolve_model_boundary(candidate(at(15),'offset'),t.current_sample)
    assert result and reason == 'below_threshold_model_boundary', reason
    cases += 1
    # Full commit: exactly one OFF/ON pair, no duplicate UDP payloads, actual valley time.
    t, req = fixture([80]*3+[3800]*8+[1700]*4+[2800]*8)
    class AllowVAD:
        def border_decision(self,*args):
            return True, False, 'test_speech', 1.
    class Source:
        def locate(self,sample):
            return None
    class Socket:
        def __init__(self):
            self.sent = []
        def sendto(self,payload,address):
            self.sent.append(payload)
    t.vad = AllowVAD()
    t.source = Source()
    t.events, t.audit = [], []
    t.sent_count = t.vad_denied_borders = 0
    sender = Socket()
    assert t.commit(candidate(req[0]+HOP_LENGTH), sender, t.current_sample)
    assert [e['Event'] for e in t.events] == ['offset','onset']
    assert all(e['BorderTime_sec'] == req[0]/SAMPLE_RATE for e in t.events)
    assert t.scanner.shape_valleys[0]['used']
    assert not t.commit(candidate(req[0]),sender,t.current_sample)
    assert len(sender.sent) == 2
    assert [struct.unpack(UDP_STRUCT_FORMAT,x)[1:4] for x in sender.sent] == [
        (0, 0, 1), (1, 0, 2)]
    cases += 1
    # Existing minimum segment and stale-result guards still prohibit sends.
    for mode in ('short','stale'):
        t, req = fixture([80]*3+[3800]*8+[1700]*4+[2800]*8)
        t.vad, t.source = AllowVAD(), Source()
        t.events, t.audit = [], []
        t.sent_count = t.vad_denied_borders = 0
        if mode == 'short':
            t.cfg.min_segment_ms = 1000.
        now = t.current_sample if mode == 'short' else t.current_sample+3*SAMPLE_RATE
        sender = Socket()
        assert not t.commit(candidate(req[0]),sender,now)
        assert not sender.sent and not t.scanner.shape_valleys[0]['used']
        cases += 1
    # Regression: orange-threshold crossing must preserve a valid local valley.
    old_cfg = cfg
    cfg = replace(cfg, rms_threshold=1550.)
    for dip in (1350, 1500, 1700):
        t, req = fixture([80]*3+[3000]*8+[dip]*4+[2400]*8)
        assert len(req) == 1, ('Cross-threshold valley lost', dip, t.scanner.shape_valleys)
        for kind in ('onset','offset'):
            result, reason = t.resolve_model_boundary(candidate(req[0],kind),t.current_sample)
            assert result and reason == 'validated_internal_valley', (dip,kind,reason)
            assert result['sample'] == req[0]
            cases += 1
    # Full commit for the reported dip emits one pair, even when both kinds
    # of prediction are returned by the asynchronous model.
    t, req = fixture([80]*3+[3000]*8+[1350]*4+[2200]*8)
    t.vad, t.source = AllowVAD(), Source()
    t.events, t.audit = [], []
    t.sent_count = t.vad_denied_borders = 0
    sender = Socket()
    assert t.commit(candidate(req[0]),sender,t.current_sample)
    assert not t.commit(candidate(req[0],'offset'),sender,t.current_sample)
    assert [e['Event'] for e in t.events] == ['offset','onset']
    assert len(sender.sent) == 2
    cases += 1
    # One frame below the lower level may be bridged; sustained quiet cannot.
    t, req = fixture([80]*3+[3000]*8+[1400]*3+[1100]+[1400]*3+[2200]*8)
    assert len(req) == 1, ('Brief lower-level dip erased peak', req)
    cases += 1
    t, req = fixture([80]*3+[3000]*8+[80]*4+[2200]*8)
    assert not req, ('Confirmed quiet was incorrectly turned into shared valley', req)
    cases += 1
    # A shallow cross-threshold drop is still insufficient, even with rebound.
    t, req = fixture([80]*3+[2000]*8+[1450]*4+[2200]*8)
    assert not req
    v = t.scanner.shape_valleys[-1]
    for kind in ('onset','offset'):
        assert t.resolve_model_boundary(candidate(v['sample'],kind),t.current_sample)[0] is None
        cases += 1
    # A deep drop without enough sustained rebound remains unconfirmed.
    t, req = fixture([80]*3+[3000]*8+[1350]*4+[1650]*8)
    assert not req
    cases += 1
    # Direct RMS path: no neural predictions, including single-hop valleys.
    for peak, trough, rebound in ((5400,1600,3500),(5800,850,1800),
                                  (3250,1550,2200),(3000,1350,2200),
                                  (5000,1900,3000),(5000,0,3000)):
        cfg = replace(cfg, rms_threshold=1200.)
        t, req = fixture([80]*3+[peak]*8+[trough]+[rebound]*6)
        assert len(req) == 1, ('Narrow valley erased', peak,trough,rebound,req)
        t.vad, t.source = AllowVAD(), Source()
        t.events, t.audit, t.pending_rms_crossings = [], [], []
        t.sent_count = t.vad_denied_borders = 0
        sender = Socket()
        t.emit_confirmed_rms_valleys(sender,t.current_sample)
        assert [e['Event'] for e in t.events] == ['offset','onset'], t.audit
        assert all(e['BoundarySource']=='acoustic_rms' for e in t.events)
        assert all(e['BorderTime_sec']==at(11)/SAMPLE_RATE for e in t.events)
        t.emit_confirmed_rms_valleys(sender,t.current_sample)
        assert len(sender.sent)==2, 'Duplicate direct valley'
        cases += 1
    # A rebound need not increase monotonically: persistence above its
    # confirmation level is sufficient, even if its new peak starts decaying.
    t, req = fixture([80]*3+[5800]*8+[850]+[3250,2600,2100,1800])
    assert len(req)==1, ('Decaying but sustained rebound lost',req)
    t.vad, t.source = AllowVAD(), Source()
    t.events, t.audit, t.pending_rms_crossings = [], [], []
    t.sent_count = t.vad_denied_borders = 0
    sender = Socket()
    t.emit_confirmed_rms_valleys(sender,t.current_sample)
    assert len(sender.sent)==2, t.audit
    cases += 1
    # Negative controls through the direct emitter, not merely the classifier.
    for levels in ([7200]*8+[6000]+[7000]*6,
                   [3000]*8+[1350]+[1650]*6,
                   [3000]*8+[1350]+[2200]*2+[80]*4):
        t, req = fixture([80]*3+levels)
        t.vad, t.source = AllowVAD(), Source()
        t.events, t.audit, t.pending_rms_crossings = [], [], []
        t.sent_count = t.vad_denied_borders = 0
        sender = Socket()
        t.emit_confirmed_rms_valleys(sender,t.current_sample)
        assert not sender.sent and not req, (levels,t.audit)
        cases += 1
    # VAD and unresolved earlier borders still prevent direct publication.
    for mode in ('vad','older_crossing'):
        t, req = fixture([80]*3+[5000]*8+[1900]+[3000]*6)
        class DenyVAD:
            def border_decision(self,*args):
                return False,False,'test_no_speech',0.
        t.vad = DenyVAD() if mode=='vad' else AllowVAD()
        t.source = Source()
        t.events, t.audit = [], []
        t.pending_rms_crossings = [dict(sample=req[0]-1)] if mode=='older_crossing' else []
        t.sent_count = t.vad_denied_borders = 0
        sender = Socket()
        t.emit_confirmed_rms_valleys(sender,t.current_sample)
        assert not sender.sent
        cases += 1
    cfg = old_cfg
    print(f'PASS: {cases} strict boundary regression cases')


def self_test():
    """Exercise WebRTC silence rejection, voiced evidence, UDP and asynchronous inference."""
    p = validate_settings(Settings())
    # RMS calibration test: first (loudest) peak is excluded, remaining pink
    # midpoint levels are averaged, and the exact analysis window is 25/20ms.
    synthetic = np.full(int(5.7*SAMPLE_RATE), 40, dtype=np.int16)
    starts = [1.00, 1.75, 2.50, 3.25, 4.00]
    levels = [9000, 2500, 3500, 3000, 4000]
    for sec, val in zip(starts, levels):
        a = int(sec*SAMPLE_RATE)
        b = int((sec+.24)*SAMPLE_RATE)
        synthetic[a:b] = val
    calibrated = analyze_rms_calibration(synthetic,p)
    assert len(calibrated['peaks']) == 5, calibrated['peaks']
    assert calibrated['peaks'][0]['excluded_first']
    expected = np.mean([(float(x)+40.)*.5 for x in levels[1:]])
    assert abs(calibrated['threshold']-expected) < 160, (calibrated['threshold'],expected)
    assert abs(calibrated['threshold']-
               np.mean([r['pink_level'] for r in calibrated['peaks'][1:]])) < 1e-8

    # Multi-frame RMS regression tests based on the marked shallow rises/dips.
    # A shallow threshold tick, or a valley that never goes far enough down,
    # must not become an RMS border merely because it touched the orange line.
    def rms_classifications(levels):
        det = AcousticDetector(p)
        for i, level in enumerate(levels):
            det.frame(np.full(WIN_LENGTH, round(level), np.int16), i)
        return det.crossing_decisions

    base = 80.
    threshold = float(p.rms_threshold)
    shallow_rise = rms_classifications([base]*8 +
            [threshold+60, threshold+120, threshold+45] + [base]*7)
    assert any(x['kind']=='onset' and x['crossing_decision']=='model_only'
               for x in shallow_rise), shallow_rise
    assert all(x['acoustic_confidence'] <= p.low_confidence_max
               for x in shallow_rise if x['crossing_decision']=='model_only')
    assert not any(x['kind']=='onset' and x['crossing_decision']=='strong_rms'
                   for x in shallow_rise), shallow_rise

    shallow_valley = rms_classifications([base]*8 + [threshold+1600]*8 +
            [threshold-65, threshold-105, threshold-85] +
            [threshold+1500]*8 + [base]*8)
    assert any(x['kind']=='offset' and x['crossing_decision']=='model_only'
               for x in shallow_valley), shallow_valley
    assert all(x['acoustic_confidence'] <= p.low_confidence_max
               for x in shallow_valley if x['crossing_decision']=='model_only')
    assert len([x for x in shallow_valley if x['kind']=='offset' and
                x['crossing_decision']=='strong_rms']) == 1, shallow_valley

    long_shallow = rms_classifications([base]*8 + [threshold+80]*11 + [base]*8)
    assert any(x['crossing_decision']=='model_only' and
               x['crossing_reason']=='insufficient_excursion_timeout'
               for x in long_shallow), long_shallow
    assert not any(x['kind']=='onset' and x['crossing_decision']=='strong_rms'
                   for x in long_shallow)

    full_transitions = rms_classifications([base]*8 + [threshold+1700]*8 + [base]*8)
    assert [(x['kind'],x['crossing_decision']) for x in full_transitions] == [
        ('onset','strong_rms'), ('offset','strong_rms')], full_transitions
    assert all(x['crossing_followthrough_frames'] >= p.rms_confirm_min_frames
               for x in full_transitions)

    # Suppress the small high-energy vowel ripples highlighted in Trials 7/8.
    def shape_requests(levels):
        det = AcousticDetector(p)
        requested = []
        for i, level in enumerate(levels):
            det.frame(np.full(WIN_LENGTH, round(level), np.int16), i)
            requested.extend(det.shape_model_requests)
        return det, requested
    ripple, ripple_requests = shape_requests([80]*8 + [3600]*10 +
        [3150, 3060, 3220, 3090, 3210, 3250, 3120, 3300, 3350, 3470] + [80]*7)
    assert not ripple_requests, ('RMS ripples incorrectly requested model', ripple_requests)
    single_frame_spike, spike_requests = shape_requests([80]*8 + [3600]*8 +
        [2450]*5 + [2950] + [2500]*3 + [80]*5)
    assert not spike_requests, ('Single rebound frame incorrectly requested model', spike_requests)
    true_valley, valley_requests = shape_requests([80]*8 + [6000]*8 +
        [3000]*6 + [4500]*7 + [80]*5)
    assert len(valley_requests)==1, ('Persistent drop/rebound lost', valley_requests)

    # The acoustic validator rejects a model ON in a sustained plateau, but
    # preserves a confirmed, shared within-speech boundary and genuine rise.
    t_guard = Trial.__new__(Trial)
    t_guard.cfg = p
    t_guard.current_sample = 35*HOP_LENGTH+WIN_LENGTH
    t_guard.arbiter = BorderArbiter(p)
    t_guard.arbiter.accepted = [dict(kind='offset', sample=10*HOP_LENGTH+WIN_LENGTH//2)]
    t_guard.scanner = ripple
    plateau_sample = 23*HOP_LENGTH+WIN_LENGTH//2
    assert not t_guard.model_onset_has_acoustic_evidence(
        dict(kind='onset', source='model_fallback', sample=plateau_sample))
    t_guard.scanner = true_valley
    t_guard.arbiter = BorderArbiter(p)
    t_guard.arbiter.propose(dict(kind='onset', source='acoustic_rms',
        sample=8*HOP_LENGTH+WIN_LENGTH//2), t_guard.current_sample)
    resolved, reason = t_guard.resolve_model_boundary(
        dict(kind='onset', source='model_fallback', sample=valley_requests[0]), t_guard.current_sample)
    assert resolved and reason == 'validated_internal_valley', reason

    # Even if a weak crossing passes VAD, no model result means NO RMS UDP.
    # Test arbitration without constructing a live microphone/UDP socket.
    class _AlwaysAllowVAD:
        def border_decision(self,*args):
            return True,False,'vad_passed',1.
    t = Trial.__new__(Trial)
    t.cfg = p
    t.vad = _AlwaysAllowVAD()
    t.arbiter = BorderArbiter(p)
    t.pending_vad_borders = []
    t.pending_unmatched_model = []
    t.vad_denied_borders = 0
    t.audit = []
    t.rms_recovered_low_crossings = 0
    t.commit = lambda *args: (_ for _ in ()).throw(
        AssertionError('Shallow RMS was incorrectly promoted to UDP border'))
    weak = next(x for x in shallow_rise if x['kind']=='onset')
    t.pending_rms_crossings = [{**weak, 'low_confidence':True}]
    deadline_sample = (weak['classified_at_sample'] +
                        round((p.low_crossing_wait_ms + 40.)*SAMPLE_RATE/1000))
    t._resolve_rms_crossings(None, deadline_sample)
    assert not t.pending_rms_crossings and not t.arbiter.accepted
    assert any(a.get('reason')=='shallow_crossing_no_model_confirmation_NO_UDP'
               for a in t.audit), t.audit

    # When the model supplies an in-window same-kind prediction, it can still
    # confirm the uncertain border via the original chronological arbiter.
    captured = []
    t.commit = lambda item, sock, sample: (captured.append(item) or True)
    t.pending_rms_crossings = [{**weak, 'low_confidence':True,
        'model_candidate':dict(kind='onset', sample=weak['sample'],
                               source='model_fallback',model_probability=.93)}]
    t._resolve_rms_crossings(None, deadline_sample)
    assert len(captured)==1 and captured[0]['source']=='model_fallback',captured

    # WebRTC regression test: zero microphone samples can never create speech,
    # even if an RMS threshold crossing or model sigmoid tries to propose it.
    class _ArraySource:
        def __init__(self, audio):
            self.audio = np.asarray(audio, dtype=np.int16)
            self.n = len(self.audio)
            self.cv = threading.Condition()

    quiet = _ArraySource(np.zeros(SAMPLE_RATE, np.int16))
    quiet_vad = WebRTCSpeechGate(p)
    quiet_vad.update_from_source(quiet, quiet.n)
    assert not quiet_vad.currently_confirmed and not any(quiet_vad.flags)
    assert not quiet_vad.border_decision('onset', 2500, quiet.n, 'acoustic_rms')[0]
    assert not quiet_vad.border_decision('offset', 2500, quiet.n, 'model_fallback')[0]

    # Deterministic WebRTC-like test stub isolates the speech-state logic.
    class _SpeechStub:
        def is_speech(self, frame_bytes, sample_rate):
            pcm = np.frombuffer(frame_bytes, dtype='<i2')
            return bool(np.max(np.abs(pcm.astype(np.int32))) > 500)

    n = p.vad_frame_ms * SAMPLE_RATE//1000
    pcm = np.r_[np.full(n*12, 100, np.int16),
                np.full(n*12, 1200, np.int16),
                np.full(n*12, 100, np.int16)]
    spoken_src = _ArraySource(pcm)
    v = WebRTCSpeechGate(p, vad=_SpeechStub())
    speaking_until = n*18
    v.update_from_source(spoken_src, speaking_until)
    voiced_onset = 12*n + WIN_LENGTH//2
    assert v.currently_confirmed
    allowed, wait, reason, ratio = v.border_decision('onset', voiced_onset,
                                  speaking_until, 'acoustic_rms')
    assert allowed and not wait, (reason, ratio)
    v.update_from_source(spoken_src, len(pcm))
    assert not v.currently_confirmed
    allowed, *_ = v.border_decision('onset', len(pcm)-n, len(pcm), 'model_fallback')
    assert not allowed, 'Late model result in silence was accepted'

    scanner = AcousticDetector(p)
    arbiter = BorderArbiter(p)
    frames = [np.full(WIN_LENGTH, 95, np.int16) for _ in range(70)]
    for i in range(15, 20):
        frames[i][:] = 700  # Quiet speech below main threshold
    for i in range(40, 48):
        frames[i][:] = min(30000, int(p.rms_threshold + 2000))  # High-confidence RMS burst
    quiet_trigger = False
    rms_on = False
    for i, f in enumerate(frames):
        strong, weak, ready, lo, end = scanner.frame(f, i)
        quiet_trigger |= ready
        rms_on |= any(x['kind']=='onset' for x in strong)
    assert quiet_trigger, 'Quiet subthreshold speech was not delegated to the model'
    assert rms_on, 'High confidence RMS onset absent'
    assert scanner.rms_frames_processed == len(frames)
    a, why = arbiter.propose(dict(kind='onset', sample=1000, source='model_fallback'), 1200)
    assert a, why
    a, why = arbiter.propose(dict(kind='offset', sample=1000 + int(.12*SAMPLE_RATE), source='model_fallback'), 3100)
    assert a, why
    assert arbiter.expected == 'onset'
    pk = probability_peak_frames([.1, .82, .92, .7, .2, .85, .9, .3], .75, .4, 2)
    assert [i for i, _ in pk] == [2, 6], pk
    for k in ('onset', 'offset'):
        unpack = struct.unpack(UDP_STRUCT_FORMAT, make_udp_packet(k, 1))
        assert unpack[:4] == (0xab, 1 if k=='onset' else 0, 0, 1)
    # Deliberately slow fake model must not block 20ms-frame RMS scanner.
    def fake_model(req):
        time.sleep(.15)
        size = 1+(len(req['audio'])-WIN_LENGTH)//HOP_LENGTH
        o = np.zeros(size, np.float32)
        f = np.zeros(size, np.float32)
        at = max(0, min(size-1, (req['scope_lo']-req['start_sample']-WIN_LENGTH//2)//HOP_LENGTH))
        o[at] = .94
        return o, f, 150.
    worker = ModelWorker(p, inference_override=fake_model)
    # Cannot use full Trial without a live AudioSource stream; test mailbox isolation.
    req = dict(id=1, trial=1, audio=np.zeros(SAMPLE_RATE//2, np.int16),
               start_sample=0, scope_lo=WIN_LENGTH//2, scope_hi=7000,
               submitted=time.perf_counter())
    assert worker.submit(req)
    t0 = time.perf_counter()
    for i in range(80):
        scanner.frame(np.full(WIN_LENGTH, 90, np.int16), 80+i)
    assert time.perf_counter()-t0 < .14, 'RMS analysis blocked on the model'
    deadline = time.perf_counter()+2
    result = []
    while time.perf_counter() < deadline and not result:
        result = worker.drain()
        if not result:
            time.sleep(.01)
    assert result and result[0]['peaks'] and not result[0]['error'], result
    worker.close()
    boundary_regression_tests()
    print('PASS: calibration, WebRTC silence, follow-through RMS, no shallow RMS recovery, UDP, parallel worker')


def main():
    parser = argparse.ArgumentParser(description='Live syllable borders or local WAV replay.')
    parser.add_argument('--config', help='Path to online YAML configuration')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--wav', help='Replay a 16 kHz mono PCM16 WAV without sending UDP')
    parser.add_argument('--checkpoint', help='Path to the trained .pth checkpoint')
    parser.add_argument('--model-version', default=None, help='Hugging Face checkpoint version or latest')
    parser.add_argument('--local-files-only', action='store_true', help='Use locally cached SylSeg checkpoint only')
    parser.add_argument('--rms-threshold', type=float,
                        help='Uncalibrated RMS threshold for WAV replay (PCM16 units)')
    parser.add_argument('--expected-syllables', type=int,
                        help='Number of onset/offset pairs in the trial')
    args = parser.parse_args()

    p = Settings.from_yaml(args.config) if args.config else Settings()

    if args.self_test or p.self_test:
        self_test()
        return

    if args.wav is not None:
        p.wav = args.wav

    if p.wav:
        p.no_udp = True

    if args.model_version is not None:
        p.model_version = args.model_version

    if args.local_files_only:
        p.local_files_only = True

    if args.rms_threshold is not None:
        if not p.wav:
            parser.error('--rms-threshold is for WAV replay')
        p.rms_threshold = args.rms_threshold
        p.calibration_enabled = False

    if args.expected_syllables is not None:
        p.required = args.expected_syllables

    p = validate_settings(p)

    if args.checkpoint:
        p.checkpoint = args.checkpoint
    elif args.model_version is not None or p.checkpoint == MODEL_CHECKPOINT:
        from .checkpoints import download_checkpoint
        p.checkpoint = download_checkpoint(
            version=p.model_version,
            local_files_only=p.local_files_only,
        )
        print(f'SylSeg checkpoint: {p.checkpoint}')

    root = Path(p.output_dir)/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True, exist_ok=True)
    # Calibration/control protocol is preserved; Trial enforces owned internal valleys.
    listener = None if p.wav else RemoteListener(p.listen_ip, p.listen_port)
    first_trial_no = 1
    try:
        if p.calibration_enabled and not p.wav and not p.calibration_wav_path:
            first_trial_no = perform_udp_rms_calibration(p, root, listener)
        else:
            perform_startup_rms_calibration(p, root)
    except (BlockEnd, KeyboardInterrupt):
        if listener is not None:
            listener.close()
        return
    except Exception:
        if listener is not None:
            listener.close()
        raise
    # Model constructed ONCE, not on each trial, to avoid per-trial startup delay.
    worker = ModelWorker(p)
    sender = None if p.no_udp else socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if sender is not None:
        sender.setblocking(False)
    try:
        trial_no = first_trial_no
        while not p.trials or trial_no <= p.trials:
            if listener:
                listener.poll(trial_no)
            trial = Trial(trial_no, p, worker)
            stop = False
            try:
                trial.run(sender, listener)
            except BlockEnd as ex:
                print(ex, flush=True)
                stop = True
            except KeyboardInterrupt:
                trial.status = 'Keyboard interrupt'
                stop = True
            except Exception as ex:
                trial.status = f'{type(ex).__name__}: {ex}'
                print(f'[ERROR] {trial.status}', flush=True)
                if p.wav:
                    raise
                stop = True
            finally:
                trial.save(root)
            if stop or worker.error or (not trial.arbiter.complete and trial.remote_reason is None):
                break
            if p.trials and trial_no >= p.trials:
                break
            print(f'[WAIT] Next trial in {p.inter_trial_pause_sec:.1f}s', flush=True)
            deadline = trial.ended_at + p.inter_trial_pause_sec
            if listener:
                listener.pause(trial_no, deadline)
            else:
                time.sleep(max(0., deadline-time.perf_counter()))
            trial_no += 1
    except (BlockEnd, KeyboardInterrupt) as ex:
        print(f'[STOP] {ex}', flush=True)
    finally:
        if listener is not None:
            listener.close()
        if sender is not None:
            sender.close()
        worker.close()


if __name__ == '__main__':
    main()


