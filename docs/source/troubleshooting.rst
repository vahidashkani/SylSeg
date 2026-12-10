Troubleshooting
===============

WAV replay: unknown format 3
----------------------------

Online replay requires 16 kHz mono signed PCM16 WAV, not floating-point WAV.
If FFmpeg is installed, convert without overwriting the original:

.. code-block:: bash

   ffmpeg -i recording.wav -ar 16000 -ac 1 -c:a pcm_s16le replay.wav

Device unavailable
------------------

Use ``device: cpu`` offline or ``model_device: cpu`` online if an accelerator
is unavailable. Offline auto selects CUDA or CPU; online auto also checks MPS.

Configuration errors
--------------------

Use the generated YAML templates. Unknown keys are rejected. Quote dated
model versions, for example ``model_version: "20260701"``. Use ``null`` for
optional unset values. Online sample rate must remain 16000.

Checkpoint and cache errors
---------------------------

Run once with network access to populate the checkpoint and Whisper caches.
Online cache-only checkpoint retrieval does not guarantee that separate
Whisper resources are available offline.

UDP and calibration
-------------------

Replay disables outgoing UDP. Live mode still listens for controller packets
even when outgoing UDP is disabled. Check the listening port and calibration
settings if startup waits for the controller. See :doc:`realtime`.
