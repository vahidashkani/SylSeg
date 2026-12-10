Real-Time Speech Processing
===========================

Online inference combines acoustic RMS analysis, WebRTC voice activity
detection and neural boundary prediction. It supports microphone trials
and local WAV replay using the same SylSeg checkpoint as offline inference.

WAV replay
----------

Use a 16 kHz mono PCM16 WAV. Replay does not send UDP packets.

.. code-block:: bash

   python -m sylseg.online_inference --wav recording.wav --model-version 20260701 --expected-syllables 11

Set the expected syllable count to match the trial. Without a calibration
reference, replay uses the configured RMS threshold (2200 PCM16 units by
default). Override it with ``--rms-threshold`` if appropriate.

Live microphone and UDP
-----------------------

The current live mode is designed for an external experiment controller.
Before running, review the settings in ``sylseg/online_inference.py`` in an
editable checkout: ``UDP_TARGET_IP``, ``UDP_TARGET_PORT``, ``UDP_LISTEN_IP``,
``UDP_LISTEN_PORT`` and calibration settings. The target IP is experiment-specific;
do not use the supplied address without configuring your controller.

.. code-block:: bash

   python -m sylseg.online_inference --model-version 20260701 --expected-syllables 11

By default the program listens on UDP port 5006 and sends events to port 5005
at the configured target. Live calibration waits for the controller's TRIAL_END
message. Incoming control packets use the configured ``<BBBBI`` struct format;
consult the implementation for the full protocol. Stop with Ctrl+C, not Ctrl+Z
(which suspends the process and can leave the port occupied).

Checkpoint selection
--------------------

Use ``--model-version YYYYMMDD`` or ``--model-version latest``. For an exact
cached version, add ``--local-files-only``. A custom local file can be supplied
with ``--checkpoint /path/to/model.pth`` and takes precedence.

Outputs
-------

Results are saved under ``Online_Test_Results_RMS_Parallel_Model`` relative
to the working directory, with timestamped run and trial folders. Outputs
include boundary and diagnostic TSVs, latency Excel traces and acoustic plots.
The pipeline records one additional second after the final accepted offset.

Testing
-------

.. code-block:: bash

   python -m sylseg.online_inference --help
   python -m sylseg.online_inference --self-test

The self-test uses synthetic cases without requiring a checkpoint or microphone.
