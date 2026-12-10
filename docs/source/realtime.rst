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

Generate and edit the configuration without changing Python source:

.. code-block:: bash

   sylseg-config --online
   python -m sylseg.online_inference --config online.yaml

The live mode retains the external experiment-controller protocol. Set
``udp_ip``, ``udp_port``, ``listen_ip`` and ``listen_port`` for your setup.
Outgoing UDP is disabled by default (``no_udp: true``); set it to false
only when a receiver is configured. Live mode still creates a UDP listener.
With default calibration enabled and no calibration WAV, startup calibration
uses the controller and waits for TRIAL_END. Incoming control packets use
the configured ``<BBBBI`` struct format. Stop with Ctrl+C, not Ctrl+Z.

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
By default, the pipeline records one additional second after the final accepted offset.

Testing
-------

.. code-block:: bash

   python -m sylseg.online_inference --help
   python -m sylseg.online_inference --self-test

The self-test uses synthetic cases without requiring a checkpoint or microphone.

See :doc:`configuration` for all online parameters and CLI precedence.
