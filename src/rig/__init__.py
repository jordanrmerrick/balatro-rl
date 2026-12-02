"""Remote training rig: a job queue between this repository's machines.

* A **submitter** (``rig submit``) puts training jobs into a shared store.
* An **agent** on the training machine (``rig agent run``) takes them one at a
  time, runs them, pauses them when the machine's owner asks, and sends back
  logs, progress and output files.
* The **store** is the only thing both sides talk to: an S3-compatible bucket,
  or a plain directory for tests. Neither side accepts inbound connections.

See ``docs/RIG.md``.
"""

__version__ = "0.1.0"
