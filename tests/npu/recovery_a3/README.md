# A3 smoke checks for the split recovery series

Temporary, local validation only. Run on six idle A3 DIEs in the original
Docker environment with the pinned base image, CANN 9.3.0.P257 and the
DeepSeek-V4-Flash W4A8 per-channel checkpoint. The build installs the
matching 910C operators, extension and endpoint metadata from the same HEAD.
No experimental executor flag is required.

```bash
export A3=tests/npu/recovery_a3
export BASE=afd-a3:recovery-pinned IFACE=eth0
export MODEL=/home/cyz/DeepSeek-V4-Flash-w4a8-mtp
export TP1_DIES=8,9,10,11,12,13
npu-smi info
bash "$A3/run.sh" build
bash "$A3/run.sh" run all
```

| Case | Expected behavior |
| --- | --- |
| `legacy-push-graph` | Global DP2 Attention, DP4 FFN, TP1, eager Attention and FULL FFN. No recovery controls. Verify HTTP readiness, absence of both control routes and repeatable batches of 1, 2 and 4. |
| `legacy-pull` | Same global numbering, eager MegaPull without recovery. Check the ordinary communication path, stable identities and repeatable generation. |
| `uni-to-mp` | Independent A0/A1/F0/F1. Kill F0 and replace UniProc with MP using the default pause, then replace A1 online with F0 surviving. Check live admission, SSE termination, outputs, identities, rank probes and retirement order. |

The first two cases omit offsets and all new control fields. Every case checks
the single-prompt text, token IDs and finish reason against the archived
global DP cold start at `41316d12` (see `cold/reference.json`). This is a
fixed W4A8 regression sample, not an accuracy gate or a fresh base build.
The last case injects faults only into process groups owned by the test.
This is a local suite outside the four-device CI gate.

The runner stops on failure. Resume with one or more case names, for example:

```bash
bash "$A3/run.sh" run legacy-pull uni-to-mp
bash "$A3/run.sh" run uni-to-mp
```

`preview all` prints commands without device access (host Python and httpx).
Each build or run writes a separate tarball under
`afd-results/<short-HEAD>/`. Keep the build and all run archives, including
failed attempts. Inspect `check/run.json` and the per-stage `shutdown.json`
separately. A logged `full_ffn_forced` identifies the known UniProc FULL
reap after busy-loop exit; it does not certify graceful shutdown.
Other forced or incomplete exits fail the audit.
