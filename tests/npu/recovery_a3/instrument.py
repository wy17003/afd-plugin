# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""仅在一次性容器内为候选插件加入业务执行观测，不改上游和宿主源码。"""

import sys
from pathlib import Path

WORKER = "v1/worker/npu/"
EDITS = {
    WORKER + "attention_worker.py": [
        (
            "                output = run()",
            """                with evidence.batch(state, self._afd_req_ids):
                    output = run()""",
        ),
    ],
    "model_executor/ffn/npu/remote.py": [
        (
            "restore_cam_dispatch_output(output, dispatch_payload.layout)",
            """restore_cam_dispatch_output(output, dispatch_payload.layout)
        if dispatch_payload.layout.use_sequence_parallel:
            evidence.shard(afd_metadata.connector, dispatch_payload.layout, output)""",
        ),
    ],
    "connectors/npu/async_cam_runtime/async_cam_dbo.py": [
        (
            "        dbo_register_recv_hook(receive)",
            """        dbo_register_recv_hook(receive)
        evidence.stage(connector, owner_stage)""",
        ),
        (
            "        return output",
            """        if overlapping:
            evidence.received(connector, owner_stage)
        return output""",
        ),
    ],
    WORKER + "attention_model_runner_v2.py": [
        (
            "            result = original_run_fullgraph(desc)",
            """            result = original_run_fullgraph(desc)
            evidence.mark(runner.connector, "target_replay")""",
        ),
    ],
    WORKER + "dspark_speculator.py": [
        (
            "            result = original_replay(desc)",
            """            result = original_replay(desc)
            evidence.mark(runner.connector, "draft_replay")""",
        ),
        (
            "            return super().propose(",
            "            result = super().propose(",
        ),
        (
            "        # ### PATCH END: scope only the native draft proposal",
            """            if not dummy_run and not is_profile:
                evidence.mark(self.afd_runner.connector, "proposal")
            return result""",
        ),
    ],
    WORKER + "async_ffn_model_runner.py": [
        (
            "            self._ffn_forward_connector_driven()",
            """            self._ffn_forward_connector_driven()
            if self.draft_model is not None:
                evidence.emit(self.connector, self._layered_executor.quantization)""",
        ),
        (
            "        self._graph_pending = False",
            """        if self._graph_replay_count:
            evidence.emit(self.connector, "ffn_replay")
            evidence.emit(self.connector, self._layered_executor.quantization)
        self._graph_pending = False""",
        ),
    ],
    "v1/fault_tolerance/engine_core_sentinel.py": [
        (
            "                return step()",
            """                result = step()
                if self._current is None and engine.batch_queue:
                    evidence.queued(self, engine.batch_queue)
                return result""",
        ),
    ],
}


def main():
    if sys.argv[1:] not in (["--check"], ["--container"]):
        sys.exit("需要 --check 或 --container")
    install = sys.argv[1] == "--container"
    if install and (
        Path.cwd() != Path("/opt/afd-plugin") or not Path("/.dockerenv").exists()
    ):
        sys.exit("仅容器内可注入")
    for file, edits in EDITS.items():
        path = Path("afd_plugin") / file
        source = path.read_text(encoding="utf-8")
        for anchor, replacement in edits:
            if source.count(anchor) != 1:
                raise RuntimeError(f"{file} 观测点不唯一: {anchor}")
            source = source.replace(anchor, replacement)
        # Append after module definitions to preserve future imports and docstrings.
        source += "\nfrom tests.npu.recovery_a3 import evidence\n"
        compile(source, str(path), "exec")
        if install:
            path.write_text(source, encoding="utf-8")
        print("观测点已注入" if install else "观测点已核对", path)


if __name__ == "__main__":
    main()
