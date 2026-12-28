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
            """            if (
                not dummy_run and not is_profile and num_speculative_tokens != 0
            ):
                if result.ndim != 2 or not result.numel():
                    raise RuntimeError("DSpark returned no draft tokens")
                evidence.mark(self.afd_runner.connector, "proposal", list(result.shape))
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


SHUTDOWN_EDITS = {
    "connectors/npu/async_cam_runtime/async_cam_session.py": [
        (
            "            torch.npu.current_stream().synchronize()",
            """            self._a3_waiting_dr = True
            try:
                torch.npu.current_stream().synchronize()
            finally:
                self._a3_waiting_dr = False""",
        ),
        (
            "            self._stopped = True\n\n    def issue_cancel_copy",
            """            self._stopped = True
            if self._active and vars(self).get("_a3_waiting_dr"):
                evidence.shutdown("active_dr")

    def issue_cancel_copy""",
        ),
    ],
    WORKER + "ffn_worker.py": [
        (
            "        session.confirm_shutdown()",
            """        session.confirm_shutdown()
        evidence.shutdown("drained")""",
        ),
        (
            "        super().shutdown()",
            """        super().shutdown()
        evidence.shutdown("ffn_returned")""",
        ),
    ],
    "connectors/npu/async_cam.py": [
        (
            "        self._session.release()",
            """        self._session.release()
        evidence.shutdown("released")""",
        ),
    ],
}


P3_EDITS = {
    "v1/fault_tolerance/manager.py": [
        (
            "        self._accepting = not request.pause",
            """        self._accepting = not request.pause
        action = "closed" if request.pause and not fenced else "accepted"
        evidence.trace(change_id, action)""",
        ),
        (
            '        logger.info("AFD change=%s stage=admission_closed", change_id)',
            """        if not self._changes[change_id].pause:
            evidence.trace(change_id, "closed")
        evidence.trace(change_id, "cancel")""",
        ),
        (
            '            self._accepting = change.status == "ready"',
            """            self._accepting = change.status == "ready"
            evidence.trace(change_id, change.status)""",
        ),
    ],
    "connectors/npu/async_cam.py": [
        (
            "        startup.plan = self.graph_startup.plan",
            "        startup.plan = evidence.candidate_plan(self, change_id)",
        ),
        (
            "            name = self._comm_name(group)",
            """            evidence.trace(change_id, "comm_begin", self.world_rank)
            name = self._comm_name(group)
            evidence.trace(change_id, "comm_end", self.world_rank)""",
        ),
        (
            "            self._confirm_candidate(startup)",
            """            evidence.before_candidate(self, change_id)
            self._confirm_candidate(startup)
            evidence.cam_stage(self, change_id, "candidate", startup)""",
        ),
        (
            "            self.graph_startup, self._session = startup, session",
            """            self.graph_startup, self._session = startup, session
            evidence.cam_stage(self, change_id, "installed", startup)""",
        ),
        (
            '            self.graph_startup.phase("probe", deadline)',
            """            self.graph_startup.phase("probe", deadline)
            evidence.cam_stage(self, change_id, "probe")""",
        ),
        (
            "                self._confirm_candidate(self.graph_startup)",
            """                self._confirm_candidate(self.graph_startup)
                evidence.cam_stage(self, change_id, "candidate")""",
        ),
        (
            "                self._start_recovered_session()",
            """                evidence.cam_stage(self, change_id, "installed")
                self._start_recovered_session()""",
        ),
    ],
    WORKER + "recovery.py": [
        (
            "                epoch = connector.prepare_online_session(",
            """                evidence.resources(worker, command, "old")
                epoch = connector.prepare_online_session(""",
        ),
        (
            '    state.stage = "verify new session"',
            """    state.stage = "verify new session"
    evidence.resources(worker, command, "new")""",
        ),
        (
            "        cancel_stream = session.issue_cancel_copy()",
            """        cancel_stream = session.issue_cancel_copy()
        evidence.skew_progress(worker, command, "cancel")""",
        ),
        (
            "        worker.synchronize_device()",
            """        worker.synchronize_device()
        evidence.skew_progress(worker, command, "synced")""",
        ),
        (
            '            state.stage = "prepared"',
            """            state.stage = "prepared"
            evidence.trace(command.change_id, "drained", state.connector.world_rank)""",
        ),
    ],
    WORKER + "attention_worker.py": [
        (
            "        self._afd_req_ids = list(scheduler_output.num_scheduled_tokens)",
            """        evidence.arm_gather(self, scheduler_output)
        self._afd_req_ids = list(scheduler_output.num_scheduled_tokens)""",
        ),
        (
            "            return super().determine_available_memory()",
            """            result = super().determine_available_memory()
            evidence.trace(self.model_runner.afd_config.change_id, "profile_done")
            return result""",
        ),
        (
            "            super().initialize_from_config(kv_cache_config)",
            """            super().initialize_from_config(kv_cache_config)
            evidence.trace(self.model_runner.afd_config.change_id, "kv_done")""",
        ),
        (
            "            return super().compile_or_warm_up_model()",
            """            result = super().compile_or_warm_up_model()
            evidence.trace(self.model_runner.afd_config.change_id, "warmup_done")
            return result""",
        ),
    ],
    WORKER + "async_ffn_model_runner.py": [
        (
            "        self.connector.send_ffn_output(output, payload.context)",
            """        evidence.hold_before_cs(
            self.connector, states.token_nums_rankid_layeridx)
        self.connector.send_ffn_output(output, payload.context)""",
        ),
    ],
}


P5_EDITS = {
    WORKER + "attention_worker.py": EDITS[WORKER + "attention_worker.py"],
    WORKER + "attention_model_runner_v2.py": EDITS[
        WORKER + "attention_model_runner_v2.py"
    ],
    WORKER + "async_ffn_model_runner.py": [
        (
            "        self._capture_graph()",
            """        evidence.before_capture(self)
        self._capture_graph()
        evidence.captured(self)""",
        ),
        EDITS[WORKER + "async_ffn_model_runner.py"][-1],
    ],
    "connectors/npu/async_cam.py": [
        (
            "                        self._retire_graph(release_graph, deadline)",
            """                        self._retire_graph(release_graph, deadline)
                        evidence.cam_stage(self, change_id, "graph_released")""",
        ),
        (
            "                startup.confirm_retirement(previous, deadline)",
            """                evidence.cam_stage(self, change_id, "quiescent_begin")
                startup.confirm_retirement(previous, deadline)""",
        ),
        (
            "        except CandidatePlanRejectedError:",
            """        except CandidatePlanRejectedError:
            self._a3_rejected = True""",
        ),
    ],
    WORKER + "recovery.py": [
        (
            "            ).recover_afd_graph()",
            """            ).recover_afd_graph()
            evidence.cam_stage(state.connector, change_id, "a_recaptured")""",
        ),
        (
            "worker.model_runner).verify_afd_graph()",
            """worker.model_runner).verify_afd_graph()
        evidence.cam_stage(state.connector, command.change_id, "a_verified")""",
        ),
    ],
}


P9_EDITS = {
    "connectors/npu/async_cam.py": [
        (
            "        self._session.dispatch((context, topk_ids, topk_weights), **args)",
            """        self._session.dispatch((context, topk_ids, topk_weights), **args)
        evidence.hold_draft(self, states.layer_idx)""",
        ),
    ],
    WORKER + "attention_model_runner_v2.py": [
        (
            "            self.output_copy_stream.synchronize()",
            """            self.output_copy_stream.synchronize()
            if "_a3_cancel_change" in vars(self.connector):
                evidence.cam_stage(
                    self.connector, self.connector._a3_cancel_change, "draft_copy_done"
                )""",
        ),
    ],
    WORKER + "dspark_speculator.py": EDITS[WORKER + "dspark_speculator.py"],
    WORKER + "attention_worker.py": [
        (
            """        return self._run_afd_step(
            state, partial(super().execute_model, scheduler_output)
        )""",
            """        result = self._run_afd_step(
            state, partial(super().execute_model, scheduler_output)
        )
        if state.command is None and any(
            scheduler_output.scheduled_spec_decode_tokens.values()
        ):
            evidence.emit(state.connector, "verify_drafts")
        return result""",
        ),
    ],
    WORKER + "async_ffn_model_runner.py": [
        (
            "            return self._mega_executor()",
            """            result = self._mega_executor()
            evidence.experts(self, self._mega_executor.batch_info)
            return result""",
        ),
        (
            "        self.connector.send_ffn_output(output, payload.context)",
            """        self.connector.send_ffn_output(output, payload.context)
        if self.effective_mode == "eager":
            evidence.experts(self, states.token_nums_rankid_layeridx)""",
        ),
    ],
}


def main():
    if sys.argv[1:2] not in (["--check"], ["--container"]) or sys.argv[2:] not in (
        [],
        ["--shutdown"],
        ["--p3"],
        ["--p5"],
        ["--p6"],
        ["--p9"],
    ):
        sys.exit(
            "需要 --check 或 --container，可选 --shutdown、--p3、--p5、--p6 或 --p9"
        )
    install = sys.argv[1] == "--container"
    if install and (
        Path.cwd() != Path("/opt/afd-plugin") or not Path("/.dockerenv").exists()
    ):
        sys.exit("仅容器内可注入")
    edits_by_file = SHUTDOWN_EDITS if "--shutdown" in sys.argv else EDITS
    if sys.argv[2:] and sys.argv[2] in ("--p3", "--p5", "--p6", "--p9"):
        edits_by_file = P3_EDITS.copy()
        if "--p3" not in sys.argv:
            for file, edits in P5_EDITS.items():
                edits_by_file[file] = [*edits_by_file.get(file, []), *edits]
        if "--p9" in sys.argv:
            for file, edits in P9_EDITS.items():
                edits_by_file[file] = [*edits_by_file.get(file, []), *edits]
        if "--p6" in sys.argv:
            for file in (
                "model_executor/ffn/npu/remote.py",
                "connectors/npu/async_cam_runtime/async_cam_dbo.py",
                "v1/fault_tolerance/engine_core_sentinel.py",
            ):
                edits_by_file[file] = EDITS[file]
            sentinel = "v1/fault_tolerance/engine_core_sentinel.py"
            launch = "        return self.control.prepare_candidate("
            edits_by_file[sentinel] = [
                *edits_by_file[sentinel],
                (launch, "        self._a3_attempt = change_id\n" + launch),
            ]
    for file, edits in edits_by_file.items():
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
