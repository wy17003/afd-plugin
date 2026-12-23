# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Cold-start host timestamps. Instrument selected modules in memory."""

import ast
import json
import os
import time
from importlib.machinery import PathFinder, SourceFileLoader
from importlib.util import find_spec
from pathlib import Path

WORKER = "afd_plugin.v1.worker.npu."
DEVICE = {
    "afd_config = assert_compatible_afd_stack(": ("worker_ready", ""),
    "self.model_runner = ": ("runner", "runner_done"),
}
# First source line of a statement -> (before, after). Require unique anchors.
POINTS = {
    "vllm.v1.engine.utils": {"proc.start()": ("spawn:local_dp_rank", "")},
    "vllm.v1.engine.core": {
        "self.input_queue = queue.Queue[": ("engine:engine_index", ""),
        "self.model_executor = executor_class(vllm_config)": ("executor", ""),
        "self._init_data_parallel(vllm_config)": ("engine_dp", "engine_dp_done"),
        "self.enable_fault_tolerance = (": ("handshake", ""),
        "handshake_socket.send(msgspec.msgpack.encode(ready_msg))": ("", "ready"),
    },
    "afd_plugin.compat.patches.engine_core": {
        "self.model_executor = executor_class(vllm_config)": ("executor", ""),
    },
    WORKER + "attention_worker": DEVICE,
    WORKER + "ffn_worker": {
        **DEVICE,
        "self._bind_cpus_once()": ("receiver", ""),
    },
    "vllm_ascend.worker.worker": {
        "torch.npu.set_device(device)": ("set_device", "set_device_done"),
        "self._init_worker_distributed_environment()": ("dist", "dist_done"),
        "init_distributed_environment(": ("world", "world_done"),
        "init_ascend_model_parallel(": ("ascend_groups", "ascend_groups_done"),
        "maybe_apply_startup_plan(self)": ("profile", ""),
        "kv_cache_memory_bytes = self._scale_kv_cache_memory_for_multi_group(": (
            "",
            "profile_done",
        ),
        "return self._apply_kvpp_memory_budget(self.available_kv_cache_memory_bytes)": (
            "profile_done",
            "",
        ),
        "self.model_runner.initialize_kv_cache(": ("kv", "kv_done"),
        "warmup_sizes = (": ("warm", ""),
        "kernel_warmup(self)": ("jit", "jit_done"),
        "npugraph_memory_bytes = self.model_runner.capture_model()": (
            "capture",
            "capture_done",
        ),
        "return CompilationTimes(": (
            "warm_done:self.vllm_config.compilation_config.cudagraph_mode.name",
            "",
        ),
    },
    "vllm.distributed.parallel_state": {
        f"_{group.upper()} = init_model_parallel_group(": (group, group + "_done")
        for group in ("tp", "dp", "ep")
    },
    "vllm.model_executor.model_loader.base_loader": {
        "model = self.create_model(": ("create", "create_done"),
        "self.load_weights(model, model_config)": ("weights", "weights_done"),
        "process_weights_after_loading(model, model_config, target_device)": (
            "process",
            "process_done",
        ),
        "return model.eval()": ("post_done", ""),
    },
    "afd_plugin.distributed.afd_process_group": {
        "rendezvous_iterator = rendezvous(": ("store:rank", ""),
        "store, rank, world_size = next(rendezvous_iterator)": ("", "store_done"),
        "store_callback(prefixed_store)": ("plan", "plan_done"),
        "process_group, _ = _new_process_group_helper(": ("hccl", "pg_done"),
    },
    "afd_plugin.connectors.npu.async_cam": {
        "self.group_name = str(backend.get_hccl_comm_name(": ("comm_name", "hccl_done"),
        "self._session.initialize(": (
            "session",
            "session_done:self.graph_startup.mode",
        ),
        "assert self.graph_startup.warmup_layer_id is not None": ("pair", ""),
        "self.wait_graph_device(done)": ("", "pair_done"),
        'self.graph_startup.phase("warmup")': ("warm_sync", "warm_synced"),
        'self.graph_startup.phase("captured")': ("graph_sync", "graph_synced"),
        "self.graph_startup.wait_service_ready()": ("service_wait", "service_done"),
    },
    WORKER + "async_ffn_model_runner": {
        "signature = self._initialize_ffn_executor()": ("ffn", "ffn_done"),
        "chunks = self.connector.graph_startup_chunks()": ("pair", ""),
        "self._wait_graph_device(done)": ("", "pair_done"),
        'self.connector.graph_startup.phase("warmup")': ("warm_sync", "warm_synced"),
        "self._capture_graph()": ("ffn_capture", "ffn_capture_done"),
        'self.connector.graph_startup.phase("captured")': (
            "graph_sync",
            "graph_synced",
        ),
        "self._first_step = False": ("", "receiver_loop"),
        "self.connector.graph_startup.service_ready()": ("", "announced"),
    },
}


def mark(event, value=None):
    now = time.monotonic_ns()
    pid = os.getpid()
    slot = os.environ["AFD_TIMING_SLOT"]
    row = [now, slot, pid, event, value]
    with open(f"/results/events/{slot}-{pid}.jsonl", "a", encoding="utf8") as out:
        out.write(json.dumps(row) + "\n")


def instrument(name, path, source):
    lines = source.splitlines()
    tree = ast.parse(source, path)
    anchors = POINTS[name].copy()
    for parent in list(ast.walk(tree)):
        for _, body in ast.iter_fields(parent):
            if (
                not isinstance(body, list)
                or not body
                or not isinstance(body[0], ast.stmt)
            ):
                continue
            for index in reversed(range(len(body))):
                stmt = body[index]
                line = lines[stmt.lineno - 1].strip()
                matches = [key for key in POINTS[name] if line.startswith(key)]
                if not matches:
                    continue
                if len(matches) != 1 or matches[0] not in anchors:
                    raise RuntimeError(f"{path}: ambiguous timing point: {line}")
                before, after = anchors.pop(matches[0])
                for offset, point in ((1, after), (0, before)):
                    if point:
                        event, _, expr = point.partition(":")
                        call = ast.parse(
                            f"_afd_stamp({event!r}, {expr or 'None'})"
                        ).body[0]
                        ast.increment_lineno(call, stmt.lineno - 1)
                        body.insert(index + offset, call)
    if anchors:
        raise RuntimeError(f"{path}: missing timing points: {list(anchors)}")
    return compile(tree, path, "exec", dont_inherit=True)


class TimingLoader(SourceFileLoader):
    def get_code(self, fullname):
        return instrument(
            fullname, self.path, Path(self.path).read_text(encoding="utf8")
        )

    def exec_module(self, module):
        module._afd_stamp = mark
        super().exec_module(module)


class TimingFinder:
    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname in POINTS:
            spec = PathFinder.find_spec(fullname, path)
            if not spec or not spec.origin:
                raise ImportError(fullname)
            spec.loader = TimingLoader(fullname, spec.origin)
            return spec
        return None


def check_sources():
    for name in POINTS:
        root = find_spec(name.split(".")[0])
        if not root or not root.origin:
            raise ImportError(name)
        path = (
            Path(root.origin).parent.joinpath(*name.split(".")[1:]).with_suffix(".py")
        )
        TimingLoader(name, str(path)).get_code(name)
        print("OK", path)
