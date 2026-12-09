"""Opt-in startup memory controls for the PCIe Ergo recipe."""

from functools import wraps
import os


def _install_decode_warmup(rows):
    if os.environ.get("SPARK_ERGO_DECODE_MOE_SM121") != "1":
        return
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager, ModelCudaGraphManager

    from spark_ergo.vllm_plugin.decode_moe_sm121 import (
        MAX_DECODE_MOE_ROWS,
        prepare_decode_warmup_workspace,
        temporary_eager_decode_workspaces,
    )

    if not 1 <= rows <= MAX_DECODE_MOE_ROWS:
        raise ValueError(f"Decode workspace rows must be within 1–{MAX_DECODE_MOE_ROWS}")
    original = CudaGraphManager.capture
    if getattr(original, "_spark_ergo_eager_scratch", False):
        return

    @wraps(original)
    def capture(manager, create_forward_fn, progress_bar_desc="Capturing CUDA graphs", stream=None):
        if not isinstance(manager, ModelCudaGraphManager):
            return original(manager, create_forward_fn, progress_bar_desc, stream)
        config = manager.vllm_config
        arch = config.model_config.hf_config
        tp = config.parallel_config.tensor_parallel_size

        def prepare(desc, warmup):
            # The image calls this factory inside its capture-stream context,
            # before either the eager warm-up or the actual graph capture.
            if warmup and desc.num_ubatches == 1 and 0 < desc.num_tokens <= rows:
                prepare_decode_warmup_workspace(
                    manager.device, rows, arch.hidden_size,
                    arch.moe_intermediate_size // tp, arch.num_experts_per_tok,
                )
            return create_forward_fn(desc, warmup=warmup)

        with temporary_eager_decode_workspaces():
            return original(manager, prepare, progress_bar_desc, stream)

    capture._spark_ergo_eager_scratch = True
    CudaGraphManager.capture = capture



def _install_host_embedding():
    from vllm.v1.worker.gpu_worker import Worker

    from spark_ergo.vllm_plugin.host_embedding import move_input_embedding_to_host

    original = Worker.load_model
    if getattr(original, "_spark_ergo_host_embedding", False):
        return

    @wraps(original)
    def load_model(worker, *args, **kwargs):
        result = original(worker, *args, **kwargs)
        move_input_embedding_to_host(worker)
        return result

    load_model._spark_ergo_host_embedding = True
    Worker.load_model = load_model


def install_startup_tuning():
    if os.environ.get("SPARK_ERGO_HOST_EMBEDDING") == "1":
        _install_host_embedding()
    rows = int(os.environ.get("SPARK_ERGO_DECODE_WORKSPACE_ROWS", "0"))
    if rows:
        _install_decode_warmup(rows)
