# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""TorchFT integration for Megatron-LM.

This module provides an experimental integration path for torchft's lighthouse/
manager protocol so Megatron workloads can continue stepping when a replica
group fails and recover newly joined groups from live peers.
"""

from __future__ import annotations

import os
import socket
import time
from datetime import timedelta
from typing import Any, Optional

import torch

from .global_vars import get_args
from .utils import print_rank_0, unwrap_model

_GLOBAL_TORCHFT_MANAGER = None
_STATE_DICT_REGISTERED = False
_STATE_DICT_LOCK_HELD = False
_INITIAL_QUORUM_READY = False


def get_manager() -> Optional[Any]:
    """Return active torchft manager (or None when disabled)."""

    return _GLOBAL_TORCHFT_MANAGER


def _semi_sync_method() -> str:
    args = get_args()
    return getattr(args, "torchft_semi_sync_method", "none")


def is_local_sgd_enabled() -> bool:
    return get_manager() is not None and _semi_sync_method() == "local_sgd"


def use_torchft_grad_allreduce() -> bool:
    """Whether gradient allreduce should route through torchft manager."""
    manager = get_manager()
    if manager is None:
        return False
    # LocalSGD mode keeps per-step updates local and performs FT sync every N steps.
    return not is_local_sgd_enabled()


def _ensure_initial_replicas_ready() -> None:
    """Block training start until initial participant target is reached."""
    manager = get_manager()
    if manager is None:
        return

    args = get_args()
    required = max(1, int(getattr(args, "torchft_initial_min_replicas", 1)))
    if required <= 1:
        return

    global _INITIAL_QUORUM_READY
    if _INITIAL_QUORUM_READY:
        return

    deadline = time.time() + max(1, int(getattr(args, "torchft_initial_wait_seconds", 300)))
    poll = max(0.1, float(getattr(args, "torchft_initial_poll_seconds", 1.0)))
    shrink_only = getattr(args, "torchft_shrink_only", False)

    while True:
        manager.start_quorum(shrink_only=shrink_only)
        manager.wait_quorum()
        participants = manager.num_participants()
        if participants >= required:
            _INITIAL_QUORUM_READY = True
            print_rank_0(
                f"TorchFT: startup barrier satisfied with participants={participants} (required={required})."
            )
            return

        if time.time() >= deadline:
            raise RuntimeError(
                "TorchFT startup barrier timed out: "
                f"participants={participants}, required={required}"
            )
        time.sleep(poll)


def is_enabled() -> bool:
    return get_manager() is not None


def _resolve_replica_id() -> str:
    args = get_args()
    if args.torchft_replica_id:
        return args.torchft_replica_id
    if os.environ.get("TORCHFT_REPLICA_ID"):
        return os.environ["TORCHFT_REPLICA_ID"]
    if os.environ.get("REPLICA_GROUP_ID"):
        return os.environ["REPLICA_GROUP_ID"]
    return socket.gethostname()


def _resolve_lighthouse_addr() -> str:
    args = get_args()
    if args.torchft_lighthouse:
        return args.torchft_lighthouse
    if os.environ.get("TORCHFT_LIGHTHOUSE"):
        return os.environ["TORCHFT_LIGHTHOUSE"]
    raise ValueError(
        "TorchFT is enabled but lighthouse address is missing. "
        "Set --torchft-lighthouse or TORCHFT_LIGHTHOUSE."
    )


def _build_process_group(timeout: timedelta) -> Any:
    args = get_args()
    backend = args.torchft_process_group

    from torchft import ProcessGroupGloo, ProcessGroupNCCL, ProcessGroupXCCL

    if backend == "gloo":
        return ProcessGroupGloo(timeout=timeout)
    if backend == "nccl":
        return ProcessGroupNCCL(timeout=timeout)
    if backend == "xccl":
        return ProcessGroupXCCL(timeout=timeout)

    # backend == "auto"
    if torch.cuda.is_available():
        return ProcessGroupNCCL(timeout=timeout)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return ProcessGroupXCCL(timeout=timeout)
    return ProcessGroupGloo(timeout=timeout)


def _build_checkpoint_transport(pg: Any, timeout: timedelta) -> Optional[Any]:
    args = get_args()
    if args.torchft_checkpoint_transport == "http":
        return None

    # PG transport usually performs best when the staging device matches the
    # active accelerator.
    if args.torchft_transport_device == "cpu":
        device = torch.device("cpu")
    elif args.torchft_transport_device == "cuda":
        device = torch.device("cuda")
    elif args.torchft_transport_device == "xpu":
        device = torch.device("xpu")
    else:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            device = torch.device("xpu")
        else:
            device = torch.device("cpu")

    from torchft.checkpointing.pg_transport import PGTransport

    return PGTransport(pg=pg, timeout=timeout, device=device)


def _get_iterator_state(data_iterator: Any) -> Any:
    if data_iterator is None:
        return None
    if isinstance(data_iterator, list):
        return [_get_iterator_state(it) for it in data_iterator]
    if hasattr(data_iterator, "state_dict") and callable(data_iterator.state_dict):
        return {"state_dict": data_iterator.state_dict()}
    return None


def _load_iterator_state(data_iterator: Any, state: Any) -> None:
    if data_iterator is None or state is None:
        return
    if isinstance(data_iterator, list):
        if not isinstance(state, list):
            return
        for iterator, iterator_state in zip(data_iterator, state):
            _load_iterator_state(iterator, iterator_state)
        return
    if (
        hasattr(data_iterator, "load_state_dict")
        and callable(data_iterator.load_state_dict)
        and isinstance(state, dict)
        and "state_dict" in state
    ):
        data_iterator.load_state_dict(state["state_dict"])


def setup() -> None:
    """Initialize torchft manager.

    This should run after `initialize_megatron` so distributed state and args
    are available.
    """

    args = get_args()
    if not args.enable_torchft:
        return

    global _GLOBAL_TORCHFT_MANAGER
    if _GLOBAL_TORCHFT_MANAGER is not None:
        return

    if not torch.distributed.is_initialized():
        raise RuntimeError(
            "TorchFT requires an initialized default process group. "
            "Call setup after initialize_megatron."
        )

    try:
        import torchft  # noqa: F401
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "TorchFT is enabled but package `torchft` is not installed. "
            "Install torchft-nightly (or torchft from source)."
        ) from exc

    timeout = timedelta(seconds=args.torchft_timeout_seconds)
    quorum_timeout = timedelta(seconds=args.torchft_quorum_timeout_seconds)
    connect_timeout = timedelta(seconds=args.torchft_connect_timeout_seconds)
    heartbeat_interval = timedelta(milliseconds=args.torchft_heartbeat_interval_ms)

    rank = (
        args.torchft_group_rank
        if args.torchft_group_rank is not None
        else torch.distributed.get_rank()
    )
    world_size = (
        args.torchft_group_world_size
        if args.torchft_group_world_size is not None
        else torch.distributed.get_world_size()
    )
    store_addr = args.torchft_store_addr or os.environ.get("MASTER_ADDR", "localhost")
    store_port = (
        args.torchft_store_port
        if args.torchft_store_port is not None
        else int(os.environ.get("MASTER_PORT", "29500"))
    )

    pg = _build_process_group(timeout=timeout)
    checkpoint_transport = _build_checkpoint_transport(pg=pg, timeout=timeout)

    from torchft import Manager

    _GLOBAL_TORCHFT_MANAGER = Manager(
        pg=pg,
        load_state_dict=None,
        state_dict=None,
        min_replica_size=args.torchft_min_replicas,
        use_async_quorum=not args.torchft_sync_quorum,
        timeout=timeout,
        quorum_timeout=quorum_timeout,
        connect_timeout=connect_timeout,
        rank=rank,
        world_size=world_size,
        store_addr=store_addr,
        store_port=store_port,
        lighthouse_addr=_resolve_lighthouse_addr(),
        replica_id=_resolve_replica_id(),
        port=args.torchft_manager_port,
        heartbeat_interval=heartbeat_interval,
        checkpoint_transport=checkpoint_transport,
        init_sync=not args.torchft_disable_init_sync,
        max_retries=(
            None
            if args.torchft_max_commit_failures < 0
            else args.torchft_max_commit_failures
        ),
        quorum_retries=args.torchft_quorum_retries,
    )

    print_rank_0(
        "TorchFT: initialized "
        f"(replica_id={_resolve_replica_id()}, "
        f"group_rank={rank}, group_world_size={world_size}, "
        f"min_replicas={args.torchft_min_replicas}, "
        f"semi_sync={_semi_sync_method()}, "
        f"sync_every={getattr(args, 'torchft_sync_every', 1)})"
    )


def register_training_state(
    model: Any,
    optimizer: Any,
    opt_param_scheduler: Any,
    train_data_iterator: Any,
) -> None:
    """Register Megatron training state functions for live recovery."""

    manager = get_manager()
    if manager is None:
        return

    global _STATE_DICT_REGISTERED
    if _STATE_DICT_REGISTERED:
        return

    def _state_dict() -> dict[str, Any]:
        args = get_args()
        unwrapped_model = unwrap_model(model)
        return {
            "model": [m.state_dict() for m in unwrapped_model],
            "optimizer": None if optimizer is None else optimizer.state_dict(),
            "opt_param_scheduler": (
                None if opt_param_scheduler is None else opt_param_scheduler.state_dict()
            ),
            "args": {
                "iteration": args.iteration,
                "consumed_train_samples": args.consumed_train_samples,
                "skipped_train_samples": args.skipped_train_samples,
                "consumed_train_bins": getattr(args, "consumed_train_bins", 0),
                "num_floating_point_operations_so_far": getattr(
                    args, "num_floating_point_operations_so_far", 0
                ),
            },
            "train_data_iterator": _get_iterator_state(train_data_iterator),
        }

    def _load_state_dict(state_dict: dict[str, Any]) -> None:
        args = get_args()

        model_states = state_dict.get("model", [])
        unwrapped_model = unwrap_model(model)
        if len(model_states) != len(unwrapped_model):
            raise RuntimeError(
                "TorchFT recovery model chunk mismatch: "
                f"expected {len(unwrapped_model)}, got {len(model_states)}"
            )
        for model_chunk, model_state in zip(unwrapped_model, model_states):
            model_chunk.load_state_dict(model_state, strict=True)

        if optimizer is not None and state_dict.get("optimizer") is not None:
            optimizer.load_state_dict(state_dict["optimizer"])
            if hasattr(optimizer, "reload_model_params"):
                optimizer.reload_model_params()

        if (
            opt_param_scheduler is not None
            and state_dict.get("opt_param_scheduler") is not None
        ):
            opt_param_scheduler.load_state_dict(state_dict["opt_param_scheduler"])

        recovered_args = state_dict.get("args", {})
        for key in (
            "iteration",
            "consumed_train_samples",
            "skipped_train_samples",
            "consumed_train_bins",
            "num_floating_point_operations_so_far",
        ):
            if key in recovered_args:
                setattr(args, key, recovered_args[key])
        if "iteration" in recovered_args:
            args.curr_iteration = recovered_args["iteration"]

        _load_iterator_state(train_data_iterator, state_dict.get("train_data_iterator"))

    manager.register_state_dict_fn(
        "megatron",
        load_state_dict=_load_state_dict,
        state_dict=_state_dict,
    )
    _STATE_DICT_REGISTERED = True
    print_rank_0("TorchFT: Megatron state registration complete.")


def on_training_step_start() -> None:
    manager = get_manager()
    if manager is None:
        return

    _ensure_initial_replicas_ready()

    if is_local_sgd_enabled():
        return

    args = get_args()
    manager.start_quorum(shrink_only=args.torchft_shrink_only)


def should_commit_optimizer_step() -> bool:
    manager = get_manager()
    if manager is None:
        return True
    if is_local_sgd_enabled():
        # In LocalSGD mode, local optimizer updates are always applied.
        # Cross-replica FT commit is evaluated only at sync boundaries.
        return True
    return manager.should_commit()


def on_optimizer_step_end(
    model: Any,
    update_successful: bool,
    iteration: Optional[int] = None,
) -> None:
    """Run post-step FT logic (LocalSGD periodic parameter sync)."""

    manager = get_manager()
    if manager is None or not is_local_sgd_enabled() or not update_successful:
        return

    args = get_args()
    sync_every = max(1, getattr(args, "torchft_sync_every", 1))
    step = (iteration + 1) if iteration is not None else (args.iteration + 1)
    if step % sync_every != 0:
        return

    try:
        manager.start_quorum(shrink_only=args.torchft_shrink_only)
        manager.wait_quorum()

        buckets: dict[tuple[torch.dtype, torch.device], list[torch.Tensor]] = {}
        for model_chunk in unwrap_model(model):
            for param in model_chunk.parameters():
                tensor = param.data
                if (not param.requires_grad) or (not torch.is_tensor(tensor)):
                    continue
                if not (tensor.is_floating_point() or tensor.is_complex()):
                    continue
                key = (tensor.dtype, tensor.device)
                if key not in buckets:
                    buckets[key] = []
                buckets[key].append(tensor)

        if not buckets:
            return

        pending: list[tuple[list[torch.Tensor], torch.Tensor, Any]] = []
        for tensors in buckets.values():
            # Flatten per-(dtype, device) tensor lists to reduce per-parameter
            # allreduce overhead in LocalSGD periodic sync.
            flat = torch._utils._flatten_dense_tensors([t.detach() for t in tensors]).contiguous()
            work = manager.allreduce(flat, reduce_op=torch.distributed.ReduceOp.AVG)
            pending.append((tensors, flat, work))

        for _, _, work in pending:
            work.wait()

        if manager.should_commit():
            # Hold write lock only for the actual in-place model update so recovery
            # checkpoints are not blocked by a long-running sync path.
            manager.disallow_state_dict_read()
            try:
                with torch.no_grad():
                    for tensors, flat, _ in pending:
                        averaged_tensors = torch._utils._unflatten_dense_tensors(flat, tensors)
                        for target, averaged in zip(tensors, averaged_tensors):
                            target.copy_(averaged)
            finally:
                manager.allow_state_dict_read()
            print_rank_0(
                f"TorchFT local_sgd: committed cross-replica parameter sync at step {step}."
            )
        else:
            print_rank_0(
                f"TorchFT local_sgd: skipped cross-replica parameter sync at step {step}."
            )
    except Exception as exc:
        manager.report_error(exc)
        print_rank_0(
            f"TorchFT local_sgd: sync failed at step {step}; continuing with local weights ({exc})."
        )


def report_error(exc: Exception) -> None:
    manager = get_manager()
    if manager is None:
        return
    manager.report_error(exc)


def on_checkpointing_start() -> None:
    manager = get_manager()
    if manager is None:
        return

    global _STATE_DICT_LOCK_HELD
    manager.disallow_state_dict_read()
    _STATE_DICT_LOCK_HELD = True


def on_checkpointing_end() -> None:
    manager = get_manager()
    if manager is None:
        return

    global _STATE_DICT_LOCK_HELD
    if _STATE_DICT_LOCK_HELD:
        manager.allow_state_dict_read()
        _STATE_DICT_LOCK_HELD = False


def shutdown() -> None:
    global _GLOBAL_TORCHFT_MANAGER
    global _STATE_DICT_REGISTERED
    global _STATE_DICT_LOCK_HELD
    global _INITIAL_QUORUM_READY
    manager = get_manager()
    if manager is None:
        return

    on_checkpointing_end()
    manager.shutdown(wait=False)
    _GLOBAL_TORCHFT_MANAGER = None
    _STATE_DICT_REGISTERED = False
    _STATE_DICT_LOCK_HELD = False
    _INITIAL_QUORUM_READY = False
    print_rank_0("TorchFT: shutdown complete.")
