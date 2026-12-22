"""Run with the ElasticMegatron and Megatron-LM 0.11 roots on PYTHONPATH.

torchrun --standalone --nproc-per-node=4 tests/test_optimizer_reshard.py
"""

import subprocess
import sys
from functools import partial


def test_optimizer_reshard():
    """Run the real reshard in fresh processes to isolate Megatron global state."""
    import pytest
    import torch

    if torch.cuda.device_count() < 4:
        pytest.skip("Distributed FusedAdam regression needs four GPUs")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=4",
            __file__,
        ],
        check=True,
        timeout=180,
    )


def update(state, iteration):
    state.model[0].zero_grad_buffer()
    state.optimizer.zero_grad()
    for param in state.model[0].parameters():
        param.main_grad.fill_(iteration / 8)
    success, _, _ = state.optimizer.step()
    assert success
    state.opt_param_scheduler.step(increment=4)


def no_decay_group(state):
    return next(g for g in state.optimizer.param_groups if g["wd_mult"] == 0)


def check_reshard():
    import torch
    import torch.distributed as dist
    from megatron.core.enums import ModelType
    from megatron.training.training import setup_model_and_optimizer
    from pretrain_gpt import model_provider
    from transformer_engine.pytorch.optimizers import FusedAdam

    from elastic_megatron import ElasticMegatronManager

    assert dist.get_world_size() == 4
    setup = partial(
        setup_model_and_optimizer, model_provider, ModelType.encoder_or_decoder
    )
    ElasticMegatronManager.register(setup, None)
    four, one = [
        {
            "world_size": size,
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
        }
        for size in (4, 1)
    ]
    manager = ElasticMegatronManager([four, one], *setup())

    state = manager.reshard(one)
    if dist.get_rank() == 0:
        assert state is not None
        # Keep an independent, unsharded reference for the group missing on rank zero.
        group = no_decay_group(state)
        assert group["params"]
        params = [p.detach().clone() for p in group["params"]]
        reference = FusedAdam([{**group, "params": params}])
        for iteration in range(1, 6):
            for param in params:
                param.grad = torch.full_like(param, iteration / 8)
            reference.step()
        update(state, 1)

    state = manager.reshard(four)
    for iteration in (2, 3, 4):
        update(state, iteration)
    group = no_decay_group(state)
    if dist.get_rank() == 0:
        assert not group["params"], "Rank zero must have an empty no-decay group"
    if group["params"]:
        assert group["step"] == 4

    state = manager.reshard(one)
    if dist.get_rank() == 0:
        assert state is not None
        group = no_decay_group(state)
        assert group["step"] == 4, (
            f"Expected step 4 after shrinking, got {group['step']}"
        )
        update(state, 5)
        assert group["step"] == 5
        assert state.opt_param_scheduler.num_steps == 20
        torch.testing.assert_close(group["params"], params, rtol=0, atol=0)
        for actual, expected in zip(group["params"], params):
            torch.testing.assert_close(
                state.optimizer.state[actual], reference.state[expected], rtol=0, atol=0
            )
        print("PASS: DP 1 -> 4 -> 1 matches five unsharded FusedAdam updates")


if __name__ == "__main__":
    # Install distributed hooks before Megatron initializes.
    import elastic_megatron  # noqa: F401

    # isort: split
    import torch.distributed as dist
    from megatron.core import parallel_state
    from megatron.training.initialize import initialize_megatron

    # Large embeddings place all LayerNorm and bias shards away from rank zero.
    model_args = """
        --lazy-mpu-init True --mock-data --tokenizer-type NullTokenizer --vocab-size 4095
        --num-layers 2 --hidden-size 256 --ffn-hidden-size 512 --num-attention-heads 4
        --group-query-attention --num-query-groups 2 --swiglu --normalization RMSNorm
        --disable-bias-linear --add-qkv-bias --untie-embeddings-and-output-weights
        --position-embedding-type rope --seq-length 64 --max-position-embeddings 64
        --use-distributed-optimizer --bf16 --clip-grad 0 --lr 0.0001 --lr-decay-style constant
        --micro-batch-size 1 --global-batch-size 4 --train-iters 5
    """
    sys.argv += model_args.split()
    finish_init = initialize_megatron()
    # Lazy initialization temporarily uses the global rank as the TP rank.
    parallel_state.set_tensor_model_parallel_rank(None)
    finish_init()
    try:
        check_reshard()
    finally:
        dist.destroy_process_group()
