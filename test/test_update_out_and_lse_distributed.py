import os

import torch
import torch.distributed as dist

import ring_flash_attn.utils as utils


def gather(tensor):
    gathered = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor)
    return gathered


def check_ring_updates(block_out, block_lse):
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    gathered_out = gather(block_out)
    gathered_lse = gather(block_lse)

    reference_out = None
    reference_lse = None
    actual_out = None
    actual_lse = None
    current_out = block_out
    current_lse = block_lse
    communication = utils.RingComm(None)
    torch_update = utils._update_out_and_lse_torch

    def reject_fallback(*args, **kwargs):
        raise AssertionError("supported distributed inputs fell back from Triton")

    utils._update_out_and_lse_torch = reject_fallback
    try:
        for step in range(world_size):
            source_rank = (rank - step) % world_size
            if reference_out is None:
                reference_out = gathered_out[source_rank].float()
                reference_lse = (
                    gathered_lse[source_rank].transpose(-2, -1).unsqueeze(-1)
                )
            else:
                reference_out, reference_lse = torch_update(
                    reference_out,
                    reference_lse,
                    gathered_out[source_rank],
                    gathered_lse[source_rank],
                )

            actual_out, actual_lse = utils.update_out_and_lse(
                actual_out,
                actual_lse,
                current_out,
                current_lse,
            )

            if step + 1 < world_size:
                next_out = communication.send_recv(current_out)
                next_lse = communication.send_recv(current_lse)
                communication.commit()
                communication.wait()
                current_out = next_out
                current_lse = next_lse
    finally:
        utils._update_out_and_lse_torch = torch_update

    torch.cuda.synchronize()
    torch.testing.assert_close(actual_out, reference_out, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(actual_lse, reference_lse, atol=2e-5, rtol=2e-5)


def main():
    dist.init_process_group("nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    rank = dist.get_rank()

    try:
        generator = torch.Generator(device="cuda").manual_seed(17 + rank)
        check_ring_updates(
            torch.randn(
                2,
                17,
                5,
                128,
                generator=generator,
                device="cuda",
                dtype=torch.bfloat16,
            ),
            torch.randn(2, 5, 17, generator=generator, device="cuda"),
        )
        check_ring_updates(
            torch.randn(
                37,
                7,
                64,
                generator=generator,
                device="cuda",
                dtype=torch.bfloat16,
            ),
            torch.randn(7, 37, generator=generator, device="cuda"),
        )
        dist.barrier()
        if rank == 0:
            print(
                f"PASS: dense and varlen Triton updates across {dist.get_world_size()} GPUs"
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()