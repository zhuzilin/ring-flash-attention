import torch

import ring_flash_attn.utils as utils


def reference(out, lse, block_out, block_lse):
    return utils._update_out_and_lse_torch(
        out.clone(), lse.clone(), block_out, block_lse
    )


def check_triton(out, lse, block_out, block_lse):
    expected_out, expected_lse = reference(out, lse, block_out, block_lse)
    result = utils._update_out_and_lse_triton(
        out.clone(), lse.clone(), block_out, block_lse
    )
    assert result is not None
    actual_out, actual_lse = result
    torch.cuda.synchronize()
    torch.testing.assert_close(actual_out, expected_out, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(actual_lse, expected_lse, atol=2e-6, rtol=2e-6)


def main():
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(7)

    check_triton(
        torch.randn(2, 17, 5, 128, generator=generator, device=device),
        torch.randn(2, 17, 5, 1, generator=generator, device=device),
        torch.randn(
            2,
            17,
            5,
            128,
            generator=generator,
            device=device,
            dtype=torch.bfloat16,
        ),
        torch.randn(2, 5, 17, generator=generator, device=device),
    )

    check_triton(
        torch.randn(37, 7, 64, generator=generator, device=device),
        torch.randn(37, 7, 1, generator=generator, device=device),
        torch.randn(
            37,
            7,
            64,
            generator=generator,
            device=device,
            dtype=torch.bfloat16,
        ),
        torch.randn(7, 37, generator=generator, device=device),
    )

    out = torch.randn(2, 18, 5, 128, generator=generator, device=device)
    lse = torch.randn(2, 18, 5, 1, generator=generator, device=device)
    block_out = torch.randn(
        2,
        17,
        5,
        128,
        generator=generator,
        device=device,
        dtype=torch.bfloat16,
    )
    block_lse = torch.randn(2, 5, 17, generator=generator, device=device)
    expected_out, expected_lse = out.clone(), lse.clone()
    expected_out[:, 1:], expected_lse[:, 1:] = reference(
        expected_out[:, 1:], expected_lse[:, 1:], block_out, block_lse
    )
    actual_out, actual_lse = utils.update_out_and_lse(
        out,
        lse,
        block_out,
        block_lse,
        slice_=(slice(None), slice(1, None)),
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(actual_out, expected_out, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(actual_lse, expected_lse, atol=2e-6, rtol=2e-6)

    extreme_lse = torch.tensor(
        [-1000.0, -100.0, 0.0, 100.0, 1000.0], device=device
    ).view(1, 5, 1, 1)
    check_triton(
        torch.randn(1, 5, 1, 32, generator=generator, device=device),
        extreme_lse,
        torch.randn(
            1,
            5,
            1,
            32,
            generator=generator,
            device=device,
            dtype=torch.bfloat16,
        ),
        -extreme_lse.squeeze(-1).transpose(1, 2),
    )

    block_out = torch.randn(
        2, 11, 3, 32, generator=generator, device=device, dtype=torch.bfloat16
    )
    block_lse = torch.randn(2, 3, 11, generator=generator, device=device)
    initialized_out, initialized_lse = utils.update_out_and_lse(
        None, None, block_out, block_lse
    )
    torch.testing.assert_close(initialized_out, block_out.float())
    torch.testing.assert_close(
        initialized_lse, block_lse.transpose(-2, -1).unsqueeze(-1)
    )

    if torch.cuda.device_count() > 1:
        cross_device_result = utils._update_out_and_lse_triton(
            torch.randn(1, 5, 2, 32, device="cuda:0"),
            torch.randn(1, 5, 2, 1, device="cuda:0"),
            torch.randn(1, 5, 2, 32, device="cuda:1", dtype=torch.bfloat16),
            torch.randn(1, 2, 5, device="cuda:0"),
        )
        assert cross_device_result is None


if __name__ == "__main__":
    main()
