from typing import Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
import inspect
from functools import cache

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False


__all__ = ["update_out_and_lse", "RingComm", "get_default_args"]


@cache
def _get_default_args(func):
    spec = inspect.getfullargspec(func)
    defaults = spec.defaults if spec.defaults is not None else ()
    padded_defaults = (None,) * (len(spec.args) - len(defaults)) + defaults
    args = dict(zip(spec.args, padded_defaults))
    if "softcap" in args:
        args["softcap"] = 0.0
    return args


def get_default_args(func):
    if inspect.isfunction(func):
        return _get_default_args(func)
    else:
        # Use the origin _init_fn in CustomOpDef
        return _get_default_args(func._init_fn)


if _TRITON_AVAILABLE:

    @triton.jit
    def _update_out_and_lse_kernel(
        out_ptr,
        lse_ptr,
        block_out_ptr,
        block_lse_ptr,
        TOTAL_ROWS: tl.constexpr,
        S: tl.constexpr,
        H: tl.constexpr,
        D: tl.constexpr,
        stride_out_b,
        stride_out_s,
        stride_out_h,
        stride_out_d,
        stride_lse_b,
        stride_lse_s,
        stride_lse_h,
        stride_block_out_b,
        stride_block_out_s,
        stride_block_out_h,
        stride_block_out_d,
        stride_block_lse_b,
        stride_block_lse_h,
        stride_block_lse_s,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        row_mask = rows < TOTAL_ROWS
        heads = rows % H
        packed_rows = rows // H
        sequences = packed_rows % S
        batches = packed_rows // S
        dim = tl.arange(0, BLOCK_D)
        mask = row_mask[:, None] & (dim[None, :] < D)

        lse_offsets = (
            batches * stride_lse_b + sequences * stride_lse_s + heads * stride_lse_h
        )
        block_lse_offsets = (
            batches * stride_block_lse_b
            + heads * stride_block_lse_h
            + sequences * stride_block_lse_s
        )
        old_lse = tl.load(lse_ptr + lse_offsets, mask=row_mask, other=-float("inf")).to(
            tl.float32
        )
        current_lse = tl.load(
            block_lse_ptr + block_lse_offsets,
            mask=row_mask,
            other=-float("inf"),
        ).to(tl.float32)
        maximum_lse = tl.maximum(old_lse, current_lse)
        old_scale = tl.exp(old_lse - maximum_lse)
        current_scale = tl.exp(current_lse - maximum_lse)
        scale_sum = old_scale + current_scale
        new_lse = maximum_lse + tl.log(scale_sum)
        current_weight = current_scale / scale_sum

        out_offsets = (
            batches[:, None] * stride_out_b
            + sequences[:, None] * stride_out_s
            + heads[:, None] * stride_out_h
            + dim[None, :] * stride_out_d
        )
        block_out_offsets = (
            batches[:, None] * stride_block_out_b
            + sequences[:, None] * stride_block_out_s
            + heads[:, None] * stride_block_out_h
            + dim[None, :] * stride_block_out_d
        )
        old_out = tl.load(out_ptr + out_offsets, mask=mask).to(tl.float32)
        current_out = tl.load(block_out_ptr + block_out_offsets, mask=mask).to(
            tl.float32
        )
        new_out = old_out - current_weight[:, None] * (old_out - current_out)

        tl.store(out_ptr + out_offsets, new_out, mask=mask)
        tl.store(lse_ptr + lse_offsets, new_lse, mask=row_mask)


def _update_out_and_lse_triton(
    out: torch.Tensor,
    lse: torch.Tensor,
    block_out: torch.Tensor,
    block_lse: torch.Tensor,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if not _TRITON_AVAILABLE:
        return None
    if not all(tensor.is_cuda for tensor in (out, lse, block_out, block_lse)):
        return None
    if not all(tensor.device == out.device for tensor in (lse, block_out, block_lse)):
        return None
    if out.shape != block_out.shape:
        return None
    if out.dtype != torch.float32 or lse.dtype != torch.float32:
        return None
    if block_lse.dtype != torch.float32:
        return None
    if out.ndim == 4:
        batch, sequence, heads, dim = out.shape
        if lse.shape != (batch, sequence, heads, 1):
            return None
        if block_lse.shape != (batch, heads, sequence):
            return None
        out_strides = out.stride()
        lse_strides = lse.stride()[:3]
        block_out_strides = block_out.stride()
        block_lse_strides = block_lse.stride()
    elif out.ndim == 3:
        sequence, heads, dim = out.shape
        batch = 1
        if lse.shape != (sequence, heads, 1):
            return None
        if block_lse.shape != (heads, sequence):
            return None
        out_strides = (0, *out.stride())
        lse_strides = (0, *lse.stride()[:2])
        block_out_strides = (0, *block_out.stride())
        block_lse_strides = (0, *block_lse.stride())
    else:
        return None
    if out.numel() == 0:
        return out, lse

    try:
        block_dim = triton.next_power_of_2(dim)
        block_rows = 8 if block_dim <= 64 else 1
        if block_dim <= 64:
            num_warps = 2
        elif block_dim <= 128:
            num_warps = 2
        elif block_dim <= 256:
            num_warps = 4
        else:
            num_warps = 8
        total_rows = batch * sequence * heads
        with torch.cuda.device(out.device):
            _update_out_and_lse_kernel[(triton.cdiv(total_rows, block_rows),)](
                out,
                lse,
                block_out,
                block_lse,
                total_rows,
                sequence,
                heads,
                dim,
                *out_strides,
                *lse_strides,
                *block_out_strides,
                *block_lse_strides,
                BLOCK_ROWS=block_rows,
                BLOCK_D=block_dim,
                num_warps=num_warps,
            )
    except (RuntimeError, ValueError):
        return None
    return out, lse


@torch.jit.script
def _update_out_and_lse_torch(
    out: torch.Tensor,
    lse: torch.Tensor,
    block_out: torch.Tensor,
    block_lse: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:

    block_out = block_out.to(torch.float32)
    block_lse = block_lse.transpose(-2, -1).unsqueeze(dim=-1)

    # new_lse = lse + torch.log(1 + torch.exp(block_lse - lse))
    # torch.exp(lse - new_lse) * out + torch.exp(block_lse - new_lse) * block_out
    # For additional context and discussion, please refer to:
    # https://github.com/zhuzilin/ring-flash-attention/pull/34#issuecomment-2076126795
    out = out - F.sigmoid(block_lse - lse) * (out - block_out)
    lse = lse - F.logsigmoid(lse - block_lse)

    return out, lse


def _update_out_and_lse(
    out: torch.Tensor,
    lse: torch.Tensor,
    block_out: torch.Tensor,
    block_lse: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    triton_result = _update_out_and_lse_triton(out, lse, block_out, block_lse)
    if triton_result is not None:
        return triton_result
    return _update_out_and_lse_torch(out, lse, block_out, block_lse)


def update_out_and_lse(
    out: Optional[torch.Tensor],
    lse: Optional[torch.Tensor],
    block_out: torch.Tensor,
    block_lse: torch.Tensor,
    slice_=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if out is None:
        if slice_ is not None:
            raise RuntimeError("first update_out_and_lse should not pass slice_ args")
        out = block_out.to(torch.float32)
        lse = block_lse.transpose(-2, -1).unsqueeze(dim=-1)
    elif slice_ is not None:
        slice_out, slice_lse = out[slice_], lse[slice_]
        slice_out, slice_lse = _update_out_and_lse(
            slice_out, slice_lse, block_out, block_lse
        )
        out[slice_], lse[slice_] = slice_out, slice_lse
    else:
        out, lse = _update_out_and_lse(out, lse, block_out, block_lse)
    return out, lse


@torch.jit.script
def flatten_varlen_lse(lse, cu_seqlens):
    new_lse = []
    for i in range(len(cu_seqlens) - 1):
        start, end = cu_seqlens[i], cu_seqlens[i + 1]
        new_lse.append(lse[i, :, : end - start])
    return torch.cat(new_lse, dim=1)


@torch.jit.script
def unflatten_varlen_lse(lse, cu_seqlens, max_seqlen: int):
    num_seq = len(cu_seqlens) - 1
    num_head = lse.shape[-2]
    new_lse = torch.empty(
        (num_seq, max_seqlen, num_head, 1), dtype=torch.float32, device=lse.device
    )
    for i in range(num_seq):
        start, end = cu_seqlens[i], cu_seqlens[i + 1]
        new_lse[i, : end - start] = lse[start:end]
    return new_lse.squeeze(dim=-1).transpose(1, 2).contiguous()


class RingComm:
    def __init__(self, process_group: dist.ProcessGroup):
        self._process_group = process_group
        self._ops = []
        self.rank = dist.get_rank(self._process_group)
        self.world_size = dist.get_world_size(self._process_group)
        self._reqs = None

        self.send_rank = (self.rank + 1) % self.world_size
        self.recv_rank = (self.rank - 1) % self.world_size

        if process_group is not None:
            self.send_rank = dist.get_global_rank(self._process_group, self.send_rank)
            self.recv_rank = dist.get_global_rank(self._process_group, self.recv_rank)

    def send_recv(
        self, to_send: torch.Tensor, recv_tensor: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if recv_tensor is None:
            res = torch.empty_like(to_send)
        else:
            res = recv_tensor

        send_op = dist.P2POp(
            dist.isend, to_send, self.send_rank, group=self._process_group
        )
        recv_op = dist.P2POp(dist.irecv, res, self.recv_rank, group=self._process_group)
        self._ops.append(send_op)
        self._ops.append(recv_op)
        return res

    def commit(self):
        if self._reqs is not None:
            raise RuntimeError("commit called twice")
        self._reqs = dist.batch_isend_irecv(self._ops)

    def wait(self):
        if self._reqs is None:
            raise RuntimeError("wait called before commit")
        for req in self._reqs:
            req.wait()
        self._reqs = None
        self._ops = []

    def send_recv_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        k_buffer: Optional[torch.Tensor] = None,
        v_buffer: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        next_k, next_v = self.send_recv(k, k_buffer), self.send_recv(v, v_buffer)
        self.commit()
        return next_k, next_v


class AllGatherComm:
    def __init__(self, group=None) -> None:
        self.group = group
        self.handles = []

    def all_gather(self, output_tensor: torch.Tensor, input_tensor: torch.Tensor):
        handle = dist.all_gather_into_tensor(
            output_tensor, input_tensor, group=self.group, async_op=True
        )
        self.handles.append(handle)

    def wait(self):
        for handle in self.handles:
            handle.wait()
        self.handles = []
