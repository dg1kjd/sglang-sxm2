import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
    reason="The native hyperconnection kernels require V100",
)


# (hidden, low rank) of Qwen3.8 Flash Next and Qwen4-35B-A3B.
SHAPES = [(2560, 320), (2048, 256)]
# 8, 12 and 16 rows run on tensor cores, for Qwen4 only.
ROWS = [1, 2, 4, 8, 12, 16]


def _skip_unsupported(rows, hidden):
    from sglang.kernels.ops.elementwise.sm70_hc_mix import MMA_ROWS_BY_WIDTH

    if rows > 4 and rows not in MMA_ROWS_BY_WIDTH.get(4 * hidden, ()):
        pytest.skip("no native kernel at this row count for this shape")


@pytest.mark.parametrize("hidden,lowrank", SHAPES)
@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("rows", ROWS)
def test_native_hc_mix_matches_fp32_reference(seed, rows, hidden, lowrank):
    from sglang.kernels.ops.elementwise.sm70_hc_mix import hc_down, hc_up

    _skip_unsupported(rows, hidden)
    torch.manual_seed(seed)
    width = 4 * hidden
    x = torch.randn(rows, width, device="cuda", dtype=torch.float16)
    down_weight = torch.randn(lowrank, width, device="cuda", dtype=torch.float16) * 0.01
    up_weight = torch.randn(width, lowrank, device="cuda", dtype=torch.float16) * 0.01
    down = hc_down(x, down_weight)
    projected = (x.float() @ down_weight.float().T).half().float() / 4
    expected_down = torch.nn.functional.silu(projected).half()
    torch.testing.assert_close(down, expected_down, rtol=0.001, atol=0.0002)

    output = hc_up(down, x, up_weight)
    up = (down.float() @ up_weight.float().T).half().float()
    expected = (torch.sigmoid(up) * x.float()).reshape(rows, 4, hidden).mean(1).half()
    torch.testing.assert_close(output, expected, rtol=0.001, atol=0.0002)

    # Replays use the current stream and fresh inputs, without stale scratch.
    # A captured site brings its own tickets (made before the capture).
    from sglang.kernels.ops.elementwise.sm70_hc_mix import new_mma_tickets

    tickets = new_mma_tickets(x.device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = hc_up(hc_down(x, down_weight, tickets=tickets), x, up_weight)
    for _ in range(3):
        x.mul_(0.5)
        graph.replay()
        eager = hc_up(hc_down(x, down_weight, tickets=tickets), x, up_weight)
        torch.testing.assert_close(captured, eager, rtol=0, atol=0)


@pytest.mark.parametrize("hidden,lowrank", SHAPES)
@pytest.mark.parametrize("rows", ROWS)
def test_gate_combine_matches_generic_combine_bitwise(rows, hidden, lowrank):
    """The gate dots computed in the mix must add up in hc_combine's order."""
    from sglang.kernels.ops.elementwise.hc_combine import hc_combine
    from sglang.kernels.ops.elementwise.sm70_hc_mix import (
        gate_supported,
        hc_apply_gate,
        hc_down,
        hc_down_with_gate,
    )

    torch.manual_seed(rows)
    width = 4 * hidden
    x = torch.randn(rows, width, device="cuda", dtype=torch.float16)
    residual = torch.randn(rows, width, device="cuda", dtype=torch.float16)
    y = torch.randn(rows, hidden, device="cuda", dtype=torch.float16)
    down_weight = torch.randn(lowrank, width, device="cuda", dtype=torch.float16) * 0.01
    inject = torch.randn(4, width, device="cuda", dtype=torch.float16) * 0.02
    if not gate_supported(x, inject):
        pytest.skip("no gate path at this row count")
    activated, partials = hc_down_with_gate(x, down_weight, inject)
    torch.testing.assert_close(activated, hc_down(x, down_weight), rtol=0, atol=0)
    expected = hc_combine(y, residual, x, inject, 4, hidden)
    output = hc_apply_gate(y, residual, partials)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_hc_unaligned_input_uses_triton_fallback(monkeypatch):
    from sglang.kernels.ops.gemm.hc_mix import sm70_hc_down_gemv_silu

    x = torch.randn(10241, device="cuda", dtype=torch.float16)[1:].view(1, 10240)
    weight = torch.randn(320, 10240, device="cuda", dtype=torch.float16) * 0.01
    assert x.is_contiguous() and x.data_ptr() % 16 != 0
    monkeypatch.setenv("SGLANG_SM70_HC_NATIVE", "0")
    reference = sm70_hc_down_gemv_silu(x, weight, 4)
    monkeypatch.setenv("SGLANG_SM70_HC_NATIVE", "1")
    output = sm70_hc_down_gemv_silu(x, weight, 4)
    torch.testing.assert_close(output, reference, rtol=0, atol=0)
