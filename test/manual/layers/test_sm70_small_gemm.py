import pytest
import torch

from sglang.kernels.ops.gemm.sm70_small_gemm import _CONFIGS, _TC_CONFIGS

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
    reason="Small GEMM kernels require V100",
)


@pytest.mark.parametrize("rows,n,k", list(_CONFIGS))
def test_small_gemm_reference_and_graph_replay(rows, n, k, monkeypatch):
    from sglang.kernels.ops.gemm.sm70_dense_gemv import linear, supported
    from sglang.kernels.ops.gemm.sm70_qwen_fusions import gate_up_supported, qkv_ba_supported

    monkeypatch.setenv("SGLANG_SM70_DENSE_GEMV", "1")
    monkeypatch.setenv("SGLANG_SM70_MTP_SMALL_GEMM", "1")
    monkeypatch.setenv("SGLANG_SM70_QWEN_FUSIONS", "1")
    torch.manual_seed(n + k + rows)
    x = torch.randn(rows, k, device="cuda", dtype=torch.float16)
    weight = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.01
    assert supported(x, weight)
    assert not gate_up_supported(x, weight)
    assert not qkv_ba_supported(x, weight, weight[:24])
    result = linear(x, weight)
    reference = (x.float() @ weight.float().T).half()
    torch.testing.assert_close(result, reference, rtol=0.002, atol=0.001)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = linear(x, weight)
    for scale in [-0.5, 2.0, 0.0]:
        x.mul_(scale)
        graph.replay()
        reference = (x.float() @ weight.float().T).half()
        torch.testing.assert_close(result, reference, rtol=0.002, atol=0.001)
    monkeypatch.setenv("SGLANG_SM70_MTP_SMALL_GEMM", "0")
    assert not supported(x, weight)


def _bits(t):
    return t.view(torch.int16)


@pytest.mark.parametrize("n,k", list(_TC_CONFIGS))
def test_tensor_core_rows_reference_graph_and_row_invariance(n, k, monkeypatch):
    """5-16 rows: error against fp64 in cuBLAS's class, graph replay, and each output
    row bitwise independent of the other rows, its position and the row count."""
    from sglang.kernels.ops.gemm.sm70_dense_gemv import linear, supported

    monkeypatch.setenv("SGLANG_SM70_DENSE_GEMV", "1")
    monkeypatch.setenv("SGLANG_SM70_MTP_SMALL_GEMM", "1")
    torch.manual_seed(n + k)
    x = torch.randn(16, k, device="cuda", dtype=torch.float16)
    weight = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.05
    full = linear(x, weight)
    exact = x.double() @ weight.double().T
    error = (full.double() - exact).abs().max().item()
    cublas_error = ((x @ weight.T).double() - exact).abs().max().item()
    assert error <= 1.5 * cublas_error, (error, cublas_error)
    for rows in (5, 7, 8, 9, 12, 14, 16):
        picked = torch.randperm(16, device="cuda")[:rows]
        others = torch.randn(rows, k, device="cuda", dtype=torch.float16) * 100
        keep = torch.rand(rows, device="cuda") < 0.5
        mixed = torch.where(keep[:, None], x[picked], others).contiguous()
        assert supported(mixed, weight)
        result = linear(mixed, weight)
        assert torch.equal(_bits(result[keep]), _bits(full[picked][keep]))
    for rows in (5, 8, 9, 13):
        part = x[:rows].clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = linear(part, weight)
        for scale in [-0.5, 2.0, 0.0]:
            part.mul_(scale)
            graph.replay()
            assert torch.equal(_bits(captured), _bits(linear(part, weight)))
            torch.testing.assert_close(
                captured,
                (part.float() @ weight.float().T).half(),
                rtol=0.002,
                atol=0.001,
            )


@pytest.mark.parametrize("n,k", list(_TC_CONFIGS))
def test_tensor_core_rows_ignore_nan_neighbours_and_stay_in_bounds(n, k):
    """A NaN row, or NaN memory right after the last row, leaves the other rows
    bitwise unchanged, and nothing is written past the output rows."""
    from sglang.kernels.ops.gemm.sm70_small_gemm import _tc_module

    torch.manual_seed(3 * n + k)
    weight = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.05
    for rows in (5, 8, 9, 16):
        storage = torch.full((rows + 1, k), float("nan"), device="cuda").half()
        x = storage[:rows]
        x.copy_(torch.randn(rows, k, device="cuda", dtype=torch.float16))
        clean = (x.float() @ weight.float().T).half()
        sentinel = torch.full((rows + 1, n), 7.0, device="cuda").half()
        out = sentinel[:rows]
        _tc_module((rows + 7) // 8, *_TC_CONFIGS[(n, k)]).run(x, weight, out)
        torch.testing.assert_close(out, clean, rtol=0.002, atol=0.001)
        assert torch.all(sentinel[rows] == 7.0)
        poisoned = x.clone()
        poisoned[rows // 2] = float("nan")
        result = torch.empty_like(out)
        _tc_module((rows + 7) // 8, *_TC_CONFIGS[(n, k)]).run(poisoned, weight, result)
        keep = torch.arange(rows, device="cuda") != rows // 2
        assert torch.equal(_bits(result[keep]), _bits(out[keep]))


def test_glm_row_exact_shapes_keep_cublas_at_five_to_sixteen_rows(monkeypatch):
    from sglang.kernels.ops.gemm.sm70_dense_gemv import _ROW_EXACT, supported

    monkeypatch.setenv("SGLANG_SM70_DENSE_GEMV", "1")
    monkeypatch.setenv("SGLANG_SM70_MTP_SMALL_GEMM", "1")
    assert not (_ROW_EXACT & set(_TC_CONFIGS))
    for n, k in _ROW_EXACT:
        weight = torch.zeros(n, k, device="cuda", dtype=torch.float16)
        for rows in range(1, 18):
            x = torch.zeros(rows, k, device="cuda", dtype=torch.float16)
            assert supported(x, weight) == (rows <= 4), (n, k, rows)


def test_tensor_core_rows_dispatch_is_limited_to_its_table(monkeypatch):
    from sglang.kernels.ops.gemm.sm70_dense_gemv import _CONFIGS as one_row, supported

    monkeypatch.setenv("SGLANG_SM70_DENSE_GEMV", "1")
    monkeypatch.setenv("SGLANG_SM70_MTP_SMALL_GEMM", "1")
    n, k = next(iter(_TC_CONFIGS))
    weight = torch.zeros(n, k, device="cuda", dtype=torch.float16)
    for rows in range(1, 18):
        x = torch.zeros(rows, k, device="cuda", dtype=torch.float16)
        expected = (
            5 <= rows <= 16
            or (rows, n, k) in _CONFIGS
            or (rows == 1 and (n, k) in one_row)
        )
        assert supported(x, weight) == expected, rows
    # The GLM row-exact shapes take the two- to four-row kernel only.
    glm = torch.zeros(4096, 2048, device="cuda", dtype=torch.float16)
    assert supported(torch.zeros(4, 2048, device="cuda", dtype=torch.float16), glm)
    assert not supported(torch.zeros(8, 2048, device="cuda", dtype=torch.float16), glm)
    monkeypatch.setenv("SGLANG_SM70_MTP_SMALL_GEMM", "0")
    assert not supported(torch.zeros(8, k, device="cuda", dtype=torch.float16), weight)


def test_hc_batch_dispatch_falls_back_for_disabled_or_unaligned(monkeypatch):
    from sglang.kernels.ops.gemm.hc_mix import (
        sm70_hc_down_gemv_silu,
        sm70_hc_down_gemv_silu_supported,
    )

    x = torch.randn(4, 10240, device="cuda", dtype=torch.float16)
    wd = torch.randn(320, 10240, device="cuda", dtype=torch.float16) * 0.01
    wu = torch.randn(10240, 320, device="cuda", dtype=torch.float16) * 0.01
    assert sm70_hc_down_gemv_silu_supported(x, wd, wu)
    assert not sm70_hc_down_gemv_silu_supported(x.repeat(2, 1), wd, wu)
    # Rows 2/4 stay on the sm70 dispatch; the native knobs and the 16B
    # alignment only select the Triton rows kernel, whose result the
    # fallback must match bit-exactly.
    monkeypatch.setenv("SGLANG_SM70_HC_NATIVE", "0")
    reference = sm70_hc_down_gemv_silu(x, wd, 4)
    shifted = torch.randn(x.numel() + 1, device="cuda", dtype=torch.float16)[
        1:
    ].view_as(x)
    shifted_reference = sm70_hc_down_gemv_silu(shifted, wd, 4)
    monkeypatch.setenv("SGLANG_SM70_HC_NATIVE", "1")
    monkeypatch.setenv("SGLANG_SM70_MTP_HC", "0")
    torch.testing.assert_close(
        sm70_hc_down_gemv_silu(x, wd, 4), reference, rtol=0, atol=0
    )
    monkeypatch.setenv("SGLANG_SM70_MTP_HC", "1")
    torch.testing.assert_close(
        sm70_hc_down_gemv_silu(shifted, wd, 4), shifted_reference, rtol=0, atol=0
    )
