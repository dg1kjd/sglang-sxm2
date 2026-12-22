from __future__ import annotations

import concurrent.futures
import functools
import logging
import time
from array import array
from contextlib import ExitStack, contextmanager, nullcontext
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    NamedTuple,
    Optional,
    Set,
    Tuple,
    Union,
)

import torch
import torch.nn as nn
import torch.nn.functional as F

import sglang.srt.models.deepseek_v2 as deepseek_v2
from sglang.kernels.ops.attention.dsv4 import (
    fused_norm_rope_inplace,
    fused_q_norm_rope,
    fused_rope_inplace,
)
from sglang.kernels.ops.attention.flash_mla_sm120 import SM120_DECODE_MAX_TOKENS
from sglang.kernels.ops.quantization.fp8_group_major_quant_ue8m0 import (
    sglang_per_token_group_quant_fp8_dsv4_wo_a,
    sglang_per_token_group_quant_fp8_dsv4_wo_a_with_rope,
)
from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)
from sglang.srt.arg_groups.engram_config import EngramPlacement
from sglang.srt.compilation.compilation_config import register_split_op
from sglang.srt.configs.deepseek_v4 import DeepSeekV4Config
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import (
    Dsv4NpuRoPE,
    prime_rope_cos_sin,
    rope_cos_sin,
)
from sglang.srt.hardware_backend.npu.utils import (
    is_npu_arch35,
    use_npu_arch35_mxfp8_wo_a,
)
from sglang.srt.hf_transformers import get_rope_config
from sglang.srt.layers.attention.deepseek_v4_backend import DSV4Metadata
from sglang.srt.layers.attention.dsa.utils import (
    is_dsa_enable_prefill_cp,
)
from sglang.srt.layers.attention.dsv4.compressor import Compressor
from sglang.srt.layers.attention.dsv4.dsv41_sparse import (
    DeepseekV41Compressor,
    DeepseekV41Indexer,
)
from sglang.srt.layers.attention.dsv4.indexer import C4Indexer
from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import index_q_and_weights
from sglang.srt.layers.attention.graph_utils import (
    pad_with_zero_rows,
    real_rows_scope,
)
from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker
from sglang.srt.layers.cp.cp_decode_attn_tp import get_cp_decode_attn_tp_ctx
from sglang.srt.layers.cp.interleave import attn_cp_interleave_gather
from sglang.srt.layers.cp.utils import (
    cp_gather_after_forward,
    cp_materialize_global_token_order,
    is_cp_active,
)
from sglang.srt.layers.dp_attention import (
    _tbo_event,
    attn_tp_all_gather,
    attn_tp_all_reduce,
    dp_attn_tp_shard,
    dp_gather_partial,
    dp_gather_replicate,
    dp_reduce_scatter_tensor,
    dp_reduce_scatterv_async,
    dp_scatter,
    get_dp_global_num_tokens,
    get_dp_tbo_comm_stream,
    get_global_dp_buffer,
    dp_shard_sizes,
    dp_slot_in,
    get_global_dp_buffer_len,
    get_local_dp_buffer,
    get_local_dp_buffer_len,
    get_tbo_persistent_buffer,
    is_allocation_symmetric,
    is_dp_attention_enabled,
    is_dp_gatherv_active,
)
from sglang.srt.layers.engram import (
    Engram,
    EngramHasher,
    EngramLayout,
    build_engram_layout,
)
from sglang.srt.layers.layer_boundary import append_stages, get_attn_tp_context
from sglang.srt.layers.layer_boundary.ops import attn_cp_interleave_reduce_scatter
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
from sglang.srt.layers.moe import get_moe_a2a_backend, should_use_dp_reduce_scatterv
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.utils import (
    current_moe_backends,
    get_num_fused_shared_experts,
    should_skip_post_experts_all_reduce,
    uses_per_rank_fused_shared_slots,
)
from sglang.srt.layers.quantization.auto_round_mx import is_compressed_tensors_mxfp
from sglang.srt.layers.quantization.batch_invariant_quant import (
    use_flashinfer_bi_quantizers,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import (
    Mxfp8DenseGemmBackend,
    view_aiter_fused_rms_transposed_fp8_scale,
)
from sglang.srt.layers.quantization.mxfp8_input import (
    Mxfp8SwizzledInput,
    deepgemm_mxfp8_linear_input,
    deepgemm_pair_takes_flashinfer,
    zero_deepgemm_mxfp8_scale_rows,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope_wrapper
from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.layer_list import make_pp_layers
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    lm_head_vp_group,
)
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.model_executor.model_interfaces import (
    CPBoundedTailLogits,
    CPLogitsInputs,
)
from sglang.srt.model_executor.runner import (
    compile_in_capture_mode,
    get_is_capture_mode,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
)
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.model_loader.deepseek_v4_names import (
    remap_weight_name_to_dpsk_hf_format,
)
from sglang.srt.model_loader.utils import maybe_executor_submit, should_async_load
from sglang.srt.model_loader.weight_utils import (
    RUNAI_STREAMER_TENSOR_ATTR,
    default_weight_loader,
    resolve_expert_param_name,
)
from sglang.srt.models import deepseek_v4_boundary as hc_boundary
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.srt.models.deepseek_common.amd.deepseek_v4_fused_mhc import (
    apply_mhc_post_pre_boundary,
    is_cross_layer_mhc_fusion_enabled,
)
from sglang.srt.models.deepseek_common.decoder_swa_bounded_replay import (
    enter_late_layer_dp,
    exit_late_layer_dp,
    late_layer_dp_counts,
)
from sglang.srt.models.deepseek_common.moe_transport import (
    SHARED_EXPERT_LOCAL,
    OverlappedMoeTransport,
    _tbo_run_moe,
)
from sglang.srt.models.deepseek_common.utils import (
    _is_cuda,
    _is_hip,
    _is_npu,
    _is_xpu,
    is_wint4afp8_or_wint4a16_config,
)
from sglang.srt.models.deepseek_v4_mhc import MHC_POST_MULT_VALUE
from sglang.srt.models.deepseek_v4_platform_stage import (
    NonCudaDecoderMixin,
    forward_layer_fused_boundary,
    fused_boundary_attn_input,
)
from sglang.srt.models.deepseek_v4_replay_tail import (
    DecoderReplayTail,
    in_replay_tail_graph,
)
from sglang.srt.runtime_context import (
    get_device,
    get_exec,
    get_forward,
    get_lora,
    get_parallel,
    get_platform,
)
from sglang.srt.utils import (
    LazyValue,
    ceil_align,
    is_gfx95_supported,
    is_gfx942_supported,
    is_gfx1250_supported,
    log_info_on_rank0,
)
from sglang.srt.utils.aiter import use_aiter, use_aiter_bpreshuffle_gfx95
from sglang.srt.utils.custom_op import register_custom_op

_use_aiter_bpreshuffle_gfx95 = use_aiter_bpreshuffle_gfx95()
if _is_npu:
    from sgl_kernel_npu.operators import matmul as npu_matmul_ops
    from sgl_kernel_npu.operators import norm as npu_norm_ops
    from sgl_kernel_npu.operators import quant as npu_quant_ops


class MhcOps(NamedTuple):
    hc_split_sinkhorn: Callable[..., Any]
    mhc_fused_post_pre: Optional[Callable[..., Any]]
    npu_hc_pre: Optional[Callable[..., Any]]
    mhc_pre: Optional[Callable[..., Any]]
    mhc_post: Optional[Callable[..., Any]]
    fused_hc_head: Optional[Callable[..., Any]]


@functools.cache
def get_mhc_ops() -> MhcOps:
    """Load MHC kernels only when a DeepSeek-V4 layer needs them.

    Model modules are imported eagerly by the registry.  Importing
    ``sglang.kernels.ops.layernorm.mhc`` owns TileLang-backed MHC kernels.
    Import it only when a DeepSeek-V4 layer executes so registry discovery
    cannot initialize an optional CUDA runtime before unrelated models set up
    their communication workspaces.  DeepSeek-V4 is the sole consumer here.
    """
    if _is_xpu:
        from sgl_kernel import (
            fused_hc_head,
            hc_post,
            hc_split_sinkhorn,
            mhc_fused_post_pre,
            mhc_pre,
        )

        return MhcOps(
            hc_split_sinkhorn=hc_split_sinkhorn,
            mhc_fused_post_pre=mhc_fused_post_pre,
            npu_hc_pre=None,
            mhc_pre=mhc_pre,
            mhc_post=hc_post,
            fused_hc_head=fused_hc_head,
        )

    from sglang.kernels.ops.layernorm.mhc import (
        hc_split_sinkhorn,
        mhc_fused_post_pre,
        npu_hc_pre,
    )

    return MhcOps(
        hc_split_sinkhorn=hc_split_sinkhorn,
        mhc_fused_post_pre=mhc_fused_post_pre,
        npu_hc_pre=npu_hc_pre,
        mhc_pre=None,
        mhc_post=None,
        fused_hc_head=None,
    )


logger = logging.getLogger(__name__)


def _dsv41_prefill_sync(where: str, forward_batch: ForwardBatch) -> None:
    """Pin an IndexKernel device-assert to the embed/layer that launched it."""
    if not envs.SGLANG_DSV41_PREFILL_SYNC.get():
        return
    if is_in_breakable_cuda_graph() or get_is_capture_mode():
        return
    if not forward_batch.forward_mode.is_extend():
        return
    logger.info("DSV41 prefill sync %s", where)
    torch.cuda.synchronize()

_FP8_WO_A_GEMM = envs.SGLANG_OPT_FP8_WO_A_GEMM.get()


def wo_a_fp8_gemm_enabled(quant_config: Optional[QuantizationConfig]) -> bool:
    """The fp8 wo_a absorb GEMM (DeepGEMM fp8_einsum, aiter mxscale) takes 128x128
    block scales, and on ROCm V4.1's 32x32 where _hip allows it; any other layout
    dequantizes wo_a to bf16 at load."""
    if not (_FP8_WO_A_GEMM and isinstance(quant_config, Fp8Config)):
        return False
    block = quant_config.weight_block_size
    return block == [128, 128] or (
        block == [32, 32] and _is_hip and _hip.wo_a_fp8_block32_enabled()
    )


_MHC_POST_MULT_VALUE = 2.0
_HC_PRENORM_DEEPGEMM_MIN_TOKENS = 1024

DEEPSEEK_V4_STACKED_PARAMS_MAPPING: List[Tuple[str, str, int]] = [
    ("gate_up_proj", "gate_proj", 0),
    ("gate_up_proj", "up_proj", 1),
]

# Official DeepSeek-V4.1-Flash shards include vision/aligner tokens. v1 is
# `--language-model-only`; skip rather than warning on every load.
_DSV41_SKIP_WEIGHT_PREFIXES = ("vision.", "aligner.")
_DSV41_SKIP_WEIGHT_EXACT = frozenset(
    {"image_start", "image_end", "image_newline"}
)


def _host_mem_available_gib() -> float:
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        return float("nan")
    return float("nan")


def _dsv41_cpu_tower_on(config) -> bool:
    return int(getattr(config, "vision_n_layers", 0) or 0) > 0 and not bool(
        getattr(config, "language_model_only", False)
    )


# schedule_batch.MM_PAD_SHIFT_VALUE. pad_input_ids rewrites image_token_id to a
# per-image hash at or above this before the forward.
_DSV41_MM_PAD_SHIFT = 1_000_000


def _dsv41_image_position_mask(
    input_ids: torch.Tensor, image_token_id: int
) -> torch.Tensor:
    """Rows that must keep the pre-Engram hidden state.

    The vision scatter finds image rows after they have been rewritten to hash
    pad ids. Matching only image_token_id lets Engram add a text n-gram on top
    of the image embedding, so the model never sees the picture.
    """
    return (input_ids == image_token_id) | (input_ids >= _DSV41_MM_PAD_SHIFT)


def _is_dsv41_tower_weight(name: str) -> bool:
    return name in _DSV41_SKIP_WEIGHT_EXACT or name.startswith(
        _DSV41_SKIP_WEIGHT_PREFIXES
    )


def _skip_dsv41_language_only_weight(
    name: str, *, language_model_only: bool = True
) -> bool:
    if not language_model_only:
        return False
    if _is_dsv41_tower_weight(name):
        return True
    return name.endswith(".gate.bias_vl") or name.endswith(
        ".e_score_correction_bias_vl"
    )


def resolve_dsv41_weight_name(
    name: str,
    *,
    tower_on: bool,
    is_nextn: bool = False,
    num_hidden_layers: Optional[int] = None,
) -> Optional[str]:
    """Checkpoint name to parameter name. None means this load skips it.

    Tower names stay as stored (`wqkv`, `wo`, `w1`). `.gate.bias_vl` becomes
    `.gate.e_score_correction_bias_vl` only when the CPU tower is on. The
    language-only path keeps today's skip, including `bias_vl`.
    """
    if _is_dsv41_tower_weight(name):
        return name if tower_on else None
    mapped = DeepseekV4ForCausalLM.remap_weight_name_to_dpsk_hf_format(
        name, is_nextn=is_nextn, num_hidden_layers=num_hidden_layers
    )
    if mapped.endswith(".gate.bias_vl"):
        if not tower_on:
            return None
        return mapped[: -len(".gate.bias_vl")] + ".gate.e_score_correction_bias_vl"
    if _skip_dsv41_language_only_weight(mapped, language_model_only=not tower_on):
        return None
    return mapped


def _is_fused_mhc_post_pre_enabled_xpu() -> bool:
    if _is_xpu:
        return envs.SGLANG_OPT_FUSE_MHC_POST_PRE.get()

    return False


# FlashInfer's mhc_pre_big_fuse only accepts these split-K counts.
_FLASHINFER_MHC_PRE_SPLITS = (1, 2, 4, 8, 16)


@functools.cache
def _cuda_sm_count() -> int:
    return torch.cuda.get_device_properties(0).multi_processor_count


def _flashinfer_mhc_pre_num_splits(num_tokens: int, hc_hidden_size: int) -> int:
    block_m = block_k = 64
    grid_m = (num_tokens + block_m - 1) // block_m
    num_block_k = (hc_hidden_size + block_k - 1) // block_k
    raw = max(1, min(_cuda_sm_count() // max(grid_m, 1), num_block_k // 4))
    best = 1
    for split in _FLASHINFER_MHC_PRE_SPLITS:
        if split <= raw:
            best = split
    return best


def _flashinfer_hc_pre(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from flashinfer.mhc import mhc_pre_big_fuse

    from sglang.srt.layers.deep_gemm_wrapper.entrypoint import tf32_hc_prenorm_gemm

    num_tokens, hc_mult, hidden_size = x.shape
    hc_hidden_size = hc_mult * hidden_size
    mix_dim = hc_fn.shape[0]  # hc_mult * (2 + hc_mult) == 24
    n_splits = _flashinfer_mhc_pre_num_splits(num_tokens, hc_hidden_size)

    dot_mix = torch.empty(
        (n_splits, num_tokens, mix_dim), dtype=torch.float32, device=x.device
    )
    sqrsum = torch.empty((n_splits, num_tokens), dtype=torch.float32, device=x.device)
    tf32_hc_prenorm_gemm(
        x.reshape(num_tokens, hc_hidden_size), hc_fn, dot_mix, sqrsum, n_splits
    )
    if n_splits == 1:
        dot_mix = dot_mix.squeeze(0)
        sqrsum = sqrsum.squeeze(0)

    post, comb, layer_input = mhc_pre_big_fuse(
        dot_mix,
        sqrsum,
        x,
        hc_scale,
        hc_base,
        hc_hidden_size,
        rms_eps=rms_eps,
        mhc_pre_eps=hc_eps,
        mhc_sinkhorn_eps=hc_eps,
        mhc_post_mult_value=MHC_POST_MULT_VALUE,
        sinkhorn_repeat=sinkhorn_iters,
        num_splits=n_splits,
    )
    return layer_input, post.squeeze(-1), comb


_use_aiter = use_aiter()
_is_gfx95_supported = is_gfx95_supported()
_is_gfx942_supported = is_gfx942_supported()
_is_gfx1250_supported = is_gfx1250_supported()
_is_sm70 = _is_cuda and get_platform().is_sm70


if _use_aiter:
    if _is_gfx95_supported or _is_gfx1250_supported:
        from aiter.ops.triton.fused_fp8_quant import fused_rms_fp8_group_quant


def _wo_a_aiter_gemm_eligible(use_aiter: bool, is_hip: bool, is_gfx95: bool) -> bool:
    """Static eligibility for the aiter ``wo_a`` reroute.

    Folds the global ``SGLANG_USE_AITER`` switch and the HIP/gfx95 platform
    gates into one predicate. Evaluated once at import (see
    ``_wo_a_aiter_batched_gemm_enabled``) so none of it runs on the per-token
    decode critical path.
    """
    return bool(use_aiter and is_hip and is_gfx95)


# Resolve eligibility and import the aiter kernel ONCE at module import: the
# decode ``wo_a`` matmul runs per layer/token on the critical path, so it must
# not pay a function-local import on every call. If the path is eligible but
# the kernel import fails, disable it here and fall back to the einsum for the
# process (logged once) instead of retrying every step.
_wo_a_aiter_batched_gemm_enabled = _wo_a_aiter_gemm_eligible(
    _use_aiter,
    _is_hip,
    _is_gfx95_supported,
)
_wo_a_batched_gemm_bf16 = None
if _wo_a_aiter_batched_gemm_enabled:
    try:
        from aiter.ops.triton.gemm.batched.batched_gemm_bf16 import (
            batched_gemm_bf16 as _wo_a_batched_gemm_bf16,
        )
    except Exception as err:  # pragma: no cover - env-dependent
        _wo_a_aiter_batched_gemm_enabled = False
        logger.warning(
            "aiter wo_a batched_gemm_bf16 import failed; using einsum for wo_a "
            "for the rest of this process: %s",
            err,
        )

# Flipped once if the (already-imported) aiter kernel raises at runtime, so a
# per-call kernel failure falls back to the einsum for the rest of the process
# instead of re-raising (and re-logging) on every layer/token.
_wo_a_aiter_batched_gemm_disabled = False

# ROCm fp8 wo_a. The CUDA fp8 path below is built on DeepGEMM's fp8_einsum, so
# gfx950 runs the equivalent aiter e8m0 block-scale batched GEMM instead. Both
# the kernel availability and the weight-scale converter resolve once at import;
# ``None`` here means the platform keeps the bf16 absorb GEMM.
_wo_a_fp8_mxscale = None
_wo_a_fp8_mxscale_fused_invrope = None
_wo_a_fp8_mxscale_prequant = None
_wo_a_weight_scale_to_e8m0 = None
_hip = None
if _is_hip:
    from sglang.srt.models.deepseek_common.amd import deepseek_v4_hip as _hip
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8 import (
        apply_wo_a_fp8_mxscale,
        apply_wo_a_fp8_mxscale_fused_invrope,
        apply_wo_a_fp8_mxscale_prequant,
        is_wo_a_fp8_fused_invrope_supported,
        is_wo_a_fp8_mxscale_supported,
        wo_a_weight_scale_to_e8m0,
    )

    if is_wo_a_fp8_mxscale_supported():
        _wo_a_fp8_mxscale = apply_wo_a_fp8_mxscale
        _wo_a_weight_scale_to_e8m0 = wo_a_weight_scale_to_e8m0
        # Fused inverse-RoPE + quant front end, bound when both the flatmm and
        # the fused aiter op are available.
        if is_wo_a_fp8_fused_invrope_supported():
            _wo_a_fp8_mxscale_fused_invrope = apply_wo_a_fp8_mxscale_fused_invrope
        _wo_a_fp8_mxscale_prequant = apply_wo_a_fp8_mxscale_prequant


@functools.lru_cache(maxsize=1)
def _fused_wo_a_arch_supported() -> bool:
    return _is_cuda and torch.cuda.get_device_capability()[0] == 10


def _apply_wo_a_bf16_matmul(
    o: torch.Tensor, wo_a: torch.Tensor, is_decode: bool
) -> torch.Tensor:
    """wo_a (attn output -> o_proj low-rank) bf16 batched matmul.

    ``o`` is ``[T, G, D]`` (tokens, groups, head_dim) and ``wo_a`` is
    ``[G, R, D]`` (groups, o_lora_rank, head_dim); the result is ``[T, G, R]``.

    Dispatch contract: on the decode path, when the reroute is enabled
    (``_wo_a_aiter_batched_gemm_enabled``, computed once at import) and has not
    been disabled by a prior runtime failure, call the pre-imported aiter
    ``batched_gemm_bf16`` (``Y[i] = X[i] @ W[i]^T``). Otherwise -- prefill, any
    gate off, or after a failure -- use the numerically-equivalent
    ``torch.einsum("tgd,grd->tgr", ...)``. The first runtime kernel failure
    disables the reroute for the process (logged once).
    """
    global _wo_a_aiter_batched_gemm_disabled
    if (
        is_decode
        and _wo_a_aiter_batched_gemm_enabled
        and not _wo_a_aiter_batched_gemm_disabled
    ):
        try:
            # aiter batched_gemm_bf16: XQ[B,M,K] @ WQ[B,N,K]^T -> [B,M,N].
            # Here batch = group G: XQ = o.transpose(0,1) [G,T,D], WQ = wo_a
            # [G,R,D] -> [G,T,R] -> transpose back to [T,G,R].
            xq = o.transpose(0, 1).contiguous()
            y = _wo_a_batched_gemm_bf16(xq, wo_a, dtype=torch.bfloat16)
            return y.transpose(0, 1).contiguous()
        except Exception as err:
            _wo_a_aiter_batched_gemm_disabled = True
            logger.warning(
                "aiter wo_a batched_gemm_bf16 failed; disabling the reroute and "
                "falling back to einsum for the rest of this process: %s",
                err,
            )
    if o.dtype != wo_a.dtype:
        wo_a = wo_a.to(dtype=o.dtype)
    # Pad T so EXTEND T=25 and TARGET_VERIFY T=6 share one cuBLAS tile.
    t = int(o.shape[0])
    mp = (t + 31) // 32 * 32
    if mp != t:
        o = torch.cat([o, o.new_zeros((mp - t,) + o.shape[1:])], dim=0)
    out = torch.einsum("tgd,grd->tgr", o, wo_a)
    return out[:t] if mp != t else out


def _wo_a_dequant_dtype() -> torch.dtype:
    """Hopper convert.py emits bf16; SM70 / ``--dtype float16`` must match acts."""
    dt = torch.get_default_dtype()
    return dt if dt in (torch.float16, torch.bfloat16) else torch.bfloat16


def _fused_rmsnorm_fp8_quant(hidden_states, weight, eps, e8m0: bool = False):
    if e8m0:
        # Consumers run the e8m0 mxscale GEMM (SGLANG_DSV4_DENSE_MXSCALE).
        from sglang.kernels.ops.layernorm.rmsnorm_fp8_e8m0 import (
            rmsnorm_fp8_e8m0_quant,
        )

        return rmsnorm_fp8_e8m0_quant(hidden_states, weight, eps)
    x_quant, x_bf16, _, _ = fused_rms_fp8_group_quant(
        hidden_states,
        weight,
        eps,
        inp2=None,
        inp2_weight=None,
        inp2_epsilon=None,
        group_size=128,
        dtype_quant=torch.float8_e4m3fn,
        res1=None,
        output_unquantized_inp1=True,
        transpose_scale=_use_aiter_bpreshuffle_gfx95,
    )
    if _use_aiter_bpreshuffle_gfx95:
        x_quant = (
            x_quant[0],
            view_aiter_fused_rms_transposed_fp8_scale(x_quant[1]),
        )
    return x_quant, x_bf16


def _sm70_dsv41_mhc_shapes_ok(
    x: torch.Tensor, hc_fn: torch.Tensor, hc_mult: int
) -> bool:
    """DSV4.1-Flash mHC geometry on SM70 (hidden 5120, hc_mult=4). Not Qwen HC."""
    if not (x.is_cuda and get_platform().is_sm70):
        return False
    from sglang.kernels.ops.elementwise.sm70_dsv41_hc_mix import dsv41_mhc_shapes_match

    return dsv41_mhc_shapes_match(x, hc_fn, hc_mult)


def make_hc_mixing_params(
    hc_mult: int, hidden_size: int
) -> Tuple[
    nn.Parameter, nn.Parameter, nn.Parameter, nn.Parameter, nn.Parameter, nn.Parameter
]:
    mix_hc = (2 + hc_mult) * hc_mult
    hc_dim = hc_mult * hidden_size
    return (
        nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32)),
        nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32)),
        nn.Parameter(torch.empty(mix_hc, dtype=torch.float32)),
        nn.Parameter(torch.empty(mix_hc, dtype=torch.float32)),
        nn.Parameter(torch.empty(3, dtype=torch.float32)),
        nn.Parameter(torch.empty(3, dtype=torch.float32)),
    )


def make_hc_head_params(
    hc_mult: int, hidden_size: int
) -> Tuple[nn.Parameter, nn.Parameter, nn.Parameter]:
    hc_dim = hc_mult * hidden_size
    return (
        nn.Parameter(torch.empty(hc_mult, hc_dim, dtype=torch.float32)),
        nn.Parameter(torch.empty(hc_mult, dtype=torch.float32)),
        nn.Parameter(torch.empty(1, dtype=torch.float32)),
    )


def hc_head_torch(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    norm_eps: float,
    hc_eps: float,
) -> torch.Tensor:
    shape, dtype = x.size(), x.dtype
    x = x.flatten(-2).float()
    rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + norm_eps)
    mixes = F.linear(x, hc_fn) * rsqrt
    pre = torch.sigmoid(mixes * hc_scale + hc_base) + hc_eps
    y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=-2)
    return y.to(dtype)


_FREQS_CIS_TO_COS_SIN: dict[
    Tuple[int, torch.dtype, torch.device], Tuple[torch.Tensor, torch.Tensor]
] = {}


def _freqs_cis_to_cos_sin(
    freqs_cis: torch.Tensor, dtype: torch.dtype, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Derive (cos, sin) bf16 contiguous tables from a complex64 `freqs_cis`,
    cached by `(id(freqs_cis), dtype, device)` so that all layers sharing the
    same `freqs_cis` (via `precompute_freqs_cis`'s lru_cache) reuse one pair."""
    key = (id(freqs_cis), dtype, device)
    cached = _FREQS_CIS_TO_COS_SIN.get(key)
    if cached is not None:
        return cached
    fr = torch.view_as_real(freqs_cis)
    cos = fr[..., 0].to(device=device, dtype=dtype).contiguous()
    sin = fr[..., 1].to(device=device, dtype=dtype).contiguous()
    _FREQS_CIS_TO_COS_SIN[key] = (cos, sin)
    return cos, sin


def _fp8_wo_a_einsum(
    o_fp8: torch.Tensor,
    o_s: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    recipe: Tuple[int, int, int],
    out: Optional[torch.Tensor | Tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """``out`` is a bf16 tensor or an (fp8, DeepGEMM-packed scale) pair."""
    import deep_gemm

    if out is None:
        groups, rank = weight.shape[:2]
        out = torch.empty(
            o_fp8.shape[0], groups, rank, device=o_fp8.device, dtype=torch.bfloat16
        )
    deep_gemm.fp8_einsum(
        "bhr,hdr->bhd", (o_fp8, o_s), (weight, weight_scale), out, recipe=recipe
    )
    return out


def _apply_gguf_grouped_wo_a(
    o: torch.Tensor,
    qweight: torch.Tensor,
    qweight_type: int,
    o_lora_rank: int,
    matmul_fn: Optional[Callable] = None,
) -> torch.Tensor:
    if matmul_fn is None:
        from sglang.srt.layers.quantization.gguf import fused_mul_mat_gguf

        matmul_fn = fused_mul_mat_gguf

    group_outputs = []
    for group_id in range(o.shape[1]):
        start = group_id * o_lora_rank
        group_outputs.append(
            matmul_fn(
                o[:, group_id, :].contiguous(),
                qweight[start : start + o_lora_rank],
                qweight_type,
            )
        )
    return torch.stack(group_outputs, dim=1)


def _materialize_cp_unified_fp8_kv(
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    forward_batch: ForwardBatch,
    stream: Optional[Any],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather a two-pool unified-KV pair in global logical-token order.

    E8M0 scales live inline in the noPE bytes, so both halves travel as one raw
    byte row and the CP permutation cannot separate scales, noPE and RoPE.
    """
    nope_bytes = k_nope.view(torch.uint8)
    rope_bytes = k_rope.view(torch.uint8)
    packed = torch.cat((nope_bytes, rope_bytes), dim=-1)
    packed = cp_materialize_global_token_order(packed, forward_batch, stream)
    nope, rope = packed.split((nope_bytes.shape[-1], rope_bytes.shape[-1]), dim=-1)
    return nope.contiguous().view(k_nope.dtype), rope.contiguous().view(k_rope.dtype)


if TYPE_CHECKING:
    from sglang.srt.layers.attention.deepseek_v4_backend import (
        DeepseekV4AttnBackend,
    )
    from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import (
        DeepseekV4HipRadixBackend,
    )
    from sglang.srt.layers.quantization import QuantizationConfig
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


@register_custom_op(mutates_args=["output"])
@register_split_op()
def deepseek_v4_attention_with_output(
    query: torch.Tensor,
    key_value: torch.Tensor,
    output: torch.Tensor,
    layer_id: int,
    compress_ratio: int,
    attn_sink: torch.Tensor,
    save_kv_cache: bool,
) -> None:
    context = get_tc_piecewise_forward_context()
    forward_batch = context.forward_batch
    attention_layers = context.attention_layers
    attention_layer = attention_layers[layer_id]
    real_num_tokens = forward_batch.global_num_token_non_padded_cpu

    if real_num_tokens == 0:
        output.zero_()
        return

    query = query[:real_num_tokens]
    key_value = key_value[:real_num_tokens]

    original_out_cache_loc = forward_batch.out_cache_loc
    forward_batch.out_cache_loc = original_out_cache_loc[:real_num_tokens]

    attn_backend = get_attn_backend()
    try:
        ret = attn_backend.forward(
            q=query,
            k=key_value,
            v=key_value,
            layer=attention_layer,
            forward_batch=forward_batch,
            compress_ratio=compress_ratio,
            attn_sink=attn_sink,
            save_kv_cache=save_kv_cache,
        )
    finally:
        forward_batch.out_cache_loc = original_out_cache_loc

    assert output[:real_num_tokens].numel() == ret.numel(), (
        f"Output tensor element mismatch: {output[:real_num_tokens].numel()} != {ret.numel()}"
    )

    output[:real_num_tokens].view(ret.shape).copy_(ret)
    output[real_num_tokens:].zero_()
    return


bcg_deepseek_v4_attention_with_output = eager_on_graph(True)(
    deepseek_v4_attention_with_output
)


def deepseek_v4_mega_attention_with_output(layer, query, output, attn_sink) -> None:
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    real_num_tokens = forward_batch.global_num_token_non_padded_cpu
    if real_num_tokens:
        layer._mega_core(
            query[:real_num_tokens],
            attn_sink,
            forward_batch,
            get_attn_backend(),
            out=output[:real_num_tokens],
        )
    output[real_num_tokens:].zero_()


bcg_deepseek_v4_mega_attention_with_output = eager_on_graph(True)(
    deepseek_v4_mega_attention_with_output
)


def deepseek_v4_mega_attention_with_mxfp8_output(
    layer, query, data, scale, attn_sink
) -> None:
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    real_num_tokens = forward_batch.global_num_token_non_padded_cpu
    if real_num_tokens:
        # DeepGEMM writes packed scales at the TMA-aligned stride of the live rows,
        # while the captured wo_b reads them at the stride of the padded rows.
        # FlashInfer-layout scales of the live rows are a prefix of the padded ones.
        swizzled = scale.dim() == 4
        restride = not swizzled and scale.stride(-1) != ceil_align(real_num_tokens, 4)
        if swizzled:
            live_scale = scale[: -(-real_num_tokens // 128)]
        elif restride:
            live_scale = mhc.empty_deepgemm_mxfp8_scales(
                real_num_tokens, data.shape[1], data.device
            )
        else:
            live_scale = scale[:real_num_tokens]
        layer._mega_core(
            query[:real_num_tokens],
            attn_sink,
            forward_batch,
            get_attn_backend(),
            out=(data[:real_num_tokens], live_scale),
        )
        if restride:
            scale[:real_num_tokens].copy_(live_scale)
    data[real_num_tokens:].zero_()
    zero_deepgemm_mxfp8_scale_rows(scale, real_num_tokens)


bcg_deepseek_v4_mega_attention_with_mxfp8_output = eager_on_graph(True)(
    deepseek_v4_mega_attention_with_mxfp8_output
)


def deepseek_v4_low_ratio_sources(layer, x, q_lora, positions) -> None:
    # The compressor and prefill indexer sync with the host, like the attention.
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    real_num_tokens = forward_batch.global_num_token_non_padded_cpu
    if real_num_tokens == 0:
        return
    get_attn_backend().forward_low_ratio_sources(
        layer=layer,
        x=x[:real_num_tokens],
        q_lora=(
            _hip.live_rows(q_lora, real_num_tokens)
            if _is_hip
            else q_lora[:real_num_tokens]
        ),
        positions=positions[:real_num_tokens],
        forward_batch=forward_batch,
    )


bcg_deepseek_v4_low_ratio_sources = eager_on_graph(deepseek_v4_low_ratio_sources)


def _low_ratio_sources_break(attn_backend, forward_batch) -> bool:
    """Whether the ratio-1/2 sources run as an eager break: inside a breakable graph
    without the in-graph low-ratio path, or in a decoder tail graph."""
    return (
        forward_batch.forward_mode.is_extend()
        and is_in_breakable_cuda_graph()
        and (
            is_cp_active(forward_batch)
            or not getattr(attn_backend, "low_ratio_prefill_graph", False)
            or in_replay_tail_graph()
        )
    )


def deepseek_v4_write_tail_source_kv(layer, x, positions) -> None:
    # Like the sources above: the compressor syncs with the host.
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    real_num_tokens = forward_batch.global_num_token_non_padded_cpu
    get_attn_backend().write_tail_source_kv(
        layer=layer,
        x=x[:real_num_tokens],
        positions=positions[:real_num_tokens],
        forward_batch=forward_batch,
    )


def _write_tail_source_kv_on_capture(layer, x, positions) -> None:
    get_attn_backend().tail_source_kv_layer_id = layer.layer_id


def maybe_prefetch_next_layer_kv(
    forward_batch: ForwardBatch, next_layer_id: int
) -> None:
    """One-layer-ahead KV owner-broadcast under cache layer-split."""
    maybe = getattr(get_token_to_kv_pool(), "maybe_prefetch_next_layer", None)
    if maybe is not None:
        maybe(next_layer_id, forward_batch)


# The captured tail reads this layer id to skip the source layer's compressor,
# so the id is also set while the graph captures.
bcg_deepseek_v4_write_tail_source_kv = eager_on_graph(
    deepseek_v4_write_tail_source_kv,
    on_capture=_write_tail_source_kv_on_capture,
)


def deepseek_v4_engram_hash_ids(
    hasher, input_ids: torch.Tensor, out: torch.Tensor
) -> None:
    # The hasher reads per-request rows, so it cannot run inside the CUDA graph.
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    out.copy_(hasher(input_ids, forward_batch))


bcg_deepseek_v4_engram_hash_ids = eager_on_graph(True)(deepseek_v4_engram_hash_ids)


def dsv41_engram_hash_ids(
    hasher, input_ids: torch.Tensor, forward_batch: ForwardBatch
) -> torch.Tensor:
    # Decode is one Triton launch; mode is host-side ForwardMode (constant
    # under a captured decode graph). Prefill stays eager (no prefill graph).
    return hasher(input_ids, forward_batch)


def dsv41_logits_processor(
    processor,
    input_ids,
    hidden_states,
    lm_head,
    forward_batch,
    aux_hidden_states,
    hidden_states_before_norm,
):
    """LM head / logits prune uses aten::index; keep it off the captured graph."""
    if envs.SGLANG_DSV41_PREFILL_SYNC.get():
        hs_fin = None
        if hidden_states is not None and hidden_states.numel():
            hs_fin = int(torch.isfinite(hidden_states).sum().item())
        logger.info(
            "DSV41 logits enter hs=%s ids=%s mode=%s hs_finite=%s/%s",
            tuple(hidden_states.shape) if hidden_states is not None else None,
            tuple(input_ids.shape) if input_ids is not None else None,
            getattr(getattr(forward_batch, "forward_mode", None), "name", None),
            hs_fin,
            hidden_states.numel() if hidden_states is not None else None,
        )
        torch.cuda.synchronize()
    out = processor(
        input_ids,
        hidden_states,
        lm_head,
        forward_batch,
        aux_hidden_states,
        hidden_states_before_norm=hidden_states_before_norm,
    )
    if envs.SGLANG_DSV41_PREFILL_SYNC.get():
        torch.cuda.synchronize()
        lg = getattr(out, "next_token_logits", None)
        lg_fin = None
        peek = None
        if torch.is_tensor(lg) and lg.numel():
            lg_fin = int(torch.isfinite(lg).sum().item())
            peek = float(lg.reshape(-1)[0].item())
        logger.info(
            "DSV41 logits ok finite=%s/%s peek=%s greedy=%s",
            lg_fin,
            None if not torch.is_tensor(lg) else lg.numel(),
            peek,
            None
            if not torch.is_tensor(getattr(out, "greedy_token_ids", None))
            else tuple(out.greedy_token_ids.shape),
        )
    return out


bcg_dsv41_logits_processor = eager_on_graph(
    dsv41_logits_processor, run_at_capture=True
)


def csa2_low_ratio_sources(layer, x, q_lora, positions, forward_batch) -> None:
    """SM70 CSA2 pack/index. D3 decode has no host sync; captured unless rollback."""
    get_attn_backend().forward_low_ratio_sources(
        layer=layer,
        x=x,
        q_lora=q_lora,
        positions=positions,
        forward_batch=forward_batch,
    )


def csa2_attention_with_output(
    query: torch.Tensor,
    key_value: torch.Tensor,
    layer,
    compress_ratio: int,
    attn_sink: torch.Tensor,
    forward_batch,
    save_kv_cache: bool,
) -> torch.Tensor:
    """SM70 CSA2 attention. Allocate the output here so it is not a captured
    ``new_empty``; wo/RoPE after this break copy into the capture-time buffer.
    """
    ret = get_attn_backend().forward(
        q=query,
        k=key_value,
        v=key_value,
        layer=layer,
        forward_batch=forward_batch,
        compress_ratio=compress_ratio,
        attn_sink=attn_sink,
        save_kv_cache=save_kv_cache,
    )
    if envs.SGLANG_DSV41_PREFILL_SYNC.get():
        lid = getattr(layer, "layer_id", None)
        q_fin = int(torch.isfinite(query).sum().item()) if query.numel() else 0
        r_fin = int(torch.isfinite(ret).sum().item()) if ret.numel() else 0
        logger.info(
            "DSV41 CSA2 L%s q_fin=%s/%s ret_fin=%s/%s",
            lid,
            q_fin,
            query.numel(),
            r_fin,
            ret.numel(),
        )
    return ret.contiguous()


def dsv41_attn_output_proj(layer, o, positions, forward_batch, tp_slice):
    """Inverse RoPE + wo. Captured wo after CSA2 produced NaN at L1 q."""
    return layer._apply_attn_output_proj(o, positions, forward_batch, tp_slice)


def _dsv41_fin(t):
    if t is None or not torch.is_tensor(t) or not t.numel():
        return "na"
    return f"{int(torch.isfinite(t).sum().item())}/{t.numel()}"


def dsv41_decoder_hc_post(layer, hidden_states, residual, post, comb):
    if envs.SGLANG_DSV41_PREFILL_SYNC.get() and getattr(layer, "layer_id", None) in (
        0,
        1,
    ):
        logger.info(
            "DSV41 hc_post L%s enter hs=%s res=%s post=%s comb=%s",
            getattr(layer, "layer_id", None),
            _dsv41_fin(hidden_states),
            _dsv41_fin(residual),
            _dsv41_fin(post),
            _dsv41_fin(comb),
        )
    return layer.hc_post(hidden_states, residual, post, comb)


def dsv41_decoder_hc_pre(
    layer, hidden_states, hc_fn, hc_scale, hc_base, norm, forward_batch
):
    if envs.SGLANG_DSV41_PREFILL_SYNC.get() and getattr(layer, "layer_id", None) in (
        0,
        1,
    ):
        logger.info(
            "DSV41 hc_pre L%s enter hs=%s",
            getattr(layer, "layer_id", None),
            _dsv41_fin(hidden_states),
        )
    return layer.hc_pre(
        hidden_states,
        hc_fn,
        hc_scale,
        hc_base,
        norm=norm,
        forward_batch=forward_batch,
    )


def dsv41_decoder_moe(layer, hidden_states, forward_batch, input_ids, input_ids_global):
    return layer._run_moe_ffn_dp_sync(
        hidden_states,
        forward_batch,
        input_ids=input_ids,
        input_ids_global=input_ids_global,
    )


def dsv41_rms(norm, x, tag=""):
    """RMSNorm after hc_pre. `.item()` only under PREFILL_SYNC (off in prod)."""
    out = norm(x)
    if envs.SGLANG_DSV41_PREFILL_SYNC.get() and torch.is_tensor(x) and x.numel():
        xf = int(torch.isfinite(x).sum().item())
        of = int(torch.isfinite(out).sum().item()) if torch.is_tensor(out) and out.numel() else 0
        if xf != x.numel() or of != out.numel():
            logger.info(
                "DSV41 rms %s in=%s/%s out=%s/%s",
                tag,
                xf,
                x.numel(),
                of,
                None if not torch.is_tensor(out) else out.numel(),
            )
    return out


def dsv41_hc_repeat(hidden_states, hc_mult):
    return hidden_states.unsqueeze(1).expand(-1, hc_mult, -1).contiguous()


def dsv41_hc_mix_and_combine(
    layer, hidden_states, hc_fn, hc_scale, hc_base, apply_pre, norm, stats_stream, tag=""
):
    """V4.1 ``forward_hc_pre_from_prev`` mix+RMSNorm."""
    out = layer._hc_mix_and_combine(
        hidden_states,
        hc_fn,
        hc_scale,
        hc_base,
        apply_pre=apply_pre,
        norm=norm,
        stats_stream=stats_stream,
    )
    if envs.SGLANG_DSV41_PREFILL_SYNC.get() and getattr(layer, "layer_id", None) in (
        0,
        1,
    ):
        y = out[0] if isinstance(out, tuple) and out else None
        logger.info(
            "DSV41 mix %s L%s in=%s y=%s",
            tag,
            getattr(layer, "layer_id", None),
            _dsv41_fin(hidden_states),
            _dsv41_fin(y),
        )
    return out


def _dsv41_capture_attn_hc(fn):
    """Capture CSA2 + mHC in the decode graph unless rollback is set."""
    if envs.SGLANG_DSV41_EAGER_CSA2_HC.get():
        return eager_on_graph(fn, run_at_capture=True)
    return fn


def _dsv41_capture_moe(fn):
    """Capture MoE when landing page-in is on, unless rollback."""
    if envs.SGLANG_DSV41_EAGER_MOE_SPILL.get():
        return eager_on_graph(fn, run_at_capture=True)
    if int(envs.SGLANG_DSV41_SPILL_LANDING.get() or 0) <= 0:
        return eager_on_graph(fn, run_at_capture=True)
    return fn


def _dsv41_capture_engram(fn):
    """Capture Engram hash unless rollback is set."""
    if envs.SGLANG_DSV41_EAGER_ENGRAM.get():
        return eager_on_graph(fn, run_at_capture=True)
    return fn


bcg_csa2_low_ratio_sources = _dsv41_capture_attn_hc(csa2_low_ratio_sources)
bcg_csa2_attention_with_output = _dsv41_capture_attn_hc(csa2_attention_with_output)
bcg_dsv41_attn_output_proj = _dsv41_capture_attn_hc(dsv41_attn_output_proj)
bcg_dsv41_decoder_hc_post = _dsv41_capture_attn_hc(dsv41_decoder_hc_post)
bcg_dsv41_decoder_hc_pre = _dsv41_capture_attn_hc(dsv41_decoder_hc_pre)
bcg_dsv41_decoder_moe = _dsv41_capture_moe(dsv41_decoder_moe)
bcg_dsv41_rms = _dsv41_capture_attn_hc(dsv41_rms)
bcg_dsv41_hc_repeat = _dsv41_capture_attn_hc(dsv41_hc_repeat)
bcg_dsv41_hc_mix_and_combine = _dsv41_capture_attn_hc(dsv41_hc_mix_and_combine)
bcg_dsv41_engram_hash_ids = _dsv41_capture_engram(dsv41_engram_hash_ids)


def _engram_image_token_id(config) -> Optional[int]:
    """The image token Engram hashes as blocked and leaves ungated (V4.1 vision)."""
    if config.model_type == "deepseek_v41" and config.vision_n_layers > 0:
        return config.image_token_id
    return None


def dsv41_decoder_mlp(layer, x, forward_batch, input_ids, input_ids_global):
    # BCG replays this break fn from its own segment loop, outside the model's
    # `with_current_layer(i)` context; re-enter it here so the expert
    # distribution recorder (stat mode) sees a layer index instead of None.
    # `Withable` asserts on nesting, so only wrap when no context is active
    # (eager prefill / capture already run inside the layer loop's context).
    rec = get_global_expert_distribution_recorder()
    cur = getattr(rec, "_current_layer_idx", None)
    if cur is None or cur.value is not None:
        ctx = nullcontext()
    else:
        ctx = rec.with_current_layer(layer.layer_id)
    with ctx:
        return layer.mlp(
            x, forward_batch, input_ids=input_ids, input_ids_global=input_ids_global
        )


bcg_dsv41_decoder_mlp = _dsv41_capture_moe(dsv41_decoder_mlp)


def deepseek_v4_enter_late_layer_tail() -> None:
    # Decoder SWA bounded replay under the prefill CUDA graph: swap the attention
    # backend onto the tail metadata of the *live* batch.
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    get_attn_backend().prefill_graph_enter_late_layer_tail(forward_batch)


def deepseek_v4_exit_late_layer_tail() -> None:
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    get_attn_backend().prefill_graph_exit_late_layer_tail(forward_batch)


# The captured tail segments read the metadata these swap in, so they also run
# while the graph captures.
bcg_deepseek_v4_enter_late_layer_tail = eager_on_graph(
    deepseek_v4_enter_late_layer_tail,
    on_capture=deepseek_v4_enter_late_layer_tail,
)
bcg_deepseek_v4_exit_late_layer_tail = eager_on_graph(
    deepseek_v4_exit_late_layer_tail,
    on_capture=deepseek_v4_exit_late_layer_tail,
)


class MqaAttentionBase(nn.Module):
    # Class-level defaults for subclasses that read them without running __init__.
    wo_a_fp8: bool = False
    wo_a_fp8_block128: bool = False
    use_mega_attention: bool = False
    # ROCm q_norm state, read by _normalize_q_lora through _hip.q_norm_for_wq_b.
    # __init__ resolves it from the quant config on HIP.
    fused_rmsnorm_fake_quant: bool = False

    def __init__(
        self,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        *,
        compress_ratio: Optional[int] = None,
        fuse_wqa_wkv: Optional[bool] = None,
        wo_a_fp8: Optional[bool] = None,
        wo_a_keeps_quant_config: Optional[bool] = None,
        wo_b_reduce_results: Optional[bool] = None,
        rope_original_seq_len: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.is_dsv41 = getattr(config, "model_type", None) == "deepseek_v41"
        self.attn_tp_rank: int = get_parallel().attn_tp_rank
        self.attn_tp_size: int = get_parallel().attn_tp_size

        self.layer_id = layer_id
        self.dim = config.hidden_size
        self.hidden_size = config.hidden_size
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_nope_head_dim = config.head_dim - config.qk_rope_head_dim
        self.head_dim = self.qk_rope_head_dim + self.qk_nope_head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.n_heads = config.num_attention_heads
        self.n_local_heads = self.n_heads // self.attn_tp_size
        self.n_groups = config.o_groups
        self.n_local_groups = self.n_groups // self.attn_tp_size
        self.q_lora_rank = config.q_lora_rank
        self.o_lora_rank = config.o_lora_rank
        self.eps = config.rms_norm_eps
        self.softmax_scale = self.head_dim**-0.5

        self.compress_ratio: int = (
            compress_ratio
            if compress_ratio is not None
            else config.compress_ratios[layer_id]
        )
        assert self.compress_ratio in (
            0,
            1,
            2,
            4,
            128,
        ), f"V4 compress_ratio: expected one of (0, 1, 2, 4, 128), got {self.compress_ratio}"
        # V4.1 official CSA2 has no per-head RMSNorm. getattr(..., True) is the
        # V4 default and would silently run fused_q_norm_rope if the field is
        # missing after a V3/V4 config alias.
        is_v41 = getattr(config, "model_type", None) == "deepseek_v41"
        self.q_head_norm = getattr(config, "q_head_norm", not is_v41)
        if is_v41 and self.q_head_norm:
            raise ValueError(
                "DeepSeek-V4.1 q_head_norm must be False (official CSA2 is "
                "q_lora RMSNorm + wq_b + RoPE on the last rope_dim only)"
            )

        assert self.head_dim == config.head_dim
        assert config.num_key_value_heads == 1

        fuse: bool = (
            envs.SGLANG_OPT_FUSE_WQA_WKV.get() if fuse_wqa_wkv is None else fuse_wqa_wkv
        )
        if (
            self.is_dsv41
            and get_lora().enable_lora
            and not get_lora().dsv41_lora_can_fuse_wqa_wkv
        ):
            fuse = False
        fp8: bool = (
            wo_a_fp8_gemm_enabled(quant_config) if wo_a_fp8 is None else wo_a_fp8
        )
        reduce_results: bool = (
            (self.attn_tp_size == get_parallel().tp_size and self.attn_tp_size > 1)
            if wo_b_reduce_results is None
            else wo_b_reduce_results
        )
        # NPU Ascend 950 runs wo_a as a batched MXFP8 GEMM instead of deep_gemm's FP8 one,
        # but it needs the same quantized weights.
        self.use_npu_arch35_mxfp8_wo_a = use_npu_arch35_mxfp8_wo_a(
            quant_config, wo_a_keeps_quant_config
        )
        quantize_wo_a = fp8 or self.use_npu_arch35_mxfp8_wo_a
        if wo_a_keeps_quant_config is None:
            keep_source_quant = (
                quant_config is not None and quant_config.get_name() == "expert_pack"
            )
            wo_a_quant_config: Optional[QuantizationConfig] = (
                quant_config if quantize_wo_a or keep_source_quant else None
            )
        elif wo_a_keeps_quant_config:
            wo_a_quant_config = quant_config
        else:
            wo_a_quant_config = None

        self.fuse_wqa_wkv = fuse
        self.wo_a_fp8 = fp8

        self.attn_sink = nn.Parameter(torch.empty(self.n_heads, dtype=torch.float32))
        self._attn_sink_local: Optional[torch.Tensor] = None
        if fuse:
            self.wqkv_a = ReplicatedLinear(
                self.hidden_size,
                self.q_lora_rank + self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("wqkv_a", prefix),
            )
        else:
            self.wq_a = ReplicatedLinear(
                self.hidden_size,
                self.q_lora_rank,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("wq_a", prefix),
            )
            self.wkv = ReplicatedLinear(
                self.hidden_size,
                self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("wkv", prefix),
            )
        self.q_norm = RMSNorm(self.q_lora_rank, eps=self.eps)
        self.wq_b = ColumnParallelLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wq_b", prefix),
            parallel_group="attn_tp",
        )
        self.kv_norm = RMSNorm(self.head_dim, eps=self.eps)
        self.wo_a = ColumnParallelLinear(
            self.n_heads * self.head_dim // self.n_groups,
            self.n_groups * self.o_lora_rank,
            bias=False,
            quant_config=wo_a_quant_config,
            prefix=add_prefix("wo_a", prefix),
            parallel_group="attn_tp",
            **({} if quantize_wo_a else {"params_dtype": _wo_a_dequant_dtype()}),
        )
        if quantize_wo_a:
            assert hasattr(self.wo_a, "weight_scale_inv"), (
                "FP8 quant_config must create weight_scale_inv"
            )
        if self.use_npu_arch35_mxfp8_wo_a:
            # Read by the NPU Ascend 950 MXFP8 weight processor to batch the
            # weight/scale per attention group for npu_transpose_quant_batchmatmul.
            self.wo_a._dsv4_npu_arch35_mxfp8_wo_a = True
            self.wo_a._dsv4_num_groups = self.n_local_groups
            self.wo_a._dsv4_o_lora_rank = self.o_lora_rank
        elif fp8:
            from sglang.srt.layers import deep_gemm_wrapper

            self.wo_a.weight_scale_inv.format_ue8m0 = (
                deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
            )
            # wo_a is quantized but never *applied* through its quant method:
            # the absorb GEMM in forward() reads .weight / .weight_scale_inv and
            # runs its own batched kernel (DeepGEMM fp8_einsum on CUDA, aiter
            # mxscale BMM on ROCm), both of which start from the plain row-major
            # [G, R, D] weight. Opt out of any backend-private weight layout the
            # linear method would otherwise install for its own GEMM -- on ROCm
            # that is aiter's B-preshuffle, which silently permutes the weight
            # in place (same shape, dtype and strides) and makes this GEMM
            # return noise.
            self.wo_a.skip_aiter_bpreshuffle = True
        self.wo_b = RowParallelLinear(
            self.n_groups * self.o_lora_rank,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            use_dp_attention_reduce=is_dp_attention_enabled(),
            prefix=add_prefix("wo_b", prefix),
            parallel_group="attn_tp",
        )

        from sglang.kernels.ops.attention.dsv4.rope import precompute_freqs_cis

        rope_theta, rope_scaling = get_rope_config(config)
        self.rope_scaling = dict(rope_scaling) if rope_scaling else None
        scaling = self.rope_scaling or {}

        # RoPE is selected at layer granularity in the reference model. Pure
        # SWA layers use the main unscaled RoPE, while C4/C128 layers use the
        # compressed YaRN RoPE for Q, their SWA branch, and compressed KV.
        self.rope_base = (
            config.compress_rope_theta if self.compress_ratio else rope_theta
        )
        original_seq_len: int = (
            rope_original_seq_len
            if rope_original_seq_len is not None
            else (
                scaling["original_max_position_embeddings"]
                if self.compress_ratio
                else 0
            )
        )
        self.rope_kwargs = dict(
            dim=self.qk_rope_head_dim,
            seqlen=config.max_position_embeddings,
            original_seq_len=original_seq_len,
            base=self.rope_base,
            factor=scaling.get("factor", 1.0),
            beta_fast=scaling.get("beta_fast", 32),
            beta_slow=scaling.get("beta_slow", 1),
        )
        freqs_cis = precompute_freqs_cis(**self.rope_kwargs)
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)
        self.freqs_cis: torch.Tensor

        # _normalize_q_lora is this base's and on HIP reads the state init_mqa_layer
        # resolves, so every subclass needs it, DSparkAttention included. It runs last
        # because init_mqa_layer derives wo_a_fp8_block128 from self.wo_a_fp8 and
        # self.wo_a.weight: called before those exist it would silently read the class
        # default False and drop the fused WO-A output of unified-KV decode on gfx950.
        if _is_hip:
            _hip.init_mqa_layer(self, quant_config)

    def _kernel_num_heads(self, num_tokens: int) -> int:
        # SM70 CSA2 is a native per-rank-head oracle (8 heads at TP8). Hopper
        # FlashMLA pads to 64 with new_empty; those leftover heads saturate
        # fp16 and were what the CSA2 Q probes reported as a "Q blowup".
        if get_platform().is_sm70:
            return self.n_local_heads
        if self.attn_tp_size == 1:
            return self.n_local_heads

        if get_platform().is_sm120:
            # Prefill already accepts the native per-rank query width.
            if num_tokens > SM120_DECODE_MAX_TOKENS:
                return self.n_local_heads

            if envs.SGLANG_SM120_FLASHMLA_BACKEND.get() == "flashinfer":
                from sglang.kernels.ops.attention.flash_mla_sm120 import (
                    flashinfer_dsv4_decode_supports_num_heads,
                )

                if flashinfer_dsv4_decode_supports_num_heads(
                    self.n_local_heads, num_tokens
                ):
                    return self.n_local_heads

        # Other FlashMLA implementations retain their existing padded shape.
        return 64 if self.n_local_heads <= 64 else self.n_heads

    def _zero_padded_q(self, x, kernel_num_heads, attn_backend) -> torch.Tensor:
        # One zeroed buffer per metadata, grown to the most rows it has served; each
        # call takes a row slice. A graph that keeps the metadata keeps the buffer,
        # so the buffer must not grow once a graph has captured it.
        meta = getattr(attn_backend, "forward_metadata", None)
        buf = getattr(meta, "q_pad_buffer", None)
        if (
            buf is None
            or buf.shape[0] < x.shape[0]
            or buf.shape[1:] != (kernel_num_heads, self.head_dim)
            or buf.dtype != x.dtype
        ):
            assert not getattr(meta, "q_pad_captured", False), (
                "the padded query buffer grew after a CUDA graph captured it"
            )
            buf = x.new_zeros(x.shape[0], kernel_num_heads, self.head_dim)
            if meta is not None:
                try:
                    meta.q_pad_buffer = buf
                except (AttributeError, TypeError):
                    pass
        if meta is not None and torch.cuda.is_current_stream_capturing():
            try:
                meta.q_pad_captured = True
            except (AttributeError, TypeError):
                pass
        return buf[: x.shape[0]]

    def _wo_a_quant_freqs(
        self, forward_batch: ForwardBatch, q_rope: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """Rope table when the fp8 unified_kv decode (aiter FlyDSL) should also
        do the inverse RoPE and the wo_a mxfp8 quant; else None."""
        mode = forward_batch.forward_mode
        if q_rope is None or not (mode.is_decode() or mode.is_target_verify()):
            return None
        if not hasattr(self, "_wo_a_freqs"):
            from sglang.kernels.ops.attention.dsv4.unified_kv_kernels import runtime

            fused = (
                _wo_a_fp8_mxscale_prequant is not None
                and self.wo_a_fp8_block128
                and runtime.flydsl_decode_supported(q_rope.shape[1])
            )
            self._wo_a_freqs = (
                torch.view_as_real(self.freqs_cis).flatten(1) if fused else None
            )
        return self._wo_a_freqs

    def _local_attn_sink(self, kernel_num_heads: Optional[int] = None) -> torch.Tensor:
        if self.attn_tp_size == 1:
            return self.attn_sink

        rank = self.attn_tp_rank
        num_heads = self.n_local_heads
        padded_num_heads = 64 if num_heads <= 64 else self.n_heads
        if kernel_num_heads is None:
            # Preserve the legacy contract for subclasses such as DSpark that
            # always pad their attention query independently of this helper.
            kernel_num_heads = padded_num_heads
        assert kernel_num_heads >= num_heads

        # Keep one fallback-width allocation and return a view matching Q.
        # Prefill and decode can alternate, and CUDA graphs can retain the
        # view, so replacing this tensor when the path changes would
        # both reallocate every transition and risk invalidating a captured
        # pointer.
        sink_num_heads = max(kernel_num_heads, padded_num_heads)
        if self._attn_sink_local is None:
            sink = self.attn_sink.new_zeros(sink_num_heads)
            self._attn_sink_local_slice = slice(
                rank * num_heads, (rank + 1) * num_heads
            )
            sink[:num_heads] = self.attn_sink[self._attn_sink_local_slice]
            self._attn_sink_local = sink
        return self._attn_sink_local[:kernel_num_heads]

    def refresh_attn_sink_cache(self) -> None:
        if self._attn_sink_local is None:
            return
        src = self.attn_sink.data[self._attn_sink_local_slice]
        self._attn_sink_local[: src.numel()].copy_(src)

    def _q_lora_quant_e8m0(self, with_indexer: bool) -> bool:
        """Whether the fused q_norm quant feeds wq_b (and the indexer's wq_b, which
        reuses it) with ue8m0 scales: only when each consumer runs the e8m0 mxscale
        GEMM. Resolved on first use, after the weights are processed."""
        key = "_q_lora_e8m0_idx" if with_indexer else "_q_lora_e8m0"
        cached = self.__dict__.get(key)
        if cached is None:
            from sglang.srt.layers.quantization.fp8_utils import dense_mxscale_ready

            indexer = getattr(self, "indexer", None) if with_indexer else None
            cached = dense_mxscale_ready(
                self.wq_b, getattr(indexer, "wq_b", None) if indexer else None
            )
            self.__dict__[key] = cached
        return cached

    def _normalize_q_lora(
        self, q: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor | Mxfp8SwizzledInput]:
        # The indexer needs the BF16 normalized row; wq_b needs the quantized one.
        if _is_hip:
            return _hip.q_norm_for_wq_b(self, q)
        # A LoRA wrapper needs the BF16 input and quantizes inside its base layer.
        method = getattr(self.wq_b, "quant_method", None)
        if (
            _is_cuda
            and self.is_dsv41
            and get_platform().is_blackwell
            and q.dtype == self.q_norm.weight.dtype == torch.bfloat16
            and q.ndim == 2
            and q.shape[0] > 0
            and q.shape[1] == 1280
            and q.stride(1) == 1
            and getattr(method, "mxfp8_dense_backend", None)
            == Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL
            and (
                getattr(method, "use_mxfp8", False)
                or getattr(self.wq_b, "block_fp8_mxfp8_ready", False)
            )
        ):
            from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
            from sglang.srt.runtime_context import get_exec

            if not (
                is_batch_invariant_mode_enabled()
                or get_exec().deterministic.enable_deterministic_inference
            ):
                from sglang.kernels.ops.layernorm.rmsnorm_mxfp8 import rmsnorm_mxfp8

                y, quant, scale = rmsnorm_mxfp8(
                    q, self.q_norm.weight, self.q_norm.variance_epsilon
                )
                return y, Mxfp8SwizzledInput(quant, scale)
        q = self.q_norm(q)
        return q, q

    @contextmanager
    def maybe_use_decode_attn_tp(self, forward_batch: ForwardBatch):
        ctx = get_cp_decode_attn_tp_ctx()
        if not ctx.is_enabled:
            yield
            return
        attn = self.attn_mqa if isinstance(self, MQALayer) else self.attn
        with ctx.maybe_use_decode_attn_tp(
            forward_batch,
            [self.wq_b, self.wo_a, self.wo_b],
            radix_attn=attn,
        ):
            if ctx.use_decode_attn_tp:
                orig = (
                    self.n_local_heads,
                    self.n_local_groups,
                    self.attn_tp_rank,
                    self.attn_tp_size,
                )
                decode_tp_size = ctx.decode_tp_size
                self.n_local_heads = self.n_heads // decode_tp_size
                self.n_local_groups = self.n_groups // decode_tp_size
                self.attn_tp_rank = ctx.decode_tp_rank
                self.attn_tp_size = decode_tp_size
                try:
                    yield
                finally:
                    (
                        self.n_local_heads,
                        self.n_local_groups,
                        self.attn_tp_rank,
                        self.attn_tp_size,
                    ) = orig
            else:
                yield

    # Cached per instance, as `accepts_mxfp8_swizzled_input` caches: the mode
    # and its opt-out are read at the first forward and frozen after.
    @functools.cached_property
    def use_flashinfer_mxfp8_wo_b(self) -> bool:
        """Whether wo_b consumes FlashInfer-swizzled MXFP8, so wo_a can fuse the
        quantization into its epilogue. Not known until wo_b's weights load."""
        # Test harnesses stand non-module objects in for wo_b, so the fetch must
        # tolerate a missing quant_method (isinstance(None, ...) is False).
        quant_method = getattr(self.wo_b, "quant_method", None)
        # Fp8LinearMethod sets `block_fp8_mxfp8_ready` on the layer while its
        # weights load, only under the method's `block_fp8_as_mxfp8` gate.
        ok = (
            isinstance(quant_method, Fp8LinearMethod)
            and quant_method.mxfp8_dense_backend
            == Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL
            and (
                quant_method.use_mxfp8
                or (quant_method.block_fp8_as_mxfp8 and self.wo_b.block_fp8_mxfp8_ready)
            )
        )
        # The deterministic mode quantizes in wo_b (FlashInfer's batch-invariant
        # kernel), not in wo_a's epilogue. Only a FlashInfer MXFP8 wo_b has
        # `weight`; other quant methods (GGUF) are decided above.
        return ok and not use_flashinfer_bi_quantizers(self.wo_b.weight.device)


class MQALayer(MqaAttentionBase):
    is_dsv41: bool = False

    def __init__(
        self,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_streams: Optional[List[torch.cuda.Stream]] = None,
        compress_ratio_override: Optional[int] = None,
    ) -> None:
        super().__init__(
            config,
            layer_id,
            quant_config,
            prefix,
            compress_ratio=compress_ratio_override,
        )

        active_rope_scaling = None
        if self.compress_ratio in (4, 128):
            active_rope_scaling = dict(self.rope_scaling or {})
            active_rope_scaling["rope_type"] = "deepseek_yarn"
        self.rotary_emb = get_rope_wrapper(
            head_size=self.rope_head_dim,
            rotary_dim=self.rope_head_dim,
            max_position=config.max_position_embeddings,
            base=self.rope_base,
            rope_scaling=active_rope_scaling,
            is_neox_style=False,
            device=get_device().device,
        )

        if _is_npu:
            rope = Dsv4NpuRoPE.for_freqs(
                self.freqs_cis, getattr(self, "rotary_emb", None)
            )
            # fp32 tables feed the compressor gather; bf16 tables make the
            # activation-dtype gathers cast-free. Bit-identical values:
            # rounding the table once equals rounding each gathered element.
            rope.ensure_tables(torch.float32)
            rope.ensure_tables(torch.bfloat16)
            # npu_rms_norm has no weight-free overload; the per-head q norm
            # reads this cached ones vector instead of paying a per-call
            # alloc + fill.
            self.register_buffer(
                "q_rms_norm_ones",
                torch.ones(self.head_dim, dtype=torch.bfloat16),
                persistent=False,
            )

        if _is_hip:
            cos_cache = (
                self.freqs_cis.real.to(torch.bfloat16).unsqueeze(-2).unsqueeze(-2)
            )
            sin_cache = (
                self.freqs_cis.imag.to(torch.bfloat16).unsqueeze(-2).unsqueeze(-2)
            )
            self.register_buffer("cos_cache", cos_cache, persistent=False)
            self.register_buffer("sin_cache", sin_cache, persistent=False)

        if alt_streams is not None and (
            (
                # the gfx950 overlap is validated on V4.1 only; DSv4 on ROCm keeps one stream
                (_is_cuda or (_is_gfx95_supported and self.is_dsv41))
                and envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
            )
            or (_is_npu and envs.SGLANG_NPU_USE_MULTI_STREAM.get())
        ):
            self.alt_streams = alt_streams[:3]
            self.alt_streams_indexer = alt_streams[-2:]
        else:
            self.alt_streams = None
            self.alt_streams_indexer = None

        self._multi_stream_bs_limit = 128 if get_platform().is_blackwell else 64

        self.compressor = None
        self.indexer = None
        if self.compress_ratio in (4, 128):
            expert_pack_quant_config = (
                quant_config
                if quant_config is not None and quant_config.get_name() == "expert_pack"
                else None
            )
            self.compressor = Compressor(
                config,
                layer_id=self.layer_id,
                is_in_indexer=False,
                freqs_cis=self.freqs_cis,
                compress_ratio=self.compress_ratio,
                head_dim=self.head_dim,
                rotate=False,
                prefix=add_prefix("compressor", prefix),
                quant_config=expert_pack_quant_config,
                rotary_emb=self.rotary_emb,
            )
            if self.compress_ratio == 4:
                self.indexer = C4Indexer(
                    config,
                    freqs_cis=self.freqs_cis,
                    layer_id=layer_id,
                    quant_config=quant_config,
                    prefix=add_prefix("indexer", prefix),
                    alt_streams=self.alt_streams_indexer,
                    rotary_emb=self.rotary_emb,
                    fp4_cos=(self.cos_cache[:, 0, 0, :] if _is_hip else None),
                    fp4_sin=(self.sin_cache[:, 0, 0, :] if _is_hip else None),
                )
        elif self.compress_ratio in (1, 2):
            # V4.1: only kv_source layers compress and only index_source layers
            # score; the layers in between read both through the attention backend.
            if self.layer_id in getattr(config, "kv_source_layer_ids", ()):
                self.compressor = DeepseekV41Compressor(
                    hidden_size=config.hidden_size,
                    head_dim=self.head_dim,
                    compress_ratio=self.compress_ratio,
                    eps=config.rms_norm_eps,
                )
            if self.layer_id in getattr(config, "index_source_layer_ids", ()):
                self.indexer = DeepseekV41Indexer(
                    config,
                    layer_id=self.layer_id,
                    head_dim=self.head_dim,
                    quant_config=quant_config,
                    prefix=add_prefix("indexer", prefix),
                )

        self.attn_mqa = RadixAttention(
            self.n_local_heads,
            self.head_dim,
            self.softmax_scale,
            num_kv_heads=1,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("attn_mqa", prefix),
        )

        self.use_mega_attention = (
            self.is_dsv41
            and _is_cuda
            and get_exec().kernel.dsv4_attn_backend == "flashmla_mega"
        )
        self.mega_cos_sin_cache = None
        if self.use_mega_attention:
            from sglang.kernels.ops.attention.dsv4.rope import (
                precompute_cos_sin_table,
            )

            self.mega_cos_sin_cache = precompute_cos_sin_table(**self.rope_kwargs)
        self.mega_wo_a = None
        self.mega_wq_b_permuted = False
        if self.use_mega_attention:
            self.wo_b.deepgemm_mxfp8_input = (
                self.n_local_groups * self.o_lora_rank == self.wo_b.weight.shape[-1]
            )
            if self.fuse_wqa_wkv:
                self.wqkv_a.deepgemm_mxfp8_input = True

        self.use_fused_qk_norm_rope = _is_hip and _hip.use_fused_qk_norm_rope(self)
        # KV cache write is always fused into the K kernel
        # (`_compute_kv_to_cache`), so the legacy "overlap store cache" flag
        # has no effect here -- the fused path is on by default.

    def uses_csa2_packed_kv(self) -> bool:
        """Packed SWA/CSA2 rows instead of the Hopper FlashMLA KV cache."""
        if self.compress_ratio in (1, 2):
            return True
        return get_platform().is_sm70 and self.compress_ratio == 0

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        if isinstance(self.indexer, C4Indexer) and hasattr(
            self.indexer.compressor, "fp4_cos"
        ):
            self.indexer.compressor.fp4_cos = self.cos_cache[:, 0, 0, :]
            self.indexer.compressor.fp4_sin = self.sin_cache[:, 0, 0, :]
        return result

    def setup_mega_attention(self) -> None:
        if not self.use_mega_attention:
            return
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
            interleave_output_columns,
            interleave_query_rows,
            quantize_wo_a,
        )

        self.mega_wq_b_permuted = (
            self.n_local_heads in (64, 128) and self._wq_b_uses_flashinfer_mxfp8()
        )
        if self.mega_wq_b_permuted:
            method = self.wq_b.quant_method
            if method.use_mxfp8:
                for param in (self.wq_b.weight, self.wq_b.weight_scale_inv):
                    param.data.copy_(
                        interleave_query_rows(param.data, self.n_local_heads)
                    )
                method._process_mxfp8_linear_weight_scale(self.wq_b)
            else:
                block_n, block_k = method.weight_block_size
                sf = self.wq_b.weight_scale_inv.data.repeat_interleave(
                    block_n // 16, dim=0
                )
                sf = (
                    sf.view(self.n_local_heads, 32, -1)
                    .transpose(0, 1)
                    .reshape(sf.shape)
                )
                self.wq_b.weight.data.copy_(
                    interleave_query_rows(self.wq_b.weight.data, self.n_local_heads)
                )
                self.wq_b.weight_scale_inv.data = sf.contiguous()
                method.weight_block_size = [16, block_k]
        wo_a = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
        self.mega_wo_a = quantize_wo_a(interleave_output_columns(wo_a))

    def accepts_deepgemm_mxfp8_input(self) -> bool:
        return self.fuse_wqa_wkv and self.wqkv_a.deepgemm_mxfp8_input

    def _wq_b_uses_flashinfer_mxfp8(self) -> bool:
        method = self.wq_b.quant_method
        backend = getattr(method, "mxfp8_dense_backend", None)
        return bool(
            (
                getattr(method, "use_mxfp8", False)
                or getattr(method, "block_fp8_as_mxfp8", False)
            )
            and backend is not None
            and (backend.is_flashinfer_cutlass() or backend.is_flashinfer_cutedsl())
        )

    def _forward_mega(
        self,
        q: torch.Tensor,
        kernel_num_heads: int,
        attn_sink: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
    ) -> torch.Tensor:
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import pack_query

        if forward_batch.forward_mode.is_idle():
            return q.new_zeros(q.shape[0], self.n_local_groups, self.o_lora_rank)
        if not self.mega_wq_b_permuted:
            out = attn_backend.packed_query_buffer(
                rows=q.shape[0], padded_heads=kernel_num_heads, dtype=q.dtype
            )
            q = pack_query(q, kernel_num_heads, out=out)
        if forward_batch.forward_mode.is_extend() and is_in_breakable_cuda_graph():
            rows = q.shape[0]
            if self._mega_mxfp8_output(rows):
                y, y_sf = mhc.empty_deepgemm_mxfp8_pair(
                    rows,
                    self.n_local_groups * self.o_lora_rank,
                    q.device,
                    flashinfer=deepgemm_pair_takes_flashinfer(),
                )
                bcg_deepseek_v4_mega_attention_with_mxfp8_output(
                    self, q, y, y_sf, attn_sink
                )
                return deepgemm_mxfp8_linear_input(y, y_sf)
            o = q.new_empty((rows, self.n_local_groups, self.o_lora_rank))
            bcg_deepseek_v4_mega_attention_with_output(self, q, o, attn_sink)
            return o
        return self._mega_core(
            q, attn_sink, forward_batch, attn_backend, allow_mxfp8_output=True
        )

    def _mega_mxfp8_output(self, rows: int) -> bool:
        return self.wo_b.deepgemm_mxfp8_input and mhc.fused_mxfp8_rows(rows)

    def _mega_core(
        self,
        q: torch.Tensor,
        attn_sink: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        allow_mxfp8_output: bool = False,
        out: Optional[torch.Tensor | Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """``out`` is a bf16 tensor or an (fp8, DeepGEMM-packed scale) pair."""
        mhc.run_deferred_attn_stats_fork()
        data, scale = attn_backend.forward(
            q=q,
            k=q,
            v=q,
            layer=self.attn_mqa,
            forward_batch=forward_batch,
            compress_ratio=self.compress_ratio,
            attn_sink=attn_sink,
            save_kv_cache=False,
            cos_sin_cache=self.mega_cos_sin_cache,
        )
        groups = self.n_local_groups
        rows = data.shape[0]
        o_fp8, o_s = data[:, :groups], scale[:, :groups]
        if out is None and allow_mxfp8_output and self._mega_mxfp8_output(rows):
            out = mhc.empty_deepgemm_mxfp8_pair(
                rows,
                groups * self.o_lora_rank,
                data.device,
                flashinfer=deepgemm_pair_takes_flashinfer(),
            )
        if isinstance(out, tuple):
            y, y_sf = out
            _fp8_wo_a_einsum(
                o_fp8,
                o_s,
                *self.mega_wo_a,
                recipe=(1, 1, 32),
                out=(y.view(rows, groups, -1), y_sf),
            )
            return deepgemm_mxfp8_linear_input(y, y_sf)
        return _fp8_wo_a_einsum(o_fp8, o_s, *self.mega_wo_a, recipe=(1, 1, 32), out=out)

    def _get_npu_rope_position_cache(
        self,
        forward_batch: ForwardBatch,
        positions: torch.Tensor,
        dtype: torch.dtype,
        inverse: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # ``rotary_emb`` is shared by layers with the same RoPE configuration and
        # can also be shared by the target and NextN models.  Only the immutable
        # full table is cached on it; position-gathered tensors are memoized per
        # forward (prime_rope_cos_sin / rope_cos_sin), never across forwards --
        # reusing them based on shape alone gives MTP decode the previous step's
        # RoPE values when positions change but batch size does not.
        return rope_cos_sin(
            self.freqs_cis,
            getattr(self, "rotary_emb", None),
            forward_batch,
            positions,
            dtype,
            inverse=inverse,
        )

    def _compute_q_a(
        self,
        x: torch.Tensor,
        qkv_a: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if qkv_a is not None:
            q = qkv_a[..., : self.q_lora_rank]
        elif self.fuse_wqa_wkv:
            qkv_a, _ = self.wqkv_a(x)
            q = qkv_a[..., : self.q_lora_rank]
        else:
            q, _ = self.wq_a(x)
        return self.q_norm(q)

    def _compute_q_b(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        q_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q, _ = self.wq_b(q)
        q = q.view(-1, self.n_local_heads, self.head_dim)
        if self.use_mega_attention:
            return q
        if q_out is None:
            q_out = torch.empty_like(q)
        if not self.q_head_norm and q_out.dtype == torch.float8_e4m3fn:
            fused_q_norm_rope(q, q_out, None, self.freqs_cis, positions)
        elif not self.q_head_norm:
            q_out.copy_(q)
            fused_rope_inplace(
                q_out[..., -self.qk_rope_head_dim :],
                None,
                self.freqs_cis,
                positions=positions,
            )
        else:
            # Fused warp-per-(token, head) rmsnorm-self + RoPE + write to q_out.
            fused_q_norm_rope(q, q_out, self.eps, self.freqs_cis, positions)
        if envs.SGLANG_DEBUG_DSV41_PROBE_STATS.get():
            from sglang.srt.debug.dsv41_probe_stats import record_qb_path

            record_qb_path(
                self.layer_id,
                q,
                q_out,
                q_head_norm=bool(self.q_head_norm),
                rope_dim=int(self.qk_rope_head_dim),
                freqs_cis=self.freqs_cis,
                rope_base=float(self.rope_base),
                positions=positions,
            )
        return q_out

    def _compute_kv_to_cache(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        qkv_a: Optional[torch.Tensor] = None,
        q_rope: Optional[torch.Tensor] = None,
    ) -> None:
        """Fused: rmsnorm + RoPE + write directly to FlashMLA paged cache.

        Replaces the bf16-kv-intermediate path. Used everywhere except the DSA
        prefill-CP case (which needs bf16 kv for the cross-rank all-gather).
        q_rope ([T, H, head_dim]) has its query heads roped by the same launch.
        """
        if envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE.get():
            assert q_rope is None
            # Quantize the nope payload from bf16-rounded values (the fused
            # kernel quantizes from fp32 registers; the bf16 rounding moves
            # values across fp8 bins relative to bf16-sourced consumers).
            kv = self._compute_kv_bf16(x, positions, qkv_a=qkv_a)
            attn_backend.store_cache(
                layer_id=self.layer_id, swa_k=kv, forward_batch=forward_batch
            )
            return
        if qkv_a is not None:
            kv = qkv_a[..., self.q_lora_rank :]
        else:
            kv, _ = self.wkv(x)
        token_to_kv_pool = get_token_to_kv_pool()
        if TYPE_CHECKING:
            assert isinstance(token_to_kv_pool, DeepSeekV4TokenToKVPool)
        token_to_kv_pool.set_swa_key_buffer_radix_fused_norm_rope(
            layer_id=self.layer_id,
            swa_loc=attn_backend.get_swa_out_cache_loc(forward_batch),
            kv=kv,
            kv_weight=self.kv_norm.weight.data,
            eps=self.eps,
            freqs_cis=self.freqs_cis,
            positions=positions,
            # the query RoPE fused into this store is HIP only
            **({} if q_rope is None else {"q": q_rope}),
        )

    def _compute_kv_bf16(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        qkv_a: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Bf16-kv path used by the DSA prefill-CP case (needs all-gather)."""
        if qkv_a is not None:
            kv = qkv_a[..., self.q_lora_rank :]
        else:
            kv, _ = self.wkv(x)
        kv = kv.contiguous()
        fused_norm_rope_inplace(
            kv,
            self.kv_norm.weight.data,
            self.eps,
            self.freqs_cis,
            positions,
        )
        return kv

    def _forward_prepare_multi_stream(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        q_out: Optional[torch.Tensor] = None,
        x_quant=None,
    ) -> torch.Tensor:
        assert self.alt_streams is not None
        assert len(self.alt_streams) >= 3

        current_stream = torch.cuda.current_stream()
        stream_kv = self.alt_streams[0]
        stream_compressor = self.alt_streams[1]
        stream_indexer = self.alt_streams[2]

        stream_kv.wait_stream(current_stream)
        stream_compressor.wait_stream(current_stream)
        stream_indexer.wait_stream(current_stream)

        x_linear = x_quant if x_quant is not None else x
        qkv_a: Optional[torch.Tensor] = None
        qkv_a_ready: Optional[torch.cuda.Event] = None
        if self.fuse_wqa_wkv:
            qkv_a, _ = self.wqkv_a(x_linear)
            qkv_a_ready = current_stream.record_event()

        q_lora = self._compute_q_a(x_linear, qkv_a=qkv_a)
        q_lora_ready = current_stream.record_event()

        if self.indexer is not None:
            with torch.cuda.stream(stream_indexer):
                self.indexer(
                    x=x,
                    q_lora=q_lora,
                    forward_batch=forward_batch,
                    attn_backend=attn_backend,
                    enable_multi_stream=True,
                    q_lora_ready=q_lora_ready,
                )

        with torch.cuda.stream(stream_kv):
            if qkv_a_ready is not None:
                stream_kv.wait_event(qkv_a_ready)
            # Fused norm + rope + cache write -- no bf16 KV intermediate.
            self._compute_kv_to_cache(
                x_linear, positions, forward_batch, attn_backend, qkv_a=qkv_a
            )

        if self.compressor is not None:
            with torch.cuda.stream(stream_compressor):
                attn_backend.forward_core_compressor(
                    x, forward_batch, self.layer_id, self.compressor
                )

        q = self._compute_q_b(q_lora, positions, q_out)
        current_stream.wait_stream(stream_kv)
        current_stream.wait_stream(stream_compressor)
        current_stream.wait_stream(stream_indexer)
        del qkv_a

        return q

    def _forward_prepare_multi_stream_npu(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        q_out: Optional[torch.Tensor] = None,
        x_quant=None,
    ) -> torch.Tensor:
        # NPU multi-stream: KV on stream_kv, Q on stream_q, overlapped with
        # indexer/compressor on current. rope is split; the kv-only call passes
        # kv.unsqueeze(1) as q_rope so the op sees [T,1,1,head_dim] like the
        # fused path.
        assert self.alt_streams is not None
        current_stream = torch.npu.current_stream()
        stream_kv = self.alt_streams[0]
        stream_q = self.alt_streams[1]
        stream_kv.wait_stream(current_stream)
        stream_q.wait_stream(current_stream)

        x_linear = x_quant if x_quant is not None else x
        qkv_a: Optional[torch.Tensor] = None
        qkv_a_ready = None
        if self.fuse_wqa_wkv:
            qkv_a, _ = self.wqkv_a(x_linear)
            qkv_a_ready = current_stream.record_event()
        if qkv_a is not None:
            q_lora = qkv_a[..., : self.q_lora_rank]
        else:
            q_lora, _ = self.wq_a(x_linear)
        q_lora = self.q_norm(q_lora)
        q_lora_ready = current_stream.record_event()

        # KV block on stream_kv.
        with torch.npu.stream(stream_kv):
            if qkv_a_ready is not None:
                stream_kv.wait_event(qkv_a_ready)
            if qkv_a is not None:
                kv = qkv_a[..., self.q_lora_rank :]
            else:
                kv, _ = self.wkv(x)
            kv = self.kv_norm(kv)
            cos4_k, sin4_k = self._get_npu_rope_position_cache(
                forward_batch, positions, kv.dtype, inverse=False
            )
            Dsv4NpuRoPE.apply_rotary_mul_inplace(
                kv.unsqueeze(1),
                None,
                cos4_k,
                sin4_k,
                qk_nope_dim=self.qk_nope_head_dim,
            )
            attn_backend.store_cache(
                layer_id=self.layer_id,
                swa_k=kv,
                forward_batch=forward_batch,
            )

        # Q block on stream_q (needs only q_lora).
        with torch.npu.stream(stream_q):
            stream_q.wait_event(q_lora_ready)
            q, _ = self.wq_b(q_lora)
            q = q.view(-1, self.n_local_heads, self.head_dim)
            q = npu_norm_ops.rms_norm(q, self.q_rms_norm_ones, self.eps)[0]
            cos4_q, sin4_q = self._get_npu_rope_position_cache(
                forward_batch, positions, q.dtype, inverse=False
            )
            Dsv4NpuRoPE.apply_rotary_mul_inplace(
                q,
                None,
                cos4_q,
                sin4_q,
                qk_nope_dim=self.qk_nope_head_dim,
            )
            if q_out is not None:
                q_out.copy_(q)
            q.record_stream(stream_q)

        # Indexer + compressor: serial on current.
        if self.indexer is not None:
            self.indexer(
                x=x,
                q_lora=q_lora,
                forward_batch=forward_batch,
                attn_backend=attn_backend,
            )
        if self.compressor is not None:
            attn_backend.forward_core_compressor(
                x,
                forward_batch,
                self.layer_id,
                self.compressor,
            )

        # Join stream_kv + stream_q before downstream attention.
        current_stream.wait_stream(stream_kv)
        current_stream.wait_stream(stream_q)
        del qkv_a
        return q

    def _forward_prepare_multi_stream_hip(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        q_out: Optional[torch.Tensor] = None,
        x_quant=None,
    ) -> torch.Tensor:
        """ATOM-style ROCm path: overlap compressors, keep Q/KV on main stream."""
        assert self.alt_streams is not None
        assert len(self.alt_streams) >= 1

        current_stream = torch.cuda.current_stream()
        stream_compressor = self.alt_streams[0]
        stream_indexer_compressor = (
            self.alt_streams[1] if len(self.alt_streams) > 1 else None
        )

        if self.compressor is not None:
            stream_compressor.wait_stream(current_stream)
            with torch.cuda.stream(stream_compressor):
                attn_backend.forward_core_compressor(
                    x, forward_batch, self.layer_id, self.compressor
                )

        if self.indexer is not None and stream_indexer_compressor is not None:
            stream_indexer_compressor.wait_stream(current_stream)
            with torch.cuda.stream(stream_indexer_compressor):
                attn_backend.forward_indexer_compressor(
                    x=x,
                    forward_batch=forward_batch,
                    layer_id=self.indexer.layer_id,
                    compressor=self.indexer.compressor,
                )

        x_linear = x_quant if x_quant is not None else x
        if self.fuse_wqa_wkv:
            qkv_a, _ = self.wqkv_a(x_linear)
            q_lora = qkv_a[..., : self.q_lora_rank]
        else:
            q_lora, _ = self.wq_a(x_linear)
            qkv_a = None

        if self.use_fused_qk_norm_rope:
            q_lora_e8m0 = (
                _is_gfx95_supported or _is_gfx1250_supported
            ) and self._q_lora_quant_e8m0(with_indexer=False)
            if (_is_gfx95_supported or _is_gfx1250_supported) and (
                _use_aiter or q_lora_e8m0
            ):
                q_for_wqb, q_lora = _fused_rmsnorm_fp8_quant(
                    q_lora,
                    self.q_norm.weight,
                    self.q_norm.variance_epsilon,
                    e8m0=q_lora_e8m0,
                )
                q, _ = self.wq_b(q_for_wqb)
            else:
                q_lora = self.q_norm(q_lora)
                q, _ = self.wq_b(q_lora)

            kv = (
                qkv_a[..., self.q_lora_rank :]
                if qkv_a is not None
                else self.wkv(x_linear)[0]
            )

            from sglang.kernels.ops.attention.fused_qk_norm_rope_store import (
                fused_qk_norm_rope_swa_store,
            )

            token_to_kv_pool = get_token_to_kv_pool()
            swa_loc = attn_backend.get_swa_out_cache_loc(forward_batch)
            swa_cache = token_to_kv_pool.get_swa_raw_buffer(self.layer_id)
            swa_page_size = token_to_kv_pool.swa_kv_pool.page_size

            q = fused_qk_norm_rope_swa_store(
                q=q,
                kv=kv,
                q_norm_weight=None,
                kv_norm_weight=self.kv_norm.weight,
                q_rms_eps=self.eps,
                kv_rms_eps=self.eps,
                rope_head_dim=self.qk_rope_head_dim,
                cos_cache=self.cos_cache,
                sin_cache=self.sin_cache,
                positions=positions,
                swa_cache=swa_cache,
                swa_loc=swa_loc,
                swa_page_size=swa_page_size,
                q_out=q_out,
                dtype=x.dtype,
            )
        else:
            q_lora, q_for_wqb = self._normalize_q_lora(q_lora)
            q = self._compute_q_b(q_for_wqb, positions, q_out)
            self._compute_kv_to_cache(
                x_linear, positions, forward_batch, attn_backend, qkv_a=qkv_a
            )

        del qkv_a

        if self.indexer is not None:
            current_stream.wait_stream(stream_compressor)
            if stream_indexer_compressor is not None:
                current_stream.wait_stream(stream_indexer_compressor)
            self.indexer(
                x=x,
                q_lora=q_lora,
                forward_batch=forward_batch,
                attn_backend=attn_backend,
                skip_compressor=True,
            )
        elif self.compressor is not None:
            current_stream.wait_stream(stream_compressor)

        return q

    def _forward_prepare(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        q_out: Optional[torch.Tensor] = None,
        x_quant=None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x_linear = x_quant if x_quant is not None else x

        if self.fuse_wqa_wkv:
            qkv_a, _ = self.wqkv_a(x_linear)
            q_lora = qkv_a[..., : self.q_lora_rank]
        else:
            q_lora, _ = self.wq_a(x_linear)
            qkv_a = None

        if self.uses_csa2_packed_kv():
            # SWA / compressed KV / index K were packed in
            # forward_low_ratio_sources. Skip FlashMLA fused store, C4 indexer,
            # and Hopper compressor (DeepGEMM). Inverse RoPE stays after attn.
            if envs.SGLANG_DEBUG_DSV41_PROBE_STATS.get():
                from sglang.srt.debug.dsv41_probe_stats import record

                record(f"L{self.layer_id}.q_lora_raw", q_lora)
            q_lora = self.q_norm(q_lora)
            if envs.SGLANG_DEBUG_DSV41_PROBE_STATS.get():
                from sglang.srt.debug.dsv41_probe_stats import record

                record(f"L{self.layer_id}.q_lora", q_lora)
            q = self._compute_q_b(q_lora, positions, q_out)
            return q, None

        use_cp = is_cp_active(forward_batch)
        kv: Optional[torch.Tensor]

        from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
            is_unified_kv_triton,
        )

        unified = is_unified_kv_triton()
        is_decode = forward_batch.forward_mode.is_decode_or_idle()
        # The kernel is token-indexed (q, kv and positions are all length M), so
        # a verify batch carrying several draft tokens per request is a shape it
        # already handles. Only the cache store differs between decode and
        # verify, and that half is left off below.
        fuse_verify = (
            envs.SGLANG_OPT_FUSED_QK_NORM_ROPE_VERIFY.get()
            and forward_batch.forward_mode.is_target_verify()
        )
        do_fused_qk_norm_rope = (unified and (is_decode or fuse_verify)) or (
            not unified and self.use_fused_qk_norm_rope
        )

        # The indexer's wq_b reuses the fp8 quant of the normed q_lora made here.
        q_lora_quant = None
        if do_fused_qk_norm_rope:
            q_lora_e8m0 = (
                _is_gfx95_supported or _is_gfx1250_supported
            ) and self._q_lora_quant_e8m0(with_indexer=True)
            if (_is_gfx95_supported or _is_gfx1250_supported) and (
                _use_aiter or q_lora_e8m0
            ):
                q_for_wqb, q_lora = _fused_rmsnorm_fp8_quant(
                    q_lora,
                    self.q_norm.weight,
                    self.q_norm.variance_epsilon,
                    e8m0=q_lora_e8m0,
                )
                q, _ = self.wq_b(q_for_wqb)
                q_lora_quant = q_for_wqb
            else:
                q_lora = self.q_norm(q_lora)
                q, _ = self.wq_b(q_lora)

            kv = (
                qkv_a[..., self.q_lora_rank :]
                if qkv_a is not None
                else self.wkv(x_linear)[0]
            )

            token_to_kv_pool = get_token_to_kv_pool()
            if unified and fuse_verify:
                # Target-verify runs through the unified_kv decode path. The
                # backend writes the current chunk's KV into the ring *before*
                # attention (save_kv_cache=True -> store_swa_into_unified ahead
                # of runtime.decode), and per-token causal index streams -- built
                # once per step in the backend metadata -- keep each draft query
                # attending only to positions up to itself. Causal masking among
                # the draft tokens comes from those index streams, not from store
                # timing. So this path skips only the fused kernel's *own* store
                # and returns kv, letting that existing causally-indexed backend
                # store run unchanged; we fuse just the norm+RoPE. swa_loc is not
                # computed -- it only addresses the kernel store this path drops.
                #
                # kv is a strided slice of qkv_a and the ring store requires a
                # contiguous buffer, so materialise it before the kernel norms
                # it in place. The unfused path pays the same copy inside
                # _compute_kv_bf16.
                kv = kv.contiguous()
                swa_cache, swa_loc = None, None
                swa_page_size, bf16_store = 1, True
            elif unified:
                swa_cache = token_to_kv_pool.get_unified_kv(self.layer_id)
                # swa_loc is layer-independent; computed once per forward by the
                # backend and cached on the metadata (read here by every layer).
                swa_loc = attn_backend.get_unified_swa_loc(forward_batch)
                swa_page_size, bf16_store = 1, True
            else:
                swa_cache = token_to_kv_pool.get_swa_raw_buffer(self.layer_id)
                swa_loc = attn_backend.get_swa_out_cache_loc(forward_batch)
                swa_page_size, bf16_store = (
                    token_to_kv_pool.swa_kv_pool.page_size,
                    False,
                )
                if use_cp:
                    # Store globally ordered KV after the CP gather.
                    swa_cache, swa_loc = None, None

            from sglang.kernels.ops.attention.fused_qk_norm_rope_store import (
                fused_qk_norm_rope_swa_store,
            )

            q = fused_qk_norm_rope_swa_store(
                q=q,
                kv=kv,
                q_norm_weight=None,
                kv_norm_weight=self.kv_norm.weight,
                q_rms_eps=self.eps,
                kv_rms_eps=self.eps,
                rope_head_dim=self.qk_rope_head_dim,
                cos_cache=self.cos_cache,
                sin_cache=self.sin_cache,
                positions=positions,
                swa_cache=swa_cache,
                swa_loc=swa_loc,
                swa_page_size=swa_page_size,
                q_out=q_out,
                dtype=x.dtype,
                bf16_store=bf16_store,
            )
            # On the verify path the kernel normed + RoPE'd kv in place and wrote
            # nothing, so hand it back: the caller feeds it to attention as the
            # current chunk (attn_k = kv) and save_kv_cache = kv is not None lets
            # the backend do its normal causally-indexed store into the ring
            # before the decode kernel runs -- exactly as the unfused path did.
            if not unified and use_cp:
                kv = cp_materialize_global_token_order(
                    kv.contiguous(),
                    forward_batch,
                    torch.cuda.current_stream(),
                )
                attn_backend.store_cache(
                    layer_id=self.layer_id,
                    swa_k=kv,
                    forward_batch=forward_batch,
                )
            elif not (unified and fuse_verify):
                kv = None
        elif _is_npu:
            q_lora = self.q_norm(q_lora)
            q, _ = self.wq_b(q_lora)
            q = q.view(-1, self.n_local_heads, self.head_dim)
            # V4 normalizes each query head before RoPE; V4.1 (q_head_norm
            # False) does not -- its only q norm is the q_lora one above.
            if self.q_head_norm:
                q = npu_norm_ops.rms_norm(q, self.q_rms_norm_ones, self.eps)[0]

            if qkv_a is not None:
                kv = qkv_a[..., self.q_lora_rank :]
            else:
                kv, _ = self.wkv(x)
            kv = self.kv_norm(kv)

            cos4, sin4 = self._get_npu_rope_position_cache(
                forward_batch, positions, q.dtype, inverse=False
            )
            Dsv4NpuRoPE.apply_rotary_mul_inplace(
                q,
                kv.unsqueeze(1),
                cos4,
                sin4,
                qk_nope_dim=self.qk_nope_head_dim,
            )
            attn_backend.store_cache(
                layer_id=self.layer_id,
                swa_k=kv,
                forward_batch=forward_batch,
            )
            kv = None
            if q_out is not None:
                q_out.copy_(q)
        else:
            q_lora, q_for_wqb = self._normalize_q_lora(q_lora)
            if _is_hip:
                q, q_lora, fuse_q_rope, self._hip_q_rope_freqs = _hip.compute_q_b(
                    self,
                    q_lora,
                    q_for_wqb,
                    positions,
                    q_out,
                    unified,
                    use_cp,
                    forward_batch,
                )
            else:
                q = self._compute_q_b(q_for_wqb, positions, q_out)
                fuse_q_rope = False
            if unified:
                # unified_kv prefill: keep bf16 kv; the backend writes
                # the ring AFTER attention (2-source path).
                kv = self._compute_kv_bf16(x_linear, positions, qkv_a=qkv_a)
                if use_cp:
                    # 2-source attention reads the whole logical chunk.
                    kv = cp_materialize_global_token_order(
                        kv.contiguous(),
                        forward_batch,
                        torch.cuda.current_stream(),
                    )
            elif use_cp:
                # NSA CP: keep bf16 kv around for the cross-rank all-gather, then
                # write to the FlashMLA cache after gather.
                kv = self._compute_kv_bf16(x_linear, positions, qkv_a=qkv_a)
                kv = cp_materialize_global_token_order(
                    kv.contiguous(),
                    forward_batch,
                    torch.cuda.current_stream(),
                )
                attn_backend.store_cache(
                    layer_id=self.layer_id,
                    swa_k=kv,
                    forward_batch=forward_batch,
                )
            else:
                self._compute_kv_to_cache(
                    x_linear,
                    positions,
                    forward_batch,
                    attn_backend,
                    qkv_a=qkv_a,
                    q_rope=q if fuse_q_rope else None,
                )
                kv = None

        del qkv_a

        if self.indexer is not None:
            self.indexer(
                x=x,
                q_lora=q_lora,
                forward_batch=forward_batch,
                attn_backend=attn_backend,
                q_lora_quant=q_lora_quant,
            )
        if self.compressor is not None:
            attn_backend.forward_core_compressor(
                x,
                forward_batch,
                self.layer_id,
                self.compressor,
            )

        return q, kv

    def _forward_real_rows(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        real_num_tokens: int,
        defer_all_reduce: bool,
    ) -> Union[torch.Tensor, mhc.AttnOutput]:
        # x_quant is laid out for every row (MXFP8 scales are swizzled), so the
        # real rows are quantized again inside attention.
        with real_rows_scope(forward_batch, real_num_tokens):
            out = self.forward(
                x[:real_num_tokens],
                positions[:real_num_tokens],
                forward_batch,
                defer_all_reduce=defer_all_reduce,
            )
        if isinstance(out, mhc.AttnOutput):
            return mhc.AttnOutput(pad_with_zero_rows(out.partial, x.shape[0]))
        return pad_with_zero_rows(out, x.shape[0])

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        x_quant: Optional[torch.Tensor] = None,
        defer_all_reduce: bool = False,
    ) -> Union[torch.Tensor, mhc.AttnOutput]:
        if not get_attn_tp_context().input_scattered and x.shape[0] == 0:
            return x

        attn_backend = get_attn_backend()
        if TYPE_CHECKING:
            assert isinstance(
                attn_backend,
                (DeepseekV4AttnBackend, DeepseekV4HipRadixBackend),
            )
        metadata = attn_backend.forward_metadata
        if (
            isinstance(metadata, DSV4Metadata)
            and metadata.real_num_tokens is not None
            and x.shape[0] > metadata.real_num_tokens
        ):
            return self._forward_real_rows(
                x,
                positions,
                forward_batch,
                real_num_tokens=metadata.real_num_tokens,
                defer_all_reduce=defer_all_reduce,
            )

        if self.uses_csa2_packed_kv():
            q_lora = self._compute_q_a(x_quant if x_quant is not None else x)
            if is_in_breakable_cuda_graph():
                bcg_csa2_low_ratio_sources(
                    self, x, q_lora, positions, forward_batch
                )
            else:
                attn_backend.forward_low_ratio_sources(
                    layer=self,
                    x=x,
                    q_lora=q_lora,
                    positions=positions,
                    forward_batch=forward_batch,
                )

        enable_multi_stream = (
            envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
            and self.alt_streams is not None
            and get_is_capture_mode()
            and (
                is_in_breakable_cuda_graph()
                or x.shape[0] <= self._multi_stream_bs_limit
            )
            and not is_cp_active(forward_batch)
            and not (_is_hip and self.compressor is None)
        ) or (
            _is_npu
            and envs.SGLANG_NPU_USE_MULTI_STREAM.get()
            and self.alt_streams is not None
            and x.shape[0] <= self._multi_stream_bs_limit
            and not forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed()
            # V4.1 runs the compressor + indexer as one ordered call, which the
            # NPU multi-stream split does not model.
            and not self.is_dsv41
        )
        if self.uses_csa2_packed_kv():
            # Multi-stream prepare still fuses FlashMLA cache write + C4 indexer.
            enable_multi_stream = False

        tp_slice, q_padded, q_out = slice(None), None, None
        kernel_num_heads = self._kernel_num_heads(x.shape[0])
        if kernel_num_heads != self.n_local_heads:
            # Backends without an exact-head specialization retain the existing
            # padded shape. attn_sink is sliced to this rank and padded to match.
            # Only [0:n_local_heads] is written below. Uninitialized padded TP
            # heads inject NaN into attention on gfx942 (fnuz), so zero-init
            # there; other archs tolerate new_empty and skip the per-forward
            # memset.
            if self.is_dsv41:
                # V4.1 kernels read all padded heads, so the padding must be zero.
                q_padded = self._zero_padded_q(x, kernel_num_heads, attn_backend)
            elif _is_gfx942_supported:
                q_padded = x.new_zeros(x.shape[0], kernel_num_heads, self.head_dim)
            else:
                q_padded = x.new_empty(x.shape[0], kernel_num_heads, self.head_dim)
            tp_slice = slice(0, self.n_local_heads)
            q_out = q_padded[:, tp_slice, :]
        attn_sink = self._local_attn_sink(kernel_num_heads)

        q_rope_freqs = None
        if enable_multi_stream:
            # Multi-stream path always fuses cache write into the K kernel,
            # so the bf16 KV intermediate is gone.
            if _is_hip:
                q = self._forward_prepare_multi_stream_hip(
                    x,
                    positions,
                    forward_batch,
                    attn_backend,
                    q_out,
                    x_quant=x_quant,
                )
            elif _is_npu:
                q = self._forward_prepare_multi_stream_npu(
                    x,
                    positions,
                    forward_batch,
                    attn_backend,
                    q_out,
                    x_quant=x_quant,
                )
            else:
                q = self._forward_prepare_multi_stream(
                    x,
                    positions,
                    forward_batch,
                    attn_backend,
                    q_out,
                    x_quant=x_quant,
                )
            kv = None
        else:
            self._hip_q_rope_freqs = None
            q, kv = self._forward_prepare(
                x,
                positions,
                forward_batch,
                attn_backend,
                q_out,
                x_quant=x_quant,
            )

        if self.use_mega_attention:
            o = self._forward_mega(
                q, kernel_num_heads, attn_sink, forward_batch, attn_backend
            )
            return self._project_wo_b(o, defer_all_reduce)

        # save_kv_cache = kv is not None selects who writes the ring. When kv is
        # None the store was already fused into _forward_prepare* (decode) or
        # done inline, so the backend skips its own store_cache; pass `q` as a
        # sentinel for the `k is v` assert (attention won't read it once
        # save_kv_cache=False). When kv is not None (target-verify, or DSA-CP),
        # _forward_prepare* deliberately left the store off and the backend does
        # its normal causally-indexed store from attn_k = kv.
        attn_k = kv if kv is not None else q
        from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
            is_unified_kv_triton,
        )

        if is_unified_kv_triton():
            o = attn_backend.forward(
                q=q_out if q_out is not None else q,
                k=attn_k,
                v=attn_k,
                layer=self.attn_mqa,
                forward_batch=forward_batch,
                compress_ratio=self.compress_ratio,
                attn_sink=attn_sink[: self.n_local_heads],
                save_kv_cache=kv is not None,
            )
        else:
            attn_q = q_padded if q_padded is not None else q
            save_kv_cache = False
            if is_in_breakable_cuda_graph() and self.uses_csa2_packed_kv():
                o = bcg_csa2_attention_with_output(
                    attn_q,
                    attn_k,
                    self.attn_mqa,
                    self.compress_ratio,
                    attn_sink,
                    forward_batch,
                    save_kv_cache,
                )
            elif forward_batch.forward_mode.is_extend() and is_in_breakable_cuda_graph():
                o = attn_q.new_empty(
                    (*attn_q.shape[:-1], self.attn_mqa.v_head_dim),
                    # TRT-LLM returns BF16 even with FP8 queries.
                    dtype=x.dtype,
                )
                # NPU backends refresh capacity-sized metadata before each
                # replay, so the attention can stay inside the captured
                # segment.  Every other platform keeps ending the segment.
                attention_with_output = (
                    deepseek_v4_attention_with_output
                    if _is_npu
                    and attn_backend.use_captured_forward_metadata_for_breakable_cuda_graph
                    else bcg_deepseek_v4_attention_with_output
                )
                attention_with_output(
                    attn_q,
                    attn_k,
                    o,
                    self.attn_mqa.layer_id,
                    self.compress_ratio,
                    attn_sink,
                    save_kv_cache,
                )
            else:
                o = attn_backend.forward(
                    q=attn_q,
                    k=attn_k,
                    v=attn_k,
                    layer=self.attn_mqa,
                    forward_batch=forward_batch,
                    compress_ratio=self.compress_ratio,
                    attn_sink=attn_sink,
                    save_kv_cache=save_kv_cache,
                )
        if is_in_breakable_cuda_graph():
            return bcg_dsv41_attn_output_proj(
                self, o, positions, forward_batch, tp_slice
            )
        return self._apply_attn_output_proj(
            o, positions, forward_batch, tp_slice, defer_all_reduce
        )

    def _apply_attn_output_proj(
        self, o, positions, forward_batch, tp_slice, defer_all_reduce=False
    ):
        o = self._project_wo_a(
            o[:, tp_slice, :],
            positions=positions,
            forward_batch=forward_batch,
            inv_rope=None,
            wo_a_quant_freqs=None,
        )
        return self._project_wo_b(o, defer_all_reduce)

    def _project_wo_a(self, o, *, positions, forward_batch, inv_rope, wo_a_quant_freqs):
        # V100 port: no fused inverse-RoPE / pre-quantized wo_a paths, so
        # inv_rope and wo_a_quant_freqs are always None here. The split from
        # wo_b follows upstream so subclasses can override either half.
        if (
            self.wo_a_fp8
            and _wo_a_fp8_mxscale_fused_invrope is not None
            and not _is_npu
        ):
            # ROCm gfx950 fused path: inverse-RoPE + per-token-group mxfp8 quant
            # in one aiter kernel on the pre-view [T,H,Dh] output, then the a8w8
            # mxscale absorb GEMM. Replaces the standalone inverse RoPE, the
            # [T,G,D] view, and the quant inside the two-kernel fp8 path below.
            G = self.n_local_groups
            cos_c, sin_c = _freqs_cis_to_cos_sin(self.freqs_cis, o.dtype, o.device)
            o = _wo_a_fp8_mxscale_fused_invrope(
                o,
                positions,
                cos_c,
                sin_c,
                G,
                self.wo_a.weight.view(G, self.o_lora_rank, -1),
                self.wo_a.weight_scale_inv.data,
            )
        else:
            if _is_npu:
                cos4, sin4 = self._get_npu_rope_position_cache(
                    forward_batch, positions, o.dtype, inverse=True
                )
                Dsv4NpuRoPE.apply_rotary_mul_inplace(
                    o,
                    None,
                    cos4,
                    sin4,
                    qk_nope_dim=self.qk_nope_head_dim,
                )
            else:
                fused_rope_inplace(
                    o[..., -self.qk_rope_head_dim :],
                    None,
                    self.freqs_cis,
                    positions=positions,
                    inverse=True,
                )

            o = o.view(o.shape[0], self.n_local_groups, -1)

            if self.use_npu_arch35_mxfp8_wo_a:
                o, o_scale = npu_quant_ops.dynamic_mx_quant(
                    o, dst_type=torch.float8_e4m3fn
                )
                o = npu_matmul_ops.transpose_quant_batchmatmul(
                    o,
                    self.wo_a.weight,
                    dtype=torch.bfloat16,
                    bias=None,
                    group_sizes=(0, 0, 32),
                    x1_scale=o_scale.view(torch.float8_e8m0fnu),
                    x2_scale=self.wo_a.weight_scale_inv.view(torch.float8_e8m0fnu),
                    perm_x1=(1, 0, 2),
                    perm_x2=(0, 1, 2),
                    perm_y=(1, 0, 2),
                )
            elif self.wo_a_fp8 and _wo_a_fp8_mxscale is not None:
                # ROCm gfx950/gfx1250: same fp8 absorb GEMM as the DeepGEMM path below,
                # but through aiter's e8m0 block-scale batched GEMM. The
                # activation is quantized per token-group inside the helper.
                T, G, D = o.shape
                o = _wo_a_fp8_mxscale(
                    o,
                    self.wo_a.weight.view(G, self.o_lora_rank, D),
                    self.wo_a.weight_scale_inv.data,
                )
            elif self.wo_a_fp8 and (
                get_platform().is_sm90
                or get_platform().is_sm100
                or get_platform().is_sm120
            ):
                import deep_gemm

                from sglang.srt.layers import deep_gemm_wrapper

                T, G, D = o.shape
                R = self.o_lora_rank
                if deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
                    # sm100 (Blackwell): ue8m0 scales via the dedicated JIT kernel.
                    o_fp8, o_s = sglang_per_token_group_quant_fp8_dsv4_wo_a(o)
                    recipe = (1, 1, 128)
                else:
                    # sm90 (Hopper): fp32 scales.
                    o_fp8, o_s = sglang_per_token_group_quant_fp8(
                        o.reshape(T * G, D).contiguous(),
                        group_size=128,
                        scale_ue8m0=False,
                    )
                    o_fp8 = o_fp8.view(T, G, D)
                    o_s = o_s.view(T, G, -1)
                    recipe = (1, 128, 128)
                o = _fp8_wo_a_einsum(
                    o_fp8,
                    o_s,
                    self.wo_a.weight.view(G, R, D),
                    self.wo_a.weight_scale_inv.data,
                    recipe=recipe,
                )
            else:
                wo_a_weight = getattr(self.wo_a, "weight", None)
                if wo_a_weight is not None:
                    wo_a = wo_a_weight.view(self.n_local_groups, self.o_lora_rank, -1)
                    o = _apply_wo_a_bf16_matmul(
                        o, wo_a, is_decode=forward_batch.forward_mode.is_decode()
                    )
                else:
                    o = _apply_gguf_grouped_wo_a(
                        o,
                        self.wo_a.qweight,
                        self.wo_a.qweight_type.weight_type,
                        self.o_lora_rank,
                    )

        return o

    def _project_wo_b(self, o, defer_all_reduce: bool = False):
        from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce

        defer_all_reduce = defer_all_reduce and (
            self.attn_tp_size > 1
            and (
                _is_cuda
                or (
                    self.attn_tp_size == get_parallel().tp_size
                    and self.wo_b.reduce_results
                    and not self.wo_b.use_decode_attn_tp
                )
            )
            and not should_skip_mlp_all_reduce()
        )
        if _is_gfx95_supported and not defer_all_reduce:
            fused_o = _hip.fused_wo_b(self, o)
            if fused_o is not None:
                return fused_o
        o, _ = self.wo_b(
            o.flatten(1) if isinstance(o, torch.Tensor) else o,
            skip_all_reduce=defer_all_reduce,
        )
        if defer_all_reduce:
            return mhc.AttnOutput(o)
        if self.attn_tp_size > 1 and self.attn_tp_size < get_parallel().tp_size:
            o = attn_tp_all_reduce(o)
        if (
            envs.SGLANG_DSV41_PREFILL_SYNC.get()
            and getattr(self, "layer_id", None) == 0
            and o is not None
            and o.numel()
        ):
            logger.info(
                "DSV41 L0 after wo finite=%s/%s",
                int(torch.isfinite(o).sum().item()),
                o.numel(),
            )
        return o

    # ---- TBO op decomposition (prefill two-batch-overlap) ----
    def op_attn(self, state):
        """Run the attention forward as a single TBO op.

        Consumes the post-input-norm hidden states produced by
        ``DeepseekV4DecoderLayer.op_mhc_prepare_attn`` and stores the attention
        output for ``op_mhc_post_attn_pre_mlp``.
        """
        state.hidden_states_after_attn = self.forward(
            x=state.pop("hidden_states_after_input_norm"),
            positions=state.positions,
            forward_batch=state.forward_batch,
            x_quant=state.pop("attn_x_quant"),
            defer_all_reduce=_is_cuda,
        )

    def accepts_mxfp8_swizzled_input(self) -> bool:
        """Whether the first projection consumes a 128x4 MXFP8 activation tuple."""
        cached = getattr(self, "_accepts_mxfp8_swizzled_input", None)
        if cached is not None:
            return cached
        if self.fuse_wqa_wkv:
            linears = [getattr(self, "wqkv_a", None)]
        else:
            # Both projections read the same activation on this path.
            linears = [getattr(self, "wq_a", None), getattr(self, "wkv", None)]

        def _takes_swizzled(linear) -> bool:
            method = getattr(linear, "quant_method", None)
            return bool(
                linear is not None
                and getattr(method, "mxfp8_dense_backend", None)
                in (
                    Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL,
                    Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS,
                )
                and (
                    getattr(method, "use_mxfp8", False)
                    or getattr(linear, "block_fp8_mxfp8_ready", False)
                )
            )

        ok = all(_takes_swizzled(linear) for linear in linears)
        if ok and use_flashinfer_bi_quantizers(linears[0].weight.device):
            # The deterministic mode quantizes in the projections (FlashInfer's
            # batch-invariant kernel), not in the fused norm / combine kernels.
            ok = False
        self._accepts_mxfp8_swizzled_input = ok
        return ok


class DeepseekV4DecoderLayerBase(nn.Module):
    def __init__(
        self,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        moe_quant_config_override: Optional[QuantizationConfig] = None,
        is_nextn: bool = False,
        prefix: str = "",
        alt_streams: Optional[List[torch.cuda.Stream]] = None,
        compress_ratio_override: Optional[int] = None,
        engram_layout: Optional[EngramLayout] = None,
        hc_stats_stream: Optional[torch.cuda.Stream] = None,
        moe_routed_quant_stream: Optional[torch.cuda.Stream] = None,
        *,
        boundary_pre_from_prev: Optional[bool] = None,
        boundary_mhc_fusions: bool = True,
    ) -> None:
        super().__init__()
        self.moe_a2a_backend = get_moe_a2a_backend()
        self.hc_stats_stream = hc_stats_stream
        self.config = config
        self.boundary_reduction = current_moe_backends().boundary_reduction
        self.hidden_size = config.hidden_size
        self.layer_id = layer_id
        self.boundary_pre_from_prev = (
            config.hc_pre_from_prev_sublayer and not is_nextn
            if boundary_pre_from_prev is None
            else boundary_pre_from_prev
        )
        self.boundary_mhc_fusions = boundary_mhc_fusions
        self.self_attn = self._build_self_attn(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
            alt_streams=alt_streams,
            compress_ratio_override=compress_ratio_override,
        )
        moe_alt_stream = (
            alt_streams[0]
            if (
                alt_streams is not None
                and (
                    _is_cuda
                    or envs.SGLANG_ROCM_USE_MULTI_STREAM.get()
                    or envs.SGLANG_NPU_USE_MULTI_STREAM.get()
                )
            )
            else None
        )
        self.mlp = deepseek_v2.DeepseekV2MoE(
            config=config,
            quant_config=moe_quant_config_override or quant_config,
            prefix=add_prefix("mlp", prefix),
            layer_id=self.layer_id,
            alt_stream=moe_alt_stream,
            routed_quant_stream=moe_routed_quant_stream,
            is_nextn=is_nextn,
            is_deepseek_v4=True,
            vl_correction_bias=config.model_type == "deepseek_v41"
            and config.vision_n_layers > 0
            and not getattr(config, "language_model_only", False),
        )

        if _use_aiter:
            # V4.1 runs its FP4 routed experts on MXFP8 activations
            self.mlp.experts.fp8_activations = config.model_type == "deepseek_v41"

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        self.hc_mult = hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        (
            self.hc_attn_fn,
            self.hc_ffn_fn,
            self.hc_attn_base,
            self.hc_ffn_base,
            self.hc_attn_scale,
            self.hc_ffn_scale,
        ) = make_hc_mixing_params(hc_mult, config.hidden_size)
        self.rms_norm_eps = config.rms_norm_eps
        self.dsa_enable_prefill_cp = is_dsa_enable_prefill_cp()
        self.use_fused_mhc_post_pre = (
            is_cross_layer_mhc_fusion_enabled() or _is_fused_mhc_post_pre_enabled_xpu()
        )
        # The fused post+pre boundary bakes in the same-sublayer pre-mix.
        self.hc_pre_from_prev_sublayer = config.hc_pre_from_prev_sublayer
        if self.hc_pre_from_prev_sublayer:
            self.use_fused_mhc_post_pre = False
        if _is_hip:
            _hip.init_decoder_layer(self, quant_config)
        self.hc_cfg = mhc.HcConfig(
            mult=hc_mult,
            sinkhorn_iters=config.hc_sinkhorn_iters,
            eps=config.hc_eps,
            rms_eps=config.rms_norm_eps,
            hidden=config.hidden_size,
            pre_from_prev=self.hc_pre_from_prev_sublayer,
            cp_prefill=self.dsa_enable_prefill_cp,
        )
        self.attn_hc: Optional[mhc.HcSubLayer] = None
        self.ffn_hc: Optional[mhc.HcSubLayer] = None
        self._hc_attn_tf32_parts = self._hc_ffn_tf32_parts = None
        self._hc_attn_bf16_parts = self._hc_ffn_bf16_parts = None
        self._hc_attn_sm103_packed = self._hc_ffn_sm103_packed = None
        self._init_hyper_connections()
        self.engram = None
        if engram_layout is not None and layer_id in engram_layout.layer_ids:
            self.engram = Engram(
                config,
                layer_id,
                engram_layout,
                quant_config=quant_config,
                prefix=add_prefix("engram", prefix),
                image_token_id=_engram_image_token_id(config),
            )
        self._input_layernorm_weight_bf16 = None
        self._post_attention_layernorm_weight_bf16 = None

    def _build_self_attn(
        self,
        *,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        alt_streams: Optional[List[torch.cuda.Stream]],
        compress_ratio_override: Optional[int],
    ) -> MQALayer:
        return MQALayer(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=prefix,
            alt_streams=alt_streams,
            compress_ratio_override=compress_ratio_override,
        )

    def _init_hyper_connections(self) -> None:
        """(Re)bind the two hyper-connections to the current mixing weights."""
        if not self.hc_pre_from_prev_sublayer:
            return
        self.attn_hc = mhc.HcSubLayer(
            self.hc_cfg,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            self.input_layernorm,
            self._hc_attn_tf32_parts,
            self._hc_attn_bf16_parts,
            self._hc_attn_sm103_packed,
        )
        self.ffn_hc = mhc.HcSubLayer(
            self.hc_cfg,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            self.post_attention_layernorm,
            self._hc_ffn_tf32_parts,
            self._hc_ffn_bf16_parts,
            self._hc_ffn_sm103_packed,
        )

    def refresh_mhc_norm_weight_cache(self):
        # Cache bf16 norm weights so the fused path does not allocate/cast per forward.
        self._input_layernorm_weight_bf16 = (
            self.input_layernorm.weight.data.bfloat16().contiguous()
        )
        self._post_attention_layernorm_weight_bf16 = (
            self.post_attention_layernorm.weight.data.bfloat16().contiguous()
        )

        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

        # The original FP32 parameters stay intact for small rows and invariant mode.
        self._hc_attn_tf32_parts = self._hc_ffn_tf32_parts = None
        self._hc_attn_bf16_parts = self._hc_ffn_bf16_parts = None
        self._hc_attn_sm103_packed = self._hc_ffn_sm103_packed = None
        if (
            self.hc_pre_from_prev_sublayer
            and (
                get_platform().is_sm100
                or get_platform().is_sm90
                or get_platform().is_sm120
            )
            and self.hc_attn_fn.shape == (24, 20480)
            and envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get()
            and getattr(self.config, "model_type", None) == "deepseek_v41"
            and not is_batch_invariant_mode_enabled()
        ):
            from sglang.kernels.ops.layernorm.mhc import split_bf16_hc_weight

            if get_platform().is_sm90 or get_platform().is_sm120:
                # Hopper's compensated projection does not require DeepGEMM.
                # SM120 takes the same pure-Triton route: the tf32 branch below
                # is less accurate on this card, and it builds parts at every
                # row count.
                self._hc_attn_bf16_parts = split_bf16_hc_weight(self.hc_attn_fn.data)
                self._hc_ffn_bf16_parts = split_bf16_hc_weight(self.hc_ffn_fn.data)
            else:
                from sglang.kernels.ops.layernorm.mhc import split_tf32_hc_weight
                from sglang.srt.layers.deep_gemm_wrapper.configurer import (
                    ENABLE_JIT_DEEPGEMM,
                )

                if ENABLE_JIT_DEEPGEMM:
                    import deep_gemm

                    if callable(getattr(deep_gemm, "tf32_hc_prenorm_gemm", None)):
                        self._hc_attn_tf32_parts = split_tf32_hc_weight(
                            self.hc_attn_fn.data
                        )
                        self._hc_ffn_tf32_parts = split_tf32_hc_weight(
                            self.hc_ffn_fn.data
                        )
                        self._hc_attn_bf16_parts = split_bf16_hc_weight(
                            self.hc_attn_fn.data
                        )
                        self._hc_ffn_bf16_parts = split_bf16_hc_weight(
                            self.hc_ffn_fn.data
                        )
                        if (
                            get_platform().device_sm == 103
                            and envs.SGLANG_ENABLE_SM103_MHC_MIX.get()
                        ):
                            from sglang.kernels.ops.layernorm.mhc_mix_sinkhorn_sm103 import (
                                pack_hc_weight_sm103,
                            )

                            self._hc_attn_sm103_packed = pack_hc_weight_sm103(
                                self._hc_attn_bf16_parts[0],
                                self._hc_attn_bf16_parts[1],
                            )
                            self._hc_ffn_sm103_packed = pack_hc_weight_sm103(
                                self._hc_ffn_bf16_parts[0],
                                self._hc_ffn_bf16_parts[1],
                            )
        if self.hc_pre_from_prev_sublayer:
            self._init_hyper_connections()
        # The fuse gates and boundaries snapshot load-time facts; weight updates
        # re-run this, so drop them and re-resolve on the next forward.
        self.__dict__.pop("_can_fuse_attn_mhc", None)
        self.__dict__.pop("_can_fuse_ffn_mhc", None)

    def _input_norm(
        self,
        hidden_states: torch.Tensor,
        allow_aiter_quant: bool = True,
        coefficients=None,
    ) -> Tuple[torch.Tensor, Optional[Tuple]]:
        """input_layernorm(hidden_states) as (the bf16 norm attention reads, the pre-quantized
        operand of its dense projections or None); coefficients is a ROCm boundary's pending
        reduce + sinkhorn."""
        if _is_hip:
            return _hip.input_norm(
                self,
                hidden_states,
                allow_aiter_quant,
                coefficients,
                _fused_rmsnorm_fp8_quant,
            )
        return self.input_layernorm(hidden_states), None

    def hc_pre(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm: Optional[nn.Module] = None,
        forward_batch: Optional[ForwardBatch] = None,
    ):
        """If *norm* is given and the TileLang path is active, the returned
        hidden_states are already post-norm (the norm is fused into the kernel)."""

        @compile_in_capture_mode
        def hc_pre_torch_impl(x, hc_fn):
            x_flat = x.flatten(1).float()
            rsqrt = torch.rsqrt(
                x_flat.square().mean(-1, keepdim=True) + self.rms_norm_eps
            )
            mixes = (F.linear(x_flat, hc_fn) * rsqrt).unsqueeze(1)
            return x_flat, mixes

        shape, dtype = x.size(), x.dtype

        if _is_npu:
            return get_mhc_ops().npu_hc_pre(
                x,
                hc_fn,
                hc_scale,
                hc_base,
                hc_mult=self.hc_mult,
                hc_sinkhorn_iters=self.hc_sinkhorn_iters,
                rms_norm_eps=self.rms_norm_eps,
                hc_eps=self.hc_eps,
                forward_batch=forward_batch,
            )

        if x.shape[0] == 0:
            y = torch.empty((0, shape[-1]), dtype=dtype, device=x.device)
            post = torch.empty((0, self.hc_mult), dtype=torch.float32, device=x.device)
            comb = torch.empty(
                (0, self.hc_mult, self.hc_mult), dtype=torch.float32, device=x.device
            )
            return y, post, comb, False

        if _is_xpu:
            norm_kwargs = {}
            if norm is not None:
                norm_kwargs["norm_weight"] = norm.weight.data
                norm_kwargs["norm_eps"] = norm.variance_epsilon

            post, comb, y = get_mhc_ops().mhc_pre(
                residual=x,
                fn=hc_fn,
                hc_scale=hc_scale,
                hc_base=hc_base,
                rms_eps=self.rms_norm_eps,
                hc_pre_eps=self.hc_eps,
                hc_sinkhorn_eps=self.hc_eps,
                hc_post_mult_value=MHC_POST_MULT_VALUE,
                sinkhorn_repeat=self.hc_sinkhorn_iters,
                **norm_kwargs,
            )
            return y, post, comb, norm is not None

        if envs.SGLANG_OPT_USE_FLASHINFER_MHC.get():
            y, post, comb = _flashinfer_hc_pre(
                x,
                hc_fn,
                hc_scale,
                hc_base,
                rms_eps=self.rms_norm_eps,
                hc_eps=self.hc_eps,
                sinkhorn_iters=self.hc_sinkhorn_iters,
            )
            return y, post, comb, False

        if envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.get():
            from sglang.kernels.ops.layernorm.mhc import mhc_pre

            norm_kwargs = {}
            if norm is not None:
                norm_kwargs["norm_weight"] = norm.weight.data
                norm_kwargs["norm_eps"] = norm.variance_epsilon

            post, comb, y = mhc_pre(
                residual=x,
                fn=hc_fn,
                hc_scale=hc_scale,
                hc_base=hc_base,
                rms_eps=self.rms_norm_eps,
                hc_pre_eps=self.hc_eps,
                hc_sinkhorn_eps=self.hc_eps,
                hc_post_mult_value=MHC_POST_MULT_VALUE,
                sinkhorn_repeat=self.hc_sinkhorn_iters,
                **norm_kwargs,
            )
            return y, post.squeeze(-1), comb, norm is not None

        if _is_hip:
            from aiter.ops.mhc import mhc_pre

            post, comb, y = mhc_pre(
                residual=x,
                fn=hc_fn,
                hc_scale=hc_scale,
                hc_base=hc_base,
                rms_eps=self.rms_norm_eps,
                hc_pre_eps=self.hc_eps,
                hc_sinkhorn_eps=self.hc_eps,
                hc_post_mult_value=MHC_POST_MULT_VALUE,
                sinkhorn_repeat=self.hc_sinkhorn_iters,
            )
            return y, post.squeeze(-1), comb, False

        # The deepgemm tf32 gemm wins at large M (prefill) but its fixed
        # dispatch cost dominates at small M (decode): dispatch by token count.
        if (
            envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get()
            and not _is_hip
            and x.shape[0] >= _HC_PRENORM_DEEPGEMM_MIN_TOKENS
        ):
            from sglang.srt.layers.deep_gemm_wrapper.entrypoint import (
                tf32_hc_prenorm_gemm,
            )

            x_flat = x.flatten(1).bfloat16()

            m, k = x_flat.shape
            mix_hc = hc_fn.size(0)
            d_out = torch.empty((m, mix_hc), dtype=torch.float, device=x.device)
            s_out = torch.empty((m,), dtype=torch.float, device=x.device)
            tf32_hc_prenorm_gemm(
                x_flat, hc_fn.float().contiguous(), d_out, s_out, num_splits=None
            )
            rsqrt = torch.rsqrt(s_out / k + self.rms_norm_eps)
            mixes = (d_out * rsqrt.unsqueeze(1)).unsqueeze(1)
        else:
            x_flat, mixes = hc_pre_torch_impl(x, hc_fn)

        pre, post, comb = get_mhc_ops().hc_split_sinkhorn(
            mixes,
            hc_scale,
            hc_base,
            self.hc_mult,
            self.hc_sinkhorn_iters,
            self.hc_eps,
        )
        from sglang.kernels.ops.layernorm.mhc import mhc_combine

        # y is the post-norm activation fed into the MoE. Allocate it in the
        # symmetric memory pool so the downstream all-reduce uses the low-latency
        # NCCL symmetric path: the Triton inplace MoE runner writes the expert
        # output back into this buffer, so a symmetric input yields a symmetric
        # all-reduce input. Gated by is_allocation_symmetric() (mirrors the
        # TileLang path in _mhc_pre_impl / mhc_fused_post_pre).
        with use_symmetric_memory(
            get_parallel().tp_group, disabled=not is_allocation_symmetric()
        ):
            y = mhc_combine(x_flat, pre.squeeze(1), self.hc_mult, dtype)
        return y, post.squeeze(1), comb.squeeze(1), False

    def hc_post(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        return mhc.post(self.hc_cfg, x, residual, post, comb)

    @functools.cached_property
    def _can_fuse_ffn_mhc(self) -> bool:
        """The MoE counterpart of `_can_fuse_attn_mhc`."""
        return (
            mhc.fused_mhc_tp_ok(self.mlp.tp_size)
            and self.moe_a2a_backend.is_none()
            and not self.mlp._shared_expert_tp1
            and not should_skip_post_experts_all_reduce(is_tp_path=True)
            and mhc.can_fuse_post(self.hc_cfg)
        )


def _gather_late_layer_ids(
    input_ids: torch.Tensor, counts: List[int], forward_batch: ForwardBatch
) -> torch.Tensor:
    # Re-gather the compact tail IDs in the late-layer MoE layout.
    gathered = input_ids.new_empty((sum(counts), 1))
    dp_gather_replicate(gathered, input_ids[:, None].clone(), forward_batch)
    return gathered.squeeze(-1)


def _needs_cp_tail_scatter(
    tail: Optional[LateLayerTail], forward_batch: ForwardBatch
) -> bool:
    """CUDA prefill CP with a replay tail: the CP gather reads this rank's full
    layout, so the tail rows go back even when DSpark captures."""
    return _is_cuda and tail is not None and is_cp_active(forward_batch)


def _scatter_tail_rows(
    tail: LateLayerTail, rows: torch.Tensor, num_tokens: int, zero: bool = False
) -> torch.Tensor:
    # Rows outside the tail are never read (see _check_late_layer_tail_readers).
    if tail.scatter_indices is not None:
        # Prefill CUDA graph: fixed-capacity tail block; padding rows land on the
        # dummy row past the extend and are dropped by the slice.
        full = rows.new_zeros((num_tokens + 1, rows.shape[1]))
        full.index_copy_(0, tail.scatter_indices, rows)
        return full[:num_tokens]
    # CP gathers this rank's whole layout. The rows outside the tail are never
    # read (see _check_late_layer_tail_readers); zeroing is defensive so the
    # all-gather buffer stays finite.
    full = (
        rows.new_zeros((num_tokens, rows.shape[1]))
        if zero
        else rows.new_empty((num_tokens, rows.shape[1]))
    )
    if tail.contiguous_start is not None:
        full[tail.contiguous_start : tail.contiguous_start + rows.shape[0]].copy_(rows)
    else:
        full[tail.token_indices] = rows[: tail.token_indices.shape[0]]
    return full


def _finalize_dspark_aux(
    aux: AuxHiddenStatePacker,
    tail: Optional[LateLayerTail],
    num_tokens: int,
    cuda_cp_tail: bool,
) -> torch.Tensor:
    """Finalize the packed DSpark captures, then move them with the tail rows.

    The packer is not iterable: every capture lands in one
    ``[tokens, K * hidden]`` buffer, so the CP scatter has to run on the
    finalized payload instead of a per-capture list.
    """
    packed = aux.finalize()
    if not cuda_cp_tail:
        return packed
    return _scatter_tail_rows(tail=tail, rows=packed, num_tokens=num_tokens, zero=True)


class DeepseekV4CudaDecoderLayer(DeepseekV4DecoderLayerBase):
    """CUDA execution with declared residual reads and writes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.self_attn.wo_b.reduce_results = False
        self.mlp.reduce_results = False
        declarations = hc_boundary.stages(self.config, self.layer_id, layer=self)
        self.attn_boundary, self.ffn_boundary = append_stages(
            (declarations[0], self.input_layernorm),
            (declarations[1], self.post_attention_layernorm),
        )

    def _run_boundary_attention(
        self, hidden_states, positions, forward_batch, quantized
    ):
        return self.self_attn(
            x=hidden_states,
            positions=positions,
            forward_batch=forward_batch,
            x_quant=quantized,
            defer_all_reduce=True,
        )

    def _bind_attention_transport(
        self, hidden_states, batch, call, rows, overlapped_rows
    ):
        return hc_boundary.AttentionTransport(self, hidden_states, batch, call, rows)

    def _bind_moe_transport(self, hidden_states, batch, call, rows, overlapped_rows):
        if call.tbo:
            if overlapped_rows is None:
                raise NotImplementedError(
                    "this operand transport has no overlapped path"
                )
            return OverlappedMoeTransport(
                self.mlp, hidden_states, batch, call.tbo_subbatch_index, overlapped_rows
            )
        return hc_boundary.MoeTransport(self, hidden_states, batch, call, rows)

    def forward(
        self,
        positions,
        hidden_states,
        input_ids,
        forward_batch,
        input_ids_global,
        *,
        allow_cross_layer_fusion=True,
    ):
        call = hc_boundary.LayerCall(
            input_ids, input_ids_global, allow_cross_layer_fusion
        )
        hidden_states = self.attn_boundary.prepare(
            hidden_states, forward_batch, read_context=call
        )
        quantized = residual_batch.written_residual(forward_batch).quantized
        with self.self_attn.maybe_use_decode_attn_tp(forward_batch):
            hidden_states = self._run_boundary_attention(
                hidden_states, positions, forward_batch, quantized
            )
            hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        hidden_states = self.ffn_boundary.prepare(
            hidden_states, forward_batch, read_context=call
        )
        transport = self.ffn_boundary.transport_context(forward_batch)
        with self.ffn_boundary.exit(forward_batch) as output:
            hidden_states = self.mlp(
                hidden_states,
                forward_batch,
                input_ids=transport.input_ids,
                input_ids_global=transport.input_ids_global,
                skip_shared_experts=transport.do_shared_local,
                return_moe_output=transport.return_moe_output,
                leave_output_sum=True,
            )
            return output.finish(hidden_states)

    @functools.cached_property
    def _can_fuse_attn_mhc(self) -> bool:
        """The static half of the attention fuse gate (dsv4.1 only); load-time
        facts, dropped by `refresh_mhc_norm_weight_cache`. Row capacity is the
        dynamic half, checked per forward via `can_fuse_all_reduce`."""
        boundary = mhc.make_boundary(
            self.post_attention_layernorm, accepts_mxfp8=False, hc=self.ffn_hc
        )
        return (
            get_parallel().tp_size == self.self_attn.attn_tp_size
            and mhc.fused_mhc_tp_ok(self.self_attn.attn_tp_size)
            and boundary.norm_fusable
            and mhc.can_fuse_post(self.hc_cfg)
        )

    def op_mhc_prepare_attn(
        self,
        state,
        positions,
        hidden_states,
        forward_batch,
        residual=None,
        tbo_subbatch_index=None,
        **kwargs,
    ):
        residual_batch.start(forward_batch)
        call = hc_boundary.LayerCall(
            forward_batch.input_ids,
            getattr(forward_batch, "_tbo_global_input_ids", forward_batch.input_ids),
            allow_cross_layer_fusion=False,
            tbo=True,
            tbo_subbatch_index=tbo_subbatch_index,
        )
        hidden_states = self.attn_boundary.prepare(
            hidden_states, forward_batch, read_context=call
        )
        state.hidden_states_after_input_norm = hidden_states
        state.attn_x_quant = residual_batch.written_residual(forward_batch).quantized
        if self.moe_a2a_backend.is_mori():
            state.num_tokens = hidden_states.shape[0]
        state.update(
            dict(
                forward_batch=forward_batch,
                positions=positions,
                tbo_subbatch_index=tbo_subbatch_index,
            )
        )

    def op_mhc_post_attn_pre_mlp(self, state):
        batch = state.forward_batch
        hidden_states = self.attn_boundary.finish(
            state.pop("hidden_states_after_attn"), batch
        )
        call = hc_boundary.LayerCall(
            batch.input_ids,
            getattr(batch, "_tbo_global_input_ids", batch.input_ids),
            allow_cross_layer_fusion=False,
            tbo=True,
            tbo_subbatch_index=state.tbo_subbatch_index,
        )
        state.hidden_states_mlp_input = self.ffn_boundary.prepare(
            hidden_states, batch, read_context=call
        )

    def op_mhc_postprocess(self, state):
        batch = state.forward_batch
        hidden_states = self.ffn_boundary.finish(
            state.pop("hidden_states_mlp_output"), batch
        )
        hidden_states = residual_batch.read_output(
            hidden_states, batch, hc_boundary.FinalRead(), None
        )
        output = dict(
            positions=state.positions,
            hidden_states=hidden_states,
            residual=None,
            forward_batch=batch,
            tbo_subbatch_index=state.tbo_subbatch_index,
        )
        state.clear(expect_keys={"positions", "forward_batch", "tbo_subbatch_index"})
        return output

    def op_gather_a(self, state):
        state.pop("hidden_states_mlp_input")
        self.ffn_boundary.transport_context(state.forward_batch).issue_gather()

    def op_gather_b(self, state):
        self.ffn_boundary.transport_context(state.forward_batch).wait_gather()

    def op_moe(self, state):
        transport = self.ffn_boundary.transport_context(state.forward_batch)
        state.global_expert_out = _tbo_run_moe(
            self,
            transport.global_hidden,
            state.forward_batch,
            transport.do_shared_local,
        )

    def op_combine_a(self, state):
        self.ffn_boundary.transport_context(state.forward_batch).issue_combine(
            state.pop("global_expert_out")
        )

    def op_combine_b(self, state):
        state.hidden_states_mlp_output = self.ffn_boundary.transport_context(
            state.forward_batch
        ).wait_combine()


class DeepseekV4PlatformDecoderLayer(NonCudaDecoderMixin, DeepseekV4DecoderLayerBase):
    """Non-CUDA execution with platform mHC state and fusion."""


class DeepseekV4Sm70DecoderLayer(nn.Module):
    def __init__(
        self,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        moe_quant_config_override: Optional[QuantizationConfig] = None,
        is_nextn: bool = False,
        prefix: str = "",
        alt_streams: Optional[List[torch.cuda.Stream]] = None,
        compress_ratio_override: Optional[int] = None,
        engram_layout: Optional[EngramLayout] = None,
        hc_stats_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__()
        self.hc_stats_stream = hc_stats_stream
        self.config = config
        self.hidden_size = config.hidden_size
        self.layer_id = layer_id
        self.self_attn = self._build_self_attn(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
            alt_streams=alt_streams,
            compress_ratio_override=compress_ratio_override,
        )
        moe_alt_stream = (
            alt_streams[0]
            if (
                alt_streams is not None
                and (
                    _is_cuda
                    or envs.SGLANG_ROCM_USE_MULTI_STREAM.get()
                    or envs.SGLANG_NPU_USE_MULTI_STREAM.get()
                )
            )
            else None
        )
        self.mlp = deepseek_v2.DeepseekV2MoE(
            config=config,
            quant_config=moe_quant_config_override or quant_config,
            prefix=add_prefix("mlp", prefix),
            layer_id=self.layer_id,
            alt_stream=moe_alt_stream,
            is_nextn=is_nextn,
            is_deepseek_v4=True,
            vl_correction_bias=_dsv41_cpu_tower_on(config) and not is_nextn,
        )

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        self.hc_mult = hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        (
            self.hc_attn_fn,
            self.hc_ffn_fn,
            self.hc_attn_base,
            self.hc_ffn_base,
            self.hc_attn_scale,
            self.hc_ffn_scale,
        ) = make_hc_mixing_params(hc_mult, config.hidden_size)
        self.rms_norm_eps = config.rms_norm_eps
        self.dsa_enable_prefill_cp = is_dsa_enable_prefill_cp()
        self.use_fused_mhc_post_pre = (
            is_cross_layer_mhc_fusion_enabled() or _is_fused_mhc_post_pre_enabled_xpu()
        )
        # The fused post+pre boundary bakes in the same-sublayer pre-mix, which
        # the predecessor-pre scheme cannot express.
        self.hc_pre_from_prev_sublayer = getattr(
            config, "hc_pre_from_prev_sublayer", False
        )
        if self.hc_pre_from_prev_sublayer:
            self.use_fused_mhc_post_pre = False
        if _is_hip:
            _hip.init_decoder_layer(self, quant_config)
        self.engram = None
        if engram_layout is not None and layer_id in engram_layout.layer_ids:
            self.engram = Engram(
                config,
                layer_id,
                engram_layout,
                quant_config=quant_config,
                prefix=add_prefix("engram", prefix),
            )
        self._input_layernorm_weight_bf16 = None
        self._post_attention_layernorm_weight_bf16 = None

    def _build_self_attn(
        self,
        *,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        alt_streams: Optional[List[torch.cuda.Stream]],
        compress_ratio_override: Optional[int],
    ) -> nn.Module:
        return MQALayer(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=prefix,
            alt_streams=alt_streams,
            compress_ratio_override=compress_ratio_override,
        )

    def refresh_mhc_norm_weight_cache(self):
        # Cache bf16 norm weights so the fused path does not allocate/cast per forward.
        self._input_layernorm_weight_bf16 = (
            self.input_layernorm.weight.data.bfloat16().contiguous()
        )
        self._post_attention_layernorm_weight_bf16 = (
            self.post_attention_layernorm.weight.data.bfloat16().contiguous()
        )

    def _input_norm(
        self,
        hidden_states: torch.Tensor,
        allow_aiter_quant: bool = True,
        coefficients=None,
    ) -> Tuple[torch.Tensor, Optional[Tuple]]:
        """input_layernorm(hidden_states) as (the bf16 norm attention reads, the pre-quantized
        operand of its dense projections or None); coefficients is a ROCm boundary's pending
        reduce + sinkhorn."""
        if _is_hip:
            return _hip.input_norm(
                self,
                hidden_states,
                allow_aiter_quant,
                coefficients,
                _fused_rmsnorm_fp8_quant,
            )
        return self.input_layernorm(hidden_states), None

    def hc_pre(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm: Optional[nn.Module] = None,
        forward_batch: Optional[ForwardBatch] = None,
    ):
        """If *norm* is given and the TileLang path is active, the returned
        hidden_states are already post-norm (the norm is fused into the kernel)."""

        @compile_in_capture_mode
        def hc_pre_torch_impl(x, hc_fn):
            x_flat = x.flatten(1).float()
            rsqrt = torch.rsqrt(
                x_flat.square().mean(-1, keepdim=True) + self.rms_norm_eps
            )
            mixes = (F.linear(x_flat, hc_fn) * rsqrt).unsqueeze(1)
            return x_flat, mixes

        shape, dtype = x.size(), x.dtype

        if _is_npu:
            return get_mhc_ops().npu_hc_pre(
                x,
                hc_fn,
                hc_scale,
                hc_base,
                hc_mult=self.hc_mult,
                hc_sinkhorn_iters=self.hc_sinkhorn_iters,
                rms_norm_eps=self.rms_norm_eps,
                hc_eps=self.hc_eps,
                forward_batch=forward_batch,
            )

        if x.shape[0] == 0:
            y = torch.empty((0, shape[-1]), dtype=dtype, device=x.device)
            post = torch.empty((0, self.hc_mult), dtype=torch.float32, device=x.device)
            comb = torch.empty(
                (0, self.hc_mult, self.hc_mult), dtype=torch.float32, device=x.device
            )
            return y, post, comb, False

        if _sm70_dsv41_mhc_shapes_ok(x, hc_fn, self.hc_mult):
            from sglang.kernels.ops.elementwise.sm70_dsv41_hc_mix import (
                hc_pre as sm70_dsv41_hc_pre,
            )

            return sm70_dsv41_hc_pre(
                x,
                hc_fn,
                hc_scale,
                hc_base,
                sinkhorn_iters=self.hc_sinkhorn_iters,
                rms_eps=self.rms_norm_eps,
                hc_eps=self.hc_eps,
            )

        if _is_xpu:
            norm_kwargs = {}
            if norm is not None:
                norm_kwargs["norm_weight"] = norm.weight.data
                norm_kwargs["norm_eps"] = norm.variance_epsilon

            post, comb, y = get_mhc_ops().mhc_pre(
                residual=x,
                fn=hc_fn,
                hc_scale=hc_scale,
                hc_base=hc_base,
                rms_eps=self.rms_norm_eps,
                hc_pre_eps=self.hc_eps,
                hc_sinkhorn_eps=self.hc_eps,
                hc_post_mult_value=_MHC_POST_MULT_VALUE,
                sinkhorn_repeat=self.hc_sinkhorn_iters,
                **norm_kwargs,
            )
            return y, post, comb, norm is not None

        if envs.SGLANG_OPT_USE_FLASHINFER_MHC.get():
            y, post, comb = _flashinfer_hc_pre(
                x,
                hc_fn,
                hc_scale,
                hc_base,
                rms_eps=self.rms_norm_eps,
                hc_eps=self.hc_eps,
                sinkhorn_iters=self.hc_sinkhorn_iters,
            )
            return y, post, comb, False

        if envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.get():
            from sglang.kernels.ops.layernorm.mhc import mhc_pre

            norm_kwargs = {}
            if norm is not None:
                norm_kwargs["norm_weight"] = norm.weight.data
                norm_kwargs["norm_eps"] = norm.variance_epsilon

            post, comb, y = mhc_pre(
                residual=x,
                fn=hc_fn,
                hc_scale=hc_scale,
                hc_base=hc_base,
                rms_eps=self.rms_norm_eps,
                hc_pre_eps=self.hc_eps,
                hc_sinkhorn_eps=self.hc_eps,
                hc_post_mult_value=_MHC_POST_MULT_VALUE,
                sinkhorn_repeat=self.hc_sinkhorn_iters,
                **norm_kwargs,
            )
            return y, post.squeeze(-1), comb, norm is not None

        if _is_hip:
            from aiter.ops.mhc import mhc_pre

            post, comb, y = mhc_pre(
                residual=x,
                fn=hc_fn,
                hc_scale=hc_scale,
                hc_base=hc_base,
                rms_eps=self.rms_norm_eps,
                hc_pre_eps=self.hc_eps,
                hc_sinkhorn_eps=self.hc_eps,
                hc_post_mult_value=_MHC_POST_MULT_VALUE,
                sinkhorn_repeat=self.hc_sinkhorn_iters,
            )
            return y, post.squeeze(-1), comb, False

        # The deepgemm tf32 gemm wins at large M (prefill) but its fixed
        # dispatch cost dominates at small M (decode): dispatch by token count.
        if (
            envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get()
            and x.shape[0] >= _HC_PRENORM_DEEPGEMM_MIN_TOKENS
        ):
            from sglang.srt.layers.deep_gemm_wrapper.entrypoint import (
                tf32_hc_prenorm_gemm,
            )

            x_flat = x.flatten(1).bfloat16()

            m, k = x_flat.shape
            mix_hc = hc_fn.size(0)
            d_out = torch.empty((m, mix_hc), dtype=torch.float, device=x.device)
            s_out = torch.empty((m,), dtype=torch.float, device=x.device)
            tf32_hc_prenorm_gemm(
                x_flat, hc_fn.float().contiguous(), d_out, s_out, num_splits=None
            )
            rsqrt = torch.rsqrt(s_out / k + self.rms_norm_eps)
            mixes = (d_out * rsqrt.unsqueeze(1)).unsqueeze(1)
        else:
            x_flat, mixes = hc_pre_torch_impl(x, hc_fn)

        pre, post, comb = get_mhc_ops().hc_split_sinkhorn(
            mixes,
            hc_scale,
            hc_base,
            self.hc_mult,
            self.hc_sinkhorn_iters,
            self.hc_eps,
        )
        from sglang.kernels.ops.layernorm.mhc import mhc_combine

        # y is the post-norm activation fed into the MoE. Allocate it in the
        # symmetric memory pool so the downstream all-reduce uses the low-latency
        # NCCL symmetric path: the Triton inplace MoE runner writes the expert
        # output back into this buffer, so a symmetric input yields a symmetric
        # all-reduce input. Gated by is_allocation_symmetric() (mirrors the
        # TileLang path in _mhc_pre_impl / mhc_fused_post_pre).
        with use_symmetric_memory(
            get_parallel().tp_group, disabled=not is_allocation_symmetric()
        ):
            y = mhc_combine(x_flat, pre.squeeze(1), self.hc_mult, dtype)
        return y, post.squeeze(1), comb.squeeze(1), False

    def hc_post(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ):

        if x.shape[0] == 0:
            return torch.empty(
                (0, self.hc_mult, x.shape[-1]), dtype=x.dtype, device=x.device
            )

        if _is_npu:
            if not is_npu_arch35():
                return torch.ops.custom.npu_hc_post(x, residual, post, comb)
            # The A5 build of npu_hc_post is batched — it requires a leading
            # batch axis on every operand.
            return torch.ops.custom.npu_hc_post(
                x.unsqueeze(0),
                residual.unsqueeze(0),
                post.unsqueeze(0),
                comb.unsqueeze(0),
            ).squeeze(0)

        if _is_xpu:
            return get_mhc_ops().mhc_post(x, residual, post, comb)

        if (
            x.is_cuda
            and get_platform().is_sm70
            and self.hc_mult == 4
            and x.dtype == torch.float16
            and residual.shape[-2:] == (4, 5120)
            and x.shape[-1] == 5120
        ):
            from sglang.kernels.ops.elementwise.sm70_dsv41_hc_mix import (
                hc_post as sm70_dsv41_hc_post,
            )

            return sm70_dsv41_hc_post(x, residual, post, comb)

        if _is_hip:
            y = _hip.hc_post(self, x, residual, post, comb)
            if y is not None:
                return y

        if envs.SGLANG_OPT_USE_FLASHINFER_MHC.get():
            from flashinfer.mhc import mhc_post

            return mhc_post(x, residual, post, comb)

        if envs.SGLANG_OPT_USE_TILELANG_MHC_POST.get():
            from sglang.kernels.ops.layernorm.mhc import mhc_post

            return mhc_post(x, residual, post, comb)

        elif _is_hip:
            from aiter.ops.mhc import mhc_post

            result = torch.empty_like(residual)
            mhc_post(result, x, residual, post, comb)
            return result

        assert residual.shape == (x.shape[0], self.hc_mult, x.shape[-1])
        assert post.shape == (x.shape[0], self.hc_mult)
        assert comb.shape == (x.shape[0], self.hc_mult, self.hc_mult)

        @compile_in_capture_mode
        def hc_post_torch_impl(x, residual, post, comb):
            return (
                post.unsqueeze(-1) * x.unsqueeze(1)
                + (comb.unsqueeze(-1) * residual.unsqueeze(2)).sum(dim=1)
            ).type_as(x)

        return hc_post_torch_impl(x, residual, post, comb)

    def _hc_post_maybe_bcg(self, hidden_states, residual, post, comb):
        if is_in_breakable_cuda_graph():
            return bcg_dsv41_decoder_hc_post(
                self, hidden_states, residual, post, comb
            )
        return self.hc_post(hidden_states, residual, post, comb)

    def _hc_pre_maybe_bcg(
        self, hidden_states, hc_fn, hc_scale, hc_base, *, norm, forward_batch
    ):
        if is_in_breakable_cuda_graph():
            return bcg_dsv41_decoder_hc_pre(
                self,
                hidden_states,
                hc_fn,
                hc_scale,
                hc_base,
                norm,
                forward_batch,
            )
        return self.hc_pre(
            hidden_states,
            hc_fn,
            hc_scale,
            hc_base,
            norm=norm,
            forward_batch=forward_batch,
        )

    def _rms_maybe_bcg(self, norm, x, tag=""):
        if is_in_breakable_cuda_graph():
            return bcg_dsv41_rms(norm, x, tag)
        return norm(x)

    def forward(
        self,
        positions: torch.tensor,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_ids_global: torch.Tensor,
        prev_residual: Optional[torch.Tensor] = None,
        prev_post: Optional[torch.Tensor] = None,
        prev_comb: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        use_fused = self.use_fused_mhc_post_pre

        if prev_residual is not None and use_fused:
            # Dispatch cascade: aiter HIP (gfx95) -> Triton (gfx95 small-batch
            # <=64 tokens, or gfx1250 all sizes) -> TileLang -> None.
            input_norm_weight = (
                self._input_layernorm_weight_bf16
                if self._input_layernorm_weight_bf16 is not None
                else self.input_layernorm.weight.data
            )
            fused = apply_mhc_post_pre_boundary(
                hidden_states,
                prev_residual,
                prev_post,
                prev_comb,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                self.hc_mult,
                self.rms_norm_eps,
                self.hc_eps,
                _MHC_POST_MULT_VALUE,
                self.hc_sinkhorn_iters,
                input_norm_weight,
                self.input_layernorm.variance_epsilon,
                fn_transpose=False,
            )
            if fused is not None:
                residual, hidden_states, post, comb, norm_fused = fused
                if not norm_fused:
                    # Triton fused post+pre (gfx95 small-batch or gfx1250) returns
                    # norm_fused=False — the input layernorm is NOT folded.
                    # gfx95 takes the fp8-quant path; gfx1250 takes plain layernorm.
                    if _use_aiter and _is_gfx95_supported:
                        x_quant, hidden_states = _fused_rmsnorm_fp8_quant(
                            hidden_states,
                            self.input_layernorm.weight,
                            self.rms_norm_eps,
                        )
                    else:
                        hidden_states = self._rms_maybe_bcg(
                            self.input_layernorm, hidden_states, "input"
                        )
                        x_quant = None
                else:
                    x_quant = None
            else:
                hidden_states = self._hc_post_maybe_bcg(
                    hidden_states, prev_residual, prev_post, prev_comb
                )
                residual = hidden_states
                hidden_states, post, comb, norm_fused = self._hc_pre_maybe_bcg(
                    hidden_states,
                    self.hc_attn_fn,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    norm=self.input_layernorm,
                    forward_batch=forward_batch,
                )
                if not norm_fused:
                    if _use_aiter and _is_gfx95_supported:
                        x_quant, hidden_states = _fused_rmsnorm_fp8_quant(
                            hidden_states,
                            self.input_layernorm.weight,
                            self.rms_norm_eps,
                        )
                    else:
                        hidden_states = self._rms_maybe_bcg(
                            self.input_layernorm, hidden_states, "input"
                        )
                        x_quant = None
                else:
                    x_quant = None
        else:
            residual = hidden_states
            hidden_states, post, comb, norm_fused = self._hc_pre_maybe_bcg(
                hidden_states,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                norm=self.input_layernorm,
                forward_batch=forward_batch,
            )
            if not norm_fused:
                if _use_aiter and _is_gfx95_supported:
                    x_quant, hidden_states = _fused_rmsnorm_fp8_quant(
                        hidden_states,
                        self.input_layernorm.weight,
                        self.rms_norm_eps,
                    )
                else:
                    hidden_states = self._rms_maybe_bcg(
                        self.input_layernorm, hidden_states, "input"
                    )
                    x_quant = None
            else:
                x_quant = None

        with self.self_attn.maybe_use_decode_attn_tp(forward_batch):
            hidden_states = self.self_attn(
                x=hidden_states,
                positions=positions,
                forward_batch=forward_batch,
                x_quant=x_quant,
            )

        if use_fused:
            post_attn_norm_weight = (
                self._post_attention_layernorm_weight_bf16
                if self._post_attention_layernorm_weight_bf16 is not None
                else self.post_attention_layernorm.weight.data
            )
            fused = apply_mhc_post_pre_boundary(
                hidden_states,
                residual,
                post,
                comb,
                self.hc_ffn_fn,
                self.hc_ffn_scale,
                self.hc_ffn_base,
                self.hc_mult,
                self.rms_norm_eps,
                self.hc_eps,
                _MHC_POST_MULT_VALUE,
                self.hc_sinkhorn_iters,
                post_attn_norm_weight,
                self.post_attention_layernorm.variance_epsilon,
                fn_transpose=True,
            )
            if fused is not None:
                residual, hidden_states, post, comb, norm_fused = fused
                if not norm_fused:
                    hidden_states = self._rms_maybe_bcg(
                        self.post_attention_layernorm, hidden_states, "post"
                    )
            else:
                hidden_states = self._hc_post_maybe_bcg(
                    hidden_states, residual, post, comb
                )
                residual = hidden_states
                hidden_states, post, comb, norm_fused = self._hc_pre_maybe_bcg(
                    hidden_states,
                    self.hc_ffn_fn,
                    self.hc_ffn_scale,
                    self.hc_ffn_base,
                    norm=self.post_attention_layernorm,
                    forward_batch=forward_batch,
                )
                if not norm_fused:
                    hidden_states = self._rms_maybe_bcg(
                        self.post_attention_layernorm, hidden_states, "post"
                    )
        else:
            hidden_states = self._hc_post_maybe_bcg(
                hidden_states, residual, post, comb
            )
            residual = hidden_states
            hidden_states, post, comb, norm_fused = self._hc_pre_maybe_bcg(
                hidden_states,
                self.hc_ffn_fn,
                self.hc_ffn_scale,
                self.hc_ffn_base,
                norm=self.post_attention_layernorm,
                forward_batch=forward_batch,
            )
            if not norm_fused:
                hidden_states = self._rms_maybe_bcg(
                    self.post_attention_layernorm, hidden_states, "post"
                )

        if is_in_breakable_cuda_graph():
            hidden_states = bcg_dsv41_decoder_moe(
                self,
                hidden_states,
                forward_batch,
                input_ids,
                input_ids_global,
            )
        else:
            hidden_states = self._run_moe_ffn_dp_sync(
                hidden_states,
                forward_batch,
                input_ids=input_ids,
                input_ids_global=input_ids_global,
            )

        if not use_fused:
            hidden_states = self._hc_post_maybe_bcg(
                hidden_states, residual, post, comb
            )
            return hidden_states, None, None, None

        # Return the deferred FFN hc_post state; the next layer consumes it with
        # cross-layer fusion, and the final layer is completed in DeepseekV4Model.
        return hidden_states, residual, post, comb

    def _run_moe_ffn_dp_sync(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        input_ids: Optional[torch.Tensor],
        input_ids_global: Optional[torch.Tensor],
    ) -> torch.Tensor:
        _use_cp = is_cp_active(forward_batch)
        _use_tp_moe_gather = (
            not _use_cp
            and get_parallel().attn_dp_size > 1
            and get_moe_a2a_backend().is_none()
        )
        _use_tp_attn_a2a_scatter = (
            not _use_cp
            and get_parallel().attn_tp_size > 1
            and not get_moe_a2a_backend().is_none()
        )
        # symmetric gather+scatter for the no-EP TP-MoE dp-attn path:
        # all_gatherv gather (in self.mlp's dp_gather) + reduce_scatterv combine.
        # The experts ARE TP-sharded by intermediate (moe_tp_size==tp_size), so
        # the post-experts reduce is a SUM. reduce_scatterv does that sum+scatter
        # in ONE op, REPLACING the MoE-internal post-experts all_reduce — so we
        # MUST tell the MoE to skip it (mlp_reduce_scatter=True) or it
        # double-reduces. Env-gated via SGLANG_DP_USE_GATHERV, default OFF.
        _use_reduce_scatterv = (
            _use_tp_moe_gather
            and is_dp_gatherv_active()
            and forward_batch.dp_padding_mode is not None
            and not forward_batch.dp_padding_mode.is_max_len()
        )
        # SGLANG_DP_USE_REDUCE_SCATTER: in the MAX_LEN decode path (equal per-rank
        # padding, gatherv inactive, no EP), replace the MoE-internal post-experts
        # all_reduce + dp_scatter with an equal-chunk reduce_scatter. On ROCm this
        # uses the aiter custom kernel (so BOTH gather and combine are aiter custom),
        # elsewhere RCCL reduce_scatter; either way it cuts combine traffic ~2x vs
        # all_reduce. tp_size==attn_dp_size required so the global buffer splits
        # evenly into per-rank chunks.
        _use_reduce_scatter = (
            envs.SGLANG_DP_USE_REDUCE_SCATTER.get()
            and _use_tp_moe_gather
            and not _use_reduce_scatterv
            and not should_use_dp_reduce_scatterv()
            and forward_batch.dp_padding_mode is not None
            and forward_batch.dp_padding_mode.is_max_len()
            and get_parallel().tp_size == get_parallel().attn_dp_size
        )
        mlp_reduce_scatter = (
            _use_cp
            or _use_reduce_scatterv
            or _use_reduce_scatter
            or (_use_tp_moe_gather and should_use_dp_reduce_scatterv())
        )
        # PoC (SGLANG_DP_SHARED_EXPERT_LOCAL): compute the replicated shared expert
        # on LOCAL hidden before the gather and add it back after the combine
        # (reduce_scatterv OR dp_scatter), instead of on the gathered global buffer.
        # Applies to BOTH prefill and decode: the shared expert is a per-token MLP,
        # so computing it on this rank's local tokens (M_local rows) is identical to
        # computing it on the gathered global buffer (M_global rows) and keeping the
        # local slice -- but costs 1/attn_dp_size the rows. With a replicated (TP1) shared
        # expert this cancels the TP1 "full-dim" cost in decode (M_local * dim ==
        # M_global * dim/tp), so decode no longer pays the ~attn_dp_size x penalty.
        _shared_local = None
        _do_shared_local = (
            SHARED_EXPERT_LOCAL
            and _use_tp_moe_gather
            and getattr(self.mlp, "shared_experts", None) is not None
            and getattr(self.mlp, "_shared_expert_tp1", False)
        )
        if _use_cp:
            moe_a2a_backend = get_moe_a2a_backend()
            if moe_a2a_backend.is_none():
                hidden_states = attn_cp_interleave_gather(hidden_states)
            else:
                assert (
                    moe_a2a_backend.is_deepep()
                    or moe_a2a_backend.is_megamoe()
                    or moe_a2a_backend.is_mori()
                ), (
                    "CP requires moe_a2a_backend in ('deepep', 'megamoe', 'mori'), "
                    f"got {moe_a2a_backend.value!r}."
                )
        elif _use_tp_moe_gather:
            hidden_states, local_hidden_states = (
                get_global_dp_buffer(get_parallel().tp_group),
                hidden_states,
            )
            if _do_shared_local and local_hidden_states.shape[0] > 0:
                _shared_local = self.mlp._forward_shared_experts(local_hidden_states)
            # self_attn has already reduced across attention TP, so these hidden
            # states are replicated and must not be summed by a partial gather.
            dp_gather_replicate(hidden_states, local_hidden_states, forward_batch)
        _a2a_scatter_chunks: Optional[List[torch.Tensor]] = None
        if _use_tp_attn_a2a_scatter:
            s, r = get_parallel().attn_tp_size, get_parallel().attn_tp_rank
            _a2a_scatter_chunks = list(hidden_states.tensor_split(s))
            hidden_states = _a2a_scatter_chunks[r].contiguous()
            # DSpark next-token layers are not hash-routed and intentionally do not
            # carry token IDs. Only split IDs for callers that actually provide them.
            if input_ids is not None:
                input_ids = input_ids.tensor_split(s)[r].contiguous()
            if input_ids_global is not None:
                input_ids_global = input_ids_global.tensor_split(s)[r].contiguous()
        # Skip the MoE-internal post-experts all_reduce when we will do the
        # reduce via reduce_scatterv/reduce_scatter at the combine below
        # (else double-reduce).
        gathered_rows = (
            _every_row_routed(forward_batch, hidden_states.shape[0])
            if _use_cp and get_moe_a2a_backend().is_none()
            else nullcontext()
        )
        with (
            get_forward().scoped(mlp_reduce_scatter=mlp_reduce_scatter),
            gathered_rows,
        ):
            hidden_states = self.mlp(
                hidden_states,
                forward_batch,
                input_ids=input_ids,
                input_ids_global=input_ids_global,
                skip_shared_experts=_do_shared_local,
            )
        if _use_cp and get_moe_a2a_backend().is_none():
            hidden_states = attn_cp_interleave_reduce_scatter(hidden_states)
        elif _use_tp_moe_gather:
            hidden_states, global_hidden_states = (
                get_local_dp_buffer(get_parallel().tp_group),
                hidden_states,
            )
            if should_use_dp_reduce_scatterv() or _use_reduce_scatterv:
                # SUM the TP-sharded per-rank partial expert outputs AND scatter
                # each rank its own token slice, in one op. Correct because the
                # MoE-internal all_reduce was skipped (mlp_reduce_scatter above).
                # This is the symmetric inverse of the all_gatherv gather.
                get_parallel().tp_group.reduce_scatterv(
                    global_hidden_states,
                    output=hidden_states,
                    sizes=get_dp_global_num_tokens(),
                )
            elif _use_reduce_scatter:
                # Equal-chunk reduce_scatter: SUM the TP-sharded per-rank partial
                # expert outputs AND scatter each rank its own (MAX_LEN-padded)
                # token chunk in one op (symmetric inverse of the MAX_LEN
                # all_gather). Correct because the MoE-internal all_reduce was
                # skipped (mlp_reduce_scatter above). dp_reduce_scatter_tensor
                # routes to the equal-chunk reduce_scatter_tensor here (its
                # variable-length reduce_scatterv branch is gated by
                # is_dp_gatherv_active(), which is False under MAX_LEN), which in
                # turn uses the aiter custom kernel when it fits (else RCCL).
                dp_reduce_scatter_tensor(hidden_states, global_hidden_states)
            else:
                dp_scatter(hidden_states, global_hidden_states, forward_batch)
            # PoC: add the locally-computed shared-expert output to this rank's
            # reduce-scattered / dp-scattered local slice (skipped inside self.mlp
            # above). Covers both prefill (gatherv) and decode (dp_scatter).
            if _shared_local is not None:
                n = hidden_states.shape[0]
                hidden_states = hidden_states + _shared_local[:n]
        if _use_tp_attn_a2a_scatter:
            assert _a2a_scatter_chunks is not None
            gathered = [torch.empty_like(t) for t in _a2a_scatter_chunks]
            attn_tp_all_gather(gathered, hidden_states.contiguous())
            hidden_states = torch.cat(gathered)
        return hidden_states

    # ------------------------------------------------------------------
    # TBO op decomposition (prefill two-batch-overlap, EP / mori path)
    #
    # These mirror the NON-fused branch of ``forward`` (cross-layer mHC
    # fusion is disabled under TBO, so every layer is self-contained), split
    # into ops so the operations engine can overlap one ubatch's MoE a2a
    # dispatch/combine with the other ubatch's attention + expert GEMM.
    # The MoE ops themselves (op_gate / op_select_experts / op_dispatch_a/b /
    # op_experts / op_combine_a/b / op_shared_experts / op_output) are reused
    # as-is from ``self.mlp`` (DeepseekV2MoE) — they decompose ``forward_deepep``.
    # ------------------------------------------------------------------
    def op_mhc_prepare_attn(
        self,
        state,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor] = None,
        tbo_subbatch_index: Optional[int] = None,
        **kwargs,
    ):
        # Non-fused attention-side mHC pre + input layernorm.
        attn_residual = hidden_states
        hidden_states, post, comb, norm_fused = self.hc_pre(
            hidden_states,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            norm=self.input_layernorm,
            forward_batch=forward_batch,
        )
        if not norm_fused:
            hidden_states, x_quant = self._input_norm(hidden_states)
        else:
            x_quant = None

        state.attn_residual = attn_residual
        state.attn_post = post
        state.attn_comb = comb
        state.hidden_states_after_input_norm = hidden_states
        state.attn_x_quant = x_quant
        # mori's op_output slices final_hidden_states[:num_tokens].
        if get_moe_a2a_backend().is_mori():
            state.num_tokens = attn_residual.shape[0]
        state.update(
            dict(
                forward_batch=forward_batch,
                positions=positions,
                tbo_subbatch_index=tbo_subbatch_index,
            )
        )

    def op_mhc_post_attn_pre_mlp(self, state):
        # Close the attention mHC (hc_post), then open the FFN-side mHC pre +
        # post-attention layernorm. Produces the 2D MoE input.
        #
        # Pop each boundary tensor from the state EXACTLY ONCE, up front, and
        # reuse the locals for both the fused attempt and the non-fused
        # fallback. apply_mhc_post_pre_boundary() returns None when it declines
        # to fuse -- most importantly for the 0-token DP two-batch-overlap idle
        # ubatch -- in which case control must fall through to the unfused
        # hc_post. Popping in the fused call's arguments and again in the
        # fallback would double-pop -> KeyError: 'hidden_states_after_attn' on
        # every idle DP rank. use_fused_mhc_post_pre is on whenever the aiter
        # gfx95 mHC path is available (is_cross_layer_mhc_fusion_enabled), so
        # this fallback is reached under DP regardless of the TileLang env.
        hidden_states_after_attn = state.pop("hidden_states_after_attn")
        attn_residual = state.pop("attn_residual")
        attn_post = state.pop("attn_post")
        attn_comb = state.pop("attn_comb")

        if self.use_fused_mhc_post_pre:
            post_attn_norm_weight = (
                self._post_attention_layernorm_weight_bf16
                if self._post_attention_layernorm_weight_bf16 is not None
                else self.post_attention_layernorm.weight.data
            )
            fused = apply_mhc_post_pre_boundary(
                hidden_states_after_attn,
                attn_residual,
                attn_post,
                attn_comb,
                self.hc_ffn_fn,
                self.hc_ffn_scale,
                self.hc_ffn_base,
                self.hc_mult,
                self.rms_norm_eps,
                self.hc_eps,
                _MHC_POST_MULT_VALUE,
                self.hc_sinkhorn_iters,
                post_attn_norm_weight,
                self.post_attention_layernorm.variance_epsilon,
                fn_transpose=True,
            )
            if fused is not None:
                ffn_residual, hidden_states, post, comb, norm_fused = fused
                if not norm_fused:
                    # The Triton fused post+pre skips the post-attention
                    # layernorm (norm_fused=False); apply it before the MoE,
                    # matching the unfused hc_pre path below.
                    hidden_states = self.post_attention_layernorm(hidden_states)
                state.ffn_residual = ffn_residual
                state.ffn_post = post
                state.ffn_comb = comb
                state.hidden_states_mlp_input = hidden_states
                return

        hidden_states = self.hc_post(
            hidden_states_after_attn,
            attn_residual,
            attn_post,
            attn_comb,
        )
        ffn_residual = hidden_states
        hidden_states, post, comb, norm_fused = self.hc_pre(
            hidden_states,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            norm=self.post_attention_layernorm,
            forward_batch=state.forward_batch,
        )
        if not norm_fused:
            hidden_states = self.post_attention_layernorm(hidden_states)
        state.ffn_residual = ffn_residual
        state.ffn_post = post
        state.ffn_comb = comb
        state.hidden_states_mlp_input = hidden_states

    def op_mhc_postprocess(self, state):
        # Close the FFN mHC (hc_post) and emit the next layer's input dict.
        hidden_states = self.hc_post(
            state.pop("hidden_states_mlp_output"),
            state.pop("ffn_residual"),
            state.pop("ffn_post"),
            state.pop("ffn_comb"),
        )
        output = dict(
            positions=state.positions,
            hidden_states=hidden_states,
            # DSV4 non-fused layers carry no residual across layers; the key is
            # required by the next layer's op_mhc_prepare_attn (ignored) and by
            # _model_forward_tbo_merge_outputs (None -> None).
            residual=None,
            forward_batch=state.forward_batch,
            tbo_subbatch_index=state.tbo_subbatch_index,
        )
        state.clear(
            expect_keys={
                "positions",
                "forward_batch",
                "tbo_subbatch_index",
            }
        )
        return output

    # ------------------------------------------------------------------
    # Non-EP (DP TP-MoE) TBO ops. Overlap the DP all_gatherv (pre-MoE gather)
    # + reduce_scatterv (post-MoE combine) with the OTHER ubatch's attn+MoE
    # compute. Used when moe_a2a_backend is "none" (DP-attention, TP-MoE) —
    # the path ATOM uses for DSV4 (+~7.7% prefill). Replaces the EP mori
    # op_dispatch/op_combine. op_mhc_* and op_attn are reused (local hidden).
    # ------------------------------------------------------------------
    def op_gather_a(self, state):
        # Launch the all_gatherv (local hidden -> global buffer) + the input_ids
        # replicate-gather on the shared comm stream; record an event.
        fb = state.forward_batch
        local = state.pop("hidden_states_mlp_input")  # LOCAL [M_local, hidden]
        # Shared-expert-local: compute on LOCAL hidden before the gather; added
        # back after the combine (same as the non-fused forward). Skipped in the
        # global MoE via skip_shared_experts.
        do_shared_local = (
            SHARED_EXPERT_LOCAL
            and getattr(self.mlp, "shared_experts", None) is not None
            and getattr(self.mlp, "_shared_expert_tp1", False)
        )
        state.do_shared_local = do_shared_local
        state.shared_local = (
            self.mlp._forward_shared_experts(local)
            if (do_shared_local and local.shape[0] > 0)
            else None
        )
        # Persistent grow-only scratch (keyed per ubatch) instead of a fresh
        # torch.empty each layer -> stops the allocator's `reserved` from
        # ballooning at large prefill chunks. input_ids_global is gathered ONCE
        # per ubatch in _forward_layers_tbo (cached on fb), not here.
        sub = state.tbo_subbatch_index
        global_rows = get_global_dp_buffer_len()
        global_hidden = get_tbo_persistent_buffer(
            ("gh", sub), global_rows, local.shape[1], local.dtype, local.device
        )
        comm = get_dp_tbo_comm_stream()
        compute = torch.cuda.current_stream()
        with torch.cuda.stream(comm):
            comm.wait_stream(compute)
            dp_gather_partial(global_hidden, local, fb)
            state.gather_event = _tbo_event(("gather", sub))
            state.gather_event.record(comm)
        state.gather_keepalive = local
        state.global_hidden = global_hidden

    def op_gather_b(self, state):
        torch.cuda.current_stream().wait_event(state.pop("gather_event"))
        # Compute now ordered after the gather -> the gather input is safe to
        # release (freed on the compute stream, no record_stream deferral).
        state.pop("gather_keepalive")

    def op_moe(self, state):
        # MoE (gate/topk/experts) on the GLOBAL gathered buffer. mlp_reduce_scatter
        # skips the MoE-internal all_reduce (we reduce_scatterv in op_combine).
        fb = state.forward_batch
        global_hidden = state.pop("global_hidden")
        global_ids = fb._tbo_global_input_ids
        with get_forward().scoped(mlp_reduce_scatter=True):
            state.global_expert_out = self.mlp(
                global_hidden,
                fb,
                input_ids=global_ids,
                input_ids_global=global_ids,
                skip_shared_experts=state.do_shared_local,
            )

    def op_combine_a(self, state):
        # Launch reduce_scatterv (global partial expert sums -> per-rank local) on
        # the comm stream; record an event. Symmetric inverse of the all_gatherv.
        global_out = state.pop("global_expert_out")
        local_out = get_tbo_persistent_buffer(
            ("lo", state.tbo_subbatch_index),
            get_local_dp_buffer_len(),
            global_out.shape[1],
            global_out.dtype,
            global_out.device,
        )
        state.combine_event = dp_reduce_scatterv_async(
            local_out,
            global_out,
            get_dp_global_num_tokens(),
            event_key=("combine", state.tbo_subbatch_index),
        )
        state.local_out = local_out
        # Keep the (variable-size) MoE output alive until op_combine_b waits on
        # the combine event (replaces record_stream; avoids reserved churn).
        state.combine_keepalive = global_out

    def op_combine_b(self, state):
        torch.cuda.current_stream().wait_event(state.pop("combine_event"))
        state.pop("combine_keepalive")
        hidden = state.pop("local_out")
        shared_local = state.pop("shared_local")
        state.pop("do_shared_local")
        if shared_local is not None:
            n = hidden.shape[0]
            hidden = hidden + shared_local[:n]
        state.hidden_states_mlp_output = hidden


    def _hc_mix_and_combine(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        apply_pre: Optional[torch.Tensor],
        norm: RMSNorm,
        stats_stream: Optional[torch.cuda.Stream] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mixing coefficients come from x; the sublayer input is x collapsed with
        apply_pre (None selects copy 0), then RMS-normalized.
        Returns (y, pre, post, comb). SM90/SM100 kernels stay behind platform
        gates; SM70 uses DSV4.1-shaped JIT CUDA when hidden=5120 / hc_mult=4.
        """
        dtype = x.dtype
        x_flat = x.flatten(1)

        def combine_and_norm():
            if apply_pre is None:
                return norm(x[:, 0, :].contiguous())
            from sglang.kernels.ops.layernorm.mhc import mhc_combine

            if (
                x.is_cuda
                and get_platform().is_sm100
                and 0 < x.shape[0] <= 8
                and self.hc_mult == 4
                and x.dtype == norm.weight.dtype == torch.bfloat16
            ):
                from sglang.kernels.ops.layernorm.hc_combine_norm import hc_combine_norm

                return hc_combine_norm(
                    x_flat, apply_pre, norm.weight, norm.variance_epsilon
                )
            return norm(mhc_combine(x_flat, apply_pre, self.hc_mult, dtype))

        if (
            x.is_cuda
            and torch.version.cuda is not None
            and (get_platform().is_sm90 or get_platform().is_sm100)
            and x.dtype == torch.bfloat16
        ):
            from sglang.kernels.ops.layernorm.mhc import hc_mix_stats_sinkhorn

            main_stream = torch.cuda.current_stream()
            y = (
                combine_and_norm()
                if stats_stream is not None and 0 < x.shape[0] <= 8
                else None
            )
            if stats_stream is not None:
                stats_stream.wait_stream(main_stream)
                x.record_stream(stats_stream)
            with (
                torch.cuda.stream(stats_stream)
                if stats_stream is not None
                else nullcontext()
            ):
                pre, post, comb = hc_mix_stats_sinkhorn(
                    x_flat,
                    hc_fn,
                    hc_scale,
                    hc_base,
                    self.hc_mult,
                    self.hc_sinkhorn_iters,
                    self.rms_norm_eps,
                    self.hc_eps,
                )
            if stats_stream is not None:
                for coefficient in (pre, post, comb):
                    coefficient.record_stream(main_stream)
            if y is None:
                y = combine_and_norm()
            return y, pre, post, comb
        if _sm70_dsv41_mhc_shapes_ok(x, hc_fn, self.hc_mult):
            from sglang.kernels.ops.elementwise.sm70_dsv41_hc_mix import mix_and_combine

            return mix_and_combine(
                x,
                hc_fn,
                hc_scale,
                hc_base,
                apply_pre,
                norm,
                sinkhorn_iters=self.hc_sinkhorn_iters,
                rms_eps=self.rms_norm_eps,
                hc_eps=self.hc_eps,
            )
        x_flat = x_flat.float()
        rsqrt = torch.rsqrt(
            x_flat.square().mean(-1, keepdim=True) + self.rms_norm_eps
        )
        mixes = (F.linear(x_flat, hc_fn) * rsqrt).unsqueeze(1)
        pre, post, comb = get_mhc_ops().hc_split_sinkhorn(
            mixes,
            hc_scale,
            hc_base,
            self.hc_mult,
            self.hc_sinkhorn_iters,
            self.hc_eps,
        )
        y = combine_and_norm()
        return y, pre.squeeze(1), post.squeeze(1), comb.squeeze(1)

    def _get_hc_stats_stream(self, hidden_states, forward_batch):
        return (
            self.hc_stats_stream
            if (
                self.hc_stats_stream is not None
                and (
                    forward_batch.forward_mode.is_decode()
                    or (
                        forward_batch.forward_mode.is_target_verify()
                        and hidden_states.shape[0] > 0
                    )
                )
                and (get_platform().is_sm90 or get_platform().is_sm100)
            )
            else None
        )

    def forward_hc_pre_from_prev(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_ids_global: torch.Tensor,
        prev_pre: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Layer forward where attention consumes the previous FFN's pre-mix and
        the FFN consumes this attention's. Returns (hidden_states, ffn_pre)."""
        stats_stream = self._get_hc_stats_stream(hidden_states, forward_batch)
        residual = hidden_states
        x, attn_pre, attn_post, attn_comb = bcg_dsv41_hc_mix_and_combine(
            self,
            hidden_states,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            prev_pre,
            self.input_layernorm,
            stats_stream,
            "attn",
        )
        if envs.SGLANG_DEBUG_DSV41_ALIGN_DUMP.get():
            from sglang.srt.debug.dsv41_align_dump import record_layer

            record_layer(self.layer_id, "attn_in", x)
        with self.self_attn.maybe_use_decode_attn_tp(forward_batch):
            x = self.self_attn(
                x=x, positions=positions, forward_batch=forward_batch, x_quant=None
            )
        if envs.SGLANG_DEBUG_DSV41_PROBE_STATS.get():
            from sglang.srt.debug.dsv41_probe_stats import record

            record(f"L{self.layer_id}.attn_out", x)
        if envs.SGLANG_DEBUG_DSV41_ALIGN_DUMP.get():
            from sglang.srt.debug.dsv41_align_dump import record_layer

            record_layer(self.layer_id, "attn_out", x)
        if stats_stream is not None:
            torch.cuda.current_stream().wait_stream(stats_stream)
        hidden_states = bcg_dsv41_decoder_hc_post(
            self, x, residual, attn_post, attn_comb
        )

        residual = hidden_states
        x, ffn_pre, ffn_post, ffn_comb = bcg_dsv41_hc_mix_and_combine(
            self,
            hidden_states,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            attn_pre,
            self.post_attention_layernorm,
            stats_stream,
            "ffn",
        )
        x = bcg_dsv41_decoder_mlp(
            self,
            x,
            forward_batch,
            input_ids,
            input_ids_global,
        )
        if envs.SGLANG_DEBUG_DSV41_PROBE_STATS.get():
            from sglang.srt.debug.dsv41_probe_stats import record

            record(f"L{self.layer_id}.moe_out", x)
        if envs.SGLANG_DEBUG_DSV41_ALIGN_DUMP.get():
            from sglang.srt.debug.dsv41_align_dump import record_layer

            record_layer(self.layer_id, "moe_out", x)
        if stats_stream is not None:
            torch.cuda.current_stream().wait_stream(stats_stream)
        hidden_states = bcg_dsv41_decoder_hc_post(
            self, x, residual, ffn_post, ffn_comb
        )
        return hidden_states, ffn_pre


# SM70 (V100) keeps its own decoder layer: CSA2 attention, SM70 mHC kernels and
# breakable-graph seams. The upstream CUDA and platform layers above are unchanged.
DeepseekV4DecoderLayer = (
    DeepseekV4Sm70DecoderLayer
    if _is_sm70
    else DeepseekV4CudaDecoderLayer if _is_cuda else DeepseekV4PlatformDecoderLayer
)


class DeepseekV4Model(nn.Module):
    fall_back_to_pt_during_load = False
    # Class-level defaults for instances built without running __init__.
    decoder_replay_tail: Optional[DecoderReplayTail] = None
    lora_bounded_replay = False
    engram_kv_stream = None

    def __init__(
        self,
        config: DeepSeekV4Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.moe_a2a_backend = get_moe_a2a_backend()
        self.config = config
        self.pp_group = get_parallel().pp_group
        self.hidden_size = config.hidden_size
        if self.pp_group.is_first_rank:
            embedding_quant_config = (
                quant_config
                if quant_config is not None and quant_config.get_name() == "expert_pack"
                else None
            )
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                enable_tp=not is_dp_attention_enabled(),
                quant_config=embedding_quant_config,
                prefix=add_prefix("embed_tokens", prefix),
            )
        else:
            self.embed_tokens = PPMissingLayer()
        self.rms_norm_eps = config.rms_norm_eps
        use_stream_pool = (
            _is_cuda
            or (
                _is_hip
                and (
                    envs.SGLANG_ROCM_USE_MULTI_STREAM.get()
                    or envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
                )
            )
            or (_is_npu and envs.SGLANG_NPU_USE_MULTI_STREAM.get())
        )
        device_module = torch.get_device_module()
        num_alt_streams = 5 if (_is_cuda or _is_npu) else 2
        self.alt_streams = (
            [device_module.Stream() for _ in range(num_alt_streams)]
            if use_stream_pool
            else None
        )
        # Routed-MoE input pre-quant, separate from the attention/indexer and
        # shared-expert streams.
        self.moe_routed_quant_stream = (
            device_module.Stream()
            if _is_cuda
            and config.hc_pre_from_prev_sublayer
            and envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
            else None
        )
        # One shared stream for all layers; every sublayer joins it before
        # reusing its residual.
        self.hc_stats_stream = (
            device_module.Stream()
            if _is_cuda
            and (get_platform().is_blackwell or get_platform().is_sm90)
            and envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
            and config.hc_pre_from_prev_sublayer
            else None
        )
        self.engram_layout = EngramLayout.from_config(config)
        self.layers, self.start_layer, self.end_layer = make_pp_layers(
            config.num_hidden_layers,
            lambda idx, prefix: DeepseekV4DecoderLayer(
                config=config,
                layer_id=idx,
                quant_config=quant_config,
                prefix=prefix,
                alt_streams=self.alt_streams,
                engram_layout=self.engram_layout,
                hc_stats_stream=self.hc_stats_stream,
                moe_routed_quant_stream=self.moe_routed_quant_stream,
            ),
            prefix=add_prefix("layers", prefix),
            final_read=hc_boundary.FinalRead() if _is_cuda else None,
            stage_facts=functools.partial(hc_boundary.stages, config)
            if _is_cuda
            else None,
        )
        if self.pp_group.is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        self.gemm_output_zero_allocator_size = 0
        self.hc_eps = config.hc_eps
        self.hc_mult = hc_mult = config.hc_mult
        self.norm_eps = config.rms_norm_eps
        self.hc_pre_from_prev_sublayer = config.hc_pre_from_prev_sublayer
        self.hc_head_fn = self.hc_head_base = self.hc_head_scale = None
        if self.pp_group.is_last_rank and not self.hc_pre_from_prev_sublayer:
            (
                self.hc_head_fn,
                self.hc_head_base,
                self.hc_head_scale,
            ) = make_hc_head_params(hc_mult, config.hidden_size)
        self.engram_hasher = None
        if self.engram_layout is not None:
            self.engram_hasher = EngramHasher.from_config(
                config,
                self.engram_layout,
                image_token_id=_engram_image_token_id(config),
            )
        # A decode step's Engram value projections, beside the first layers.
        self.engram_kv_stream = (
            device_module.Stream()
            if _is_cuda
            and self.engram_layout is not None
            and envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
            else None
        )

        if not _is_cuda:
            self.use_fused_mhc_post_pre = (
                is_cross_layer_mhc_fusion_enabled()
                or _is_fused_mhc_post_pre_enabled_xpu()
            )

        self.dspark_layers_to_capture: Optional[List[int]] = None

        # Decoder SWA bounded replay: layers from late_layer_start on run over each
        # request's last SWA_WINDOW extend tokens only.
        self.late_layer_start: Optional[int] = None
        # The tail starts at the last kv_source layer, whose compressed KV is first
        # written for every row (DeepseekV4AttnBackend.write_tail_source_kv).
        self.tail_writes_source_kv = False
        if get_exec().features.enable_decoder_swa_bounded_replay:
            assert config.kv_source_layer_ids, (
                "decoder SWA bounded replay needs kv_source_layer_ids"
            )
            last_source = max(config.kv_source_layer_ids)
            self.tail_writes_source_kv = True
            self.late_layer_start = (
                last_source if self.tail_writes_source_kv else last_source + 1
            )
            if self.tail_writes_source_kv:
                assert self.layers[last_source].engram is None, (
                    "the last kv_source layer must not carry an Engram"
                )
                # The tail layers read the top-k and candidates the source layer
                # publishes inside the tail; no earlier layer carries them over.
                assert (
                    last_source in config.index_source_layer_ids
                    and config.candidate_source_layer_id in (-1, last_source)
                ), (
                    "the last kv_source layer must also be the index and candidate source"
                )
            late_ratios = set(
                config.compress_ratios[last_source + 1 : config.num_hidden_layers]
            )
            assert late_ratios <= {
                0,
                1,
            }, f"late layers must not compress on their own, got ratios {late_ratios}"
            assert getattr(config, "num_hash_layers", 0) <= self.late_layer_start, (
                "decoder SWA bounded replay needs hash routing before the late layers"
            )
        # Only vision routing reads token IDs in the late layers.
        self.late_layer_vl_routing = (
            config.model_type == "deepseek_v41"
            and config.vision_n_layers > 0
            and not getattr(config, "language_model_only", False)
        )
        # The standalone tail graph has no replay buffer for adapter slots.
        self.lora_bounded_replay = (
            self.late_layer_start is not None and get_lora().enable_lora
        )
        if not self.lora_bounded_replay:
            self.decoder_replay_tail = DecoderReplayTail.maybe_create(self)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def hc_head(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ):
        if x.numel() > 0:
            if _is_xpu:
                return get_mhc_ops().fused_hc_head(
                    x.contiguous(),
                    hc_fn,
                    hc_scale,
                    hc_base,
                    norm_eps=self.norm_eps,
                    hc_eps=self.hc_eps,
                )
            from sglang.kernels.ops.layernorm.mhc_head import fused_hc_head

            return fused_hc_head(
                x.contiguous(),
                hc_fn,
                hc_scale,
                hc_base,
                norm_eps=self.norm_eps,
                hc_eps=self.hc_eps,
            )
        return hc_head_torch(
            x,
            hc_fn,
            hc_scale,
            hc_base,
            norm_eps=self.norm_eps,
            hc_eps=self.hc_eps,
        )

    def _check_late_layer_tail_readers(
        self, forward_batch: ForwardBatch, tail: LateLayerTail
    ) -> None:
        # Rows outside the tail are never computed from late_layer_start on;
        # late_layer_whole_extend gives the requests that read them a whole tail.
        extend_lens = forward_batch.extend_seq_lens_cpu
        if (
            forward_batch.capture_hidden_mode == CaptureHiddenMode.FULL
            and self.dspark_layers_to_capture is None
            and list(tail.extend_seq_lens_cpu) != list(extend_lens)
        ):
            raise ValueError(
                "decoder SWA bounded replay tail misses captured hidden-state rows"
            )
        if forward_batch.return_logprob and any(
            start < n - t
            for start, n, t in zip(
                forward_batch.extend_logprob_start_lens_cpu,
                extend_lens,
                tail.extend_seq_lens_cpu,
            )
        ):
            raise ValueError(
                "decoder SWA bounded replay tail misses prompt-logprob rows"
            )

    def _hoist_engram_kv(
        self,
        hash_ids: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        *,
        num_tokens: int,
    ) -> Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.cuda.Event]]]:
        """A decode or verify step's Engram keys and value per layer id, with the
        event that marks them ready. They read only the token hashes, so the lookups
        run before the first layer and their projections on a side stream beside the
        first layers. None leaves each Engram to its own layer."""
        mode = forward_batch.forward_mode
        if (
            self.engram_kv_stream is None
            or hash_ids is None
            or num_tokens == 0
            or not (mode.is_decode() or mode.is_target_verify())
            or get_parallel().attn_dp_size > 1
            or is_cp_active(forward_batch)
        ):
            return None
        layer_ids = [
            i
            for i in range(self.start_layer, self.end_layer)
            if self.layers[i].engram is not None
        ]
        if not layer_ids:
            return None
        current_stream = torch.cuda.current_stream()
        # Every rank looks up in layer order: the lookups' TP all-reduces stay here.
        embs = [
            self.layers[i].engram.embed_rows(
                hash_ids[:, self.layers[i].engram.layer_hash_index],
                forward_batch,
                False,
            )
            for i in layer_ids
        ]
        side_stream = self.engram_kv_stream
        side_stream.wait_stream(current_stream)
        hoisted = {}
        with torch.cuda.stream(side_stream):
            for i, emb in zip(layer_ids, embs):
                kv = self.layers[i].engram.project(emb)
                # emb is held until the layer joins this stream.
                hoisted[i] = (emb, kv, side_stream.record_event())
        return hoisted

    def _forward_layers_hc_pre_from_prev(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        input_ids: torch.Tensor,
        input_ids_global: torch.Tensor,
        capture_dspark: bool,
        dspark_aux_hidden_states: Optional[AuxHiddenStatePacker],
        *,
        lora_scope: Optional[ExitStack] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[LateLayerTail]]:
        assert self.pp_group.world_size == 1, "pre-mix hand-off across PP is not wired"
        hash_ids = None
        cp_extend = (
            is_cp_active(forward_batch) and forward_batch.forward_mode.is_extend()
        )
        if self.engram_hasher is not None:
            if cp_extend:
                # N-gram hashing needs each token's predecessors, so hash the
                # whole prompt before selecting this CP rank's interleaved rows.
                total = int(forward_batch.attn_cp_metadata.total_seq_lens)
                global_input_ids = forward_batch.input_ids[:total]
                if is_in_breakable_cuda_graph():
                    hash_ids = self.engram_hasher.new_hash_ids(global_input_ids)
                    bcg_deepseek_v4_engram_hash_ids(
                        self.engram_hasher, global_input_ids, hash_ids
                    )
                else:
                    hash_ids = self.engram_hasher(global_input_ids, forward_batch)
                parallel = get_parallel()
                hash_ids = hash_ids[parallel.attn_cp_rank :: parallel.attn_cp_size]
                pad_rows = hidden_states.shape[0] - hash_ids.shape[0]
                if pad_rows > 0:
                    hash_ids = torch.cat(
                        [hash_ids, hash_ids.new_zeros(pad_rows, *hash_ids.shape[1:])]
                    )
            elif (
                forward_batch.forward_mode.is_extend() and is_in_breakable_cuda_graph()
            ):
                hash_ids = self.engram_hasher.new_hash_ids(input_ids)
                bcg_deepseek_v4_engram_hash_ids(self.engram_hasher, input_ids, hash_ids)
            else:
                hash_ids = self.engram_hasher(input_ids, forward_batch)
        tail = None
        if (
            self.late_layer_start is not None
            and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            attn_backend = get_attn_backend()
            tail = attn_backend.tail_forward_metadata.late_layer_tail
            self._check_late_layer_tail_readers(forward_batch, tail)
        tail_in_graph = (
            tail is not None
            and tail.scatter_indices is not None
            and is_in_breakable_cuda_graph()
        )
        late_dp_counts = None
        saved_dp = None
        if (
            self.late_layer_start is not None
            and get_parallel().attn_dp_size > 1
            # The prefill graph's capture batch leaves is_extend_in_batch unset.
            and (forward_batch.is_extend_in_batch or tail_in_graph or _is_hip)
        ):
            late_dp_counts = late_layer_dp_counts(
                forward_batch,
                (
                    tail.token_indices.shape[0]
                    if tail is not None
                    else hidden_states.shape[0]
                ),
                in_graph=tail_in_graph,
            )
        use_tail_graph, tail_graph_dp_rows = False, None
        if self.decoder_replay_tail is not None:
            use_tail_graph, tail_graph_dp_rows = self.decoder_replay_tail.plan(
                tail,
                forward_batch=forward_batch,
                num_tokens=input_ids.shape[0],
                tail_in_graph=tail_in_graph,
            )
        saved_full = None
        hoisted_engram_kv = self._hoist_engram_kv(
            hash_ids, forward_batch, num_tokens=input_ids.shape[0]
        )
        # The HIP defer_post gate excludes residual readers. CUDA materializes
        # its producer update explicitly before these readers below.
        # mHC assumes full token rows per rank; LayerNorm SP needs its own path.
        assert not get_forward().sp_active
        state = mhc.HcState(hidden_states)
        fused_step = _is_hip and _hip.fused_boundary_this_step(forward_batch)
        if _is_cuda:
            residual_batch.start(forward_batch)
            hidden_states = residual_batch.set_written(state, forward_batch)
        for i in range(self.start_layer, self.end_layer):
            if _is_cuda:
                layer = self.layers[i]
                if (
                    (
                        (tail is not None or use_tail_graph)
                        and i == self.late_layer_start
                    )
                    or layer.engram is not None
                    or (capture_dspark and i in self.dspark_layers_to_capture)
                ):
                    call = hc_boundary.LayerCall(
                        input_ids,
                        input_ids_global,
                    )
                    next_boundary = (
                        hc_boundary.HcRead(layer, True)
                        .bind(forward_batch, call)
                        .next_boundary
                    )
                    hidden_states = state = hc_boundary.materialize(
                        hidden_states, forward_batch, next=next_boundary
                    )
            if tail is not None and i == self.late_layer_start:
                if self.tail_writes_source_kv:
                    source = self.layers[i]
                    if fused_step and source.hc_boundary_fused:
                        # The previous FFN hc_post has not run yet, so run it here too.
                        source_x = fused_boundary_attn_input(source, state)
                    else:
                        source_x = mhc.combine(source.attn_hc, state)
                    if _low_ratio_sources_break(attn_backend, forward_batch):
                        bcg_deepseek_v4_write_tail_source_kv(
                            source.self_attn, source_x, positions
                        )
                    else:
                        attn_backend.write_tail_source_kv(
                            layer=source.self_attn,
                            x=source_x,
                            positions=positions,
                            forward_batch=forward_batch,
                        )
                # Decode reaches back at most SWA_WINDOW positions.
                if tail_in_graph:
                    # Eager break: re-run at replay so the backend swaps onto the
                    # live batch's tail metadata; the gathers below are captured
                    # against the persistent index buffers.
                    bcg_deepseek_v4_enter_late_layer_tail()
                    saved_full = attn_backend.prefill_graph_late_layer_saved
                    if (
                        self.decoder_replay_tail is not None
                        and self.decoder_replay_tail.breaks_out_of_prefill_graph(
                            tail, num_tokens=input_ids.shape[0]
                        )
                    ):
                        residual, pre, aux = (
                            self.decoder_replay_tail.run_in_prefill_graph(
                                state=state,
                                positions=positions,
                                input_ids=input_ids,
                                input_ids_global=input_ids_global,
                                capture_dspark=capture_dspark,
                                block_rows=tail.token_indices.shape[0],
                                source_kv_layer_id=(
                                    self.late_layer_start
                                    if self.tail_writes_source_kv
                                    else None
                                ),
                            )
                        )
                        if capture_dspark:
                            dspark_aux_hidden_states.extend(aux)
                        residual_batch.clear(forward_batch)
                        bcg_deepseek_v4_exit_late_layer_tail()
                        return residual, pre, tail
                else:
                    saved_full = attn_backend.enter_late_layer_tail(forward_batch)
                if lora_scope is not None:
                    # Keep source KV on the full mapping. Graph padding gathers
                    # row zero but scatters past the current bucket.
                    padding_mask = None
                    if tail.scatter_indices is not None:
                        padding_mask = tail.scatter_indices >= input_ids.shape[0]
                    backend = attn_backend.model_runner.lora_manager.lora_backend
                    lora_scope.enter_context(
                        backend.use_token_rows(tail.rows, padding_mask=padding_mask)
                    )
                state = state.take_rows(tail.rows)
                if _is_cuda:
                    hidden_states = residual_batch.set_written(state, forward_batch)
                input_ids = tail.rows(input_ids)
                if not (
                    get_parallel().attn_dp_size > 1 and self.moe_a2a_backend.is_none()
                ):
                    input_ids_global = tail.rows(input_ids_global)
                positions = tail.positions
                if hash_ids is not None:
                    hash_ids = tail.rows(hash_ids)
                if use_tail_graph:
                    residual, pre, aux = self.decoder_replay_tail.run(
                        state=state,
                        positions=positions,
                        input_ids=input_ids,
                        input_ids_global=input_ids_global,
                        forward_batch=forward_batch,
                        capture_dspark=capture_dspark,
                        dp_rows=tail_graph_dp_rows,
                    )
                    if capture_dspark:
                        dspark_aux_hidden_states.extend(aux)
                    residual_batch.clear(forward_batch)
                    attn_backend.exit_late_layer_tail(saved_full, forward_batch)
                    return residual, pre, tail
            if use_tail_graph and tail is None and i == self.late_layer_start:
                residual, pre, aux = self.decoder_replay_tail.run_idle(
                    state=state,
                    positions=positions,
                    input_ids=input_ids,
                    input_ids_global=input_ids_global,
                    forward_batch=forward_batch,
                    capture_dspark=capture_dspark,
                    dp_rows=tail_graph_dp_rows,
                )
                if capture_dspark:
                    dspark_aux_hidden_states.extend(aux)
                residual_batch.clear(forward_batch)
                return residual, pre, None
            if late_dp_counts is not None and i == self.late_layer_start:
                saved_dp = enter_late_layer_dp(forward_batch, late_dp_counts)
                if self.moe_a2a_backend.is_none():
                    # Full-prefill IDs are not indexed by this rank's tail rows.
                    input_ids_global = (
                        _gather_late_layer_ids(input_ids, late_dp_counts, forward_batch)
                        if self.late_layer_vl_routing
                        else None
                    )
            engram = self.layers[i].engram
            if engram is not None:
                # No local name holds the pre-Engram residual: it would stay alive
                # until the next Engram layer.
                gate_basis = getattr(self, "engram_gate_basis", None)
                if hoisted_engram_kv is not None:
                    _, kv, kv_ready = hoisted_engram_kv.pop(i)
                    torch.cuda.current_stream().wait_event(kv_ready)
                    hidden_states = engram.gate(
                        state.residual, kv, input_ids=input_ids, gate_basis=gate_basis
                    )
                    del kv
                else:
                    hidden_states = engram(
                        state.residual,
                        hash_ids[:, engram.layer_hash_index],
                        forward_batch,
                        input_ids=input_ids,
                        cp_all_tokens=cp_extend,
                        gate_basis=gate_basis,
                    )
                state = state.with_residual(hidden_states)
                if _is_cuda:
                    hidden_states = residual_batch.set_written(state, forward_batch)
            if capture_dspark and i in self.dspark_layers_to_capture:
                from sglang.kernels.ops.layernorm.mhc import mhc_stream_mean

                # The draft head reads the attention input of its target layers.
                aux = state.residual
                if tail is not None and i < self.late_layer_start:
                    aux = tail.rows(aux)
                mhc_stream_mean(aux, out=dspark_aux_hidden_states.slot(aux[:, 0]))
                del aux
            ctx = (
                nullcontext()
                if check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
                else get_global_expert_distribution_recorder().with_current_layer(i)
            )
            with ctx:
                if _is_cuda:
                    hidden_states = self.layers[i](
                        positions=positions,
                        hidden_states=hidden_states,
                        input_ids=input_ids,
                        forward_batch=forward_batch,
                        input_ids_global=input_ids_global,
                    )
                else:
                    if fused_step and self.layers[i].hc_boundary_fused:
                        state = forward_layer_fused_boundary(
                            self,
                            i,
                            state,
                            positions=positions,
                            input_ids=input_ids,
                            forward_batch=forward_batch,
                            input_ids_global=input_ids_global,
                            capture_dspark=capture_dspark,
                        )
                        continue
                    state = self.layers[i].forward_hc_pre_from_prev(
                        positions=positions,
                        state=state,
                        input_ids=input_ids,
                        forward_batch=forward_batch,
                        input_ids_global=input_ids_global,
                    )
        if _is_cuda:
            state = residual_batch.read_output(
                hidden_states, forward_batch, hc_boundary.FinalRead(), None
            )
            residual_batch.clear(forward_batch)
        state = state.materialized(self.layers[self.end_layer - 1].hc_cfg)
        if saved_dp is not None:
            exit_late_layer_dp(forward_batch, saved_dp)
        if saved_full is not None:
            if tail_in_graph:
                bcg_deepseek_v4_exit_late_layer_tail()
            else:
                attn_backend.exit_late_layer_tail(saved_full, forward_batch)
            return state.residual, state.pre, tail
        return state.residual, state.pre, None

    def _can_run_tbo(self, forward_batch: ForwardBatch) -> bool:
        """DSV4 prefill-only two-batch-overlap gate.

        TBO batch prep (tbo_split_seq_index / tbo_children) is populated
        model-agnostically when --enable-two-batch-overlap is set and the
        DP-attention preparer allows it (mori `normal` mode permits prefill
        TBO). We additionally restrict to prefill (EXTEND), single PP, and
        non-CP paths supported by the DSV4 op strategy. The non-EP strategy
        uses variable-size DP collectives and therefore requires CP1,
        multi-rank DP, and SUM_LEN padding.
        """
        from sglang.srt.layers.moe import is_tbo_enabled

        path_ok = not is_cp_active(forward_batch) and (
            not self.moe_a2a_backend.is_none()
            or (
                get_parallel().attn_cp_size == 1
                and get_parallel().attn_dp_size > 1
                and forward_batch.dp_padding_mode is not None
                and forward_batch.dp_padding_mode.is_sum_len()
            )
        )
        return (
            is_tbo_enabled()
            and forward_batch.can_run_tbo
            and forward_batch.tbo_children is not None
            and forward_batch.global_forward_mode is not None
            # MTP target-verify also reports is_extend(); only real prefill
            # should enter the prefill TBO strategy.
            and forward_batch.global_forward_mode.is_extend_without_speculative()
            and path_ok
            and self.pp_group.world_size == 1
        )

    def _forward_layers_tbo(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        from sglang.srt.batch_overlap.operations import execute_overlapped_operations
        from sglang.srt.batch_overlap.operations_strategy import (
            OperationsStrategy,
            compute_moe_deepseek_v4_layer_operations_strategy_tbo,
        )
        from sglang.srt.batch_overlap.two_batch_overlap import (
            _model_forward_filter_inputs,
            _model_forward_tbo_merge_key,
        )

        layers = [self.layers[i] for i in range(self.start_layer, self.end_layer)]
        operations_strategy = OperationsStrategy.concat(
            [
                compute_moe_deepseek_v4_layer_operations_strategy_tbo(
                    layer, forward_batch.global_forward_mode
                )
                for layer in layers
            ]
        )

        # Split the per-rank batch into the 2 ubatches (token-range slice + pad
        # to tbo_padded_len). residual is unused by the DSV4 non-fused layer ops.
        inputs_arr = [
            _model_forward_filter_inputs(
                hidden_states=hidden_states,
                residual=None,
                positions=positions,
                output_forward_batch=child,
                tbo_subbatch_index=idx,
            )
            for idx, child in enumerate(forward_batch.tbo_children)
        ]

        # Non-EP DP TP-MoE: the per-ubatch DP gather/combine (op_gather/op_combine)
        # needs each ubatch's per-rank token counts, but tbo_padded_len is computed
        # per-rank locally (not synced). All-gather both ubatches' padded lengths
        # once across DP ranks, then populate each child's global_num_tokens +
        # global_dp_buffer_len so the gatherv/reduce_scatterv buffers size correctly.
        if self.moe_a2a_backend.is_none() and get_parallel().attn_dp_size > 1:
            tp_group = get_parallel().tp_group
            world = tp_group.world_size
            attn_tp_size = get_parallel().attn_tp_size
            children = forward_batch.tbo_children
            local_lens = torch.tensor(
                [int(c.tbo_padded_len) for c in children],
                dtype=torch.int64,
                device=hidden_states.device,
            )
            gathered = torch.empty(
                (world, local_lens.shape[0]),
                dtype=torch.int64,
                device=hidden_states.device,
            )
            tp_group.all_gather_into_tensor(gathered, local_lens)
            gathered_cpu = gathered.tolist()
            dp_rank = get_parallel().attn_dp_rank
            parent_sizes = forward_batch.global_num_tokens_cpu
            parent_dp_offset = sum(parent_sizes[: dp_slot_in(parent_sizes)])
            for idx, child in enumerate(children):
                rank_sizes = [gathered_cpu[r][idx] for r in range(world)]
                dp_sizes, tp_sizes = dp_shard_sizes(rank_sizes, attn_tp_size)
                child.global_num_tokens_cpu = dp_sizes
                child.global_num_tokens_gpu = gathered[::attn_tp_size, idx].contiguous()
                child.global_dp_buffer_len = sum(dp_sizes)
                child._tbo_tp_sizes = tp_sizes
                child.tbo_parent_dp_offset = parent_dp_offset
                # Gather the ubatch's input_ids -> global ONCE here (cached on the
                # child) instead of per-layer in op_gather_a. The hash MoE reads
                # the SAME global ids every layer, so 61x2 per-layer all_gatherv of
                # VARYING size (-> RCCL registers a new internal buffer per size ->
                # HSA_STATUS_ERROR_OUT_OF_RESOURCES) collapses to 1 per ubatch.
                local_ids = child.input_ids
                rows = dp_sizes[dp_rank]
                if local_ids.shape[0] < rows:
                    padded_ids = local_ids.new_zeros((rows,))
                    padded_ids[: local_ids.shape[0]] = local_ids
                elif local_ids.shape[0] > rows:
                    padded_ids = local_ids[:rows]
                else:
                    padded_ids = local_ids
                gids = torch.empty(
                    (sum(dp_sizes),),
                    dtype=local_ids.dtype,
                    device=local_ids.device,
                )
                tp_group.all_gatherv(
                    dp_attn_tp_shard(padded_ids, tp_sizes), sizes=tp_sizes, output=gids
                )
                child._tbo_global_input_ids = gids

        try:
            outputs_arr = execute_overlapped_operations(
                inputs_arr=inputs_arr,
                operations_arr=[operations_strategy.operations] * 2,
                delta_stages=[0, operations_strategy.tbo_delta_stages],
            )

            return _model_forward_tbo_merge_key(
                outputs_arr[0], outputs_arr[1], "hidden_states", hidden_states.shape[0]
            )
        finally:
            if _is_cuda:
                for child in forward_batch.tbo_children:
                    residual_batch.clear(child)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, PPProxyTensors]:
        if not _is_cuda:
            return self._forward_impl(
                input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
            )
        from sglang.srt.layers.moe.mega_gate import mega_gate_forward_scope

        try:
            with mega_gate_forward_scope(forward_batch):
                return self._forward_impl(
                    input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
                )
        finally:
            residual_batch.clear(forward_batch)

    @torch.no_grad()
    def _forward_impl(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor],
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, PPProxyTensors]:
        if self.pp_group.is_first_rank:
            if input_embeds is None:
                hidden_states = self.embed_tokens(input_ids)
            else:
                hidden_states = input_embeds
            from sglang.kernels.ops.layernorm.mhc import hc_broadcast

            hidden_states = hc_broadcast(hidden_states, self.hc_mult)
        else:
            assert pp_proxy_tensors is not None
            hidden_states = pp_proxy_tensors["hidden_states"]
            # Unflatten 2D PP IPC tensor back to 3D mHC shape.
            if hidden_states.ndim == 2:
                hidden_states = hidden_states.view(
                    hidden_states.shape[0], self.hc_mult, self.hidden_size
                )

        if get_parallel().attn_dp_size > 1 and self.moe_a2a_backend.is_none():
            input_ids_global = torch.empty(
                (get_global_dp_buffer_len(), 1),
                dtype=input_ids.dtype,
                device=input_ids.device,
            )
            # Token ids are replicated within an attention-TP group. Use replicate
            # gather here to avoid summing duplicated ids when attention_tp_size > 1.
            # Clone because the MAX_LEN gather may zero its local input in place.
            dp_gather_replicate(
                input_ids_global, input_ids[:, None].clone(), forward_batch
            )
            input_ids_global = input_ids_global.squeeze(-1)
        else:
            input_ids_global = getattr(forward_batch, "input_ids_global", input_ids)

        capture_dspark = self.dspark_layers_to_capture is not None
        dspark_aux_hidden_states = (
            AuxHiddenStatePacker(len(self.dspark_layers_to_capture))
            if capture_dspark
            else None
        )

        attn_backend = get_attn_backend()
        if _is_npu and forward_batch.attn_cp_metadata is not None:
            attn_backend.prepare_dsv4_cp_metadata(forward_batch)
            local_positions = getattr(forward_batch, "dsv4_cp_local_positions", None)
            if (
                local_positions is not None
                and positions.shape[0] == local_positions.shape[0]
            ):
                forward_batch.positions = positions

        # Reset Compressor's per-step freqs_cis cache from any previous step.
        for _attr in ("freqs_cis_c4", "freqs_cis_c128"):
            if hasattr(forward_batch, _attr):
                delattr(forward_batch, _attr)

        run_tbo = self._can_run_tbo(forward_batch) and not capture_dspark

        if _is_npu and not run_tbo:
            # Rope cos/sin for the whole forward: one bf16 gather per rope
            # config on the current stream, before the layer loop forks the
            # KV/Q side streams. TBO children carry their own positions and
            # recompute per layer.
            prime_rope_cos_sin(
                (
                    self.layers[i].self_attn
                    for i in range(self.start_layer, self.end_layer)
                ),
                forward_batch,
                positions,
            )
        last_pre = None
        tail = None
        if self.hc_pre_from_prev_sublayer:
            assert not run_tbo, "two-batch overlap is not wired for this hc scheme"
            # Hand the layer input over without keeping a reference here, so the
            # layer loop can free it once the first residual replaces it.
            layer_input = [hidden_states]
            del hidden_states
            # Restore the original adapter rows before logits, also on errors.
            with (
                ExitStack()
                if self.lora_bounded_replay
                and forward_batch.forward_mode.is_extend_without_speculative()
                else nullcontext()
            ) as lora_scope:
                hidden_states, last_pre, tail = self._forward_layers_hc_pre_from_prev(
                    positions,
                    layer_input.pop(),
                    forward_batch,
                    input_ids,
                    input_ids_global,
                    capture_dspark,
                    dspark_aux_hidden_states,
                    lora_scope=lora_scope,
                )
        elif run_tbo:
            # Two-batch-overlap prefill (EP / mori). Cross-layer mHC fusion is
            # disabled here (each layer self-contained), so no trailing hc_post.
            hidden_states = self._forward_layers_tbo(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )
        else:
            if _is_cuda:
                residual_batch.start(forward_batch)
            use_fused = not _is_cuda and self.use_fused_mhc_post_pre
            prev_residual, prev_post, prev_comb = None, None, None
            last_layer = None
            for i in range(self.start_layer, self.end_layer):
                layer = self.layers[i]
                last_layer = layer
                ctx = (
                    nullcontext()
                    if check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
                    else get_global_expert_distribution_recorder().with_current_layer(i)
                )
                with ctx:
                    if _is_cuda:
                        hidden_states = layer(
                            positions=positions,
                            hidden_states=hidden_states,
                            forward_batch=forward_batch,
                            input_ids=input_ids,
                            input_ids_global=input_ids_global,
                        )
                    else:
                        hidden_states, prev_residual, prev_post, prev_comb = layer(
                            positions=positions,
                            hidden_states=hidden_states,
                            forward_batch=forward_batch,
                            input_ids=input_ids,
                            input_ids_global=input_ids_global,
                            prev_residual=prev_residual,
                            prev_post=prev_post,
                            prev_comb=prev_comb,
                        )
                if capture_dspark and i in self.dspark_layers_to_capture:
                    from sglang.kernels.ops.layernorm.mhc import mhc_stream_mean

                    if _is_cuda:
                        completed = hc_boundary.materialize(
                            hidden_states, forward_batch, consume=False
                        )
                    elif use_fused:
                        completed = layer.hc_post(
                            hidden_states, prev_residual, prev_post, prev_comb
                        )
                    else:
                        completed = hidden_states
                    mhc_stream_mean(
                        completed, out=dspark_aux_hidden_states.slot(completed[:, 0])
                    )
                # Layer-split prefetch (loop-body tail, matching the hc-pre
                # loop): layer i's reads consumed kick(i), and kick(i+1) issued
                # here overlaps the next layer's head kernels. No-op unless the
                # layer-split pool is active.
                maybe_prefetch_next_layer_kv(forward_batch, i + 1)
            if _is_cuda:
                hidden_states = residual_batch.read_output(
                    hidden_states, forward_batch, hc_boundary.FinalRead(), None
                )
            elif use_fused and last_layer is not None:
                hidden_states = last_layer.hc_post(
                    hidden_states, prev_residual, prev_post, prev_comb
                )

        if not self.pp_group.is_last_rank:
            # Flatten 3D mHC tensor for PP IPC.
            return PPProxyTensors({"hidden_states": hidden_states.flatten(1)})

        pre_hc_head = hidden_states.flatten(1)

        if self.hc_pre_from_prev_sublayer:
            from sglang.kernels.ops.layernorm.mhc import mhc_combine

            # The kernel widens each element to fp32 as it loads it.
            hidden_states = mhc_combine(
                pre_hc_head, last_pre, self.hc_mult, hidden_states.dtype
            )
        else:
            hidden_states = self.hc_head(
                hidden_states, self.hc_head_fn, self.hc_head_scale, self.hc_head_base
            )
        hidden_states = self.norm(hidden_states)

        # DSpark's model-boundary hook gathers compact tail rows. Other CP
        # outputs are gathered with this rank's full shard layout.
        cuda_cp_tail = not capture_dspark and _needs_cp_tail_scatter(
            tail, forward_batch
        )
        num_tokens = input_ids.shape[0]
        if tail is not None and (not capture_dspark or cuda_cp_tail):
            # The logits processor indexes rows by the full extend layout.
            hidden_states = _scatter_tail_rows(
                tail=tail,
                rows=hidden_states,
                num_tokens=num_tokens,
                zero=cuda_cp_tail,
            )
            pre_hc_head = _scatter_tail_rows(
                tail=tail,
                rows=pre_hc_head,
                num_tokens=num_tokens,
                zero=cuda_cp_tail,
            )
        if capture_dspark:
            return (hidden_states, pre_hc_head), _finalize_dspark_aux(
                dspark_aux_hidden_states, tail, num_tokens, cuda_cp_tail
            )

        return hidden_states, pre_hc_head


# Quark keys its per-layer specs by checkpoint module names (layers.N.attn.wq_a,
# mtp.0.ffn.experts.N.w1, ...); this maps them onto the module prefixes built here.
_QUARK_CKPT_TO_SGLANG_MAPPER = WeightsMapper(
    orig_to_new_prefix={"layers.": "model.layers.", "mtp.": "model.mtp."},
    orig_to_new_substr={".attn.": ".self_attn.", ".ffn.": ".mlp."},
    orig_to_new_suffix={".w1": ".gate_proj", ".w2": ".down_proj", ".w3": ".up_proj"},
)


def _is_quark_checkpoint(config: DeepSeekV4Config) -> bool:
    quantization_config = getattr(config, "quantization_config", None) or {}
    return quantization_config.get("quant_method") == "quark"


# SM70 (V100) keeps its own model loop: our decoder layer returns
# (hidden, residual, post, comb) for the next layer's fused hc_post, and DSpark's
# aux hidden states go to a fixed buffer that CUDA graphs can capture. The
# upstream model above drives the upstream layers.
class DeepseekV4Sm70Model(nn.Module):
    fall_back_to_pt_during_load = False

    def __init__(
        self,
        config: DeepSeekV4Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.pp_group = get_parallel().pp_group
        self.hidden_size = config.hidden_size
        if self.pp_group.is_first_rank:
            embedding_quant_config = (
                quant_config
                if quant_config is not None and quant_config.get_name() == "expert_pack"
                else None
            )
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                enable_tp=not is_dp_attention_enabled(),
                quant_config=embedding_quant_config,
                prefix=add_prefix("embed_tokens", prefix),
            )
        else:
            self.embed_tokens = PPMissingLayer()
        self.rms_norm_eps = config.rms_norm_eps
        use_stream_pool = (
            _is_cuda
            or (
                _is_hip
                and (
                    envs.SGLANG_ROCM_USE_MULTI_STREAM.get()
                    or envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
                )
            )
            or (_is_npu and envs.SGLANG_NPU_USE_MULTI_STREAM.get())
        )
        device_module = torch.get_device_module()
        num_alt_streams = 5 if (_is_cuda or _is_npu) else 2
        self.alt_streams = (
            [device_module.Stream() for _ in range(num_alt_streams)]
            if use_stream_pool
            else None
        )
        # SM90/SM100 only: overlap hc stats with the following sublayer.
        self.hc_stats_stream = (
            device_module.Stream()
            if _is_cuda
            and (get_platform().is_sm100 or get_platform().is_sm90)
            and envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
            and getattr(config, "hc_pre_from_prev_sublayer", False)
            else None
        )
        # Host Engram gather vs previous layer. Not the attention alt_streams.
        engram_config = get_exec().offload.engram_config
        self.engram_prefetch_stream = (
            device_module.Stream()
            if _is_cuda
            and engram_config is not None
            and engram_config.placement == EngramPlacement.CPU
            and envs.SGLANG_DSV41_ENGRAM_OVERLAP.get()
            else None
        )
        self.engram_layout = build_engram_layout(config)
        self.layers, self.start_layer, self.end_layer = make_pp_layers(
            config.num_hidden_layers,
            lambda idx, prefix: DeepseekV4DecoderLayer(
                config=config,
                layer_id=idx,
                quant_config=quant_config,
                prefix=prefix,
                alt_streams=self.alt_streams,
                engram_layout=self.engram_layout,
                hc_stats_stream=self.hc_stats_stream,
            ),
            prefix=add_prefix("layers", prefix),
        )
        if self.pp_group.is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        self.gemm_output_zero_allocator_size = 0
        self.hc_eps = config.hc_eps
        self.hc_mult = hc_mult = config.hc_mult
        self.norm_eps = config.rms_norm_eps
        self.hc_pre_from_prev_sublayer = getattr(
            config, "hc_pre_from_prev_sublayer", False
        )
        self.config = config
        self.hc_head_fn = self.hc_head_base = self.hc_head_scale = None
        if self.pp_group.is_last_rank and not self.hc_pre_from_prev_sublayer:
            (
                self.hc_head_fn,
                self.hc_head_base,
                self.hc_head_scale,
            ) = make_hc_head_params(hc_mult, config.hidden_size)

        self.engram_hasher = None
        if self.engram_layout is not None:
            self.engram_hasher = EngramHasher.from_config(
                config,
                self.engram_layout,
                image_token_id=_engram_image_token_id(config),
            )
        self.engram_prefetch_stream = None
        self.late_layer_start = None

        self.use_fused_mhc_post_pre = (
            is_cross_layer_mhc_fusion_enabled() or _is_fused_mhc_post_pre_enabled_xpu()
        )

        self.dspark_layers_to_capture: Optional[List[int]] = None
        self._dspark_aux_buf: Optional[torch.Tensor] = None
        self._dspark_aux_n_tok: int = 0

    def _store_dspark_aux_hidden(self, layer_id: int, hidden_states: torch.Tensor) -> None:
        """Write layer hidden into a fixed [n_layers, T, H] buffer (graph-safe)."""
        ids = self.dspark_layers_to_capture
        if not ids:
            return
        try:
            slot = ids.index(layer_id)
        except ValueError:
            return
        hs = hidden_states.mean(dim=1) if hidden_states.ndim == 3 else hidden_states
        n_tok = int(hs.shape[0])
        try:
            from sglang.srt.layers.moe.dsv41_expert_spill import _decode_shaped_max_tokens

            pad_t = max(n_tok, _decode_shaped_max_tokens())
        except Exception:
            pad_t = max(n_tok, 2)
        buf = self._dspark_aux_buf
        if (
            buf is None
            or buf.shape[0] != len(ids)
            or buf.shape[1] < pad_t
            or buf.shape[2] != int(hs.shape[-1])
            or buf.dtype != hs.dtype
            or buf.device != hs.device
        ):
            if get_is_capture_mode():
                raise RuntimeError(
                    "DSpark aux-hidden buffer missing during CUDA graph capture; "
                    f"need [{len(ids)}, {pad_t}, {int(hs.shape[-1])}]"
                )
            self.alloc_dspark_aux_hidden(
                n_tok=pad_t,
                hidden=int(hs.shape[-1]),
                dtype=hs.dtype,
                device=hs.device,
            )
            buf = self._dspark_aux_buf
        buf[slot, :n_tok].copy_(hs)
        self._dspark_aux_n_tok = n_tok

    def alloc_dspark_aux_hidden(
        self,
        n_tok: int = 0,
        hidden: Optional[int] = None,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        """Fixed [n_layers, T, H] aux buffer. Must exist before CUDA-graph capture."""
        ids = self.dspark_layers_to_capture
        if not ids:
            return
        try:
            from sglang.srt.layers.moe.dsv41_expert_spill import _decode_shaped_max_tokens

            pad_t = max(int(n_tok), _decode_shaped_max_tokens(), 2)
        except Exception:
            pad_t = max(int(n_tok), 2)
        if hidden is None:
            hidden = int(getattr(self, "hidden_size", None) or self.config.hidden_size)
        if device is None or dtype is None:
            embed = getattr(self, "embed_tokens", None)
            w = getattr(embed, "weight", None)
            if isinstance(w, torch.Tensor) and w.numel() > 0:
                if device is None:
                    device = w.device
                if dtype is None:
                    dtype = w.dtype
            else:
                p = next((p for p in self.parameters() if p.numel() > 0), None)
                if p is None:
                    return
                if device is None:
                    device = p.device
                if dtype is None:
                    dtype = (
                        p.dtype
                        if p.dtype in (torch.float16, torch.bfloat16, torch.float32)
                        else torch.float16
                    )
        buf = self._dspark_aux_buf
        if (
            buf is None
            or buf.shape[0] != len(ids)
            or buf.shape[1] < pad_t
            or buf.shape[2] != int(hidden)
            or buf.dtype != dtype
            or buf.device != device
        ):
            self._dspark_aux_buf = torch.empty(
                (len(ids), pad_t, int(hidden)), dtype=dtype, device=device
            )
        self._dspark_aux_n_tok = 0

    def _dspark_aux_views(self) -> List[torch.Tensor]:
        buf = self._dspark_aux_buf
        n_tok = int(self._dspark_aux_n_tok)
        if buf is None or n_tok <= 0:
            return []
        return [buf[i, :n_tok] for i in range(buf.shape[0])]

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def hc_head(
        self,
        x: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ):
        if x.numel() > 0:
            if _is_xpu:
                return get_mhc_ops().fused_hc_head(
                    x.contiguous(),
                    hc_fn,
                    hc_scale,
                    hc_base,
                    norm_eps=self.norm_eps,
                    hc_eps=self.hc_eps,
                )
            from sglang.kernels.ops.layernorm.mhc_head import fused_hc_head

            return fused_hc_head(
                x.contiguous(),
                hc_fn,
                hc_scale,
                hc_base,
                norm_eps=self.norm_eps,
                hc_eps=self.hc_eps,
            )
        return hc_head_torch(
            x,
            hc_fn,
            hc_scale,
            hc_base,
            norm_eps=self.norm_eps,
            hc_eps=self.hc_eps,
        )

    def _can_run_tbo(self, forward_batch: ForwardBatch) -> bool:
        """DSV4 prefill-only two-batch-overlap gate.

        TBO batch prep (tbo_split_seq_index / tbo_children) is populated
        model-agnostically when --enable-two-batch-overlap is set and the
        DP-attention preparer allows it (mori `normal` mode permits prefill
        TBO). We additionally restrict to prefill (EXTEND), single PP, and
        non-CP paths supported by the DSV4 op strategy.
        """
        from sglang.srt.layers.moe import is_tbo_enabled

        path_ok = not is_cp_active(forward_batch) and (
            not _is_hip
            or not get_moe_a2a_backend().is_none()
            or get_parallel().attn_dp_size > 1
        )
        return (
            is_tbo_enabled()
            and forward_batch.can_run_tbo
            and forward_batch.tbo_children is not None
            and forward_batch.global_forward_mode is not None
            # MTP target-verify also reports is_extend(); only real prefill
            # should enter the prefill TBO strategy.
            and forward_batch.global_forward_mode.is_extend_without_speculative()
            and path_ok
            and self.pp_group.world_size == 1
        )

    def _forward_layers_tbo(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        from sglang.srt.batch_overlap.operations import execute_overlapped_operations
        from sglang.srt.batch_overlap.operations_strategy import OperationsStrategy
        from sglang.srt.batch_overlap.two_batch_overlap import (
            _model_forward_filter_inputs,
            _model_forward_tbo_merge_outputs,
        )

        layers = [self.layers[i] for i in range(self.start_layer, self.end_layer)]
        operations_strategy = OperationsStrategy.init_new_tbo(
            layers, forward_batch.global_forward_mode
        )

        # Split the per-rank batch into the 2 ubatches (token-range slice + pad
        # to tbo_padded_len). residual is unused by the DSV4 non-fused layer ops.
        inputs_arr = [
            _model_forward_filter_inputs(
                hidden_states=hidden_states,
                residual=None,
                positions=positions,
                output_forward_batch=child,
                tbo_subbatch_index=idx,
            )
            for idx, child in enumerate(forward_batch.tbo_children)
        ]

        # Non-EP DP TP-MoE: the per-ubatch DP gather/combine (op_gather/op_combine)
        # needs each ubatch's per-rank token counts, but tbo_padded_len is computed
        # per-rank locally (not synced). All-gather both ubatches' padded lengths
        # once across DP ranks, then populate each child's global_num_tokens +
        # global_dp_buffer_len so the gatherv/reduce_scatterv buffers size correctly.
        if get_moe_a2a_backend().is_none() and get_parallel().attn_dp_size > 1:
            tp_group = get_parallel().tp_group
            world = tp_group.world_size
            children = forward_batch.tbo_children
            local_lens = torch.tensor(
                [int(c.tbo_padded_len) for c in children],
                dtype=torch.int64,
                device=hidden_states.device,
            )
            gathered = torch.empty(
                (world, local_lens.shape[0]),
                dtype=torch.int64,
                device=hidden_states.device,
            )
            tp_group.all_gather_into_tensor(gathered, local_lens)
            gathered_cpu = gathered.tolist()
            rank = tp_group.rank_in_group
            for idx, child in enumerate(children):
                sizes = [gathered_cpu[r][idx] for r in range(world)]
                child.global_num_tokens_cpu = sizes
                child.global_num_tokens_gpu = gathered[:, idx].contiguous()
                child.global_dp_buffer_len = sum(sizes)
                # Gather the ubatch's input_ids -> global ONCE here (cached on the
                # child) instead of per-layer in op_gather_a. The hash MoE reads
                # the SAME global ids every layer, so 61x2 per-layer all_gatherv of
                # VARYING size (-> RCCL registers a new internal buffer per size ->
                # HSA_STATUS_ERROR_OUT_OF_RESOURCES) collapses to 1 per ubatch.
                local_ids = child.input_ids
                rows = sizes[rank]
                if local_ids.shape[0] < rows:
                    padded_ids = local_ids.new_zeros((rows,))
                    padded_ids[: local_ids.shape[0]] = local_ids
                elif local_ids.shape[0] > rows:
                    padded_ids = local_ids[:rows]
                else:
                    padded_ids = local_ids
                gids = torch.empty(
                    (sum(sizes),), dtype=local_ids.dtype, device=local_ids.device
                )
                tp_group.all_gatherv(padded_ids, sizes=sizes, output=gids)
                child._tbo_global_input_ids = gids

        outputs_arr = execute_overlapped_operations(
            inputs_arr=inputs_arr,
            operations_arr=[operations_strategy.operations] * 2,
            delta_stages=[0, operations_strategy.tbo_delta_stages],
        )

        hidden_states, _ = _model_forward_tbo_merge_outputs(
            outputs_arr[0], outputs_arr[1], hidden_states.shape[0]
        )
        return hidden_states

    def _engram_overlap_active(self, forward_batch, hash_ids) -> bool:
        if hash_ids is None or self.engram_prefetch_stream is None:
            return False
        if not envs.SGLANG_DSV41_ENGRAM_OVERLAP.get():
            return False
        if envs.SGLANG_DSV41_ENGRAM_ZERO.get():
            return False
        if get_is_capture_mode() or is_in_breakable_cuda_graph():
            return False
        if get_parallel().attn_dp_size > 1:
            return False
        return True

    def _prefetch_engram_gather(
        self, layer_id: int, hash_ids: torch.Tensor, gathered: dict
    ) -> None:
        engram = self.layers[layer_id].engram
        ids = hash_ids[:, engram.layer_hash_index].contiguous()
        stream = self.engram_prefetch_stream
        default = torch.cuda.current_stream()
        with torch.cuda.stream(stream):
            stream.wait_stream(default)
            gathered[layer_id] = engram.embed.gather_rows(ids)

    def _forward_layers_hc_pre_from_prev(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        input_ids: torch.Tensor,
        input_ids_global: torch.Tensor,
        capture_dspark: bool,
        dspark_aux_hidden_states: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, None]:
        hash_ids = None
        if self.engram_hasher is not None:
            hash_ids = bcg_dsv41_engram_hash_ids(
                self.engram_hasher, input_ids, forward_batch
            )
        if envs.SGLANG_DEBUG_DSV41_ALIGN_DUMP.get():
            from sglang.srt.debug.dsv41_align_dump import begin_forward

            begin_forward(
                forward_batch,
                input_ids,
                positions,
                hidden_states,
                hash_ids=hash_ids,
                hasher=self.engram_hasher,
            )
        prev_pre = None
        overlap_engram = self._engram_overlap_active(forward_batch, hash_ids)
        gathered = {}
        prefetch_i = 0
        engram_lids = (
            [
                lid
                for lid in range(self.start_layer, self.end_layer)
                if self.layers[lid].engram is not None
            ]
            if overlap_engram
            else []
        )
        if engram_lids:
            self._prefetch_engram_gather(engram_lids[0], hash_ids, gathered)
            prefetch_i = 1
        for i in range(self.start_layer, self.end_layer):
            engram = self.layers[i].engram
            if engram is not None:
                before_engram = hidden_states
                if overlap_engram:
                    torch.cuda.current_stream().wait_stream(
                        self.engram_prefetch_stream
                    )
                    hidden_states = engram.finish_from_gathered(
                        hidden_states, gathered.pop(i), input_ids
                    )
                    if prefetch_i < len(engram_lids):
                        self._prefetch_engram_gather(
                            engram_lids[prefetch_i], hash_ids, gathered
                        )
                        prefetch_i += 1
                else:
                    ids_l = hash_ids[:, engram.layer_hash_index]
                    hidden_states = engram(
                        hidden_states,
                        ids_l,
                        forward_batch,
                        input_ids=input_ids,
                    )
                if envs.SGLANG_DEBUG_DSV41_PROBE_STATS.get():
                    from sglang.srt.debug.dsv41_probe_stats import record

                    record(f"L{i}.engram_in", before_engram)
                    record(f"L{i}.engram_out", hidden_states)
                    record(f"L{i}.engram_delta", hidden_states - before_engram)
                if envs.SGLANG_DEBUG_DSV41_ALIGN_DUMP.get():
                    from sglang.srt.debug.dsv41_align_dump import record_layer

                    record_layer(i, "engram_in", before_engram)
                    record_layer(i, "engram_out", hidden_states)
                if (
                    getattr(self.config, "model_type", None) == "deepseek_v41"
                    and getattr(self.config, "vision_n_layers", 0) > 0
                ):
                    hidden_states = torch.where(
                        _dsv41_image_position_mask(
                            input_ids, self.config.image_token_id
                        )[:, None, None],
                        before_engram,
                        hidden_states,
                    )
            if capture_dspark and i in self.dspark_layers_to_capture:
                self._store_dspark_aux_hidden(i, hidden_states)
            ctx = (
                nullcontext()
                if check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
                else get_global_expert_distribution_recorder().with_current_layer(i)
            )
            with ctx:
                hidden_states, prev_pre = self.layers[i].forward_hc_pre_from_prev(
                    positions=positions,
                    hidden_states=hidden_states,
                    input_ids=input_ids,
                    forward_batch=forward_batch,
                    input_ids_global=input_ids_global,
                    prev_pre=prev_pre,
                )
            if envs.SGLANG_DEBUG_DSV41_ALIGN_DUMP.get():
                from sglang.srt.debug.dsv41_align_dump import record_layer

                record_layer(i, "hidden", hidden_states)
            _dsv41_prefill_sync(f"layer {i}", forward_batch)
        return hidden_states, prev_pre, None

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor],
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, PPProxyTensors]:
        if self.pp_group.is_first_rank:
            if input_embeds is None:
                hidden_states = self.embed_tokens(input_ids)
            else:
                hidden_states = input_embeds
            _dsv41_prefill_sync("embed", forward_batch)
            if envs.SGLANG_DEBUG_DSV41_PROBE_STATS.get():
                from sglang.srt.debug.dsv41_probe_stats import record

                record("embed", hidden_states)
            hidden_states = bcg_dsv41_hc_repeat(hidden_states, self.hc_mult)
        else:
            assert pp_proxy_tensors is not None
            hidden_states = pp_proxy_tensors["hidden_states"]
            # Unflatten 2D PP IPC tensor back to 3D mHC shape.
            if hidden_states.ndim == 2:
                hidden_states = hidden_states.view(
                    hidden_states.shape[0], self.hc_mult, self.hidden_size
                )

        if get_parallel().attn_dp_size > 1 and get_moe_a2a_backend().is_none():
            input_ids_global = torch.empty(
                (get_global_dp_buffer_len(), 1),
                dtype=input_ids.dtype,
                device=input_ids.device,
            )
            # Token ids are replicated within an attention-TP group. Use replicate
            # gather here to avoid summing duplicated ids when attention_tp_size > 1.
            # Clone because the MAX_LEN gather may zero its local input in place.
            dp_gather_replicate(
                input_ids_global, input_ids[:, None].clone(), forward_batch
            )
            input_ids_global = input_ids_global.squeeze(-1)
        else:
            input_ids_global = getattr(forward_batch, "input_ids_global", input_ids)

        capture_dspark = self.dspark_layers_to_capture is not None
        dspark_aux_hidden_states: List[torch.Tensor] = []
        # DSpark aux capture needs the per-layer eager loop (TBO's overlapped
        # execution cannot expose per-layer completed hidden states), so skip
        # TBO when capturing -- a perf-only downgrade, not a correctness one.

        # Reset Compressor's per-step freqs_cis cache from any previous step.
        for _attr in ("freqs_cis_c4", "freqs_cis_c128"):
            if hasattr(forward_batch, _attr):
                delattr(forward_batch, _attr)

        run_tbo = self._can_run_tbo(forward_batch) and not capture_dspark

        if _is_npu and not run_tbo:
            # Rope cos/sin for the whole forward: one bf16 gather per rope
            # config on the current stream, before the layer loop forks the
            # KV/Q side streams. TBO children carry their own positions and
            # recompute per layer.
            prime_rope_cos_sin(
                (
                    self.layers[i].self_attn
                    for i in range(self.start_layer, self.end_layer)
                ),
                forward_batch,
                positions,
            )

        last_pre = None
        if self.hc_pre_from_prev_sublayer:
            assert not run_tbo, "two-batch overlap is not wired for this hc scheme"
            hidden_states, last_pre, _ = self._forward_layers_hc_pre_from_prev(
                positions,
                hidden_states,
                forward_batch,
                input_ids,
                input_ids_global,
                capture_dspark,
                dspark_aux_hidden_states,
            )
        elif run_tbo:
            # Two-batch-overlap prefill (EP / mori). Cross-layer mHC fusion is
            # disabled here (each layer self-contained), so no trailing hc_post.
            hidden_states = self._forward_layers_tbo(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )
        else:
            use_fused = self.use_fused_mhc_post_pre
            prev_residual, prev_post, prev_comb = None, None, None
            last_layer = None
            for i in range(self.start_layer, self.end_layer):
                layer = self.layers[i]
                last_layer = layer
                ctx = (
                    nullcontext()
                    if check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
                    else get_global_expert_distribution_recorder().with_current_layer(i)
                )
                with ctx:
                    hidden_states, prev_residual, prev_post, prev_comb = layer(
                        positions=positions,
                        hidden_states=hidden_states,
                        forward_batch=forward_batch,
                        input_ids=input_ids,
                        input_ids_global=input_ids_global,
                        prev_residual=prev_residual,
                        prev_post=prev_post,
                        prev_comb=prev_comb,
                    )
                if capture_dspark and i in self.dspark_layers_to_capture:
                    if use_fused:
                        completed = layer.hc_post(
                            hidden_states, prev_residual, prev_post, prev_comb
                        )
                    else:
                        completed = hidden_states
                    self._store_dspark_aux_hidden(i, completed)
            if use_fused and last_layer is not None:
                hidden_states = last_layer.hc_post(
                    hidden_states, prev_residual, prev_post, prev_comb
                )

        if not self.pp_group.is_last_rank:
            # Flatten 3D mHC tensor for PP IPC.
            return PPProxyTensors({"hidden_states": hidden_states.flatten(1)})

        pre_hc_head = hidden_states.flatten(1)

        if self.hc_pre_from_prev_sublayer:
            from sglang.kernels.ops.layernorm.mhc import mhc_combine

            # The kernel widens each element to fp32 as it loads it.
            hidden_states = mhc_combine(
                pre_hc_head, last_pre, self.hc_mult, hidden_states.dtype
            )
        else:
            hidden_states = self.hc_head(
                hidden_states, self.hc_head_fn, self.hc_head_scale, self.hc_head_base
            )
        hidden_states = self.norm(hidden_states)
        if envs.SGLANG_DEBUG_DSV41_PROBE_STATS.get():
            from sglang.srt.debug.dsv41_probe_stats import record

            record("final_norm", hidden_states)
            record("pre_hc_head", pre_hc_head)
        if envs.SGLANG_DEBUG_DSV41_ALIGN_DUMP.get():
            from sglang.srt.debug.dsv41_align_dump import record_hidden, flush

            record_hidden("final_norm", hidden_states)
            flush()

        if capture_dspark:
            dspark_aux_hidden_states = self._dspark_aux_views()
            return (hidden_states, pre_hc_head), dspark_aux_hidden_states

        return hidden_states, pre_hc_head

    def _check_late_layer_tail_readers(self, forward_batch: ForwardBatch) -> None:
        # Rows outside the tail are never computed past the last kv_source layer.
        if (
            forward_batch.capture_hidden_mode == CaptureHiddenMode.FULL
            and self.dspark_layers_to_capture is None
        ):
            raise ValueError(
                "decoder SWA bounded replay cannot capture hidden states of all "
                "prompt tokens"
            )
        if forward_batch.return_logprob and any(
            start < n
            for start, n in zip(
                forward_batch.extend_logprob_start_lens_cpu,
                forward_batch.extend_seq_lens_cpu,
            )
        ):
            raise ValueError(
                "decoder SWA bounded replay cannot return logprobs of prompt tokens; "
                "set logprob_start_len to the prompt length"
            )


def _is_mxfp_checkpoint(config: DeepSeekV4Config) -> bool:
    quant = getattr(config, "quantization_config", None) or {}
    method = quant.get("quant_method")
    if method in {"compressed-tensors", "auto-round", "auto_round"}:
        return is_compressed_tensors_mxfp(quant) or (
            method != "compressed-tensors" and quant.get("data_type") == "mx_fp"
        )
    return False


class DeepseekV4ForCausalLM(nn.Module, CPBoundedTailLogits):
    supports_cuda_vmm_feature_transport = True

    @classmethod
    def get_hf_to_sglang_mapper(cls, config) -> Optional[WeightsMapper]:
        if _is_quark_checkpoint(config):
            return _QUARK_CKPT_TO_SGLANG_MAPPER
        if _is_mxfp_checkpoint(config):
            return _DeepSeekV4QuantTargetMapper()
        return None

    def __init__(
        self,
        config: DeepSeekV4Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        # DeepseekV4 enables, by default, the CK w8a8-block GEMM (MLA proj) and the
        # batched/contiguous-load rope kernels (faster on gfx95; .
        # Module-level toggles default OFF; flipped True here for DSV4
        if _is_hip:
            from sglang.kernels.ops.attention.dsv4.rope import set_batched_rope
            from sglang.srt.layers.quantization.fp8_utils import (
                set_dense_mxscale,
                set_force_ck_w8a8,
            )

            set_force_ck_w8a8(True)
            set_batched_rope(True)
            # TODO(aiter#6004): remove once ROCm/aiter#6004 is in the aiter pin
            # TODO(aiter#6029): remove once ROCm/aiter#6029 is in the aiter pin
            # TODO(aiter#6030): remove once ROCm/aiter#6030 is in the aiter pin
            from sglang.srt.models.deepseek_common.amd.aiter_intree_tune import (
                install_aiter_intree_tune,
            )

            install_aiter_intree_tune()
            if envs.SGLANG_DSV4_DENSE_MXSCALE.get():
                set_dense_mxscale(True)
        self.config = config
        self.tp_size = get_parallel().tp_size
        self.quant_config = quant_config
        self.wo_a_fp8 = wo_a_fp8_gemm_enabled(quant_config)
        self.use_npu_arch35_mxfp8_wo_a = use_npu_arch35_mxfp8_wo_a(quant_config)
        # The weight loader reads this after the build.
        self.num_fused_shared_experts = get_num_fused_shared_experts()
        model_cls = DeepseekV4Sm70Model if _is_sm70 else DeepseekV4Model
        self.model = model_cls(
            config, quant_config, prefix=add_prefix("model", prefix)
        )
        self.pp_group = get_parallel().pp_group
        self._cpu_vision_on = _dsv41_cpu_tower_on(config)
        self._cpu_vision_owner = (
            self._cpu_vision_on
            and self.pp_group.is_first_rank
            and get_parallel().tp_group.rank_in_group == 0
        )
        if self._cpu_vision_owner:
            self._install_cpu_vision(config)
        if self.pp_group.is_last_rank:
            if self.pp_group.world_size == 1 and config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                vp_group = lm_head_vp_group()
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=quant_config,
                    prefix=add_prefix("lm_head", prefix),
                    use_attn_tp_group=(
                        get_parallel().enable_dp_lm_head if vp_group is None else False
                    ),
                    tp_group=vp_group,
                )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config)
        self.capture_aux_hidden_states = False
        get_attn_tp_context().init_context(config.q_lora_rank, is_dsa=True)

        self._routed_experts_weights_of_layer = LazyValue(
            lambda: {
                layer_id: self.model.layers[layer_id].mlp.get_moe_weights()
                for layer_id in range(self.model.start_layer, self.model.end_layer)
                if isinstance(
                    self.model.layers[layer_id].mlp, deepseek_v2.DeepseekV2MoE
                )
            }
        )

        # Expose start_layer/end_layer for model_runner PP support
        self.start_layer = self.model.start_layer
        self.end_layer = self.model.end_layer

        # update_weights_from_disk/_tensor/_distributed re-enter load_weights
        # mid-serving (RL refit sends many partial batches); the prewarm and
        # its barrier must only run on the first (startup) load.
        self._mhc_prewarmed_at_load = False

    @property
    def routed_experts_weights_of_layer(self):
        return self._routed_experts_weights_of_layer.value

    def get_input_embeddings(self) -> nn.Module:
        return self.model.get_input_embeddings()

    def set_dspark_layers_to_capture(self, layer_ids: List[int]) -> None:
        if not self.pp_group.is_last_rank:
            return
        if layer_ids is None:
            raise ValueError(
                "DSPARK requires explicit layer_ids for aux hidden capture."
            )
        self.capture_aux_hidden_states = True
        self.model.dspark_layers_to_capture = list(layer_ids)
        self.model._dspark_aux_n_tok = 0
        self.model.alloc_dspark_aux_hidden()

    def alloc_dspark_aux_hidden(self, n_tok: int = 0) -> None:
        alloc = getattr(self.model, "alloc_dspark_aux_hidden", None)
        if callable(alloc):
            alloc(n_tok)

    def init_engram_history(self, num_req_slots: int, device) -> None:
        hasher = getattr(self.model, "engram_hasher", None)
        if hasher is not None:
            hasher.init_history(num_req_slots, device)

    @classmethod
    def shared_experts_fusion_disable_reason(cls, hf_config, quant_config):
        """V4 only fuses when explicitly asked to, and then the checkpoint must
        carry exactly one shared expert. Asked once per model role, before the
        model is built."""
        # Need to disable if quant precision mismatch, even if
        # --enforce-shared-experts-fusion is specified
        if quant_config is not None and not quant_config.can_fuse_shared_expert():
            return (
                "Quantization keeps shared experts at a higher precision than the "
                "routed experts, so they cannot be fused into the quantized "
                "routed-expert path."
            )
        if get_parallel().moe_ep_size > 1 and not uses_per_rank_fused_shared_slots():
            return (
                "Expert parallelism keeps only a slice of the routed experts on "
                "each rank, so the fused shared expert cannot be appended to the "
                "routed weight tensor (only DeepEP/MegaMOE per-rank shared slots "
                "support fusion under EP)."
            )
        if not get_exec().moe.enforce_shared_experts_fusion:
            return "Config does not support fused shared expert(s)."
        if hf_config.n_shared_experts != 1:
            raise ValueError(
                "DeepSeek V4 shared-experts fusion expects exactly one shared "
                f"expert, but got n_shared_experts={hf_config.n_shared_experts}."
            )
        return None

    @classmethod
    def num_fusable_shared_experts(cls, hf_config) -> int:
        """Shared experts fused as routed slots when fusion is on."""
        return hf_config.n_shared_experts or 0

    def prepare_cp_logits_inputs(
        self, input_ids: torch.Tensor, forward_batch: ForwardBatch
    ) -> CPLogitsInputs:
        if not (
            self.capture_aux_hidden_states
            and self.model.late_layer_start is not None
            and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            return CPLogitsInputs(input_ids, forward_batch)

        tail = get_attn_backend().tail_forward_metadata.late_layer_tail
        if tail is None:
            raise RuntimeError("CP bounded-tail logits require prepared tail metadata")
        logits_metadata = LogitsMetadata.from_forward_batch(forward_batch)
        logits_metadata.extend_seq_lens = tail.extend_seq_lens
        logits_metadata.extend_seq_lens_cpu = tail.extend_seq_lens_cpu
        logits_metadata.extend_logprob_start_lens_cpu = tail.extend_seq_lens_cpu
        return CPLogitsInputs(tail.rows(input_ids), logits_metadata, tail.token_indices)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> torch.Tensor:

        if envs.SGLANG_DEBUG_DSV41_PROBE_STATS.get():
            from sglang.srt.debug.dsv41_probe_stats import maybe_record_weights

            maybe_record_weights(self)
        if (
            input_embeds is None
            and self._cpu_vision_on
            and forward_batch.forward_mode.is_extend()
            and forward_batch.contains_image_inputs()
        ):
            # Clone happens inside. Engram still sees the real image_token_id.
            input_embeds = self._prepare_mm_embeddings(input_ids, forward_batch)
        with get_attn_tp_context().maybe_input_scattered(forward_batch):
            hidden_states = self.model.forward(
                input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
            )
        if not self.pp_group.is_last_rank:
            return hidden_states

        return self._postprocess_output(hidden_states, input_ids, forward_batch)

    def _get_dspark_prefill_tail(self, forward_batch):
        if (
            self.capture_aux_hidden_states
            and self.model.late_layer_start is not None
            and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            return get_attn_backend().tail_forward_metadata.late_layer_tail
        return None

    def postprocess_cp_output(self, hidden_states, forward_batch):
        """Gather the model's output layout before logits and DSpark KV injection."""
        tail = self._get_dspark_prefill_tail(forward_batch)
        full_cp_metadata = forward_batch.attn_cp_metadata
        if tail is not None:
            if tail.cp_metadata is None or tail.global_token_indices is None:
                raise RuntimeError(
                    "CP bounded replay output is missing its tail layout"
                )
            forward_batch.attn_cp_metadata = tail.cp_metadata
        try:
            aux_hidden_states = None
            if self.capture_aux_hidden_states:
                hidden_states, aux_hidden_states = hidden_states
            stream = torch.cuda.current_stream()
            hidden_states = cp_gather_after_forward(
                hidden_states, forward_batch, stream
            )
            if aux_hidden_states is not None:
                aux_hidden_states = cp_gather_after_forward(
                    aux_hidden_states, forward_batch, stream
                )
        finally:
            forward_batch.attn_cp_metadata = full_cp_metadata
        if self.capture_aux_hidden_states:
            hidden_states = hidden_states, aux_hidden_states
        return self._postprocess_output(
            hidden_states, forward_batch.input_ids, forward_batch
        )

    def _postprocess_output(self, hidden_states, input_ids, forward_batch):
        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states
        hidden_states, pre_hc_head = hidden_states

        logits_metadata = forward_batch
        tail = self._get_dspark_prefill_tail(forward_batch)
        token_indices = None
        if tail is not None:
            # CP output has been gathered into compact global request order.
            # Ordinary prefill retains the rank-local/graph tail selector.
            token_indices = tail.global_token_indices
            input_ids = (
                input_ids[token_indices]
                if token_indices is not None
                else tail.rows(input_ids)
            )
            if token_indices is None:
                token_indices = tail.token_indices
            if tail.real_rows_count is not None:
                # Fixed-capacity tail block from the prefill CUDA graph: drop padding.
                n = tail.real_rows_count
                input_ids = input_ids[:n]
                hidden_states = hidden_states[:n]
                pre_hc_head = pre_hc_head[:n]
                token_indices = token_indices[:n]
                if aux_hidden_states is not None:
                    aux_hidden_states = aux_hidden_states[:n]
            logits_metadata = LogitsMetadata.from_forward_batch(forward_batch)
            logits_metadata.extend_seq_lens = tail.extend_seq_lens
            logits_metadata.extend_seq_lens_cpu = tail.extend_seq_lens_cpu
            logits_metadata.extend_logprob_start_lens_cpu = (
                # A prompt-logprob reader's tail is its whole extend, so its start
                # stands; every other start is the extend's end.
                [
                    min(start, t)
                    for start, t in zip(
                        forward_batch.extend_logprob_start_lens_cpu,
                        tail.extend_seq_lens_cpu,
                    )
                ]
                if forward_batch.return_logprob
                else tail.extend_seq_lens_cpu
            )

        logits_kwargs = dict(
            processor=self.logits_processor,
            input_ids=input_ids,
            hidden_states=hidden_states,
            lm_head=self.lm_head,
            forward_batch=logits_metadata,
            aux_hidden_states=aux_hidden_states,
            hidden_states_before_norm=(
                None if aux_hidden_states is not None else pre_hc_head
            ),
        )
        if is_in_breakable_cuda_graph():
            out = bcg_dsv41_logits_processor(**logits_kwargs)
        else:
            out = dsv41_logits_processor(**logits_kwargs)
        if tail is not None:
            out.hidden_states_token_indices = token_indices
        if envs.SGLANG_DEBUG_DSV41_PROBE_STATS.get():
            from sglang.srt.debug.dsv41_probe_stats import (
                flush,
                record_logits,
            )

            record_logits(getattr(out, "next_token_logits", None))
            mode = getattr(forward_batch, "forward_mode", None)
            flush(tag=str(mode))
        return out

    def _setup_fp8_wo_a_scales(self, is_nextn: bool) -> None:
        from sglang.srt.layers import deep_gemm_wrapper

        platform = get_platform()
        use_deepgemm_layout = deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0 and (
            platform.is_sm90 or platform.is_sm100 or platform.is_sm120
        )
        # SM70 has no DeepGEMM wo_a path (forward uses the bf16 absorb GEMM).
        # Skip the UE8M0 layout transform so we never `import deep_gemm` here.
        if not use_deepgemm_layout and _wo_a_weight_scale_to_e8m0 is None:
            return

        if use_deepgemm_layout:
            from deep_gemm import transform_sf_into_required_layout

        if is_nextn:
            layers = [self.model.decoder]
        else:
            layers = [
                self.model.layers[layer_id]
                for layer_id in range(self.model.start_layer, self.model.end_layer)
            ]
        for layer in layers:
            attn = layer.self_attn
            G = attn.n_local_groups
            R = attn.o_lora_rank
            D = attn.wo_a.weight.shape[1]

            if _wo_a_weight_scale_to_e8m0 is not None:
                # ROCm: aiter's mxscale GEMM reads uint8 e8m0 block scales, and
                # requantizes the weight when the checkpoint's scales are not
                # already powers of two. It starts from the row-major weight
                # (and applies the layout its kernel reads itself), so check the
                # linear method honoured keep_plain_weight_layout: a preshuffled
                # weight has the same shape, dtype and strides and would only
                # show up as garbage output.
                assert not getattr(attn.wo_a, "aiter_bpreshuffled", False), (
                    "DSV4 wo_a was B-preshuffled by the fp8 linear method; the "
                    "aiter mxscale absorb GEMM needs the row-major weight"
                )
                weight, scale = _wo_a_weight_scale_to_e8m0(
                    attn.wo_a.weight.data,
                    attn.wo_a.weight_scale_inv.data,
                    G,
                    R,
                )
                attn.wo_a.weight.data = weight.view(G * R, D)
                attn.wo_a.weight_scale_inv.data = scale
                attn.wo_a.weight_scale_inv.format_ue8m0 = True
                continue

            raw_scale = attn.wo_a.weight_scale_inv.data.view(G, R // 128, D // 128)
            if use_deepgemm_layout:
                attn.wo_a.weight_scale_inv.data = transform_sf_into_required_layout(
                    raw_scale,
                    mn=R,
                    k=D,
                    recipe=(1, 128, 128),
                    num_groups=G,
                    is_sfa=False,
                )
                attn.wo_a.weight_scale_inv.format_ue8m0 = True
            else:
                attn.wo_a.weight_scale_inv.data = raw_scale.contiguous()
                attn.wo_a.weight_scale_inv.format_ue8m0 = False

    def post_load_weights(self, is_nextn=False, weight_names=None):
        if self.wo_a_fp8:
            self._setup_fp8_wo_a_scales(is_nextn)

        for module in self.modules():
            if isinstance(module, MQALayer):
                module.setup_mega_attention()

        if is_nextn:
            return
        load_gate_basis = getattr(self.quant_config, "load_engram_gate_basis", None)
        if load_gate_basis is not None:
            load_gate_basis(self.config, self.model)
        for layer_id in range(self.model.start_layer, self.model.end_layer):
            layer = self.model.layers[layer_id]
            self_attn = layer.self_attn
            if (
                self_attn.compress_ratio in (4, 128)
                and not self_attn.compressor.ape_converted
            ):
                self_attn.compressor.apply_ape_hotfix()
            if (
                self_attn.compress_ratio == 4
                and not self_attn.indexer.compressor.ape_converted
            ):
                self_attn.indexer.compressor.apply_ape_hotfix()
            self_attn.refresh_attn_sink_cache()
            layer.refresh_mhc_norm_weight_cache()
            if getattr(layer, "engram", None) is not None:
                layer.engram.embed.finish_load(label=f"layer {layer_id}")
        layers = self.model.layers
        for i, layer in enumerate(layers):
            if isinstance(layer, DeepseekV4PlatformDecoderLayer):
                layer.bind_next(layers[i + 1] if i + 1 < len(layers) else None)

    def finalize_after_quant_processing(self) -> None:
        """Pack spill-host rows after GPU Marlin rewrite, then attach the LRU.

        ``post_load_weights`` runs *inside* ``load_weights``, before
        ``process_weights_after_loading``. Host pack there produced Marlin
        ``int32 (320, 9216)`` rows while GPU ``w13`` was still checkpoint
        ``int8 (4608, 2560)``, and LRU ``_swap_row`` died on warmup.
        """
        from sglang.srt.layers.moe.dsv41_expert_spill import (
            maybe_spill_model_routed_experts,
        )

        maybe_spill_model_routed_experts(self)

    def precompile_kernels_after_loading(self) -> None:
        from sglang.srt.layers.moe.mega_moe import (
            build_mega_moe_shared_weights,
            should_fuse_mega_moe_shared_experts,
        )

        # The only deployments whose fused-collective gates can fire; registration
        # must happen eagerly here, before graph capture.
        if get_platform().is_blackwell and mhc.fused_mhc_tp_ok(get_parallel().tp_size):
            from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
                register_fused_all_reduce_comm,
            )

            register_fused_all_reduce_comm()

        for module in self.modules():
            if isinstance(
                module, deepseek_v2.DeepseekV2MoE
            ) and should_fuse_mega_moe_shared_experts(module):
                module.mega_shared_l1_weights, module.mega_shared_l2_weights = (
                    build_mega_moe_shared_weights(module.shared_experts)
                )

        if _is_gfx95_supported:
            # only MQALayer routes wo_b through _hip.fused_wo_b
            _hip.prepare_fused_wo_b(
                [m.wo_b for m in self.modules() if isinstance(m, MQALayer)]
            )

    @staticmethod
    def remap_weight_name_to_dpsk_hf_format(
        name: str,
        is_nextn: bool = False,
        num_hidden_layers: Optional[int] = None,
    ) -> str:
        # Vision, aligner, and the three image vectors keep checkpoint names.
        # The language substitutions below would turn `wqkv` / `w1` into
        # attention and MLP names the CPU tower does not have.
        if _is_dsv41_tower_weight(name):
            return name
        if name.startswith("embed."):
            return "model.embed_tokens." + name.removeprefix("embed.")
        if name.startswith("head."):
            return "lm_head." + name.removeprefix("head.")
        if name == "norm.weight":
            return "model.norm.weight"
        if name.startswith("hc_head_"):
            return "model." + name

        if is_nextn and name.startswith("mtp."):
            parts = name.split(".", 2)
            if len(parts) >= 3:
                rest = parts[2]
                nextn_spec_prefixes = [
                    "e_proj",
                    "h_proj",
                    "emb",
                    "enorm",
                    "hnorm",
                    "norm",
                    "head",
                    "hc_head",
                ]
                is_nextn_spec = any(rest.startswith(p) for p in nextn_spec_prefixes)
                if is_nextn_spec:
                    if rest.startswith("emb.tok_emb"):
                        rest = rest.replace("emb.tok_emb", "embed_tokens")
                    elif rest == "norm.weight":
                        rest = "shared_head.norm.weight"
                    elif rest.startswith("head."):
                        rest = "shared_head.head.weight"
                    elif rest == "e_proj.scale":
                        rest = "e_proj.weight_scale_inv"
                    elif rest == "h_proj.scale":
                        rest = "h_proj.weight_scale_inv"
                name = f"model.layers.{num_hidden_layers}." + rest

        if name.startswith("layers."):
            name = "model." + name
        name = name.replace(".attn.", ".self_attn.")
        name = name.replace(".ffn.", ".mlp.")
        name = name.replace(".attn_norm.", ".input_layernorm.")
        name = name.replace(".ffn_norm.", ".post_attention_layernorm.")

        # EngramEmbedding keeps `.scale`; every other quantized Linear uses
        # `.weight_scale_inv`. Official V4.1-Flash shards are inference-format
        # (`layers.N.attn`, `ffn.experts.E.w1.scale`) and hit this remap.
        if name.endswith(".scale") and ".engram.embed." not in name:
            name = name.removesuffix(".scale") + ".weight_scale_inv"

        name = name.replace(".gate.tid2eid", ".topk.tid2eid")
        # Exact `.gate.bias` only. Official ckpts also ship `.gate.bias_vl`
        # (vision-language); a substring replace would mangle it into
        # `e_score_correction_bias_vl`.
        if name.endswith(".gate.bias"):
            name = name[: -len(".gate.bias")] + ".gate.e_score_correction_bias"
        name = name.replace(".w1.", ".gate_proj.")
        name = name.replace(".w2.", ".down_proj.")
        name = name.replace(".w3.", ".up_proj.")

        return name

    def _prewarm_mhc_kernels(self) -> None:
        """One-shot MHC JIT prewarm at load time, synced across ranks.

        Runs before any forward so the compile burst stays off the serving
        path; the barrier keeps ranks from proceeding while a peer is still
        compiling. The early returns below must stay rank-uniform.
        """
        if self._mhc_prewarmed_at_load:
            return
        self._mhc_prewarmed_at_load = True
        if (
            _is_npu
            or _is_xpu
            or get_platform().is_sm70
            or not envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.get()
        ):
            return
        layer = next(
            (m for m in self.model.layers if isinstance(m, DeepseekV4DecoderLayer)),
            None,
        )
        if layer is None:
            return

        from sglang.kernels.ops.layernorm.mhc import mhc_post, prewarm_mhc_pre

        tic = time.perf_counter()
        residual = torch.zeros(
            (1, layer.hc_mult, layer.hidden_size),
            dtype=torch.bfloat16,
            device=layer.hc_attn_fn.device,
        )
        prewarm_mhc_pre(
            # Template carrying dtype/device; buckets allocate their own sizes.
            residual=residual,
            fn=layer.hc_attn_fn,
            hc_scale=layer.hc_attn_scale,
            hc_base=layer.hc_attn_base,
            rms_eps=layer.rms_norm_eps,
            hc_pre_eps=layer.hc_eps,
            hc_sinkhorn_eps=layer.hc_eps,
            hc_post_mult_value=MHC_POST_MULT_VALUE,
            sinkhorn_repeat=layer.hc_sinkhorn_iters,
            n_splits=1,
            n_splits_pre=32,
            norm_weight=layer.input_layernorm.weight.data,
            norm_eps=layer.input_layernorm.variance_epsilon,
        )
        mhc_post(
            x=residual.new_zeros((1, layer.hidden_size)),
            residual=residual,
            post_layer_mix=torch.zeros(
                (1, layer.hc_mult, 1),
                dtype=torch.float32,
                device=residual.device,
            ),
            comb_res_mix=torch.zeros(
                (1, layer.hc_mult, layer.hc_mult),
                dtype=torch.float32,
                device=residual.device,
            ),
        )
        torch.cuda.synchronize()
        compile_secs = time.perf_counter() - tic
        # Runs before init_memory_pool(); don't let transients skew pool sizing.
        torch.cuda.empty_cache()
        get_parallel().tp_group.barrier()
        logger.info(
            "DeepSeek V4 MHC prewarm at load: compile %.1fs, rank sync +%.1fs",
            compile_secs,
            time.perf_counter() - tic - compile_secs,
        )

    def checkpoint_tensor_reader(self):
        """Skip expert and Engram bytes this rank will not copy. See ``finish``."""
        from sglang.srt.model_loader.dsv4_checkpoint_read import (
            make_dsv4_checkpoint_reader,
        )

        reader = make_dsv4_checkpoint_reader(
            n_routed_experts=int(self.config.n_routed_experts),
            mtp_only=False,
            engram_rows=self._engram_checkpoint_rows(),
            use_expert_location_metadata=True,
        )
        self._checkpoint_reader = reader
        return reader

    def _engram_checkpoint_rows(self) -> Optional[dict[str, tuple[int, int]]]:
        """This rank's [start, end) rows of each Engram table, keyed by its
        checkpoint prefix: the rows EngramEmbedding._load_rows copies. None with
        one TP rank, which reads the tables whole."""
        if get_parallel().tp_size <= 1:
            return None
        rows = {}
        for layer_id in range(self.model.start_layer, self.model.end_layer):
            engram = self.model.layers[layer_id].engram
            if engram is not None:
                embed = engram.embed
                rows[f"layers.{layer_id}.engram.embed."] = (
                    embed.row_start,
                    embed.row_start + embed.rows,
                )
        return rows

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]], is_nextn=False):
        params_dict = dict(self.named_parameters())
        loaded_params: Set[str] = set()
        # The DSV4.1 CPU vision tower (set in __init__); getattr: weight-mapping
        # tests call this on a stand-in object without it.
        cpu_vision_on = getattr(self, "_cpu_vision_on", False)

        if is_nextn:
            if hasattr(self.config, "num_nextn_predict_layers"):
                num_nextn_layers = self.config.num_nextn_predict_layers
                assert num_nextn_layers == 1, "Only 1 nextn layer is supported"
                nextn_layer_id = (
                    0
                    if self.config.num_hidden_layers == 1
                    else self.config.num_hidden_layers
                )
            else:
                raise ValueError("num_nextn_predict_layers is not in the config")

        # Must mirror MQALayer.__init__'s `quantize_wo_a`: dequantizing wo_a here
        # while the layer allocated an FP8 parameter (or vice versa) fails the
        # weight loader's dtype check.
        if not (self.wo_a_fp8 or self.use_npu_arch35_mxfp8_wo_a):
            weights = _prepare_deepseek_v4_weights(
                weights,
                self.quant_config,
                mxfp_checkpoint=_is_mxfp_checkpoint(self.config),
            )

        stacked_params_mapping = DEEPSEEK_V4_STACKED_PARAMS_MAPPING

        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts + self.num_fused_shared_experts,
        )

        if is_wint4afp8_or_wint4a16_config(self.quant_config):
            expert_params_mapping += FusedMoE.make_expert_input_scale_params_mapping(
                num_experts=self.config.n_routed_experts
            )

        cache_compressor_weight = {}
        COMPRESSOR_PART = ".compressor.w"

        cache_wqkv_a_weight: dict[str, dict[str, torch.Tensor]] = {}

        def auto_weight_loader(module):
            return getattr(module, "weight_loader", default_weight_loader)

        if is_nextn:
            nextn_layer_prefix = f"model.layers.{nextn_layer_id}"
            nextn_spec_weight_names_out_of_layer = [
                "shared_head.norm",
                "shared_head.head",
                "embed_tokens",
                ".e_proj",
                "h_proj",
                "enorm",
                "hnorm",
                "hc_head_base",
                "hc_head_fn",
                "hc_head_scale",
            ]

        if self.num_fused_shared_experts > 0:
            assert self.num_fused_shared_experts == 1
            log_info_on_rank0(logger, "Shared experts fusion optimization enabled.")

        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = []
            weight_names = []
            for name, loaded_weight in weights:
                if (
                    (self.wo_a_fp8 or self.use_npu_arch35_mxfp8_wo_a)
                    and name.endswith(".wo_a.weight")
                    and loaded_weight.dtype != torch.float8_e4m3fn
                ):
                    raise ValueError(
                        f"FP8 wo_a is enabled but {name} has "
                        f"dtype {loaded_weight.dtype}, expected "
                        "torch.float8_e4m3fn. This checkpoint does not provide "
                        "a supported fp8-quantized wo_a."
                    )
                try:
                    use_async_loading = should_async_load(loaded_weight)

                    name = resolve_dsv41_weight_name(
                        name,
                        tower_on=cpu_vision_on,
                        is_nextn=is_nextn,
                        num_hidden_layers=self.config.num_hidden_layers,
                    )
                    if name is None:
                        continue
                    if _is_npu:
                        name = name.replace("weight_packed", "weight")
                    if (
                        cpu_vision_on
                        and not self._cpu_vision_owner
                        and _is_dsv41_tower_weight(name)
                    ):
                        continue

                    layer_id = get_layer_id(name)
                    if (
                        layer_id is not None
                        and hasattr(self.model, "start_layer")
                        and (
                            layer_id < self.model.start_layer
                            or layer_id >= self.model.end_layer
                        )
                    ):
                        continue
                    if (
                        self.num_fused_shared_experts > 0
                        and "mlp.shared_experts" in name
                    ):
                        name = name.replace(
                            "mlp.shared_experts",
                            f"mlp.experts.{self.config.n_routed_experts}",
                        )

                    weight_names.append(name)

                    if not is_nextn:
                        if hasattr(self.config, "num_nextn_predict_layers"):
                            num_nextn_layers = self.config.num_nextn_predict_layers
                            if num_nextn_layers > 0 and name.startswith("model.layers"):
                                name_list = name.split(".")
                                if (
                                    len(name_list) >= 3
                                    and int(name_list[2])
                                    >= self.config.num_hidden_layers
                                ):
                                    continue

                            if name.startswith("mtp"):
                                continue
                    else:
                        if "shared_head.head" in name or "embed_tokens" in name:
                            continue

                        if not name.startswith(nextn_layer_prefix):
                            continue

                        in_decoder = True
                        for weight_name in nextn_spec_weight_names_out_of_layer:
                            if weight_name in name:
                                in_decoder = False
                                name = name.replace(nextn_layer_prefix, "model")
                                break

                        if in_decoder:
                            name = name.replace(nextn_layer_prefix, "model.decoder")

                    if "rotary_emb.inv_freq" in name:
                        continue
                    for param_name, weight_name, shard_id in stacked_params_mapping:
                        if weight_name not in name:
                            continue
                        if ("mlp.experts." in name) and name not in params_dict:
                            continue
                        name = name.replace(weight_name, param_name)
                        if name.endswith(".bias") and name not in params_dict:
                            continue
                        if name not in params_dict and name.startswith("mtp"):
                            break
                        param = params_dict[name]
                        weight_loader = param.weight_loader
                        maybe_executor_submit(
                            executor=executor,
                            futures=futures,
                            use_async=use_async_loading,
                            func=weight_loader,
                            func_args=(param, loaded_weight, shard_id),
                        )
                        loaded_params.add(name)
                        break
                    else:
                        skip_unmaterialized_expert_param = False
                        for mapping in expert_params_mapping:
                            param_name, weight_name, expert_id, shard_id = mapping
                            if weight_name not in name:
                                continue
                            resolved_name = resolve_expert_param_name(
                                name.replace(weight_name, param_name), params_dict
                            )
                            if resolved_name is None:
                                skip_unmaterialized_expert_param = True
                                continue
                            param = params_dict[resolved_name]
                            weight_loader = param.weight_loader
                            maybe_executor_submit(
                                executor=executor,
                                futures=futures,
                                use_async=use_async_loading,
                                func=weight_loader,
                                func_args=(
                                    param,
                                    loaded_weight,
                                    resolved_name,
                                ),
                                func_kwargs={
                                    "shard_id": shard_id,
                                    "expert_id": expert_id,
                                },
                            )
                            loaded_params.add(resolved_name)
                            break
                        else:
                            if skip_unmaterialized_expert_param:
                                continue
                            if name.endswith(".bias") and name not in params_dict:
                                continue
                            if (
                                ".embed_tokens." in name
                                and not self.pp_group.is_first_rank
                            ):
                                continue
                            if (
                                name == "model.norm.weight"
                                and not self.pp_group.is_last_rank
                            ):
                                continue
                            if (
                                name.startswith("model.hc_head_")
                                or name == "lm_head.weight"
                            ) and not self.pp_group.is_last_rank:
                                continue
                            elif (
                                COMPRESSOR_PART in name
                                and (
                                    name.endswith(".wkv.weight")
                                    or name.endswith(".wgate.weight")
                                )
                                and (
                                    name.rsplit(".", 2)[0] + ".wkv_gate.weight"
                                )
                                in params_dict
                            ):
                                is_kv = name.endswith(".wkv.weight")
                                is_wgate = name.endswith(".wgate.weight")
                                assert is_kv != is_wgate
                                key = name.rsplit(".", 2)[0]
                                assert key.endswith(".compressor")
                                if key not in cache_compressor_weight:
                                    cache_compressor_weight[key] = (
                                        is_kv,
                                        _clone_if_runai_streamed_tensor(loaded_weight),
                                    )
                                else:
                                    assert key in cache_compressor_weight
                                    cached_is_kv, cached_weight = (
                                        cache_compressor_weight[key]
                                    )
                                    assert cached_is_kv != is_kv
                                    kv = loaded_weight if is_kv else cached_weight
                                    wgate = loaded_weight if is_wgate else cached_weight
                                    fused_weight = torch.cat([kv, wgate], dim=0)
                                    param_name = key + ".wkv_gate.weight"
                                    param = params_dict[param_name]
                                    weight_loader = auto_weight_loader(param)
                                    maybe_executor_submit(
                                        executor=executor,
                                        futures=futures,
                                        use_async=use_async_loading,
                                        func=weight_loader,
                                        func_args=(param, fused_weight),
                                    )
                                    loaded_params.add(param_name)
                                    cache_compressor_weight.pop(key)
                            elif (
                                ".compressor." not in name
                                and ".engram." not in name
                                and name.replace(".wq_a.", ".wqkv_a.").replace(
                                    ".wkv.", ".wqkv_a."
                                )
                                in params_dict
                                and (
                                    name.endswith(".wq_a.weight")
                                    or name.endswith(".wq_a.weight_scale")
                                    or name.endswith(".wq_a.weight_scale_inv")
                                    or name.endswith(".wkv.weight")
                                    or name.endswith(".wkv.weight_scale")
                                    or name.endswith(".wkv.weight_scale_inv")
                                    or name.endswith(".wq_a.qweight")
                                    or name.endswith(".wkv.qweight")
                                    or name.endswith(".wq_a.qweight_type")
                                    or name.endswith(".wkv.qweight_type")
                                )
                            ):
                                is_q = ".wq_a." in name
                                param_name = name.replace(
                                    ".wq_a." if is_q else ".wkv.", ".wqkv_a."
                                )
                                bucket = cache_wqkv_a_weight.setdefault(param_name, {})
                                shard_key = "q" if is_q else "kv"
                                assert shard_key not in bucket, (
                                    f"duplicate shard {shard_key} for {param_name}"
                                )
                                bucket[shard_key] = _clone_if_runai_streamed_tensor(
                                    loaded_weight
                                )
                                if len(bucket) == 2:
                                    fused_weight = _fuse_deepseek_v4_wqkv_a_pair(
                                        param_name, bucket
                                    )
                                    param = params_dict[param_name]
                                    weight_loader = auto_weight_loader(param)
                                    maybe_executor_submit(
                                        executor=executor,
                                        futures=futures,
                                        use_async=use_async_loading,
                                        func=weight_loader,
                                        func_args=(param, fused_weight),
                                    )
                                    loaded_params.add(param_name)
                                    cache_wqkv_a_weight.pop(param_name)
                            else:
                                if (
                                    "k_scale" in name or "v_scale" in name
                                ) and name not in params_dict:
                                    for scale in ["k_scale", "v_scale"]:
                                        if scale in name:
                                            name = name.replace(
                                                f"{scale[0]}_proj", "attn_mqa"
                                            )
                                            break
                                if name not in params_dict:
                                    if not name.startswith("mtp"):
                                        logger.warning(
                                            f"{name} not found in params_dict."
                                        )
                                    continue
                                param = params_dict[name]

                                weight_loader = auto_weight_loader(param)
                                maybe_executor_submit(
                                    executor=executor,
                                    futures=futures,
                                    use_async=use_async_loading,
                                    func=weight_loader,
                                    func_args=(param, loaded_weight),
                                )
                                loaded_params.add(name)
                except Exception as e:
                    e.add_note(f"{name=} {loaded_weight.shape=}")
                    raise

            for future in concurrent.futures.as_completed(futures):
                future.result()

        assert len(cache_compressor_weight) == 0
        assert len(cache_wqkv_a_weight) == 0, cache_wqkv_a_weight.keys()
        unloaded_params = params_dict.keys() - loaded_params

        skipped_checking_patterns = [
            "attn_mqa.k_scale",
            "attn_mqa.v_scale",
            "blockscale_swizzled",
        ]
        if not self.pp_group.is_first_rank:
            skipped_checking_patterns.append("embed_tokens")
        if not self.pp_group.is_last_rank:
            skipped_checking_patterns.append("model.norm.")
            skipped_checking_patterns.extend(["lm_head", "hc_head_"])
        if is_nextn:
            skipped_checking_patterns.extend(["lm_head", "embed_tokens"])
        unloaded_params = {
            p
            for p in unloaded_params
            if all(
                skipped_checking_pattern not in p
                for skipped_checking_pattern in skipped_checking_patterns
            )
        }
        if unloaded_params:
            logger.warning(
                f"Some weights are not initialized from checkpoints: {unloaded_params}"
            )

        reader = getattr(self, "_checkpoint_reader", None)
        if reader is not None:
            reader.finish()
        self.post_load_weights(is_nextn=is_nextn, weight_names=weight_names)

        if not is_nextn:
            self._prewarm_mhc_kernels()

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head(self, embed, head):
        del self.model.embed_tokens.weight
        del self.lm_head.weight
        self.model.embed_tokens.weight = embed
        self.lm_head.weight = head
        # Hot weight reload (RL workflows). Use the device-agnostic module
        # accessor so this works on both CUDA/HIP and NPU.
        torch.get_device_module().empty_cache()
        torch.get_device_module().synchronize()

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.n_routed_experts,
            num_groups=None,
        )

    @torch.inference_mode()
    def wants_prefill_autotune(self) -> bool:
        return getattr(self.config, "model_type", None) == "deepseek_v41"

    def autotune_prefill_kernels(self, num_tokens: int, *, dtype: torch.dtype) -> int:
        """Tune resident MXFP8 linears for every M bucket up to ``num_tokens``.
        The quant method is called directly, so no TP collectives run and no
        request/KV/draft state is touched; the runner owns the autotune context."""
        if getattr(self.config, "model_type", None) != "deepseek_v41":
            return 0
        from flashinfer.fused_moe.utils import map_to_hybrid_bucket_uncapped

        num_tokens = map_to_hybrid_bucket_uncapped(num_tokens)
        seen = set()
        # The backbone excludes vision and lm_head, whose prefill shapes differ.
        for layer in self.model.modules():
            method = getattr(layer, "quant_method", None)
            if not isinstance(method, Fp8LinearMethod):
                continue
            if not (method.use_mxfp8 or method.block_fp8_as_mxfp8):
                continue
            if method.block_fp8_as_mxfp8 and not getattr(
                layer, "block_fp8_mxfp8_ready", False
            ):
                # No swizzled MXFP8 scale buffer: these kept the block-FP8 fallback.
                continue
            backend = method.mxfp8_dense_backend
            if backend is None or not backend.is_flashinfer_cutedsl():
                continue
            if method.block_fp8_as_mxfp8:
                # Deterministic execution keeps its pinned tactic.
                method.mxfp8_prefill_autotune_min_tokens = 1
            weight = layer.weight
            if weight.numel() == 0:
                continue
            scale = layer.weight_scale_inv_swizzled
            key = (
                weight.shape,
                weight.stride(),
                weight.dtype,
                scale.shape,
                scale.stride(),
                scale.dtype,
            )
            if key in seen:
                continue
            seen.add(key)
            x = torch.zeros(
                (num_tokens, weight.shape[1]),
                dtype=dtype,
                device=weight.device,
            )
            method.apply(layer, x)
            del x
        if seen:
            logger.info(
                "FlashInfer prefill autotune: %d MXFP8 weight layouts at M=%d.",
                len(seen),
                num_tokens,
            )
        return len(seen)

    def pad_input_ids(self, input_ids, mm_inputs):
        from sglang.srt.managers.mm_utils import pad_mm_tokens

        return pad_mm_tokens(input_ids, mm_inputs)

    def _install_cpu_vision(self, config) -> None:
        from sglang.srt.models.deepseek_v41_vit import CpuAligner, CpuViT

        hidden = config.hidden_size
        self.vision = CpuViT(config)
        self.aligner = CpuAligner(config)
        self.image_start = nn.Parameter(
            torch.zeros(hidden, dtype=torch.float32, device="cpu"),
            requires_grad=False,
        )
        self.image_newline = nn.Parameter(
            torch.zeros(hidden, dtype=torch.float32, device="cpu"),
            requires_grad=False,
        )
        self.image_end = nn.Parameter(
            torch.zeros(hidden, dtype=torch.float32, device="cpu"),
            requires_grad=False,
        )
        logger.info(
            "DSV41 CPU vision: rank 0 fp32 tower, %d layers, hidden %d",
            config.vision_n_layers,
            hidden,
        )

    def _vision_device(self) -> torch.device:
        weight = getattr(self.model.embed_tokens, "weight", None)
        if isinstance(weight, torch.Tensor):
            return weight.device
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _broadcast_vision_span(self, span: Optional[torch.Tensor]) -> torch.Tensor:
        group = get_parallel().tp_group
        device = self._vision_device()
        if group.world_size == 1:
            return span
        if group.rank_in_group == 0:
            meta = torch.tensor(list(span.shape), dtype=torch.int64, device=device)
        else:
            meta = torch.empty(2, dtype=torch.int64, device=device)
        group.broadcast(meta, src=0)
        if group.rank_in_group != 0:
            span = torch.empty(
                int(meta[0]), int(meta[1]), dtype=torch.float16, device=device
            )
        group.broadcast(span, src=0)
        return span

    def _encode_cpu_vision_item(self, item) -> torch.Tensor:
        from sglang.srt.multimodal.deepseek_v41_image_processing import (
            GPU_PLAN_KEY,
            image_token_types,
            materialize_image_gpu,
        )

        h, w = int(item.n_vit_h), int(item.n_vit_w)
        pixels = torch.as_tensor(item.feature)
        plan = item.model_specific_data.get(GPU_PLAN_KEY)
        patches = materialize_image_gpu(pixels, plan) if plan is not None else pixels
        device = self._vision_device()
        r = self.config.vision_downsample_ratio
        types = image_token_types((h + r - 1) // r, (w + r - 1) // r)
        if device.type == "cuda":
            # fp16 GEMMs on rank 0. Each weight is copied for that op and dropped.
            features = self.aligner.streaming_gpu(
                self.vision.streaming_gpu(patches, h, w, device), h, w
            )
            span = torch.empty(
                (types.shape[0], self.config.hidden_size),
                device=device,
                dtype=torch.float16,
            )
            types = types.to(device)
            span[types == 0] = self.image_start.detach().to(device=device, dtype=span.dtype)
            span[types == 1] = features
            span[types == 2] = self.image_newline.detach().to(device=device, dtype=span.dtype)
            span[types == 3] = self.image_end.detach().to(device=device, dtype=span.dtype)
            torch.cuda.empty_cache()
            return span
        features = self.aligner(self.vision(patches.cpu(), h, w), h, w)
        span = torch.empty(
            (len(types), self.config.hidden_size), dtype=torch.float32
        )
        span[types == 0] = self.image_start.detach().to(device=span.device)
        span[types == 1] = features.to(device=span.device)
        span[types == 2] = self.image_newline.detach().to(device=span.device)
        span[types == 3] = self.image_end.detach().to(device=span.device)
        return span

    def get_image_feature(self, items):
        """Rank 0 runs the CPU tower. Every rank receives the fp16 span."""

        spans = []
        if self._cpu_vision_owner:
            avail = _host_mem_available_gib()
            tic = time.perf_counter()
            device_index = self._vision_device().index
            if device_index is None:
                device_index = 0
            for item in items:
                item.reconstruct(device_index, ipc_consumer_count=self.tp_size)
                spans.append(self._encode_cpu_vision_item(item))
            logger.info(
                "DSV41 vision forward: %.2fs images=%d host_available=%.2fGiB device=%s",
                time.perf_counter() - tic,
                len(items),
                avail,
                self._vision_device().type,
            )
        else:
            spans = [None] * len(items)
        if get_parallel().tp_group.world_size > 1:
            spans = [self._broadcast_vision_span(span) for span in spans]
        return spans

    def _prepare_mm_embeddings(self, input_ids, forward_batch):
        from sglang.srt.managers.mm_utils import embed_mm_inputs
        from sglang.srt.managers.req_types import MultimodalInputs

        # Keep scheduler hash IDs intact: the shared embedder clamps its input in place.
        input_embeds, _ = embed_mm_inputs(
            mm_inputs_list=[
                item if item is not None else MultimodalInputs(mm_items=[])
                for item in forward_batch.mm_inputs
            ],
            extend_prefix_lens=forward_batch.extend_prefix_lens_cpu,
            extend_seq_lens=forward_batch.extend_seq_lens_cpu,
            input_ids=input_ids.clone(),
            input_embedding=self.get_input_embeddings(),
            multimodal_model=self,
        )
        forward_batch.mm_input_embeds = input_embeds
        return input_embeds


EntryClass = [DeepseekV4ForCausalLM]


class _DeepSeekV4QuantTargetMapper(WeightsMapper):
    """Map literal quantization targets; regex targets use runtime module names."""

    def _map_name(self, key: str) -> Optional[str]:
        if key.startswith("re:"):
            return key
        mapped = remap_weight_name_to_dpsk_hf_format(f"{key}.weight").removesuffix(
            ".weight"
        )
        return super()._map_name(mapped)


def _dequant_fp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    from einops import rearrange

    assert weight.dtype == torch.float8_e4m3fn, (
        f"expected fp8_e4m3fn, got {weight.dtype}"
    )
    assert scale.dtype in (
        torch.float8_e8m0fnu,
        torch.float32,
    ), f"expected fp8_e8m0fnu or float32, got {scale.dtype}"

    # Block size is per-checkpoint (V4 128x128, V4.1 32x32); take it from the scale.
    block = weight.shape[-1] // scale.shape[-1]
    weight_f32 = rearrange(
        weight.float(), "(sn bn) (sk bk) -> sn bn sk bk", bn=block, bk=block
    )
    result = rearrange(
        weight_f32 * scale.float()[:, None, :, None], "sn bn sk bk -> (sn bn) (sk bk)"
    )

    return result.to(_wo_a_dequant_dtype())


def _clone_if_runai_streamed_tensor(tensor: torch.Tensor) -> torch.Tensor:
    if getattr(tensor, RUNAI_STREAMER_TENSOR_ATTR, False):
        return tensor.clone().detach()
    return tensor


def _dequant_fp8_wo_a_streaming(
    weights: Iterable[Tuple[str, torch.Tensor]],
    *,
    mxfp_checkpoint: bool = False,
) -> Iterable[Tuple[str, torch.Tensor]]:
    pending_weights: dict[str, torch.Tensor] = {}
    pending_scales: dict[str, tuple[str, torch.Tensor]] = {}
    saw_wo_a_scale = False
    emitted = False

    for name, tensor in weights:
        prefix, _, suffix = name.rpartition(".")
        if not prefix.endswith(".wo_a"):
            yield name, tensor
            continue

        if suffix == "weight" and (
            not mxfp_checkpoint or tensor.dtype == torch.float8_e4m3fn
        ):
            weight = tensor
            scale_entry = pending_scales.pop(prefix, None)
            if scale_entry is None:
                pending_weights[prefix] = _clone_if_runai_streamed_tensor(tensor)
                continue
            scale_suffix, scale = scale_entry
        elif suffix == "scale" or (mxfp_checkpoint and suffix == "weight_scale"):
            saw_wo_a_scale = True
            scale_suffix, scale = suffix, tensor
            weight = pending_weights.pop(prefix, None)
            if weight is None:
                pending_scales[prefix] = (
                    suffix,
                    _clone_if_runai_streamed_tensor(tensor),
                )
                continue
        else:
            yield name, tensor
            continue

        if scale_suffix == "weight_scale":
            converted = _dequant_mxfp8_wo_a(prefix, weight, scale)
        else:
            converted = _dequant_fp8(weight, scale)
        emitted = True
        yield f"{prefix}.weight", converted

    if mxfp_checkpoint and (pending_weights or pending_scales):
        missing = sorted(pending_weights.keys() | pending_scales.keys())
        raise ValueError(f"Missing DeepSeek V4 wo_a weight or scale: {missing}")
    if emitted:
        logger.info("Finished streaming dequant fp8 wo_a")
    for prefix, weight in pending_weights.items():
        assert not saw_wo_a_scale, f"{prefix}.scale is missing"
        yield f"{prefix}.weight", weight
    for prefix, (_, scale) in pending_scales.items():
        yield f"{prefix}.scale", scale


def _dequant_mxfp8_wo_a(
    prefix: str, weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_mxfp8 import (
        MXFP8_GROUP_SIZE,
        dequant_mxfp8_weight,
    )

    if (
        scale.dtype not in (torch.uint8, torch.float8_e8m0fnu)
        or weight.ndim != 2
        or weight.shape[1] % MXFP8_GROUP_SIZE
        or scale.shape != (weight.shape[0], weight.shape[1] // MXFP8_GROUP_SIZE)
    ):
        raise ValueError(
            f"Expected row-major E8M0 MXFP8 scales for {prefix}; "
            f"got {scale.dtype} scales of shape {tuple(scale.shape)} "
            f"for weight shape {tuple(weight.shape)}"
        )
    return dequant_mxfp8_weight(weight, scale)


def _dequant_fp8_wo_a(
    weights: Iterable[Tuple[str, torch.Tensor]],
) -> Iterable[Tuple[str, torch.Tensor]]:
    weights_dict = dict(weights)

    for name in list(weights_dict.keys()):
        if name not in weights_dict:
            continue
        if not name.endswith(".wo_a.weight"):
            continue
        scale_name = name.replace(".wo_a.weight", ".wo_a.scale")
        assert scale_name in weights_dict
        weight = weights_dict.pop(name)
        scale = weights_dict.pop(scale_name)
        yield name, _dequant_fp8(weight, scale)

    yield from weights_dict.items()


def _prepare_deepseek_v4_weights(
    weights: Iterable[Tuple[str, torch.Tensor]],
    quant_config: Optional[QuantizationConfig],
    *,
    mxfp_checkpoint: bool = False,
) -> Iterable[Tuple[str, torch.Tensor]]:
    """Keep Expert Pack GGUF weights on the streaming load path."""

    if quant_config is not None and quant_config.get_name() == "expert_pack":
        logger.info("Keep Expert Pack GGUF weights on the streaming load path")
        return weights
    if quant_config is not None and quant_config.get_name() == "quark":
        weights = _rename_quark_fp8_block_scales(weights)
    return _dequant_fp8_wo_a_streaming(weights, mxfp_checkpoint=mxfp_checkpoint)


def _rename_quark_fp8_block_scales(
    weights: Iterable[Tuple[str, torch.Tensor]],
) -> Iterable[Tuple[str, torch.Tensor]]:
    # Quark spells the FP8-block scale ".weight_scale" where native V4 spells it
    # ".scale" (both e8m0); MXFP4 scales are uint8 and keep their name.
    for name, tensor in weights:
        if name.endswith(".weight_scale") and tensor.dtype == torch.float8_e8m0fnu:
            name = name.removesuffix(".weight_scale") + ".scale"
        yield name, tensor


def _fuse_deepseek_v4_wqkv_a_pair(
    param_name: str, bucket: dict[str, torch.Tensor]
) -> torch.Tensor:
    """Fuse Q/KV rows while preserving their common GGUF type scalar."""

    q = bucket["q"]
    kv = bucket["kv"]
    if param_name.endswith(".qweight_type"):
        if q.numel() != 1 or kv.numel() != 1 or q.item() != kv.item():
            raise ValueError(
                f"cannot fuse different GGUF qweight types for {param_name}: "
                f"q={q.tolist()} kv={kv.tolist()}"
            )
        return q
    return torch.cat([q, kv], dim=0)

@contextmanager
def _every_row_routed(forward_batch: ForwardBatch, num_rows: int):
    # Under CP the real rows are not a prefix, so every row must be routed.
    saved = (
        forward_batch.num_token_non_padded,
        forward_batch.global_num_token_non_padded_cpu,
    )
    if saved[0] is not None:
        forward_batch.num_token_non_padded = torch.full_like(saved[0], num_rows)
    forward_batch.global_num_token_non_padded_cpu = num_rows
    try:
        yield
    finally:
        (
            forward_batch.num_token_non_padded,
            forward_batch.global_num_token_non_padded_cpu,
        ) = saved

