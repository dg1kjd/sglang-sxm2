"""compressed-tensors W4A16 (int4 symmetric, group 128) on SM70 (V100).

- scheme selection: on SM70 the WNA16 branch picks SM70CompressedTensorsWNA16,
  min capability 70; asymmetric, actorder, 8-bit, channelwise and other group
  sizes raise instead of reaching the SM80-only Marlin stubs;
- parity: every per-rank linear of the Sophon thinker (TP4) at M in
  {1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 64, 128, 512, 2048} (all three kernels of the
  dispatch) vs fp32 x @ dequant(W).T from the checkpoint-format tensors, random
  weights;
- loader: one real layer per fused type of the 4-bit Sophon thinker checkpoint
  (attention qkv with the output gate, GDN in_proj_qkv + in_proj_z, MLP
  gate/up, and the row-parallel o_proj / out_proj / down_proj), built with the
  model's linear classes and packed loaders at simulated TP ranks 0..3: identity
  inputs give the fp32-dequantized checkpoint slice bit for bit on every kernel,
  and random inputs stay within fp16 level. Skipped when the checkpoint is absent.

Not registered for GPU CI (V100 worktree only).
"""

from __future__ import annotations

import json
import os
import unittest

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(
    est_time=300,
    stage="base-b",
    runner_config="1-gpu-large",
    disabled="SM70 V100 worktree only; do not register GPU CI",
)

G = 128
SHAPES = {  # per-rank (N, K) at TP4
    "qkv_proj": (3584, 5120),
    "o_proj/out_proj": (5120, 1536),
    "in_proj_qkvz": (4096, 5120),
    "gate_up_proj": (8704, 5120),
    "down_proj": (5120, 4352),
}
MS = (1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 64, 128, 512, 2048)
CKPT = os.path.expanduser("~/models/Sophon-Realtime-v2-29B-4bit/thinker")
PACKED_MODULES = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
    "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
    "in_proj_ba": ["in_proj_b", "in_proj_a"],
}


def _sm70() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 0)


def _pack(codes: torch.Tensor) -> torch.Tensor:
    """compressed-tensors pack_to_int32: nibble i of word w = column 8w + i."""
    n, k = codes.shape
    shifts = torch.arange(0, 32, 4, device=codes.device, dtype=torch.int32)
    packed = (codes.view(n, k // 8, 8).to(torch.int32) << shifts).sum(-1, dtype=torch.int64)
    return torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)


def _dequant(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(0, 32, 4, device=packed.device, dtype=torch.int32)
    codes = ((packed.unsqueeze(-1) >> shifts) & 15).reshape(packed.shape[0], -1)
    return (codes - 8).float() * scale.float().repeat_interleave(G, 1)


def _rel(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.float() - ref).abs().max() / ref.abs().max()).item()


def _scheme(**overrides):
    from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_sm70 import (
        SM70CompressedTensorsWNA16,
    )

    kwargs = dict(strategy="group", num_bits=4, group_size=128, symmetric=True, actorder=None)
    kwargs.update(overrides)
    return SM70CompressedTensorsWNA16(**kwargs)


@unittest.skipUnless(_sm70(), "SM70 (V100) only")
class TestCompressedTensorsWNA16SM70(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_sm70 import (
            sm70_wna16_backend_available,
        )

        if not sm70_wna16_backend_available():
            raise unittest.SkipTest("prebuilt SM70 TurboMind ops unavailable")

    def test_scheme_selection_and_capability(self):
        from compressed_tensors.quantization import ActivationOrdering

        from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
            CompressedTensorsConfig,
        )
        from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_sm70 import (
            SM70CompressedTensorsWNA16,
        )

        def config(**weights):
            w = dict(num_bits=4, type="int", symmetric=True, strategy="group",
                     group_size=128, dynamic=False, actorder=None)
            w.update(weights)
            return CompressedTensorsConfig.from_config({
                "quant_method": "compressed-tensors",
                "format": "pack-quantized",
                "config_groups": {"group_0": {"targets": ["Linear"], "weights": w}},
                "ignore": [],
            })

        def scheme_for(cfg):
            from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
                QuantizationArgs,
            )

            weights = cfg.target_scheme_map["Linear"]["weights"]
            assert isinstance(weights, QuantizationArgs)
            return cfg._get_scheme_from_parts(weights, None)

        scheme = scheme_for(config())
        self.assertIsInstance(scheme, SM70CompressedTensorsWNA16)
        self.assertEqual(scheme.get_min_capability(), 70)
        cfg = config()
        cfg._check_scheme_supported(scheme.get_min_capability())

        for overrides, match in (
            (dict(symmetric=False), "asymmetric"),
            (dict(actorder="group"), "actorder"),
            (dict(num_bits=8), "num_bits=8"),
            (dict(strategy="channel", group_size=None), "strategy=channel"),
            (dict(group_size=64), "group_size=64"),
        ):
            with self.subTest(**{k: str(v) for k, v in overrides.items()}):
                with self.assertRaisesRegex(NotImplementedError, match):
                    scheme_for(config(**overrides))
        with self.assertRaisesRegex(NotImplementedError, "actorder"):
            _scheme(actorder=ActivationOrdering.WEIGHT)

    def test_rejects_unsupported_layers(self):
        layer = torch.nn.Module()
        kwargs = dict(output_size=1024, input_size=1024, output_partition_sizes=[1024],
                      input_size_per_partition=1024, weight_loader=lambda *a, **k: None)
        with self.assertRaisesRegex(NotImplementedError, "float16"):
            _scheme().create_weights(layer, params_dtype=torch.bfloat16, **kwargs)
        kwargs["output_partition_sizes"] = [1000]
        with self.assertRaisesRegex(NotImplementedError, "N % 32"):
            _scheme().create_weights(layer, params_dtype=torch.float16, **kwargs)

    def _layer(self, n: int, k: int, packed: torch.Tensor, scale: torch.Tensor):
        layer = torch.nn.Module()
        scheme = _scheme()
        with torch.device("cuda"):
            scheme.create_weights(
                layer, output_size=n, input_size=k, output_partition_sizes=[n],
                input_size_per_partition=k, params_dtype=torch.float16,
                weight_loader=lambda *a, **kw: None,
            )
        layer.weight_packed.data.copy_(packed)
        layer.weight_scale.data.copy_(scale)
        layer.weight_shape.weight_loader(
            layer.weight_shape, torch.tensor([n, k], dtype=torch.int32)
        )
        scheme.process_weights_after_loading(layer)
        self.assertEqual(layer.weight_shape.tolist(), [n, k])
        self.assertEqual(layer.weight_packed.numel(), 0)  # checkpoint copy freed
        return scheme, layer

    def test_parity_random_weights(self):
        for name, (n, k) in SHAPES.items():
            gen = torch.Generator(device="cuda").manual_seed(n * 7 + k)
            codes = torch.randint(0, 16, (n, k), generator=gen, device="cuda")
            scale = torch.rand(n, k // G, generator=gen, device="cuda") * 0.03 + 0.002
            scale = scale.to(torch.bfloat16).to(torch.float16)
            packed = _pack(codes)
            dequant = _dequant(packed, scale)
            scheme, layer = self._layer(n, k, packed, scale)
            w16 = dequant.half()
            bias = torch.randn(n, device="cuda", dtype=torch.float16)
            for m in MS:
                with self.subTest(shape=name, m=m):
                    # Seeded: at some prefill shapes cuBLAS reduces split-K partials in fp16, so the bound is draw-dependent.
                    torch.manual_seed(1000 * m + k)
                    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
                    ref = x.float() @ dequant.t()
                    out = scheme.apply_weights(layer, x, None)
                    err, cublas = _rel(out, ref), _rel(F.linear(x, w16), ref)
                    self.assertLess(err, 2e-3)
                    self.assertLess(err, 2 * cublas + 2e-4, f"cuBLAS {cublas:.2e}")
                    if m in (1, 64, 512):
                        out_b = scheme.apply_weights(layer, x.view(1, m, k), bias)
                        self.assertEqual(out_b.shape, (1, m, n))
                        torch.testing.assert_close(out_b[0], out + bias, rtol=0, atol=0)
            self.assertEqual(scheme.apply_weights(layer, x[:0], None).shape, (0, n))

    def test_misaligned_and_strided_inputs(self):
        n, k = SHAPES["o_proj/out_proj"]
        codes = torch.randint(0, 16, (n, k), device="cuda")
        scale = (torch.rand(n, k // G, device="cuda") * 0.03 + 0.002).half()
        scheme, layer = self._layer(n, k, _pack(codes), scale)
        for m in (1, 8, 32, 64, 512):
            x = torch.randn(m, k, device="cuda", dtype=torch.float16)
            want = scheme.apply_weights(layer, x, None)
            buf = torch.empty(m * k + 1, device="cuda", dtype=torch.float16)
            shifted = buf[1:].view(m, k)  # contiguous, 2 bytes off 16-byte alignment
            shifted.copy_(x)
            wide = torch.zeros(m, 2 * k, device="cuda", dtype=torch.float16)
            wide[:, :k] = x  # row stride 2K
            for xin in (shifted, wide[:, :k]):
                with self.subTest(m=m, contiguous=xin.is_contiguous()):
                    torch.testing.assert_close(
                        scheme.apply_weights(layer, xin, None), want, rtol=0, atol=0
                    )


@unittest.skipUnless(_sm70(), "SM70 (V100) only")
@unittest.skipUnless(os.path.isdir(CKPT), f"checkpoint {CKPT} not present")
class TestCompressedTensorsWNA16SM70Loader(CustomTestCase):
    """Real layers of the 4-bit Sophon thinker through the model's linears."""

    @classmethod
    def setUpClass(cls):
        from safetensors import safe_open

        from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_sm70 import (
            sm70_wna16_backend_available,
        )

        if not sm70_wna16_backend_available():
            raise unittest.SkipTest("prebuilt SM70 TurboMind ops unavailable")
        with open(os.path.join(CKPT, "config.json")) as f:
            cls.qcfg = json.load(f)["quantization_config"]
        with open(os.path.join(CKPT, "model.safetensors.index.json")) as f:
            index = json.load(f)["weight_map"]

        def get(name):
            with safe_open(os.path.join(CKPT, index[name]), "pt", device="cpu") as f:
                return f.get_tensor(name)

        cls.get = staticmethod(get)

    def setUp(self):
        from sglang.srt.runtime_context import reset_context

        reset_context()
        self.addCleanup(reset_context)

    def _specs(self, qc):
        from sglang.srt.layers.linear import (
            MergedColumnParallelLinear,
            QKVParallelLinear,
            RowParallelLinear,
        )

        gdn = "language_model.model.layers.0.linear_attn."
        mlp = "language_model.model.layers.0.mlp."
        attn = "language_model.model.layers.3.self_attn."
        return {
            # name: (build, [(checkpoint tensor, shard id)], {tensor: logical split},
            #        row parallel)
            "qkv_proj": (
                lambda: QKVParallelLinear(5120, 256, 48, 4, bias=False, quant_config=qc, params_dtype=torch.float16,
                                          prefix="model.layers.3.self_attn.qkv_proj"),
                [(attn + "q_proj", "q"), (attn + "k_proj", "k"), (attn + "v_proj", "v")],
                None, False),
            "in_proj_qkvz": (
                lambda: MergedColumnParallelLinear(5120, [2048, 2048, 6144, 6144], bias=False, params_dtype=torch.float16,
                                                   quant_config=qc,
                                                   prefix="model.layers.0.linear_attn.in_proj_qkvz"),
                [(gdn + "in_proj_qkv", (0, 1, 2)), (gdn + "in_proj_z", 3)],
                {gdn + "in_proj_qkv": [2048, 2048, 6144]}, False),
            "gate_up_proj": (
                lambda: MergedColumnParallelLinear(5120, [17408, 17408], bias=False, quant_config=qc, params_dtype=torch.float16,
                                                   prefix="model.layers.0.mlp.gate_up_proj"),
                [(mlp + "gate_proj", 0), (mlp + "up_proj", 1)], None, False),
            "o_proj": (
                lambda: RowParallelLinear(6144, 5120, bias=False, quant_config=qc, params_dtype=torch.float16, reduce_results=False,
                                          prefix="model.layers.3.self_attn.o_proj"),
                [(attn + "o_proj", None)], None, True),
            "out_proj": (
                lambda: RowParallelLinear(6144, 5120, bias=False, quant_config=qc, params_dtype=torch.float16, reduce_results=False,
                                          prefix="model.layers.0.linear_attn.out_proj"),
                [(gdn + "out_proj", None)], None, True),
            "down_proj": (
                lambda: RowParallelLinear(17408, 5120, bias=False, quant_config=qc, params_dtype=torch.float16, reduce_results=False,
                                          prefix="model.layers.0.mlp.down_proj"),
                [(mlp + "down_proj", None)], None, True),
        }

    def test_tp4_ranks(self):
        from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
            CompressedTensorsConfig,
        )
        from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_sm70 import (
            SM70CompressedTensorsWNA16,
        )
        from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet
        from sglang.srt.runtime_context import SpawnRanks, reset_context
        from sglang.srt.server_args import ServerArgs
        from sglang.test.parallel_groups import publish

        qc = CompressedTensorsConfig.from_config(self.qcfg)
        qc.packed_modules_mapping = PACKED_MODULES
        full = {}
        for name, (build, sources, splits, row) in self._specs(qc).items():
            # The full fp32 dequant of each checkpoint tensor, split by logical shard.
            parts = []
            for src, _ in sources:
                w = _dequant(self.get(src + ".weight_packed").cuda(),
                             self.get(src + ".weight_scale").cuda())
                parts.extend(w.split(splits[src]) if splits and src in splits else [w])
            full[name] = parts
            for rank in range(4):
                with self.subTest(layer=name, rank=rank):
                    reset_context()
                    publish(ServerArgs(model_path="dummy", tp_size=4), role="test",
                            ranks=SpawnRanks(world_rank=rank))
                    with torch.device("cuda"):
                        layer = build()
                    self.assertIsInstance(layer.scheme, SM70CompressedTensorsWNA16)
                    if name == "in_proj_qkvz":
                        Qwen3_5GatedDeltaNet._bind_packed_weight_loaders(layer)
                    for src, shard in sources:
                        for p in ("weight_packed", "weight_scale", "weight_shape"):
                            param = getattr(layer, p)
                            tensor = self.get(f"{src}.{p}")
                            if shard is None:
                                param.weight_loader(param, tensor)
                            else:
                                param.weight_loader(param, tensor, shard)
                    layer.quant_method.process_weights_after_loading(layer)
                    if row:
                        ref = parts[0].chunk(4, dim=1)[rank]
                    else:
                        ref = torch.cat([p.chunk(4)[rank] for p in parts])
                    n, k = ref.shape
                    eye = torch.eye(k, device="cuda", dtype=torch.float16)
                    want = ref.t().half()
                    # M = K (dequant + cuBLAS), 128 (TurboMind), 32 and 8 (small-M).
                    for m in (k, 128, 32, 8):
                        out = layer.quant_method.apply(layer, eye[:m])
                        torch.testing.assert_close(out, want[:m], rtol=0, atol=0)
                    for m in (1, 8, 17, 64, 512):
                        x = torch.randn(m, k, device="cuda", dtype=torch.float16)
                        err = _rel(layer.quant_method.apply(layer, x), x.float() @ ref.t())
                        self.assertLess(err, 2e-3)
                    del layer


if __name__ == "__main__":
    unittest.main()
