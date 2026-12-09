"""A5 W4A8 channel-scale regression, comparing the real kernel with CPU matmul."""

import torch
import torch_npu  # noqa: F401
import sglang.srt.layers.quantization  # noqa: F401
from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
    NPUW4A8Int8MoEMethod,
)

torch.npu.set_device(0)
torch.manual_seed(17)
for k, n in [(512, 256), (5120, 4608), (2304, 5120)]:
    e = 2
    w = torch.randint(-8, 8, (e, k, n), dtype=torch.int8)
    packed = (
        (
            (w[..., 0::2].to(torch.int16) & 15)
            | ((w[..., 1::2].to(torch.int16) & 15) << 4)
        )
        .to(torch.uint8)
        .view(torch.int8)
    )
    x = torch.randint(-20, 21, (4, k), dtype=torch.int8)
    scale = torch.rand((e, n)) * 0.02 + 0.01
    ps = torch.rand(4) * 0.3 + 0.1
    for prefix in ["w13", "w2"]:
        layer = torch.nn.Module()
        layer.moe_tp_size = 1
        layer.moe_tp_rank = 0

        def param(name, tensor):
            layer.register_parameter(
                prefix + name, torch.nn.Parameter(tensor.npu(), requires_grad=False)
            )

        param("_weight", packed.transpose(1, 2).contiguous())
        param("_weight_scale", scale.unsqueeze(-1))
        param("_scale_bias", torch.zeros((e, n, 1)))
        method = NPUW4A8Int8MoEMethod(is_per_channel_weight=True)
        method.process_weights_after_loading(layer, prefix)
        out = method.apply(
            layer,
            x.npu(),
            torch.tensor([2, 2], dtype=torch.int64, device="npu"),
            ps.npu(),
            torch.bfloat16,
            prefix,
            1,
        )
        torch.npu.synchronize()
        expected = torch.cat(
            [
                (x[i * 2 : i * 2 + 2].float() @ w[i].float())
                * scale[i]
                * ps[i * 2 : i * 2 + 2, None]
                for i in range(e)
            ]
        ).bfloat16()
        torch.testing.assert_close(out.cpu(), expected, rtol=0.02, atol=0.25)
        print(
            "PASS",
            prefix,
            k,
            n,
            "max_abs",
            float((out.cpu().float() - expected.float()).abs().max()),
            flush=True,
        )
