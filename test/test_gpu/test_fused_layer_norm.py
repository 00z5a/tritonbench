import unittest
from unittest import mock

import torch
import torch.nn.functional as F
import triton
from tritonbench.operators.layer_norm import fused_triton
from tritonbench.utils.env_utils import get_num_sms


class FusedLayerNormBackwardTest(unittest.TestCase):
    def _check(self, rows: int, cols: int = 1024) -> None:
        torch.manual_seed(5)
        x = torch.randn(rows, cols, device="cuda", requires_grad=True)
        weight = torch.rand(cols, device=x.device, requires_grad=True)
        # The fused kernel has no bias term, so compare against a zero bias.
        bias = torch.zeros(cols, device=x.device, requires_grad=True)
        y = fused_triton.layer_norm(x, (cols,), weight, bias, 1e-5)
        gold = F.layer_norm(x, (cols,), weight, bias, 1e-5)
        dy = torch.randn_like(y)
        want = torch.autograd.grad(gold, (x, weight), dy)
        got = torch.autograd.grad(y, (x, weight), dy)
        torch.testing.assert_close(y, gold)
        for actual, expected in zip(got, want, strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)

    def test_fewer_rows_than_program_heuristic(self):
        # Under 8 rows per SM the row block used to round down to zero.
        self._check(rows=7)

    def test_row_block_smaller_than_m_increment(self):
        # Two rows per program, while each iteration loads 16 rows.
        kernel = fused_triton._layer_norm_bwd_dx_fused
        config = triton.Config({"M_INCREMENT": 16}, num_warps=4)
        with (
            mock.patch.object(kernel, "configs", [config]),
            mock.patch.dict(kernel.cache, clear=True),
        ):
            self._check(rows=16 * get_num_sms())


if __name__ == "__main__":
    unittest.main()
