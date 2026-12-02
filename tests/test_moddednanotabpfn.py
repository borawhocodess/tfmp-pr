import torch

from tfmplayground.models.moddednanotabpfn import ThinkingRows


def test_thinking_rows_match_concatenation():
    """one buffer gives the same table and dtype as the three torch.cat calls it replaced"""
    torch.manual_seed(0)
    rows = ThinkingRows(num_thinking_rows=4, e=8)
    x = torch.randn(2, 10, 5, 8, dtype=torch.bfloat16)
    y = torch.randn(2, 10, 1, 8, dtype=torch.bfloat16)
    out, sep = rows(x, y, sep=6)
    thinking = rows.row_tokens.unsqueeze(0).unsqueeze(2).expand(2, -1, 6, -1)
    expected = torch.cat([thinking, torch.cat([x, y], 2)], dim=1)
    assert sep == 10
    assert out.dtype == expected.dtype == torch.float32
    assert torch.equal(out, expected)
