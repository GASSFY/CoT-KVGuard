import numpy as np
import torch

from calib.routing_audit import decompose, quota_map


def test_attention_chain_and_shift():
    rng = torch.Generator().manual_seed(17)
    z, d = torch.randn(2,128,29,dtype=torch.float64,generator=rng)
    z[:,-4:] = -torch.inf
    far = torch.arange(29)<11
    split = decompose(z,d,far)
    expected = (z.softmax(-1)*(z.log_softmax(-1)-(z+d).log_softmax(-1)).nan_to_num()).sum(-1)
    torch.testing.assert_close(split[:,1:].sum(-1),expected)
    torch.testing.assert_close(split,decompose(z,d+9,far))
    assert split.min()>-1e-12
    only_gate = decompose(z,far.double(),far)
    assert only_gate[:,2:].abs().max()<1e-12
    assert only_gate[:,1].min()>0


def test_preserve_tiers():
    ref = np.array([[2,1,0],[0,1,0]])
    score = torch.tensor([[1.,4.,3.],[5.,2.,6.]])
    out = quota_map(score,ref)
    np.testing.assert_array_equal(out,[[0,1,0],[1,0,2]])
