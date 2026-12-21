import torch
from scripts.c_features import dispersion, fusion


def test_minimal_variance():
    # Same mean 1.5, but only the second distribution is overdispersed.
    p = torch.tensor([[0., .5, .5, 0.], [.5, 0., 0., .5]])
    d = dispersion(p.log())
    torch.testing.assert_close(d[:,2], torch.tensor([0.,2.]))
    torch.testing.assert_close(d[0,0], d[1,0])


def test_fusion_budget():
    for step in (1,2):
        branch = fusion(step)
        assert sum(p.numel() for p in branch.parameters()) == 4672
        assert branch(torch.zeros(1,64,8*step,8*step)).shape == (1,64,8,8)
