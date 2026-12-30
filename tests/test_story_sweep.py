import torch
import pytest

from data.tokenize import PAD
from experiments.story_sweep import observed_loss
from minibasil.config import config
from minibasil.modeling.network import Transformer
from minibasil.runtime import seed_all
from training.objectives import objective


@pytest.mark.parametrize("family",["ce","duo"])
def test_instrumentation_is_inert(family):
    model=Transformer(config("configs/debug.toml")[0])
    ids=torch.randint(10,4096,(3,24))
    ids[0,-1]=PAD
    valid=torch.ones_like(ids,dtype=torch.bool)
    valid[:,:8]=False
    seed_all(90)
    ref,_=objective(model,ids,valid,4,.9,ignore_pad=True,denoising_loss=family)
    grad=torch.autograd.grad(ref.sum()/47,model.head.weight)[0]
    seed_all(90)
    loss,per,obs,mask=observed_loss(model,ids,valid,family,"fp32")
    assert mask.sum()==47 and not per[~mask].any()
    assert torch.equal(ref,per)
    assert torch.equal(grad,torch.autograd.grad(loss,model.head.weight)[0])
    assert torch.equal(obs["xt"][:,:8],ids[:,:8])
    assert not obs["sigma"][:,:8].any()
    assert not obs["sigma"].reshape(3,3,8).diff(dim=2).any()
    assert not model._forward_pre_hooks
