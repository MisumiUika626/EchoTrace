import random
import pytest
from experiments.small_models import lora_pilot as p


def test_optimizer_dropout_and_shuffle_resume_matches_uninterrupted_training(tmp_path):
    torch=pytest.importorskip('torch')
    original_rng=torch.get_rng_state();original_python=random.getstate()
    try:
        torch.manual_seed(11);random.seed(11)
        def build():
            model=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.Dropout(.3),torch.nn.Linear(4,1))
            return model,torch.optim.AdamW(model.parameters(),lr=.01)
        def step(model,opt):
            order=[0,1,2];random.shuffle(order);opt.zero_grad()
            x=torch.tensor([[1.,2.,3.],[2.,1.,0.],[0.,1.,2.]])[order]
            loss=model(x).square().mean();loss.backward();opt.step();return loss.item()
        model,opt=build();step(model,opt)
        path=tmp_path/'resume.pt'
        p.save_training_checkpoint(path,model,opt,{'updates':1,'contract':'fixed'})
        expected_losses=[step(model,opt) for _ in range(3)]
        expected={n:v.clone() for n,v in model.state_dict().items()}
        other,other_opt=build()
        restored=p.load_training_checkpoint(path,other,other_opt,expected_contract='fixed')
        assert restored['updates']==1
        assert [step(other,other_opt) for _ in range(3)]==expected_losses
        assert all(torch.equal(other.state_dict()[n],v) for n,v in expected.items())
        with pytest.raises(ValueError,match='contract'):
            p.load_training_checkpoint(path,other,other_opt,expected_contract='different')
    finally:
        torch.set_rng_state(original_rng);random.setstate(original_python)


def test_expired_formal_seed_is_not_started_even_for_one_second(monkeypatch):
    from scripts import finish_lora_runs as runner
    monkeypatch.setattr(runner,'read',lambda n:{'status':'planned','planned_seeds':[11],'completed_seeds':[],'probe_predictions_opened':False} if n=='seed-decision.json' else {'start_epoch':0,'budget_seconds':1})
    monkeypatch.setattr(runner,'save',lambda d:None)
    monkeypatch.setattr(runner.subprocess,'run',lambda *a,**k:pytest.fail('expired model worker started'))
    with pytest.raises(TimeoutError):runner.main()


def test_active_budget_ignores_wall_clock_jump(monkeypatch):
    import time
    budget={'accounting':'active_monotonic','start_monotonic':100.,'start_epoch':1000.,'budget_seconds':120.}
    monkeypatch.setattr(time,'time',lambda:999999999.)
    monkeypatch.setattr(time,'monotonic',lambda:140.)
    assert p.remaining_budget_seconds(budget)==80.
