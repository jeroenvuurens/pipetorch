"""Tests that need a CUDA card. They are skipped on machines without one.

On a shared server, limit the cards: CUDA_VISIBLE_DEVICES=3,4 pytest tests
The tests that spread models over cards need two of them.
"""
import pytest
import torch
from torch import nn

from pipetorch import devices
from pipetorch.train import Trainer

from conftest import linear

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA card')


def make(db, **kwargs):
    return Trainer(linear(), nn.MSELoss(), db=db, silent=True, **kwargs)


def losses(trainer):
    return [t.metrics_optimum('loss')['loss'] for t in trainer.alltrainers]


def test_single_model_trains_on_gpu(regression_db):
    t = make(regression_db, lr=0.1)
    t.train(5, pbar=False)
    assert t.device.type == 'cuda'
    assert next(t.model.parameters()).is_cuda
    assert losses(t)[0] < 0.1


def test_checkout_on_gpu(regression_db):
    t = make(regression_db, lr=0.1)
    t.train(2, pbar=False)
    weights = t.model.weight.detach().clone()
    t.commit('a')
    t.train(2, pbar=False)
    t.checkout('a')
    assert (t.model.weight.detach() == weights).all()


def test_cotrain_on_gpu(regression_db):
    lead = make(regression_db, lr=0.1)
    lead.cotrain(linear(), nn.MSELoss(), lr=0.001)
    lead.train(5, pbar=False)
    fast, slow = losses(lead)
    assert fast < slow
    assert all(next(t.model.parameters()).is_cuda for t in lead.alltrainers)


def test_cotraining_equals_training_alone(regression_db):
    torch.manual_seed(1)
    model = linear()
    start = {k: v.clone() for k, v in model.state_dict().items()}
    alone = Trainer(model, nn.MSELoss(), db=regression_db, silent=True, lr=0.05)
    torch.manual_seed(2)  # the same order of the data for both
    alone.train(3, pbar=False)

    model = linear()
    model.load_state_dict(start)
    lead = Trainer.multi(model, nn.MSELoss(), db=regression_db, lrs=[0.05, 0.01], silent=True)
    torch.manual_seed(2)
    lead.train(3, pbar=False)
    torch.testing.assert_close(lead.model.weight.cpu(), alone.model.weight.cpu(), atol=1e-4, rtol=0)


def test_many_cotrainers(regression_db):
    lead = Trainer.multi(linear(), nn.MSELoss(), db=regression_db,
                         lrs=[0.1 / (i + 1) for i in range(20)], silent=True)
    lead.train(3, pbar=False)
    assert len(losses(lead)) == 20


two_cards = pytest.mark.skipif(torch.cuda.device_count() < 2, reason='needs two CUDA cards')


def test_cotraining_can_be_limited_to_one_card(regression_db, monkeypatch, tmp_path):
    (tmp_path / 'pipetorch.ini').write_text('[gpu]\nmax_gpus = 1\n')
    monkeypatch.setattr(devices, 'CONFIG_FILE', str(tmp_path / 'pipetorch.ini'))
    lead = Trainer.multi(linear(), nn.MSELoss(), db=regression_db,
                         lrs=[0.1, 0.05, 0.01, 0.005], silent=True)
    lead.train(1, pbar=False)
    assert len({t.device for t in lead.alltrainers}) == 1



@two_cards
def test_cotraining_spreads_over_cards(regression_db, monkeypatch, tmp_path):
    monkeypatch.setattr(devices, 'CONFIG_FILE', str(tmp_path / 'no.ini'))
    lead = Trainer.multi(linear(), nn.MSELoss(), db=regression_db,
                         lrs=[0.1, 0.05, 0.01, 0.005], silent=True)
    lead.train(5, pbar=False)
    assert len({t.device for t in lead.alltrainers}) == 2
    assert all(next(t.model.parameters()).device == t.device for t in lead.alltrainers)
    assert len(losses(lead)) == 4


@two_cards
@pytest.mark.parametrize('cotrainer_hidden', [0, 64])
def test_spread_cotraining_equals_training_alone(regression_db, monkeypatch, tmp_path, cotrainer_hidden):
    # with a larger cotrainer, the lead is the one that moves to the second card
    monkeypatch.setattr(devices, 'CONFIG_FILE', str(tmp_path / 'no.ini'))

    def model(hidden):
        torch.manual_seed(1)
        if not hidden:
            return linear()
        return nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def alone(hidden, lr):
        t = Trainer(model(hidden), nn.MSELoss(), db=regression_db, silent=True, lr=lr)
        torch.manual_seed(2)
        t.train(3, pbar=False)
        return t

    expected = [alone(0, 0.05), alone(cotrainer_hidden, 0.01)]
    lead = Trainer(model(0), nn.MSELoss(), db=regression_db, silent=True, lr=0.05)
    lead.cotrain(model(cotrainer_hidden), nn.MSELoss(), lr=0.01)
    torch.manual_seed(2)
    lead.train(3, pbar=False)

    assert len({t.device for t in lead.alltrainers}) == 2
    for together, single in zip(lead.alltrainers, expected):
        for a, b in zip(together.model.parameters(), single.model.parameters()):
            torch.testing.assert_close(a.cpu(), b.cpu(), atol=1e-4, rtol=0)


def test_plotting_leaves_the_trained_model_on_the_cpu(regression_db):
    model = linear()
    t = Trainer(model, nn.MSELoss(), db=regression_db, silent=True)
    t.train(2, lr=0.1, pbar=False)
    assert not model.weight.is_cuda
    t.curves()
    t.validation_curve()
    assert not model.weight.is_cuda
