import warnings

import pytest
import torch
from torch import nn
from sklearn.metrics import r2_score

from pipetorch.train import Trainer

from conftest import linear


def make(db, **kwargs):
    return Trainer(linear(), nn.MSELoss(), db=db, gpu=False, silent=True, **kwargs)


def test_learns_linear_regression(regression_db):
    t = make(regression_db, metrics=[r2_score], lr=0.1)
    t.train(10, pbar=False)
    optimum = t.metrics_optimum('r2_score')
    assert optimum['r2_score'] > 0.99


def test_predict_shape(regression_db):
    t = make(regression_db)
    t.train(1, pbar=False)
    X = regression_db.valid_dl.dataset[:][0]
    assert t.predict(X).shape == (len(X), 1)


def test_save_and_load_state(regression_db, tmp_path):
    t = make(regression_db, lr=0.1)
    t.train(2, pbar=False)
    weights = t.model.weight.detach().clone()
    t.commit('a')
    t.train(2, pbar=False)
    t.checkout('a')
    assert (t.model.weight.detach() == weights).all()


def test_cotrain_registers(regression_db):
    lead = make(regression_db)
    lead.cotrain(linear(), nn.MSELoss(), lr=0.1, gpu=False)
    assert len(lead.cotrainers) == 1


def test_multi_creates_trainers(regression_db):
    lead = Trainer.multi(linear(), nn.MSELoss(), db=regression_db,
                         lrs=[0.1, 0.01], gpu=False, silent=True)
    assert len(lead.alltrainers) == 2


def test_cotrain_trains_all_models_on_cpu(regression_db):
    lead = make(regression_db, lr=0.1)
    lead.cotrain(linear(), nn.MSELoss(), lr=0.1, gpu=False)
    before = [t.model.weight.detach().clone() for t in lead.alltrainers]
    lead.train(1, pbar=False)
    for t, w in zip(lead.alltrainers, before):
        assert not (t.model.weight.detach() == w).all()


def test_default_gpu_setting_falls_back_to_cpu(regression_db):
    if torch.cuda.is_available():
        pytest.skip('this machine has a GPU')
    t = Trainer(linear(), nn.MSELoss(), db=regression_db, silent=True)
    t.train(1, pbar=False)
    assert t.device.type == 'cpu'


def test_multi_trains_with_default_gpu_setting_on_cpu(regression_db):
    if torch.cuda.is_available():
        pytest.skip('this machine has a GPU')
    lead = Trainer.multi(linear(), nn.MSELoss(), db=regression_db,
                         lrs=[0.1, 0.001], silent=True)
    lead.train(3, pbar=False)
    fast, slow = [t.metrics_optimum('loss')['loss'] for t in lead.alltrainers]
    assert fast < slow


def test_session_can_be_resumed_after_halting_the_notebook(regression_db, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    halted = []
    monkeypatch.setattr(Trainer, 'halt_notebook', staticmethod(lambda: halted.append(True)))
    t = make(regression_db, lr=0.1)
    t.train(2, pbar=False, halt_notebook=True)
    assert halted and 'calling trainer.load()' in capsys.readouterr().out
    resumed = make(regression_db, lr=0.1)
    resumed.load()
    assert resumed.epochid == t.epochid
    assert (resumed.model.weight == t.model.weight).all()


def test_warns_when_training_too_short_to_record_anything(regression_db):
    t = make(regression_db)
    with pytest.warns(UserWarning, match='No metrics are recorded'):
        t.train(3, lr=(1e-3, 1e-2), cycle=5, pbar=False)


@pytest.mark.parametrize('kwargs', [dict(cycle=5), dict(cycle=20, report=1), dict()])
def test_no_warning_when_results_are_recorded(regression_db, kwargs):
    t = make(regression_db)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='No metrics are recorded')
        t.train(5, lr=(1e-3, 1e-2), pbar=False, **kwargs)
    assert len(t.evaluator.results) > 0


def test_databunch_as_third_argument(regression_db):
    t = Trainer(linear(), nn.MSELoss(), regression_db, gpu=False, silent=True)
    assert t.databunch is regression_db
