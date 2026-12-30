"""The Trainer as it is used in the lesson notebooks."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import accuracy_score, f1_score, r2_score
from torch import nn

from pipetorch import DFrame
from pipetorch.train import Trainer


@pytest.fixture(autouse=True)
def quiet_plots():
    torch.manual_seed(0)
    yield
    plt.close('all')


@pytest.fixture
def db():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (160, 2))
    y = (x[:, 0] + x[:, 1] > 0).astype(np.float32)
    frame = DFrame(pd.DataFrame({'x1': x[:, 0], 'x2': x[:, 1], 'y': y}))
    return frame.astype(np.float32).split(0.2, random_state=0).to_databunch()


def classifier():
    return nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1), nn.Sigmoid())


def make(db, **kwargs):
    kwargs.setdefault('metrics', accuracy_score)
    return Trainer(classifier(), nn.BCELoss(), db.train_dl, db.valid_dl,
                   halt_notebook=False, silent=True, **kwargs)


def test_train_with_learning_rates_and_plots(db):
    t = make(db, metrics=[accuracy_score, f1_score])
    t.train(5, lr=(1e-2, 1e-1))
    t.train(3, lr=1e-2, cycle=True, weight_decay=1e-4)
    loss, accuracy, f1 = t.optimum()
    assert accuracy > 0.8
    assert t.optimum(f1_score)[0] > 0.8
    t.learning_curve()
    t.validation_curve()
    t.validation_curve(y=f1_score)
    t.validation_curve(y='loss', label='model', label_prefix='a ')
    t.curves()


def test_lowest_returns_to_the_best_model(db):
    t = make(db)
    t.train(5, lr=0.05, save_lowest=True)
    best = t.metrics_optimum('loss')['loss']
    t.lowest()
    t.model.eval()
    with torch.no_grad():
        y_pred = t.model(db.valid_X.to(t.device))
    loss = nn.BCELoss()(y_pred.cpu(), db.valid_y)
    assert float(loss) == pytest.approx(float(best), abs=1e-4)


def test_lr_find(db):
    t = make(db)
    t.lr_find(steps=10)
    t.lr_find(lr=[1e-6, 1e-3], steps=5)


def test_save_and_load(db, tmp_path):
    t = make(db)
    t.train(2, lr=0.05)
    t.save(str(tmp_path), 'model')
    other = make(db)
    other.load(str(tmp_path), 'model')
    torch.testing.assert_close(other.predict(db.valid_X), t.predict(db.valid_X))


def test_continue_training_after_loading_the_optimizer(db, tmp_path):
    t = make(db)
    t.train(2, lr=0.05)
    t.save(str(tmp_path), 'model', optim=True)
    assert list(make(db).list_train(str(tmp_path), filename='model').has_opt) == [True]
    other = make(db)
    other.load(str(tmp_path), 'model')
    other.train(1, lr=0.05)


def test_checkout_of_an_unknown_name(db, capsys):
    make(db).checkout('nothing')
    assert 'commit point nothing not found' in capsys.readouterr().out


def test_databunch_as_third_argument(db):
    t = Trainer(classifier(), nn.BCELoss(), db=db, metrics=accuracy_score, silent=True,
                halt_notebook=False)
    t.train(2, lr=0.05)
    assert len(t.predict(db.valid_X)) == len(db.valid_X)


def test_multi_with_a_list_of_models(db):
    t = Trainer.multi([classifier(), classifier()], nn.BCELoss(), train_dl=db.train_dl,
                      valid_dl=db.valid_dl, metrics=accuracy_score, lrs=[(1e-2, 1e-1), 1e-2],
                      weight_decays=[1e-4, 1e-3], halt_notebook=False)
    t.train(3)
    assert len(t.alltrainers) == 2
    assert all(c.metrics_optimum('loss')['loss'] < 0.8 for c in t.alltrainers)


def test_multi_silent(db):
    Trainer.multi([classifier(), classifier()], nn.BCELoss(), db=db, lrs=[1e-2, 1e-3],
                  halt_notebook=False, silent=True).train(1)


def test_regression_metric():
    frame = DFrame(pd.DataFrame({'x': np.linspace(-1, 1, 100), 'y': np.linspace(-2, 2, 100)}))
    db = frame.astype(np.float32).split(0.2, random_state=0).to_databunch()
    t = Trainer(nn.Linear(1, 1), nn.MSELoss(), db=db, metrics=r2_score, silent=True,
                halt_notebook=False)
    t.train(30, lr=0.1)
    assert t.metrics_optimum(r2_score, direction='maximize')['r2_score'] > 0.9
