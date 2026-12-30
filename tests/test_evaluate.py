"""The results a trainer records: finding the best epoch, selecting, plotting and torch metrics."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from torch import nn
from torcheval.metrics import R2Score

from pipetorch import DFrame
from pipetorch.train import Trainer

from conftest import linear


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def make(db, metrics=(r2_score,), **kwargs):
    return Trainer(linear(), nn.MSELoss(), db=db, gpu=False, metrics=list(metrics), silent=True, **kwargs)


def values(t, metric, phase='valid'):
    r = t.evaluator.results
    return r[(r.phase == phase) & (r.metric == metric)].value.astype(float).tolist()


@pytest.fixture
def trained(regression_db):
    t = make(regression_db)
    t.train(4, lr=0.1, pbar=False)
    return t


def test_optimum_of_the_validation_results(trained):
    loss, r2 = values(trained, 'loss'), values(trained, 'r2_score')
    assert trained.evaluator.optimum('loss') == [pytest.approx(min(loss))]
    assert trained.evaluator.optimum('r2_score') == [pytest.approx(max(r2))]
    assert trained.evaluator.optimum(r2_score) == [pytest.approx(max(r2))]


def test_optimum_follows_the_given_direction(trained):
    r2 = values(trained, 'r2_score')
    assert trained.evaluator.optimum('r2_score', direction='minimize') == [pytest.approx(min(r2))]
    assert trained.evaluator.optimum('r2_score', directions=['minimize']) == [pytest.approx(min(r2))]


def test_optimum_within_an_annotation(regression_db):
    t = make(regression_db)
    t.train(2, lr=0.01, pbar=False, annotation={'run': 1})
    t.train(2, lr=0.1, pbar=False, annotation={'run': 2})
    r = t.evaluator.results
    first = r[(r.run == 1) & (r.phase == 'valid') & (r.metric == 'loss')].value
    assert t.evaluator.optimum('loss', run=1) == [pytest.approx(first.min())]


def test_select_on_several_columns(trained):
    plt.figure()
    trained.validation_curve(select={'phase': 'valid', 'epoch': 2})
    lines = plt.gca().get_lines()
    assert [list(l.get_xdata()) for l in lines] == [[2]]


def test_curves_with_a_title(trained):
    trained.curves(title='training')
    assert len(plt.gcf().axes) == 2
    assert plt.gcf()._suptitle.get_text() == 'training'


def test_torch_metrics(regression_db):
    t = make(regression_db, metrics=[R2Score])
    t.train(3, lr=0.1, pbar=False)
    r2 = values(t, 'R2Score')
    assert len(r2) == 3 and r2[-1] > r2[0]
    X, y = regression_db.valid_dl.dataset[:]
    assert r2[-1] == pytest.approx(r2_score(y, t.model(X).detach()), rel=1e-4)


def test_loss_surface():
    x = np.linspace(0, 1, 30)
    df = DFrame(pd.DataFrame({'x': x, 'y': 2 * x + 1}))
    model = LinearRegression()
    df.loss_surface(model, mean_squared_error, intersects=10)
    assert plt.gcf().axes[0].name == '3d'


def test_curves_without_metrics(regression_db):
    t = make(regression_db, metrics=[])
    t.train(2, lr=0.1, pbar=False)
    t.curves()
    assert len(plt.gcf().axes) == 1
    plt.figure()
    t.validation_curve()
    assert plt.gca().get_ylabel() == 'loss'
