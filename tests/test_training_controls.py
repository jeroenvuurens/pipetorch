"""Stopping early, optimizers, best models, the learning rate finder and result plots."""
import matplotlib.pyplot as plt
import pytest
import torch
from sklearn.metrics import r2_score
from torch import nn

from pipetorch.train import Trainer

from conftest import linear


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def make(db, **kwargs):
    kwargs.setdefault('silent', True)
    return Trainer(linear(), nn.MSELoss(), db=db, gpu=False, metrics=[r2_score], **kwargs)


def epochs_run(t):
    return int(t.evaluator.results.epoch.max())


@pytest.mark.parametrize('patience', [1, 3])
def test_early_stopping_when_the_validation_loss_does_not_improve(regression_db, patience, capsys):
    t = make(regression_db, silent=False)
    t.train(20, lr=1e-20, pbar=False, earlystop=patience)   # too small to change a weight
    assert epochs_run(t) == patience + 1
    assert 'has not improved' in capsys.readouterr().out


class ScriptedLoss(nn.MSELoss):
    """MSE while training, a given validation loss per epoch"""
    def __init__(self, validation_losses):
        super().__init__()
        self.validation_losses = validation_losses
        self.weights = {}

    def forward(self, pred, y):
        if pred.requires_grad:
            return super().forward(pred, y)
        epoch = self.trainer.epochid
        self.weights[epoch] = self.trainer.model.weight.detach().clone()
        return pred.sum() * 0 + self.validation_losses[epoch - 1]


def test_early_stopping_counts_from_the_best_validation_loss(regression_db):
    loss = ScriptedLoss([10, 5, 6, 7, 8, 9, 9, 9])     # best after 2 epochs, still below the first
    loss.trainer = t = Trainer(linear(), loss, db=regression_db, gpu=False, silent=True)
    t.train(8, lr=0.1, pbar=False, earlystop=2, save_lowest=True)
    assert epochs_run(t) == 4
    assert torch.equal(t.model.weight.detach(), loss.weights[2])   # reverted to the best model
    with torch.no_grad():
        t.model.weight.zero_()
    t.lowest()                                                    # is still available
    assert torch.equal(t.model.weight.detach(), loss.weights[2])
    results = t.evaluator.results
    assert list(results[(results.phase == 'valid') & (results.metric == 'loss')].epoch) == [1, 2, 3, 4]


@pytest.mark.parametrize('target', ['targetloss', 'targettrainloss'])
def test_stop_when_the_target_loss_is_reached(regression_db, target):
    t = make(regression_db, lr=0.1)
    t.train(20, pbar=False, **{target: 1e9})
    assert epochs_run(t) == 1


@pytest.mark.parametrize('name, expected', [
    ('adam', torch.optim.Adam), ('adamw', torch.optim.AdamW), ('RMSprop', torch.optim.RMSprop),
    ('adadelta', torch.optim.Adadelta), ('adagrad', torch.optim.Adagrad),
    ('adamax', torch.optim.Adamax), ('sgd', torch.optim.SGD)])
def test_optimizer_by_name(regression_db, name, expected):
    t = make(regression_db)
    t.train(1, lr=1e-2, pbar=False, optimizer=name)
    assert type(t.optimizer) is expected


def test_unknown_optimizer_is_refused(regression_db):
    with pytest.raises(ValueError, match='Unsupported'):
        make(regression_db).train(1, pbar=False, optimizer='newton')


@pytest.mark.parametrize('save, restore, pick', [
    ('save_lowest', 'lowest', ('loss', min)), ('save_highest', 'highest', ('r2_score', max))])
def test_the_best_model_can_be_restored(regression_db, save, restore, pick):
    torch.manual_seed(0)
    t = make(regression_db)
    t.train(8, lr=1.5, pbar=False, **{save: True})        # unstable: the last model is not the best
    getattr(t, restore)()
    metric, best = pick
    results = t.evaluator.results
    expected = best(results[(results.phase == 'valid') & (results.metric == metric)].value)
    X, y = regression_db.valid_dl.dataset[:]
    with torch.no_grad():
        actual = nn.MSELoss()(t.model(X), y).item() if metric == 'loss' else r2_score(y, t.model(X))
    assert actual == pytest.approx(expected, rel=1e-3)


def test_reset_model_starts_with_new_weights(regression_db):
    t = make(regression_db, lr=0.1)
    t.train(3, pbar=False)
    trained = t.model.weight.detach().clone()
    t.reset_model()
    assert not torch.equal(t.model.weight.detach(), trained)


def test_curves_show_the_train_and_valid_results(regression_db):
    t = make(regression_db, lr=0.1)
    t.train(3, pbar=False)
    for plot, name in [(t.learning_curve, 'loss'), (t.validation_curve, 'r2_score')]:
        plt.close('all')
        plot()
        lines = plt.gca().get_lines()
        assert len(lines) == 2 and list(lines[0].get_xdata()) == [1, 2, 3], name


def test_learning_rate_finder_keeps_the_model(regression_db):
    t = make(regression_db)
    before = t.model.weight.detach().clone()
    t.lr_find(lr=[1e-4, 1], steps=10)
    assert torch.equal(t.model.weight.detach(), before)
    assert plt.gcf().axes[0].get_xlabel() == 'lr'
