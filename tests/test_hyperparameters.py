import pytest

from pipetorch.evaluate import plot_hyperparameters

optuna = pytest.importorskip('optuna')
optuna.logging.set_verbosity(optuna.logging.ERROR)


def objective(trial):
    lr = trial.suggest_float('lr', 1e-4, 1, log=True)
    units = trial.suggest_int('units', 1, 8)
    activation = trial.suggest_categorical('activation', ['relu', 'tanh'])
    if activation == 'relu':
        trial.suggest_float('slope', 0, 1)  # conditional parameter
    return lr * units


def test_plot_single_target():
    study = optuna.create_study()
    study.optimize(objective, n_trials=12)
    fig = plot_hyperparameters(study, targets='loss')
    axes = {ax.get_title(): ax for ax in fig.axes}
    assert set(axes) >= {'lr', 'units', 'activation'}
    assert axes['lr'].get_xscale() == 'log'
    assert axes['units'].get_xscale() == 'linear'


def test_plot_multiple_targets():
    study = optuna.create_study(directions=['minimize', 'maximize'])
    study.optimize(lambda t: (t.suggest_float('x', 0, 1), 1.0), n_trials=3)
    fig = plot_hyperparameters(study, targets=['loss', 'accuracy'])
    assert len(fig.axes) == 2


def test_plot_without_trials_explains_why():
    with pytest.raises(ValueError, match='no completed trials'):
        plot_hyperparameters(optuna.create_study())


def test_old_study_import_explains_the_replacement():
    with pytest.raises(ImportError, match='optuna.create_study'):
        from pipetorch.evaluate import Study
