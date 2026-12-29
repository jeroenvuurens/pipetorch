"""Plots for hyperparameter tuning.

The functions take a regular Optuna study, but do not import Optuna:

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=50)
    plot_hyperparameters(study, targets='accuracy')
"""
import matplotlib.pyplot as plt

__all__ = ['plot_hyperparameters']


def plot_hyperparameters(study, targets=None, logscale=('loss',), figsize=None):
    """
    Scatter plots of every hyperparameter against every target. The color of a
    point shows the order of the trials (dark is early, light is late).

    Arguments:
        study: optuna.Study
            only completed trials are shown
        targets: str or [str] (None)
            names for the values that the objective returns, in the same order.
            By default 'value', or 'value 0', 'value 1', etc.
        logscale: [str] (('loss',))
            targets that are shown on a log scale
        figsize: (width, height) (None)

    Returns: the matplotlib figure
    """
    trials = [t for t in study.trials if t.values is not None and t.state.name == 'COMPLETE']
    if not trials:
        raise ValueError('The study has no completed trials to plot')

    count = len(trials[0].values)
    if targets is None:
        targets = ['value'] if count == 1 else [f'value {i}' for i in range(count)]
    elif isinstance(targets, str):
        targets = [targets]
    if len(targets) != count:
        raise ValueError(f'The study has {count} target(s), but {len(targets)} name(s) were given')

    # conditional parameters do not occur in every trial
    parameters = list(dict.fromkeys(p for t in trials for p in t.params))
    if not parameters:
        raise ValueError('The trials have no hyperparameters to plot')

    if figsize is None:
        figsize = (4 * len(parameters), 4 * count)
    fig, axs = plt.subplots(count, len(parameters), sharey='row', figsize=figsize, squeeze=False)

    for column, parameter in enumerate(parameters):
        used = [t for t in trials if parameter in t.params]
        x = [t.params[parameter] for t in used]
        distribution = used[0].distributions[parameter]
        if hasattr(distribution, 'choices'):  # categorical
            x = [str(value) for value in x]
        for row, target in enumerate(targets):
            ax = axs[row, column]
            ax.scatter(x, [t.values[row] for t in used], c=[t.number for t in used],
                       cmap='plasma', vmin=trials[0].number, vmax=trials[-1].number)
            if getattr(distribution, 'log', False):
                ax.set_xscale('log')
            if target in logscale:
                ax.set_yscale('log')
            if row == 0:
                ax.set_title(parameter)
            if column == 0:
                ax.set_ylabel(target)
    return fig
