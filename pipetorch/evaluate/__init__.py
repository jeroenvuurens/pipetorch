from .evaluate import Evaluator
from .hyperparameters import plot_hyperparameters
import matplotlib.pyplot as plt
from sklearn.metrics import *
from torcheval.metrics import *


def __getattr__(name):
    if name == 'Study':
        raise ImportError('pipetorch no longer has its own Study class. Use Optuna directly, '
                          'e.g. study = optuna.create_study(), and '
                          'pipetorch.evaluate.plot_hyperparameters(study) to plot the results.')
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
