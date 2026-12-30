# Examples

Short notebooks that each show one technique. They use small datasets that come with scikit-learn or are generated, so nothing has to be downloaded. A GPU is not needed.

PipeTorch is only used for training, validating and plotting; the data is prepared with PyTorch and scikit-learn.

1. [Training and validating a model](01_training_and_validation.ipynb): train, validation and test set, learning curves
2. [Choosing a learning rate](02_learning_rate_finder.ipynb): the learning rate finder
3. [Overfitting and early stopping](03_overfitting_and_early_stopping.ipynb)
4. [How models draw boundaries](04_decision_boundaries.ipynb): six kinds of models on the same data
5. [Tuning hyperparameters with Optuna](05_tuning_with_optuna.ipynb): needs `pip install optuna`
