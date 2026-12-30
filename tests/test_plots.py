"""Decision boundary plots on an ordinary matplotlib figure, without PipeTorch data."""
import matplotlib.pyplot as plt
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import torch

from pipetorch.data import plot_boundaries
from pipetorch.train import Trainer

# with these limits np.arange gave 601 points instead of 600
UNEVEN = next((lo, lo + width) for lo, width in np.random.default_rng(0).uniform(1, 3, (1000, 2))
              if len(np.arange(lo, lo + width, width / 600)) != 600)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def axes(xlim=(0, 10), ylim=(0, 10)):
    ax = plt.figure().gca()
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    return ax


def line(ax):
    """the points of the contour that was drawn"""
    return np.vstack([path.vertices for c in ax.collections for path in c.get_paths() if len(path.vertices)])


@pytest.mark.parametrize('limits', [(0, 10), UNEVEN])
def test_boundary_is_drawn_where_the_prediction_changes(limits):
    ax = axes(limits, limits)
    middle = sum(limits) / 2
    plot_boundaries(lambda X: (X[:, 0] > middle).astype(float))
    points = line(ax)
    step = (limits[1] - limits[0]) / 600
    np.testing.assert_allclose(points[:, 0], middle, atol=step)
    assert np.ptp(points[:, 1]) > 0.99 * (limits[1] - limits[0])


def test_horizontal_boundary_on_the_given_axes():
    ax = axes(xlim=(-1, 1), ylim=(0, 100))
    plt.figure()  # another figure becomes the current one
    plot_boundaries(lambda X: (X[:, 1] > 25).astype(float), gca=ax)
    np.testing.assert_allclose(line(ax)[:, 1], 25, atol=100 / 600)


def test_sklearn_model_with_a_scaler_as_pipeline():
    X = np.random.default_rng(0).uniform(0, 10, (200, 2))
    y = X[:, 0] > 5
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(C=1000).fit(scaler.transform(X), y)
    ax = axes()
    plot_boundaries(model.predict, pipeline=scaler.transform)
    np.testing.assert_allclose(line(ax)[:, 0], 5, atol=0.3)


def test_pytorch_model_through_the_trainer():
    torch.manual_seed(0)
    X = torch.rand(400, 2)
    y = (X[:, :1] > 0.5).float()
    model = nn.Sequential(nn.Linear(2, 1), nn.Sigmoid())
    trainer = Trainer(model, nn.BCELoss(), DataLoader(TensorDataset(X, y), batch_size=32),
                      DataLoader(TensorDataset(X, y), batch_size=400))
    trainer.train(30, lr=0.1, silent=True)
    ax = axes((0, 1), (0, 1))
    plot_boundaries(trainer.predict)
    np.testing.assert_allclose(line(ax)[:, 0], 0.5, atol=0.1)
