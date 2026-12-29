import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from pipetorch import DFrame


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)
    np.random.seed(0)


@pytest.fixture
def frame():
    """A small, linearly separable binary classification problem."""
    rng = np.random.default_rng(0)
    x1, x2 = rng.normal(10, 3, 200), rng.normal(-5, 2, 200)
    y = ((x1 - 10) / 3 + (x2 + 5) / 2 > 0).astype(int)
    return DFrame(pd.DataFrame({'x1': x1, 'x2': x2, 'y': y}))


@pytest.fixture
def regression_db():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (200, 2))
    y = x @ [2.0, -1.0] + 0.5
    df = DFrame(pd.DataFrame({'x1': x[:, 0], 'x2': x[:, 1], 'y': y}))
    return df.split(0.2, random_state=0).to_databunch(batch_size=16)


def linear():
    return nn.Linear(2, 1)
