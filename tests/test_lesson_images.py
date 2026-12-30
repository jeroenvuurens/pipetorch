"""Images and the models of pipetorch.model, with a tiny fake MNIST."""
import numpy as np
import pytest
import torch
from torch import nn
from torchvision import models

from pipetorch import helper
from pipetorch.data import mnist
from pipetorch.model import ConvNet, Perceptron, Transfer
from pipetorch.train import Trainer


def write_idx(path, array):
    header = bytes([0, 0, 8, array.ndim])
    header += b''.join(int(n).to_bytes(4, 'big') for n in array.shape)
    path.write_bytes(header + array.astype(np.uint8).tobytes())


@pytest.fixture
def fake_mnist(tmp_path, monkeypatch):
    """A shared folder with 80 images, so nothing is downloaded."""
    monkeypatch.setenv('HOME', str(tmp_path))
    raw = tmp_path / 'notebooks' / 'datasetsshared' / '_FastMNIST' / 'raw'
    raw.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for prefix, n in (('train', 80), ('t10k', 20)):
        write_idx(raw / f'{prefix}-images-idx3-ubyte', rng.integers(0, 255, (n, 28, 28)))
        write_idx(raw / f'{prefix}-labels-idx1-ubyte', np.arange(n) % 10)


def test_mnist_databunch(fake_mnist):
    db = mnist(num_workers=0, batch_size=16)
    X, y = next(iter(db.train_dl))
    assert X.shape == (16, 1, 28, 28)
    assert len(db.train_dl.dataset) + len(db.valid_dl.dataset) == 80


def test_train_a_convnet_on_images(fake_mnist):
    db = mnist(num_workers=0, batch_size=16)
    model = ConvNet(1, 4, size=28, linear=[16], num_classes=10)
    t = Trainer(model, nn.CrossEntropyLoss(), db=db, silent=True, halt_notebook=False)
    t.train(1, lr=0.01)
    X = next(iter(db.valid_dl))[0]
    assert t.predict(X).shape == (len(X),)   # predicts the class of every image


def test_perceptron():
    assert Perceptron(3, 5, 1)(torch.zeros(4, 3)).shape[0] == 4


@pytest.mark.parametrize('name', ['out_features', 'output_nodes'])
def test_transfer_replaces_the_last_layer(tmp_path, monkeypatch, name):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('TORCH_HOME', 'restored after the test')
    model = Transfer(model=models.resnet18, weights=False, **{name: 3})
    assert model(torch.zeros(2, 3, 32, 32)).shape == (2, 3)
    model.freeze()
    assert not all(p.requires_grad for p in model.parameters())
