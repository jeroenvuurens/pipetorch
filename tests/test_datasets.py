"""Shared datasets: on a server with little disk space, datasets in
~/notebooks/datasetsshared must be used instead of downloading a copy per user.

The tests use a temporary home folder and replace the Kaggle download, so they
never download anything or touch real dataset folders.
"""
import os

import pandas as pd
import pytest
from torchvision import models

from pipetorch import DFrame
from pipetorch.data import read_from_kaggle, read_all_from_kaggle, imagedatasets
from pipetorch.data.helper import read_excel
from pipetorch.data.kagglereader import KaggleDataset
from pipetorch.model.transfer import Transfer


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    (tmp_path / 'work').mkdir()
    monkeypatch.chdir(tmp_path / 'work')  # '../input' is checked first (Kaggle notebooks)
    return tmp_path / 'notebooks'


@pytest.fixture
def downloads(monkeypatch):
    """Records the downloads and creates the file Kaggle would have delivered."""
    calls = []

    def fake_download(self, path):
        calls.append(self.id)
        write(path / 'data.csv', 'download')

    monkeypatch.setattr(KaggleDataset, '_download', fake_download)
    return calls


def write(path, source):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'source': [source]}).to_csv(path, index=False)


READERS = {
    'read_from_kaggle': lambda id: read_from_kaggle(id),
    'read_all_from_kaggle': lambda id: list(read_all_from_kaggle(id).values())[0],
    'DFrame.read_from_kaggle': lambda id: DFrame.read_from_kaggle(id),
}


@pytest.mark.parametrize('reader', READERS)
@pytest.mark.parametrize('id', ['owner/wine', 'titanic'])  # a dataset and a competition
def test_shared_dataset_is_used_without_download(home, downloads, reader, id):
    write(home / 'datasetsshared' / id.split('/')[-1] / 'data.csv', 'shared')
    assert READERS[reader](id).source[0] == 'shared'
    assert downloads == []
    assert not (home / 'datasets').exists()


@pytest.mark.parametrize('reader', READERS)
def test_shared_dataset_goes_before_a_user_copy(home, downloads, reader):
    write(home / 'datasetsshared' / 'wine' / 'data.csv', 'shared')
    write(home / 'datasets' / 'wine' / 'data.csv', 'user')
    assert READERS[reader]('owner/wine').source[0] == 'shared'


@pytest.mark.parametrize('reader', READERS)
def test_missing_dataset_is_downloaded_once_to_the_user_folder(home, downloads, reader):
    assert READERS[reader]('owner/wine').source[0] == 'download'
    assert READERS[reader]('owner/wine').source[0] == 'download'
    assert downloads == ['owner/wine']
    assert (home / 'datasets' / 'wine' / 'data.csv').exists()
    assert not (home / 'datasetsshared').exists()


def test_shared_excel_file_is_used(home, monkeypatch):
    shared = home / 'datasetsshared' / 'sales.csv'
    write(shared, 'shared')
    opened = []
    monkeypatch.setattr(pd, 'read_excel', lambda path, **kwargs: opened.append(path))
    read_excel('https://example.com/sales.xlsx')
    assert opened == [shared]


def test_shared_image_dataset_is_used(home):
    def dataset(root, download, **kwargs):
        assert not download
        if root.name != 'datasetsshared':
            raise RuntimeError('Dataset not found')
        return root

    found = imagedatasets._fast_torchvision(dataset, download=True)
    assert found == home / 'datasetsshared'


@pytest.mark.parametrize('user, folder', [(False, 'datasetsshared'), (True, 'datasets')])
def test_pretrained_weights_folder(home, monkeypatch, user, folder):
    monkeypatch.setenv('TORCH_HOME', 'restored after the test')
    Transfer(model=models.resnet18, weights=False, user=user)
    assert os.environ['TORCH_HOME'] == str(home / folder)
