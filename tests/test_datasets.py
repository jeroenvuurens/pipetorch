"""Shared datasets: on a server with little disk space, datasets in
~/notebooks/datasetsshared must be used instead of downloading a copy per user.

The tests use a temporary home folder and replace the Kaggle download, so they
never download anything or touch real dataset folders.
"""
import os
import stat

import pandas as pd
import pytest
from torchvision import models

from pipetorch import DFrame, helper
from pipetorch.data import read_from_kaggle, read_all_from_kaggle, imagedatasets
from pipetorch.data.helper import read_excel
from pipetorch.data.kagglereader import KaggleDataset
from pipetorch.model.transfer import Transfer


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    (tmp_path / 'work').mkdir()
    monkeypatch.chdir(tmp_path / 'work')  # '../input' is checked first (Kaggle notebooks)
    # never use the cache of the machine that runs the tests
    (tmp_path / 'pipetorch.ini').write_text(f'[datasets]\ncache = {tmp_path}/cache/pipetorch-datasets\n')
    monkeypatch.setattr(helper, 'CONFIG_FILE', str(tmp_path / 'pipetorch.ini'))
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


@pytest.fixture
def read_only_shared(home):
    """A shared folder that the user may not write in, as for students."""
    shared = home / 'datasetsshared'
    shared.mkdir(parents=True)
    shared.chmod(0o555)
    yield shared
    shared.chmod(0o755)


def mode(path):
    return stat.S_IMODE(path.stat().st_mode)


@pytest.mark.parametrize('reader', READERS)
def test_missing_dataset_goes_to_a_writable_shared_folder(home, downloads, reader):
    (home / 'datasetsshared').mkdir(parents=True)
    assert READERS[reader]('owner/wine').source[0] == 'download'
    assert READERS[reader]('owner/wine').source[0] == 'download'
    assert downloads == ['owner/wine']
    assert mode(home / 'datasetsshared' / 'wine') == 0o755
    assert mode(home / 'datasetsshared' / 'wine' / 'data.csv') == 0o444
    assert not (home / 'datasets').exists()


@pytest.mark.parametrize('reader', READERS)
def test_missing_dataset_goes_to_the_cache_and_is_reused_by_others(home, read_only_shared, downloads,
                                                             monkeypatch, reader):
    assert READERS[reader]('owner/wine').source[0] == 'download'
    monkeypatch.setenv('HOME', str(home.parent / 'other'))   # another user
    (home.parent / 'other' / 'notebooks' / 'datasetsshared').mkdir(parents=True)
    (home.parent / 'other' / 'notebooks' / 'datasetsshared').chmod(0o555)
    assert READERS[reader]('owner/wine').source[0] == 'download'
    assert downloads == ['owner/wine']
    cached = helper.path_cache('owner/wine')
    assert mode(helper.path_cache()) == 0o1777
    assert mode(cached) == 0o755
    assert mode(cached / 'data.csv') == 0o444
    assert not (home / 'datasets').exists()


@pytest.mark.parametrize('reader', READERS)
def test_force_keeps_a_read_only_shared_copy(home, downloads, reader, monkeypatch):
    write(home / 'datasetsshared' / 'wine' / 'data.csv', 'shared')
    (home / 'datasetsshared').chmod(0o555)
    try:
        dataset = KaggleDataset('owner/wine', force=True)
        assert pd.read_csv(dataset.file()).source[0] == 'shared'
    finally:
        (home / 'datasetsshared').chmod(0o755)
    assert downloads == []


@pytest.mark.parametrize('folder', ['datasetsshared', 'datasets'])
def test_force_replaces_a_copy_that_may_be_written(home, downloads, folder):
    write(home / folder / 'wine' / 'data.csv', 'old')
    assert read_from_kaggle('owner/wine').source[0] == 'old'
    assert downloads == []
    assert read_from_kaggle('owner/wine', force=True).source[0] == 'download'
    assert downloads == ['owner/wine']


def test_empty_shared_folder_is_not_a_dataset(home, downloads):
    (home / 'datasetsshared' / 'wine').mkdir(parents=True)
    assert read_from_kaggle('owner/wine').source[0] == 'download'
    assert (home / 'datasetsshared' / 'wine' / 'data.csv').exists()


def test_failed_download_leaves_nothing_behind(home, read_only_shared, monkeypatch):
    def broken(self, path):
        write(path / 'data.csv', 'half')
        raise ConnectionError('interrupted')

    monkeypatch.setattr(KaggleDataset, '_download', broken)
    with pytest.raises(ConnectionError):
        read_from_kaggle('owner/wine')
    assert list(helper.path_cache().iterdir()) == []


def test_cache_is_in_tmp_without_configuration(home, monkeypatch):
    monkeypatch.setattr(helper, 'CONFIG_FILE', str(home / 'absent.ini'))
    assert str(helper.path_cache('owner/wine')).endswith('tmp/pipetorch-datasets/wine')


def test_downloads_in_the_user_folder_are_not_locked(home, downloads):
    read_from_kaggle('owner/wine')
    assert mode(home / 'datasets' / 'wine' / 'data.csv') == 0o644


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


def test_weights_that_cannot_be_shared_go_to_the_user_folder(home, monkeypatch):
    tried = []

    def model(weights):
        tried.append(os.environ['TORCH_HOME'])
        if tried[-1].endswith('datasetsshared'):
            raise PermissionError('read-only')
        return models.resnet18()

    monkeypatch.setenv('TORCH_HOME', 'restored after the test')
    Transfer(model=model, weights=True)
    assert tried == [str(home / 'datasetsshared'), str(home / 'datasets')]
