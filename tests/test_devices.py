import pytest
import torch

from pipetorch import devices

# index, uuid, fraction of memory used, load
CARDS = [(0, 'GPU-aaa', 0.0, 0.5), (1, 'GPU-bbb', 0.9, 0.0),
         (2, 'GPU-ccc', 0.1, 0.0), (3, 'GPU-ddd', 0.0, 0.9)]


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(devices, '_nvidia_smi', lambda: CARDS)
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    return monkeypatch


def test_busy_cards_are_skipped_and_least_busy_comes_first(server):
    assert devices.free_gpus() == [2, 0]


@pytest.mark.parametrize('setting, expected', [
    ('2', [0]),           # torch numbers the visible cards from 0
    ('3,0', [1]),         # card 3 is busy, card 0 is torch device 1
    ('GPU-ccc,GPU-aaa', [0, 1]),
    ('', []),
])
def test_only_visible_cards_are_used(server, setting, expected):
    server.setenv('CUDA_VISIBLE_DEVICES', setting)
    assert devices.free_gpus() == expected


def test_one_card_unless_the_administrator_allows_more(monkeypatch, tmp_path):
    monkeypatch.setattr(devices, 'CONFIG_FILE', str(tmp_path / 'pipetorch.ini'))
    assert devices.max_gpus() == 1
    (tmp_path / 'pipetorch.ini').write_text('[gpu]\nmax_gpus = 3\n')
    assert devices.max_gpus() == 3
