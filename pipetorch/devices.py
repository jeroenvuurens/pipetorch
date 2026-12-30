"""Choosing GPU cards.

A single model trains on the least busy card. Models that are trained together
with cotrainers are spread over all cards that have room. On a shared server the
administrator can limit that with the file /etc/pipetorch.ini:

    [gpu]
    max_gpus = 1

To restrict PipeTorch (and PyTorch) to specific cards, set CUDA_VISIBLE_DEVICES
before torch is imported.
"""
import configparser
import os
import subprocess

import torch

from pipetorch.helper import CONFIG_FILE

# cards that are busier than this are not selected
MAX_LOAD = 0.7
MAX_MEMORY = 0.8


def max_gpus():
    """The maximum number of cards for cotraining, or None when there is no limit."""
    config = configparser.ConfigParser()
    config.read(CONFIG_FILE)
    limit = config.getint('gpu', 'max_gpus', fallback=None)
    return None if limit is None else max(1, limit)


def _nvidia_smi():
    """(index, uuid, fraction of memory used, load) for every card in the machine."""
    output = subprocess.run(
        ['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu',
         '--format=csv,noheader,nounits'],
        capture_output=True, text=True, check=True).stdout
    cards = []
    for line in output.strip().splitlines():
        index, uuid, used, total, load = [v.strip() for v in line.split(',')]
        load = float(load) / 100 if load.replace('.', '').isdigit() else 0.0
        cards.append((int(index), uuid, float(used) / float(total), load))
    return cards


def _visible(cards):
    """The cards that torch can use, in the order of torch's device numbers."""
    setting = os.environ.get('CUDA_VISIBLE_DEVICES')
    if setting is None:
        return cards
    visible = []
    for name in setting.split(','):
        name = name.strip()
        match = [c for c in cards
                 if name == str(c[0]) or (name.startswith('GPU-') and c[1].startswith(name))]
        if not match:  # CUDA ignores everything after an invalid entry
            break
        visible.append(match[0])
    return visible


def free_gpus():
    """Torch device numbers of the cards with room to train, least busy first."""
    if not torch.cuda.is_available():
        return []
    try:
        cards = _visible(_nvidia_smi())
    except (OSError, subprocess.CalledProcessError):
        # without nvidia-smi the load is unknown
        return list(range(torch.cuda.device_count()))
    free = [(load, memory, number) for number, (_, _, memory, load) in enumerate(cards)
            if load <= MAX_LOAD and memory <= MAX_MEMORY]
    return [number for _, _, number in sorted(free)]
