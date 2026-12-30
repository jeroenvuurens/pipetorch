"""The code in the example notebooks runs."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

EXAMPLES = sorted((Path(__file__).parent.parent / 'examples').glob('*.ipynb'))


@pytest.mark.parametrize('path', EXAMPLES, ids=lambda p: p.stem)
def test_example(path):
    if 'optuna' in path.stem:
        pytest.importorskip('optuna')
    namespace = {}
    for cell in json.loads(path.read_text())['cells']:
        if cell['cell_type'] == 'code':
            exec(''.join(cell['source']), namespace)
    plt.close('all')


def test_examples_are_found():
    assert len(EXAMPLES) == 5
