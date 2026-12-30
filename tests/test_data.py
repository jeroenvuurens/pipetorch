import numpy as np
import pandas as pd
import pytest

from pipetorch import DFrame


def test_split_sizes_and_no_overlap(frame):
    df = frame.split(valid_size=0.2, random_state=0)
    assert len(df.train) == 160
    assert len(df.valid) == 40
    assert not set(df.train.index) & set(df.valid.index)


def test_first_argument_of_split_is_the_test_size(frame):
    df = frame.split(0.2, random_state=0)
    assert (len(df.train), len(df.test)) == (160, 40)


def test_split_with_testset(frame):
    df = frame.split(valid_size=0.2, test_size=0.1, random_state=0)
    assert (len(df.train), len(df.valid), len(df.test)) == (140, 40, 20)


def test_split_is_reproducible(frame):
    a = frame.split(valid_size=0.2, random_state=1)
    b = frame.split(valid_size=0.2, random_state=1)
    assert list(a.valid.index) == list(b.valid.index)


def test_scale_is_fitted_on_train_only(frame):
    df = frame.split(valid_size=0.2, random_state=0).scale()
    np.testing.assert_allclose(df.train_X.mean(axis=0), 0, atol=1e-6)
    np.testing.assert_allclose(df.train_X.std(axis=0), 1, atol=1e-6)
    assert np.abs(df.valid_X.mean(axis=0)).max() > 1e-6
    # the DataFrame itself keeps the original values
    assert df.train.x1.mean() == pytest.approx(10, abs=1)


def test_columny_vector(frame):
    df = frame.split(valid_size=0.2, random_state=0)
    assert df.train_y.shape == (160,)
    assert df.columny('y', vector=False).train_y.shape == (160, 1)


def test_folds(frame):
    df = frame.folds(5, shuffle=True, random_state=0)
    valid = [set(f.valid.index) for f in df.iterfolds()]
    assert len(valid) == 5
    assert set().union(*valid) == set(frame.index)


def test_balance(frame):
    frame.loc[frame.index[:50], 'y'] = 0
    df = frame.split(valid_size=0.2, random_state=0).columny('y', vector=True).balance(True)
    _, counts = np.unique(df.train_y, return_counts=True)
    assert counts[0] == counts[1]


def test_to_databunch(frame):
    db = frame.split(valid_size=0.2, random_state=0).to_databunch(batch_size=16)
    X, y = next(iter(db.train_dl))
    assert tuple(X.shape) == (16, 2)
    assert len(y) == 16


@pytest.fixture
def grouped():
    return DFrame(pd.DataFrame({'g': [1] * 10 + [2] * 10, 'x': np.arange(20.), 'y': np.arange(20.)}))


def test_group_a_subset(grouped):
    train = grouped.split(valid_size=0.2, random_state=0).train
    counts = train.groupby(by='g').x.count()
    assert counts.sum() == 16
    assert train.groupby('g').mean().shape == (2, 2)
    assert [len(group) for _, group in train.groupby('g')] == list(counts)
    assert len(train.groupby('g').get_group(2)) == counts[2]


def test_sequences_per_group(grouped):
    ds = grouped.sequence(3).train.groupby('g').to_dataset()
    assert len(ds) == 2 * (10 - 3)                 # no window crosses a group
