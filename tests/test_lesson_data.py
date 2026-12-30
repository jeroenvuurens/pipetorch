"""Data handling as it is used in the lesson notebooks."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from pipetorch import DFrame, dam_outflow


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


@pytest.fixture
def flowers():
    rng = np.random.default_rng(0)
    return DFrame(pd.DataFrame({'length': rng.normal(4, 1, 60), 'width': rng.normal(1, 0.3, 60),
                                'species': np.repeat([0, 1], 30)}))


def test_dam_outflow_with_polynomials():
    df = dam_outflow().split(0.7, random_state=42).polynomials(2).astype(np.float64).scale()
    db = df.to_databunch()
    X, y = next(iter(db.train_dl))
    assert X.shape[1] == 2 and len(y) == len(X)
    assert len(df.train) + len(df.test) == len(dam_outflow())


def test_inverse_scale_y_restores_the_target():
    df = dam_outflow().scale()
    db = df.to_databunch()
    restored = db.inverse_scale_y(db.train_y)
    np.testing.assert_allclose(np.ravel(restored), np.ravel(df.train.iloc[:, -1]), rtol=1e-4, atol=1e-4)


def test_train_valid_test(flowers):
    df = flowers.split(0.2, 0.2, random_state=1).scale()
    assert (len(df.train), len(df.valid), len(df.test)) == (36, 12, 12)
    assert df.train_X.shape == (36, 2)
    assert df.valid_y.shape == (12,)


def test_column_selection_and_plots(flowers):
    df = flowers.columnx('length', 'width').columny('species').scalex()
    assert df.train_X.shape == (60, 2)


PLOTS = {
    'scatter': lambda df: df.scatter(),
    'line': lambda df: df.line(y=lambda X: np.zeros(len(X)), c='red', linewidth=1),
}


@pytest.mark.xfail(strict=True, raises=AttributeError,
                   reason='bug: the plots of a DSet call DFrame._evaluator, which does not exist')
@pytest.mark.parametrize('plot', PLOTS)
def test_plot_a_part_of_the_data(plot):
    PLOTS[plot](dam_outflow().split(0.3, random_state=0).train)


@pytest.mark.xfail(strict=True, raises=AttributeError,
                   reason='bug: the plots of a DSet call DFrame._evaluator, which does not exist')
def test_plot_classes_and_boundary(flowers):
    df = flowers.split(0.2, random_state=0)
    df.train.scatter2d_class(s=5, noise=0.1)
    df.train.plot_boundary(lambda X: np.zeros(len(X)))


@pytest.mark.xfail(strict=True, raises=AttributeError,
                   reason='bug: to_databunch fails after columny(vector=False)')
def test_target_as_a_column(flowers):
    flowers.columny(vector=False).split(0.2).to_databunch()


def test_sequence_for_time_series():
    frame = DFrame(pd.DataFrame({'co2': np.arange(100.0), 'light': np.arange(100.0) * 2,
                                'occupied': np.arange(100.0) % 2}))
    df = frame.sequence(12).split(0.2).scale()
    X, y = next(iter(df.to_databunch().train_dl))
    assert X.shape[1:] == (12, 2)


def test_folds_use_every_row_once_for_testing(flowers):
    df = flowers.folds(5, random_state=0)
    seen = []
    for i in range(5):
        fold = df.fold(i)
        assert len(fold.train) + len(fold.valid) + len(fold.test) == 60
        seen.extend(fold.test.index)
    assert sorted(seen) == list(range(60))


def test_csv_to_databunch(tmp_path, flowers):
    path = tmp_path / 'flowers.csv'
    flowers.to_csv(path, index=False)
    df = DFrame.read_csv(path)
    assert df.to_databunch(batch_size=8, shuffle=False).train_dl.batch_size == 8
