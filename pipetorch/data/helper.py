from pathlib import Path
import pandas as pd
import numpy as np
import shutil
import math
import os
from io import StringIO
import pkgutil
from zipfile import ZipFile
from collections import Counter
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset
from torch import Tensor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib.pyplot as plt
from .kagglereader import Kaggle
from pipetorch.helper import path_user, path_shared

def to_numpy(arr):
    try:
        return arr.data.cpu().numpy()
    except: pass
    try:
        return arr.to_numpy()
    except: pass
    return arr

def get_stored_path(filename, path=None):
    if path is not None:
        storedpath = path / filename
    else:
        storedpath = (path_user() / filename)
        if not storedpath.exists():
            storedpath = (path_shared() / filename)
        if not storedpath.exists():
            storedpath = (path_user() / filename)
    return storedpath

def get_filename(url):
    fragment_removed = url.split("#")[0]  # keep to left of first #
    query_string_removed = fragment_removed.split("?")[0]
    scheme_removed = query_string_removed.split("://")[-1].split(":")[-1]
    if scheme_removed.find("/") == -1:
        filename = scheme_removed
    else:
        filename = os.path.basename(scheme_removed)
    if '.' in filename:
        filename = filename.rsplit( ".", 1 )[ 0 ] + '.csv'
    return filename

def to_csv(df, filename, **kwargs):
    kwargs = { key:value for key, value in kwargs.items() if key in {'sep', 'quoting', 'quotechar', 'lineterminator', 'decimal', 'line_terminator', 'doublequote', 'escapechar'}}
    kwargs['index'] = False
    if 'sep' in kwargs and len(kwargs['sep']) > 1:
        sep = kwargs['sep']
        kwargs['sep'] = '¤'
        csv = df.to_csv(**kwargs).replace('¤', sep)
        with open(filename, 'w') as fout:
            fout.write(csv)
    else:
        df.to_csv(filename, **kwargs)   

def read_excel(path, filename=None, save=True, **kwargs):
    if filename is None:
        filename = get_filename(path)
    if (path_user() / filename).is_file():
        return pd.read_excel(path_user() / filename, **kwargs)
    if (path_shared() / filename).is_file():
        return pd.read_excel(path_shared() / filename, **kwargs)
    #print('Downloading new file ' + path)
    df = pd.read_excel(path, **kwargs)
    df.columns = df.columns.str.replace(' ', '') 
    return df
  
def read_from_package(package, filename, **kwargs):
    csv = pkgutil.get_data(package, filename).decode()
    return pd.read_csv(StringIO(csv), **kwargs)

def read_from_function(filename, function, path=None, save=True, **kwargs):
    """
    First checks if a .csv file is already stored, otherwise, calls the custom function to retrieve a 
    DataFrame. 
    
    The place to store the file is indicated by path / filename.
    The file is only retrieved from the function if it does not exsists on the filing system. 
    If the file is retrieved and save=True, it is also stored for future use.
    
    Arguments:
        filename: str (None)
            the filename to store the downloaded file under.
        function: func
            a function that is called to retrieve the DataFrame if the file does not exist.
        path: str (None)
            the path in which the file is stored. If None, it will first check the 
            ~/notebooks/datasetsshared (for sharing dataset between users) 
            and then ~/notebooks/datasets (for user specific caching of datasets).
        save: bool (True)
            whether to save a downloaded .csv
        **kwargs:
            additional parameters passed to pd.read_csv. For example, when a multichar delimiter is used
            you will have to set engine='python'.
            
    Returns: pd.DataFrame
    """
    storedpath = get_stored_path(filename, path)
    if storedpath.is_file():
        return pd.read_csv(storedpath, **kwargs)
    df = function()
    to_csv(df, storedpath, **kwargs)
    return df
    
def train_test_split_stratified(*dfs, test_size=0.2, bins=None, random_state=None):
    """
    Splits DataFrames into a stratified train and test set, similar to sklearns train_test_split.
    
    Args:
        *df: DataFrame
            can be a single or multiple DataFrames
        test_size: float
            fraction to be assigned to the test set
        bins: int/float (None)
            the number of bins that is used to divide the variables into
            if None, test_size is used
        random_state: int (None)
            set to a value for reproducible splits
            
    Returns: *DataFrame
        e.g. when called with (X, y) it returns train_X, test_X, train_y, test_y.
    """
    
    target = pd.concat([ df.copy() for df in dfs ], axis=1)
    if bins is None:
        bins = test_size
    if bins > 1:
        bins = len(target) // bins
    else:
        if bins >= 0.5:
            bins = 1 - bins
        bins = math.ceil(1 / bins)
        bins = len(target) // bins
    np.random.RandomState(seed=random_state)
    for c in target.columns:
        if pd.api.types.is_float_dtype(target[c]):
            target[c] = pd.qcut(target[c] + np.random.random(len(target))/1000, bins, labels=False)

    splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train, test = next(splitter.split(target, target))

    r_train = [ df.iloc[sorted(train)] for df in dfs ]
    r_test = [ df.iloc[sorted(test)] for df in dfs ]
    r = [ df for r in zip(r_train, r_test) for df in r ]
    return r

def create_dummies( *dfs ):
    """
    Fits a OneHotEncoder to the first DataFrame (train set) and applies it to all. 
    
    Only columns with an 'object' dtype are converted and the other columns are left as is.
    The train set should contain all values for the categories and one of the columns is dropped
    to avoid multicolinearity.
    
    Args:
        dfs: [ DataFrame ]
    Returns: [ DataFrame ]
        list of DataFrames who's categorical columns have been converted to dummy variables. 
    """
    assert len(dfs) > 0, 'You need to pass at least one dataframe'
    assert all( [ isinstance(d, pd.DataFrame) for d in dfs ] ), 'You can only pass pandas DataFrames'
    train = dfs[0]
    object_columns = train.select_dtypes(include='O').columns
    ohe = OneHotEncoder(drop='first', sparse_output=False).set_output(transform='pandas')
    ohe.fit(train[object_columns])
    dummies = [ pd.DataFrame(ohe.transform(df[object_columns]), index=df.index) for df in dfs ]
    if len(dummies) == 1:
        return dummies[0]
    else:
        return dummies

def scale_standard( *dfs ):
    """
    Fits a StandardScaler to the first DataFrame (train set) and applies it to all.
    
    Args:
        dfs: [ DataFrame ]
    Returns: [ DataFrame ]
        list of DataFrames that have been scaled
    """
    assert len(dfs) > 0, 'You need to pass at least one dataframe'
    assert all( [ isinstance(d, pd.DataFrame) for d in dfs ] ), 'You can only pass pandas DataFrames'
    train = dfs[0]
    numeric_columns = train.select_dtypes(exclude='O').columns
    scaler = StandardScaler().set_output(transform='pandas')
    scaler.fit(train[numeric_columns])
    scaled = [ pd.DataFrame(scaler.transform(df[numeric_columns]), index=df.index) for df in dfs ]
    if len(scaled) == 1:
        return scaled[0]
    else:
        return scaled


def concat_odd_even( *dfs, axis=1 ):
    """
    Concatenates the first and second DataFrame, third and fourth, etc. and returns the concatenated DataFrames.
    
    Args:
        *dfs: [ DataFrame ]
        axis: axis used to concatenate the DataFrames
    Returns: [ DataFrame ]
    """
    
    assert len(dfs) % 2 == 0, 'You need to pass an even numbers of dataframes'
    assert all( [ isinstance(d, pd.DataFrame) for d in dfs ] ), 'You can only pass pandas DataFrames'
    return [ pd.concat( [odd, even], axis=axis ) for odd, even in zip(dfs[::2], dfs[1::2]) ]

def create_dl(*dfs, dtype=None, target=None, batch_size=32, shuffle=True):
    """
    Create X and y tensors from the give DataFrame(s), wrap these in a TensorDataset and the DataLoader.
    
    Args:
        dfs: [ DataFrame ]
            (list of) DataFrame to be converted into a DataLoader. The DataFrames should be all numeric.
            The first DataFrame is considered to be a train set, the others for out of sample testing.
        target: str or [str]
            The column name(s) of the target variable(s), to split the DataFrame in X and y
        dtype: (None)
            the dataframes are cast to the given dtype if not None
        batch_size: int (32)
            batch_size for the first DataLoader
        shuffle: bool (True)
            If True, the DataLoader shuffles the training data (note: this is not the DataLoader default, but better 
            in general, set to False for deterministic training).
            
    Returns: [ Dataloader ]
        list of PyTorch Dataloaders
    """
    assert isinstance(target, str) or all([isinstance(t, str) for t in target]), \
        'target must be a str or list of str]'
    if dtype is not None:
        dfs = [ df.astype( dtype ) for df in dfs ]
    X = [ Tensor(df.drop(columns=target).values) for df in dfs ]
    y = [ Tensor(df[[target]].values) for df in dfs ]
    dfs = zip(X, y)
    ds = [ TensorDataset( *t ) for t in dfs ]
    train_dl = DataLoader( ds[0], batch_size=batch_size, shuffle=shuffle )
    if len(ds) == 1:
        return train_dl
    else:
        dl = [train_dl] + [ DataLoader( d ) for d in ds[1:] ]
        return dl

def read_from_kaggle(dataset, filename=None, shared=True, force=False, ext='csv', **kwargs):
    """
    Reads a Kaggle dataset as a DataFrame. 
    
    The downloaded dataset is automatically stored so that the next time it is read from file rather 
    than downloaded. See `read_csv`. The dataset is stored by default in a folder
    with the dataset name in `~/notebooks/datasets`.
    
    Often Kaggle datasets have only one file and filename can be omitted. When there are multiple files,
    you will have to specify the filename.

    If the dataset is not cached, this functions requires a valid .kaggle/kaggle.json file, that you can 
    create manually or with the function `create_kaggle_authentication()`.

    Note: there is a difference between a Kaggle dataset and a Kaggle competition. For Kaggle competitions
    you must only specify the name after the last /

    Example:
        read_from_kaggle('uciml/autompg-dataset')
            to read/download `https://www.kaggle.com/datasets/uciml/autompg-dataset`
        read_from_kaggle('robmarkcole/occupancy-detection-data-set-uci', 'datatraining.txt')
    
    Arguments:
        dataset: str
            the username/dataset part of the kaggle url, e.g. uciml/autompg-dataset for 

        filename: str (None)
            the filename that is used as the train set, e.g. 'train.csv'. If None, and there
            is only one file in the dataset that matches the ext, that is used. 
            Otherwise am Exception is thrown.
        shared: bool (False)
            for admins only, to save the dataset in ~/notebooks/datasetsshared instead of ~/notebooks/datasets, 
            allowing to share downloaded files between users.
        force: bool (False)
            when True, if the dataset was cached it is removed, then downloaded again.
        ext: str ('csv')
            The extension to use when no filename has been specified
        **kwargs:
            additional parameters passed to pd.read_csv. For example, when a multichar delimiter is used
            you will have to set engine='python'.

    Returns: DataFrame
    """
    return Kaggle.read_df(dataset, filename=filename, shared=shared, force=force, ext=ext, **kwargs)

def read_all_from_kaggle(dataset, shared=True, force=False, ext='csv', **kwargs):
    """
    Returns a dictionary in which all files from a Kaggle dataset are
    read as a DataFrame. 
    
    The downloaded dataset is automatically stored so that the next time it is read from file rather 
    than downloaded. See `read_csv`. The dataset is stored by default in a folder
    with the dataset name in `~/notebooks/datasets`.
    
    If the dataset is not cached, this functions requires a valid .kaggle/kaggle.json file, that you can 
    create manually or with the function `create_kaggle_authentication()`.

    Note: there is a difference between a Kaggle dataset and a Kaggle competition. For Kaggle competitions
    you must only specify the name after the last /

    Example:
        read_all_from_kaggle('robmarkcole/occupancy-detection-data-set-uci')
    
    Arguments:
        dataset: str
            the username/dataset part of the kaggle url, e.g. uciml/autompg-dataset for 
        shared: bool (False)
            for admins only, to save the dataset in ~/notebooks/datasetsshared instead of 
            ~/notebooks/datasets, allowing to share downloaded files between users.
        force: bool (False)
            when True, if the dataset was cached it is removed, then downloaded again.
        ext: str ('csv')
            The extension to use to filter valid datafiles
        **kwargs:
            additional parameters passed to pd.read_csv. For example, when a multichar delimiter is used
            you will have to set engine='python'.

    Returns: { filename:DataFrame }
    """
    return Kaggle.read_all(dataset, shared=shared, force=force, ext=ext, **kwargs)

def meshgrid(gca=None, grid=600):
    """
    Create a 2D meshgrid for the given Figure. 
    
    Args:
        gca: Axes (None)
            The Axes (gca) object of a figure, in which the decision bounary is drawn
        grid: int (600)
            Number of intersections on both axes used for the meshgrid.
            The default of 600 will result in a 600x600 grid, meaning that predictions
            are generated for 360k values. For some models, this can take a long time.
            
    Returns xx, yy: 
    """
    if gca is None:
        gca = plt.gca()                                          # get current figure
    x_min, x_max = gca.get_xlim()                            # get axis limits for current figure
    y_min, y_max = gca.get_ylim()
    stepx = (x_max - x_min) / grid                          # divide axis into grid*grid parts
    stepy = (y_max - y_min) / grid 
    xx, yy = np.meshgrid(np.arange(x_min, x_max, stepx),    # create a grid 600x600 for the image
                         np.arange(y_min, y_max, stepy))
    X = np.array(np.vstack([xx.ravel(), yy.ravel()])).T     # convert every grid cell into an input in X
    return X


def plot_boundaries(predict, pipeline=None, gca=None, levels=0.5, grid=600):
    """
    Plot a decision boundary on a 2D matplotlib figure.
    
    Using the Axis of the figure (gca), a meshgrid is formed for the feature
    values. These are then preprocessed using the optional pipeline function and
    turned into predictions using the predict function. Typically, this is only
    suitable for 2-dimensional examples, although in theory you could modify the 
    2D matrix within the pipeline to whatever format predict requires. 
    
    Args:
        predict: callable
            function that can be used to predict te likelihood P(y=1; X) using some
            training model. X must be a 2 feature data matrix
        pipeline: callable(X) -> X (None)
            function that preprocessed the meshgrid according to the model setup.
            A typical examples is scaler.transform to scale the data.
        gca: Axes (None)
            The Axes (gca) object of a figure, in which the decision bounary is drawn
        levels: float or [float] (0.5)
            The iso-value for the contour plot. The default 0.5 will draw a contour on
            P = 0.5. When a list is provided, multiple contours are drawn.
        grid: int (600)
            Number of intersections on both axes used for the meshgrid.
            The default of 600 will result in a 600x600 grid, meaning that predictions
            are generated for 360k values. For some models, this can take a long time.
    """
    if isinstance(levels, float):
        levels = [levels]
    if gca is None:
        gca = plt.gca()                                              # get current figure

    X = meshgrid(gca, grid=grid) 
    if pipeline is not None:
        X_transformed = pipeline(X)
    boundaries = to_numpy(predict(X_transformed))                    # use our trained model to compute the likelihood P(y=1;X)
    boundaries.resize((grid, grid)) 
    gca.contour(X[:grid,0], X[::grid,1], boundaries, levels=levels)  # use contour to plot a line at P=0.5 which is the decision boundary
    

def generate(function, start_x=0, end_x=1, n_samples=50, noise_std=0.3, random_state=None, columns=None):
    if random_state is not None:
        torch.manual_seed(seed)
    x = np.linspace(0, 1, n_samples)
    x += np.random.normal(0, 1 / n_samples, n_samples)
    x = x * (end_x - start_x) + start_x
    y = function( x )
    y = np.clip(y, 0, None) + y * np.random.normal(0, noise_std, n_samples)
    xy = np.concatenate([x[:, None], y[:, None]], axis=1)
    df = pd.DataFrame(xy, columns=columns)
    return df
    
