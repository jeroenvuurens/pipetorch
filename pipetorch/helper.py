from functools import wraps
from pathlib import Path
import configparser
import tempfile

def is_documented_by(original, replace={}):
    @wraps(original)
    def wrapper(target):
        docstring = original.__doc__
        for key, value in replace.items():
            docstring = docstring.replace(key, value)
        target.__doc__ = docstring
        return target
    return wrapper

def run_magic(magic, line, cell=None):
    from IPython import get_ipython
    ipython = get_ipython()
    if cell is None:
        ipython.run_line_magic(magic, line)
    else:
        ipython.run_cell_magic(magic, line, cell)

def halt_notebook():
    import IPython
    ip = IPython.get_ipython()
    ip.ask_exit()
        
def path_user(dataset=None):
    if dataset is not None:
        return Path.home() / 'notebooks' / 'datasets' / dataset.split('/')[-1]
    return Path.home() / 'notebooks' / 'datasets'

def path_shared(dataset=None):
    if dataset is not None:
        return Path.home() / 'notebooks' / 'datasetsshared' / dataset.split('/')[-1]    
    return Path.home() / 'notebooks' / 'datasetsshared'

CONFIG_FILE = '/etc/pipetorch.ini'

def path_cache(dataset=None):
    """
    Where datasets are downloaded by users who may not write in the shared folder, so that 
    others can reuse them. This is /tmp/pipetorch-datasets, or the folder that the
    administrator sets in /etc/pipetorch.ini:

        [datasets]
        cache = /some/disk/pipetorch-datasets
    """
    config = configparser.ConfigParser()
    config.read(CONFIG_FILE)
    root = config.get('datasets', 'cache', fallback=None)
    if root is None:
        tmp = Path('/tmp') if Path('/tmp').is_dir() else Path(tempfile.gettempdir())
        root = tmp / 'pipetorch-datasets'
    root = Path(root)
    if dataset is not None:
        return root / dataset.split('/')[-1]
    return root
