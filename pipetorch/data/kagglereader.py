from pathlib import Path
import pandas as pd
import shutil
import os
import tempfile
from io import StringIO
import pkgutil
from zipfile import ZipFile
from collections import Counter
from pipetorch.helper import path_shared, path_user, path_cache

def _has_files(path):
    """
    Whether a folder contains at least one file that we can see. An empty or unreadable 
    folder does not count as a cached dataset.
    """
    try:
        return path.is_dir() and any(f.is_file() for f in path.rglob('*'))
    except PermissionError:
        return False

def _set_permissions(path, lock):
    """
    Lets every user read a downloaded dataset. With lock=True the files are made read-only,
    so that a dataset that others use is not changed by accident.
    """
    for p in [path, *path.rglob('*')]:
        os.chmod(p, 0o755 if p.is_dir() else 0o444 if lock else 0o644)

def create_kaggle_authentication(username, key):
    """
    Writes the authentication by kaggle to a file, so that PipeTorch can use the kaggle api to 
    download datasets.

    Arguments:
        username: str
            your username at kaggle (you do need to register)
        key: str
            the token that you have generated on your kaggle account (can be read in the .json file)
    """
    if not os.path.exists(Path.home() / '.kaggle'):
        os.mkdir(Path.home() / '.kaggle')
        os.chmod(Path.home() / '.kaggle', 0o700)
    kagglejson = Path.home() / '.kaggle' / 'kaggle.json'
    if not os.path.exists(kagglejson):
        with open (kagglejson, "w") as fout:
            fout.write("{" + f'"username":"{username}", "key":"{key}"' + "}")
            print(f'kaggle authorization written to {kagglejson}')
        os.chmod(kagglejson, 0o600)
    else:
        print(f'kaggle authorization already exists, check {kagglejson}')

def get_kaggle_api():
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
    except:
        raise ValueError('''
        the Kaggle library is not installed, install with (for example)
        conda install -c conda-forge kaggle
        ''')
    try:
        api.authenticate()
        return api
    except:
        raise ValueError('''
        Error authenticating kaggle you need to:
        (1) register at kaggle 
        (2) generate a token/key, and 
        (3) put your user credentials in ~/.kaggle/kaggle.json. 

        You can perform (3) using pipetorch.data.create_kaggle_authentication(username, key)
        ''')

class KaggleDataset():
    """
    Represents a Kaggle dataset that can be downloaded into a DataFrame. 

    Downloaded datasets are stored so that they are only downloaded once. A dataset is looked up
    in ~/notebooks/datasetsshared (shared between users) and then in ~/notebooks/datasets. When it
    is not found, it is downloaded to:
    - the shared folder, when you are allowed to write there,
    - otherwise the download cache (see path_cache), where all users on the machine reuse it,
    - ~/notebooks/datasets when there is no shared folder (e.g. on your own laptop).

    If the dataset is not cached, this functions requires a valid .kaggle/kaggle.json file, that you can 
    create manually or with the function `create_kaggle_authentication()`.

    Args:
        id: str
            An identifier for the Kaggle dataset. For competitions this is the competitionname,
            for other datasets this is username/datasetname. For competitions, the useraccount with the 
            Kaggle credentials must have accepted the competition rules on the Kaggle website.

        shared: Bool (True)
            When False, only ~/notebooks/datasets is used.

        force: bool (False)
            Download again, to replace an earlier download. A dataset in a shared folder that you
            are not allowed to write is used as it is.

        ext: str (csv)
            this extension is used to only consider files with this extension, so that
            a dataset that contains only a single .csv (or othert ext) files, 
            and additional files with metadata or documentation, there is no need
            to specify the filename. Set to None or '' to not use an ext.
    """
    def __init__(self, id, shared=True, force=False, ext='csv', **kwargs):
        self.id = id
        self.shared = shared
        self.force = force
        self.competition = (id is None) or ('/' not in id)
        self.ext = ext
        self.kwargs = kwargs
        self.read_csv = {}
            
    def __repr__(self):
        return f'KaggleDataset({self.id})'
    
    @property
    def api(self):
        try:
            return self._api
        except:
            self._api = get_kaggle_api()
            return self._api

    @property
    def path_user(self):
        return path_user() / self.id.split('/')[-1]

    @property
    def path_shared(self):
        return path_shared() / self.id.split('/')[-1]    

    @property
    def path_kaggle(self):
        return Path('../input') / self.id.split('/')[-1]
        
    @property
    def url(self):
        if self.competition:
            return f'https://www.kaggle.com/competitions/{self.id}'
        else:
            return f'https://www.kaggle.com/datasets/{self.id}'
        
    @property
    def path_cache(self):
        return path_cache() / self.id.split('/')[-1]

    @property
    def path(self):
        try:
            return self._path
        except AttributeError: pass
        self._path = self._locate()
        return self._path

    def _locate(self):
        """Returns the folder with the dataset, downloading it when needed."""
        if self.path_kaggle.exists():
            return self.path_kaggle
        has_shared = self.shared and path_shared().is_dir()
        may_write_shared = has_shared and os.access(path_shared(), os.W_OK)
        if self.shared and _has_files(self.path_shared):
            if self.force:
                if may_write_shared:
                    self._fetch(self.path_shared)
                else:
                    print(f'Using the shared copy of {self.id}, you cannot replace it')
            return self.path_shared
        if _has_files(self.path_user):
            if self.force:
                self._fetch(self.path_user)
            return self.path_user
        if may_write_shared:
            target = self.path_shared
        elif has_shared:
            target = self.path_cache
        else:
            target = self.path_user
        if self.force or not _has_files(target):
            self._fetch(target)
        return target

    def _fetch(self, target):
        """
        Downloads into a temporary folder next to the target and renames that when the 
        download is complete, so that nobody sees half a dataset.
        """
        root = target.parent
        if not root.is_dir():
            root.mkdir(parents=True, exist_ok=True)
            if root == path_cache():
                os.chmod(root, 0o1777)   # everyone may add datasets, only remove their own
        staging = Path(tempfile.mkdtemp(prefix=f'.{target.name}-', dir=root))
        try:
            self._download(staging)
            if not _has_files(staging):
                raise ValueError(f'No files downloaded for {self.id}')
            _set_permissions(staging, lock=target != self.path_user)
            try:
                if target.exists():
                    shutil.rmtree(target)
                staging.rename(target)
            except OSError:
                # someone else owns the folder, or downloaded it at the same moment
                if not _has_files(target):
                    raise
                print(f'Using the existing copy of {self.id} in {target}')
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def remove_user(self):
        try:
            shutil.rmtree(self.path_user)
        except: pass 
    
    def _download(self, path):
        if self.competition:
            print(f'Downloading competition {self.id} from kaggle to {path}')
            self.api.competition_download_files(self.id, path=path)
            self.unzip(path)
        else:
            print(f'Downloading dataset {self.id} from kaggle to {path}')
            self.api.dataset_download_files(self.id, path=path, unzip=True)
                 
    def unzip(self, path=None):
        path = path or self.path
        for zfile in list(path.glob('*.zip')):
            zip = ZipFile(zfile)
            zip.extractall(path=path)
            zfile.unlink()     
          
    @property
    def files(self):
        try:
            return self._files
        except:
            assert self.path.exists(), f'Problem (down)loading Kaggle dataset {self.id}'
            if self.ext is not None and len(self.ext) > 0:
                self._files = [ str(f) for f in self.path.glob(f'**/*.{self.ext}') ]
                if len(self._files) > 0:
                    return self._files
                self._files = [ str(f) for f in self.path.glob('**/*') ]
            return self._files
      
    def file(self, filename=None):
        if filename is None and len(self.files) == 1:
            return self.files[0]
        for f in self.files:
            if f.endswith( str(filename) ):
                return f
        for f in self.files:
            if f.endswith( str(filename) + '.' + self.ext ):
                return f
        for f in self.files:
            if f.startswith( str(filename) ):
                return f
        print(f'Specify one of the files: {self.files}')
        return None
        
    def _get(self, key):
        """
        Returns a Pandas DataFrame for the (downloaded or cached) datafile.
        """
        filepath = self.file(key)
        if filepath:
            if filepath in self.read_csv:
                kwargs = self.read_csv[filepath]
            else:
                kwargs = self.kwargs
            df = pd.read_csv(filepath, **kwargs)
            df.attrs = {'filename':filepath,
                         'args':kwargs,
                         'kaggle_url':self.url,
                         'dataset':self }
            return df
        
    @property
    def dfs(self):
        return { key: self._get(key) for key in self.files }
            
    def read(self, filename=None, **kwargs):
        filepath = self.file(filename)
        if filepath:
            self.read_csv[ filepath ] = kwargs
            return self._get( filename )
        
    def info(self):
        """
        Dumps a dictionary of properties of a dataset listed in the Kaggle database.
        
        Note: only works for datasets and not for competitions.
        """
        return _Kaggle().search_datasets(search=self.id)
    
class _Kaggle:
    def dataset(self, id, shared=True, force=False, ext='csv', **kwargs):
        """
        Returns a Kaggle dataset object.

        If the dataset is not cached it will be downloaded and stored. 
        The dataset is stored by default in a folder
        with the dataset name in `~/notebooks/datasets`. A shared folder ~/notebooks/datasetsshared is used to
        share dataset with multiple users.

        If the dataset is not cached, this functions requires a valid .kaggle/kaggle.json file, that you can 
        create manually or with the function `create_kaggle_authentication()`.
    
        Arguments:
            id: str identifier for a Kaggle dataset
                for datasets: last two parts of the kaggle url, e.g. 'uciml/autompg-dataset'
                for competitions: only last part of the kaggle url, e.g. 'mlms1'
            shared: bool (False)
                save the dataset in notebooks/datasetsshared instead of notebooks/datasets, allowing to share downloaded
                files between users.
            force: bool (False)
                when True, the dataset is always downloaded
        """
        return KaggleDataset(id, shared=shared, force=force, ext=ext, **kwargs)

    def read_all(self, id, shared=True, force=False, ext='csv', **kwargs):
        """
        Reads a Kaggle dataset as a DataFrame. 

        Example:
            read_df('uciml/autompg-dataset')
                to read/download `https://www.kaggle.com/datasets/uciml/autompg-dataset`
            read_df('robmarkcole/occupancy-detection-data-set-uci', 'datatraining.txt')
                to read a specific file from a dataset

        Arguments:
            id: str identifier for a Kaggle dataset
                for datasets: last two parts of the kaggle url, e.g. 'uciml/autompg-dataset'
                for competitions: only last part of the kaggle url, e.g. 'mlms1'
            filename: str (None)
                the filename that is used as the train set, e.g. 'train.csv'. If None, and there
                is only one file in the dataset, that is used. Otherwise am Exception is thrown.
            shared: bool (False)
                save the dataset in ~/notebooks/datasetsshared instead of ~/notebooks/datasets, allowing to share downloaded
                files between users.
            force: bool (False)
                when True, the dataset is always downloaded
            ext: str ('csv')
                The extension to use when no filename has been specified
            **kwargs:
                additional parameters passed to pd.read_csv. For example, when a multichar delimiter is used
                you will have to set engine='python'.

        Returns: DataFrame
        """        
        k = self.dataset(id, shared=shared, force=force, ext=ext, **kwargs)
        return k.dfs
                        
    def read_df(self, id, filename=None, shared=True, force=False, ext='csv', **kwargs):
        """
        Reads a Kaggle dataset as a DataFrame. 

        Example:
            read_df('uciml/autompg-dataset')
                to read/download `https://www.kaggle.com/datasets/uciml/autompg-dataset`
            read_df('robmarkcole/occupancy-detection-data-set-uci', 'datatraining.txt')
                to read a specific file from a dataset

        Arguments:
            id: str identifier for a Kaggle dataset
                for datasets: last two parts of the kaggle url, e.g. 'uciml/autompg-dataset'
                for competitions: only last part of the kaggle url, e.g. 'mlms1'
            filename: str (None)
                the filename that is used as the train set, e.g. 'train.csv'. If None, and there
                is only one file in the dataset, that is used. Otherwise am Exception is thrown.
            shared: bool (False)
                save the dataset in ~/notebooks/datasetsshared instead of ~/notebooks/datasets, allowing to share downloaded
                files between users.
            force: bool (False)
                when True, the dataset is always downloaded
            ext: str ('csv')
                The extension to use when no filename has been specified
            **kwargs:
                additional parameters passed to pd.read_csv. For example, when a multichar delimiter is used
                you will have to set engine='python'.

        Returns: DataFrame
        """        
        k = self.dataset(id, shared=shared, force=force, ext=ext)
        if filename is None:
            if len(k.files) == 1:
                return k.read(k.files[0], **kwargs)
            print(f'There are multiple files in the dataset {k.files}')
        else:
            return k.read(filename, **kwargs)
            
    @property
    def api(self):
        try:
            return self._api
        except:
            self._api = get_kaggle_api()
            return self._api
  
    def search_datasets(self, search=None, sort_by='downloadCount'):
        return self.api.datasets_list(search=search, sort_by=sort_by)
    
    def search_datasets_urls(self, search=None, sort_by='downloadCount'):
        return [ d['url'] for d in self.search_datasets( search=search, sort_by=sort_by) ]

    def search_competitions(self, search=None, online=False, sort_by='numberOfTeams'):
        return self.api.competitions_list(search=search, sort_by=sort_by)
            
    def search_competitions_urls(self, search=None, online=False, sort_by='numberOfTeams'):
        return [ d.url for d in self.search_competitions(search=search, sort_by=sort_by) ]
            
    def _print_urls(self, urls, levels):
        parts = [ u.split('/') for u in urls ]
        names = [ '/'.join( p[-levels:] ) for p in parts ]
        print('\n'.join( [ f'{name} - {url}' for name, url in zip(names, urls) ] ) )            
        
    def search(self, search=None):
        path = path_shared()
        matches =[ str(f) for f in path.glob('*') if f.is_dir() and search in f.parts[-1] ]
        if len(matches) > 0:
            print('Cached shared matches')
            print('---------------------')
            self._print_urls(matches, 1 )
            print()
        path = path_user()
        matches =[ str(f) for f in path.glob('*') if f.is_dir() and search in f.parts[-1] ]
        if len(matches) > 0:
            print('Cached user matches')
            print('-------------------')
            self._print_urls(matches, 1 )
            print()
        matches = self.search_datasets_urls(search=search)
        if len(matches) > 0:
            print('Online datasets (first page) name is username/name')
            print('---------------')
            self._print_urls(matches, 2 )
            print()
        matches = self.search_competitions_urls(search=search)
        if len(matches) > 0:
            print('Online competitions (first page) name part after last /')
            print('-------------------')
            self._print_urls(matches, 1 )

    def info(self, id):
        """
        Dumps a dictionary of properties of a dataset listed in the Kaggle database.
        
        Note: only works for datasets and not for competitions.
        
        Args:
            id: str, a kaggle dataset identifier (e.g. username/datasetname)
        """
        assert '/' in id, 'info only works for dataset and not for competitions'
        matches = self.search_datasets(search=id)
        matches = [ m for m in matches if m['url'].endswith( '/' + id ) ]
        if len(matches) > 0:
            return matches[0]
        else:
            print(f'{id} not found as a dataset')
            
Kaggle = _Kaggle()
