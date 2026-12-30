from collections import Counter
from torch.utils.data import DataLoader, IterableDataset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data.dataset import random_split
from .databunch import Databunch
from .kagglereader import KaggleDataset
import torch
import copy
import warnings

DEFAULT_TOKENIZER = 'distilbert-base-uncased'

class Vocab:
    """
    The vocabulary of a Hugging Face tokenizer, with the methods that were used on the
    vocabulary of torchtext.
    """
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self._special = { '<pad>': tokenizer.pad_token_id, '<unk>': tokenizer.unk_token_id }

    def __len__(self):
        return len(self.tokenizer)

    def __getitem__(self, token):
        if token in self._special:
            return self._special[token]
        return self.tokenizer.convert_tokens_to_ids(token)

    def __contains__(self, token):
        return token in self.tokenizer.get_vocab()

    def __call__(self, tokens):
        return self.lookup_indices(tokens)

    def lookup_indices(self, tokens):
        return self.tokenizer.convert_tokens_to_ids(list(tokens))

    def lookup_tokens(self, ids):
        return self.tokenizer.convert_ids_to_tokens([ int(i) for i in ids ])

    def get_itos(self):
        try:
            return self._itos
        except AttributeError:
            self._itos = self.lookup_tokens(range(len(self)))
            return self._itos

class TextCollection:
    """
    Setup an in memory text collection. The texts are split into tokens by a tokenizer of
    Hugging Face, which also provides the vocabulary.

    Args:
        train: TextDataSet
        valid: TextDataSet (None)
        test: TextDataSet (None)
        tokenizer: str or Hugging Face tokenizer ('distilbert-base-uncased')
            the name of a tokenizer on Hugging Face, or a tokenizer that was already loaded
        labels: LabelSet (None)
            a set of labes to use. If None, a LabelSet is constructed from the train set
        collate: callable (None)
            a function to prepare a batch, for example by padding all sentences to equal
            length.
        max_length: int (None)
            when set, longer texts are cut off after this number of tokens

    The arguments language, min_freq, vocab and specials of earlier versions are ignored:
    the tokenizer determines the vocabulary.
    """

    def __init__(self, train, test=None, valid=None, language=None, min_freq=None, vocab=None,
                 labels = None, specials=None, collate=None, tokenizer=None, max_length=None):
        if language is not None or min_freq is not None or vocab is not None or specials is not None:
            warnings.warn('language, min_freq, vocab and specials are ignored, the tokenizer '
                          'determines the vocabulary')
        self.test = test
        self.train = train
        self.valid = valid
        self.labels = labels
        self.max_length = max_length
        self._tokenizer = DEFAULT_TOKENIZER if tokenizer is None else tokenizer
        self._vocab = None
        self.__collate = collate

    @classmethod
    def from_hf(cls, dataset, text_column='text', label_column='label', **kwargs):
        """
        Reads a TextCollection from a dataset on Hugging Face, using its train split and,
        when present, its test and validation split.

        Example:
            TextCollection.from_hf('ag_news').split(0.05).collate('offset')

        Arguments:
            dataset: str or DatasetDict
                the name of the dataset, or the result of datasets.load_dataset
            text_column: str ('text')
                the column that contains the texts
            label_column: str ('label')
                the column that contains the labels
            **kwargs: see the TextCollection constructor, e.g. tokenizer or max_length

        Returns: TextCollection
        """
        if isinstance(dataset, str):
            from datasets import load_dataset
            dataset = load_dataset(dataset)
        def pairs(split):
            if split not in dataset:
                return None
            return zip(dataset[split][label_column], dataset[split][text_column])
        return cls.from_iter(pairs('train'), test_iter=pairs('test'),
                             valid_iter=pairs('validation'), **kwargs)

    @classmethod
    def from_iter(cls, train_iter, test_iter=None, valid_iter=None, **kwargs):
        """
        Reads a TextCollection from iterators over (label, text) pairs.
        
        Arguments:
            train_iter: str
                iterator that is used as the train set, e.g. 'train.csv'
            test_iter: str (None)
                iterator that is used as the test set, e.g. 'test.csv'
            valid_iter: str (None)
                iterator that is used as the valid set, e.g. 'valid.csv'
            **kwargs: see the TextCollection constructor for additional arguments
                      such as tokenizer, max_length, labels, collate 
        Returns: TextCollection
        """
        train = TextDataSet.from_iter(train_iter)
        test = None if test_iter is None else TextDataSet.from_iter(test_iter)
        valid = None if valid_iter is None else TextDataSet.from_iter(valid_iter)
        return cls(train, test=test, valid=valid, **kwargs)
    
    @classmethod
    def from_csv(cls, train_filename, test_filename=None, valid_filename=None, **kwargs):
        """
        Reads a TextCollection from csv files. 
        
        Typically, the files are assumed to be organized in lines with the format: label, text
        Although often these files have a .csv extension, the files are not true csv files.
        
        Example:
            read_from_csv('train.csv', test_filename='test.csv', min_freq=1)
            to combine a train and test set in a single TextCollection

        Arguments:
            train_filename: str
                the filename that is used as the train set, e.g. 'train.csv'
            test_filename: str (None)
                the filename that is used as the test set, e.g. 'test.csv'
            valid_filename: str (None)
                the filename that is used as the valid set, e.g. 'valid.csv'
            **kwargs: see the TextCollection constructor for additional arguments
                      such as tokenizer, max_length, labels, collate 
        Returns: TextCollection
        """
        train = TextDataSet.from_csv(train_filename)
        test = None if test_filename is None else TextDataSet.from_csv(test_filename)
        valid = None if valid_filename is None else TextDataSet.from_csv(valid_filename)
        return cls(train, test=test, valid=valid, **kwargs)

    @classmethod
    def from_kaggle(cls, dataset, train=None, test=None, valid=None, shared=True, force=False, **kwargs):
        """
        Reads a TextCollection from a Kaggle dataset. The files are forwarded to from_csv().
        
        The downloaded dataset is automatically stored so that the next time
        it is read from file rather than downloaded. 
        The dataset is stored by default in a folder
        with the dataset name in `~/notebooks/datasets`. 

        If the dataset is not cached, this functions requires a valid .kaggle/kaggle.json file, that you can 
        create manually or with the function `create_kaggle_authentication()`.

        Note: there is a difference between a Kaggle dataset and a Kaggle competition. For the latter, 
        you have to use `read_from_kaggle_competition`.

        Example:
            read_from_kaggle('yufengdev/bbc-text-categorization')
                to read/download `https://www.kaggle.com/datasets/yufengdev/bbc-text-categorization`

        Arguments:
            dataset: str
                the username/dataset part of the kaggle url, e.g. uciml/autompg-dataset for 
            train: str (None)
                the filename that is used as the train set, e.g. 'train.csv'
            test: str (None)
                the filename that is used as the test set, e.g. 'test.csv'
            valid: str (None)
                the filename that is used as the valid set, e.g. 'valid.csv'
            shared: bool (False)
                save the dataset in ~/notebooks/datasetsshared instead of ~/notebooks/datasets, allowing to share downloaded
                files between users.
            force: bool (False)
                when True, the dataset is always downloaded
            **kwargs: see the TextCollection constructor for additional arguments
                      such as tokenizer, max_length, labels, collate 
        Returns: TextCollection
        """
        k = KaggleDataset(dataset, shared=shared, force=force)
        train = k.file(train)
        if test is not None:
            test = k.file(test)
        if valid is not None:
            valid = k.file(valid)
        return cls.from_csv(train, test_filename=test, valid_filename=valid, **kwargs)

    @property
    def _collate(self):
        return self.__collate
    
    def collate(self, collate):
        """
        Return a textcollection for which the dataset is prepared as:
        'pad': the sentences ae padded with a '<pad>' token to have equal length
        'offset': a batch is a list of tokenids and a seperate list of offsets indicate where a new sentence starts.
        ...: a cusrom collation function
        
        """
        cls = { 'offset': OffsetTextCollection, 'pad': PaddedTextCollection }.get(collate, TextCollection)
        return cls(self.train, test=self.test, valid=self.valid, labels=self._labels,
                   tokenizer=self._tokenizer, max_length=self.max_length,
                   collate=None if isinstance(collate, str) else collate)

    def split(self, *perc, test_perc=None, valid_perc=None):
        """
        Creates out-of-sample test and valid sets.
        
        Args:
            perc, test_perc, valid_perc: float[0-1]
                fraction of the data that is used resp. for the test and valid set.
                When a fixed test set is used, the first positional argument is used as
                valid_perc, otherwise as test_perc.

        Returns: TextCollection
            a shallow copy of this TextCollection that is configured to 
            split the data in a train, test and/or valid set

        Note: you cannot resplit a textcollection that was already split, or if it has a fixed validation set.
        """
        assert test_perc is None or self.test is None, 'You cannot specify a test_perc if a fixed test set is given'
        assert self.valid is None, 'You cannot resplit a text collection that was already split or that has a fixed validation set'
        assert len(perc) < 3, 'Too many percentages'
        assert len(perc) < 2 or (test_perc is None and valid_perc is None), 'Too many percentages'
        if len(perc) == 2:
            test_perc, valid_perc = perc
        elif len(perc) == 1:
            if self.test is not None or test_perc is not None:
                valid_perc = perc[0]
            else:
                test_perc = perc[0]

        r = copy.copy(self)
        test_count = 0 if test_perc is None else round(test_perc * len(r.train))
        valid_count = 0 if valid_perc is None else round(valid_perc * len(r.train))
        train_count = len(r.train) - test_count - valid_count
        train, test, valid = random_split(r.train, [train_count, test_count, valid_count])
        r.train = train
        if test_count:
            r.test = test
        if valid_count:
            r.valid = valid
        return r

    @property
    def tokenizer(self):
        """
        The Hugging Face tokenizer that transforms a text into token ids.
        """
        if isinstance(self._tokenizer, str):
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self._tokenizer)
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, value):
        self._tokenizer = value
        self._vocab = None

    @property
    def vocab(self):
        """
        The vocabulary of the tokenizer, that maps all tokens to numbers.
        """
        if self._vocab is None:
            self._vocab = Vocab(self.tokenizer)
        return self._vocab

    @property
    def labels(self):
        """
        Collection of groud truth labels for the TextCollection
        """
        if self._labels is None:
            self._labels = LabelSet(Counter( l for l, _ in self.train ))
        return self._labels

    @labels.setter
    def labels(self, value):
        self._labels = value

    @property
    def _pad_id(self):
        if self.tokenizer.pad_token_id is not None:
            return self.tokenizer.pad_token_id
        return self.tokenizer.eos_token_id

    def decode_sentence_index(self, words, index):
        """
        returns a list of tokens for the text at index in words.
        """
        return self.decode_sentence(words[index])
    
    def decode_sentence(self, tokenids):
        # lookup_tokens on vocab transforms List(int) -> List(str)
        return self.vocab.lookup_tokens(list(tokenids))

    def encode_sentence(self, sentence):
        """
        returns the list of token ids for a text
        """
        return self.tokenizer(sentence, add_special_tokens=False, verbose=False,
                              truncation=self.max_length is not None,
                              max_length=self.max_length)['input_ids']

    def to_databunch(self, batch_size=32, shuffle=True, balance=False, **kwargs):
        """
        Return: a databunch (object with a dataloader for the train, valid, (test) set)
        batch_size (None): the batch_size used by the DataLoader
        shuffle (True): whether the samples are shuffled between epochs
        balance (False): if the training set is to be balanced (only works for binary classification)
        **kwargs: any other named argument that Databunch accepts
        
        Note: creating a databunch does not modify the original TextCollection, instead a shallow copy is made
        and creating the databunch usually triggers split, balance and creation of the vocabulary to be triggered.
        You can access the shallow copy of the textcollection through db.textcollection and the generated 
        vocabulary through db.vocab.
        """
        r = copy.copy(self)
        r.labels, r.vocab   # build these once, before the DataLoader starts workers
        db = Databunch(None, r.train, r.test, r.valid, batch_size=batch_size, test_batch_size=batch_size, shuffle=shuffle, balance=balance, collate=r._collate, **kwargs)
        db.textcollection = r
        db.vocab = r.vocab
        return db

    def GloVe(self, *args, **kwargs):
        raise NotImplementedError('GloVe came with torchtext, which no longer exists. Load word '
                                  'vectors from a .vec file instead.')

class PaddedTextCollection(TextCollection):
    def _collate(self, batch):
        label_list, text_list = [], []
        for (_label, _text) in batch:
            label_list.append(self.labels[_label])
            processed_text = torch.tensor(self.encode_sentence(_text), dtype=torch.int64)
            text_list.append(processed_text)
        label_list = torch.tensor(label_list, dtype=torch.int64)
        text_list = pad_sequence(text_list, batch_first=True, padding_value=self._pad_id)
        return text_list, label_list

    def decode_sentence_index(self, words, index):
        return super().decode_sentence(words[index].squeeze())
        
    def decode_sentences(self, words):
        return [ self.decode_sentence(words, i) for i in range(len(words))]
    
class OffsetTextCollection(TextCollection):
    def _collate(self, batch):
        label_list, text_list, offsets = [], [], [0]
        for (_label, _text) in batch:
            label_list.append(self.labels[_label])
            processed_text = torch.tensor(self.encode_sentence(_text), dtype=torch.int64)
            text_list.append(processed_text)
            offsets.append(processed_text.size(0))
        label_list = torch.tensor(label_list, dtype=torch.int64)
        offsets = torch.tensor(offsets[:-1]).cumsum(dim=0)
        text_list = torch.cat(text_list)
        return text_list, offsets, label_list

    def decode_sentence_index(self, words, offsets, index):
        start = offsets[index]
        end = offsets[index+1] if index < len(offsets)-1 else len(words)
        return super().decode_sentence(words[start:end])
        
    def decode_sentences(self, words, offsets):
        return [ self.decode_sentence(words, offsets, i) for i in range(len(offsets))]
    
class LabelSet:
    def __init__(self, labels):
        self.labels = labels
        self._itol = sorted(labels.keys())
        self._ltoi = {l:i for i, l in enumerate(self._itol)}
        
    def __getitem__(self, label):
        return self._ltoi[label]
    
    def __len__(self):
        return len(self._itol)
    
    def lookup_labels(self, labels):
        return [self._ltoi[l] for l in labels]
    
    def lookup_ints(self, ints):
        return [self._itol[i] for i in ints]

class TextDataSet:    
    @classmethod
    def from_iter(cls, it):
        r = cls()
        r.data = list(it)
        return r
        
    @classmethod
    def from_csv(cls, filename, header=True, delimiter=','):
        r = cls()
        with open(filename) as fin:
            r.data = [ l.split(delimiter, 1) for l in fin ]
        if header:
            r.data = r.data[1:]
        return r
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        return self.data.__getitem__(index)
