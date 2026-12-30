"""TextCollection with a Hugging Face tokenizer. The tokenizer here is a tiny one, so that
nothing is downloaded."""
from collections import Counter

import numpy as np
import pytest
import torch
from sklearn.metrics import accuracy_score
from torch import nn

from pipetorch.data import TextCollection
from pipetorch.data.kagglereader import KaggleDataset
from pipetorch.train import Trainer

transformers = pytest.importorskip('transformers')

WORDS = ['goal', 'match', 'team', 'stock', 'market', 'price', 'the', 'a']


@pytest.fixture
def tokenizer(tmp_path):
    vocab = tmp_path / 'vocab.txt'
    vocab.write_text('\n'.join(['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]'] + WORDS))
    return transformers.BertTokenizerFast(vocab_file=str(vocab))


def pairs(n=40):
    rng = np.random.default_rng(0)
    topics = [WORDS[:3], WORDS[3:6]]
    return [(i % 2, ' '.join(rng.choice(topics[i % 2], rng.integers(2, 6)))) for i in range(n)]


@pytest.fixture
def news(tokenizer):
    return TextCollection.from_iter(pairs(), test_iter=pairs(10), tokenizer=tokenizer)


def test_offset_batches(news):
    tc = news.split(0.2).collate('offset')
    db = tc.to_databunch(num_workers=2, batch_size=8)
    X, offsets, y = db.sample()
    assert len(offsets) == len(y) == 8 and offsets[0] == 0
    words = tc.decode_sentence_index(X, offsets, 0)
    assert set(words) <= set(WORDS)
    assert (len(db.train_dl.dataset), len(db.valid_dl.dataset), len(db.test_dl.dataset)) == (32, 8, 10)


def test_padded_batches(news):
    tc = news.collate('pad')
    X, y = tc.to_databunch(num_workers=0, batch_size=8, shuffle=False).sample()
    assert X.shape[0] == len(y) == 8
    assert (X == tc.vocab['<pad>']).any()


def test_split_without_a_test_set(tokenizer):
    one = TextCollection.from_iter(pairs(), tokenizer=tokenizer).split(0.25).collate('offset')
    db = one.to_databunch(num_workers=0)
    assert len(db.valid_dl.dataset) == 10   # the test set is used for validation
    two = TextCollection.from_iter(pairs(), tokenizer=tokenizer).split(0.25, 0.5)
    assert (len(two.train), len(two.test), len(two.valid)) == (10, 10, 20)


def test_vocabulary(news):
    assert len(news.vocab) == len(WORDS) + 5
    assert news.vocab.get_itos()[5:] == WORDS
    assert news.encode_sentence('the goal') == news.vocab(['the', 'goal'])
    assert news.encode_sentence('unknown') == [news.vocab['<unk>']]


def test_max_length(tokenizer):
    tc = TextCollection.from_iter(pairs(), tokenizer=tokenizer, max_length=2)
    assert len(tc.encode_sentence('the goal the goal')) == 2


def test_train_the_model_of_the_lesson(news):
    class NewsModel(nn.Module):
        def __init__(self, vocab_size):
            super().__init__()
            self.embedding = nn.EmbeddingBag(vocab_size, 4)
            self.fc = nn.Linear(4, 2)

        def forward(self, text, offsets):
            return self.fc(self.embedding(text, offsets))

    torch.manual_seed(0)
    tc = news.split(0.2).collate('offset')
    db = tc.to_databunch(num_workers=0, batch_size=8)
    t = Trainer(NewsModel(len(tc.vocab)), nn.CrossEntropyLoss(), db.train_dl, db.valid_dl,
                metrics=[accuracy_score], halt_notebook=False, silent=True)
    t.train(10, lr=0.1)
    assert t.optimum(accuracy_score)[0] > 0.9


def test_from_hf(tokenizer):
    split = {'text': ['goal team', 'stock price'], 'label': [1, 0]}
    tc = TextCollection.from_hf({'train': split, 'test': split}, tokenizer=tokenizer)
    assert len(tc.train) == len(tc.test) == 2 and tc.valid is None
    assert tc.labels[0] == 0 and tc.labels[1] == 1


def test_from_csv_and_kaggle(tmp_path, monkeypatch, tokenizer):
    monkeypatch.setenv('HOME', str(tmp_path))

    def fake_download(self, path):
        (path / 'train.csv').write_text('label,text\nsport,goal team\neconomy,stock price\n')

    monkeypatch.setattr(KaggleDataset, '_download', fake_download)
    tc = TextCollection.from_kaggle('owner/news', 'train.csv', shared=False, tokenizer=tokenizer)
    assert [label for label, _ in tc.train] == ['sport', 'economy']
    assert len(tc.labels) == 2


def test_most_common_tokens_for_a_plot(news):
    """The embedding plot of the lesson: index the split train set and look up the words."""
    tc = news.split(0.2)
    counts = Counter(t for i in range(len(tc.train)) for t in tc.encode_sentence(tc.train[i][1]))
    common = [token for token, _ in counts.most_common(3)]
    words = tc.vocab.get_itos()
    assert len(common) == 3 and all(words[token] in WORDS for token in common)
