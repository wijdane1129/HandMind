"""S8 (optional) - EEGNet, a small convolutional network for EEG.

Lawhern et al. (2018), "EEGNet: a compact convolutional neural network for
EEG-based brain-computer interfaces", J. Neural Eng. Version EEGNet-8,2:

    input (1, n_channels, n_times)
    1. temporal convolution (8 filters, 0.5 s long)   -> learned band-pass filters
    2. depthwise spatial convolution (2 per filter)   -> learned CSP-like filters
    3. average pooling + dropout
    4. separable convolution (16 filters)             -> summarises in time
    5. average pooling + dropout -> linear layer -> class probabilities

So it learns by itself the same 3 steps as the classic pipelines
(frequency band, spatial filter, classification), with ~2,000 weights.

Wrapped as a scikit-learn classifier (fit / predict_proba / classes_), so
scripts.evaluate --models eegnet and the online bundle work unchanged.
PyTorch is needed only for this model:  pip install torch
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from . import config


def _torch():
    try:
        import torch
    except ImportError as err:  # pragma: no cover - depends on the machine
        raise ImportError("EEGNet needs PyTorch: pip install torch") from err
    return torch


def torch_available():
    try:
        _torch()
        return True
    except ImportError:
        return False


def build_eegnet(n_channels, n_times, n_classes, sfreq=config.SFREQ,
                 F1=8, D=2, F2=16, dropout=0.5):
    torch = _torch()
    nn = torch.nn
    k1 = int(sfreq // 2)            # 0.5 s temporal kernel (64 at 128 Hz in the paper)
    p1, p2 = 4, 8

    class EEGNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.block1 = nn.Sequential(
                nn.Conv2d(1, F1, (1, k1), padding=(0, k1 // 2), bias=False),
                nn.BatchNorm2d(F1),
                nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),
                nn.BatchNorm2d(F1 * D),
                nn.ELU(),
                nn.AvgPool2d((1, p1)),
                nn.Dropout(dropout),
            )
            self.block2 = nn.Sequential(
                nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8),
                          groups=F1 * D, bias=False),
                nn.Conv2d(F1 * D, F2, 1, bias=False),
                nn.BatchNorm2d(F2),
                nn.ELU(),
                nn.AvgPool2d((1, p2)),
                nn.Dropout(dropout),
            )
            with torch.no_grad():
                n_out = self.block2(self.block1(
                    torch.zeros(1, 1, n_channels, n_times))).numel()
            self.classify = nn.Linear(n_out, n_classes)

        def forward(self, x):
            x = self.block2(self.block1(x))
            return self.classify(x.flatten(1))

    return EEGNet()


class EEGNetClassifier(BaseEstimator, ClassifierMixin):
    """scikit-learn wrapper around EEGNet.

    The signal (volts) is standardised per channel with the training-set
    statistics, then the network is trained with Adam for `epochs` passes
    (fixed number, no early stopping: no validation set is taken from the
    few trials of one subject).
    """

    def __init__(self, sfreq=config.SFREQ, epochs=config.EEGNET_EPOCHS,
                 batch_size=config.EEGNET_BATCH, lr=config.EEGNET_LR,
                 seed=config.RANDOM_SEED):
        self.sfreq = sfreq
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed

    def _prep(self, X):
        torch = _torch()
        X = (np.asarray(X, dtype=np.float32) - self.mean_) / self.std_
        return torch.from_numpy(X[:, None].astype(np.float32))

    def fit(self, X, y):
        torch = _torch()
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=np.float32)
        self.classes_ = np.unique(y)
        idx = np.searchsorted(self.classes_, y)
        self.mean_ = X.mean(axis=(0, 2), keepdims=True)[0]
        self.std_ = X.std(axis=(0, 2), keepdims=True)[0] + 1e-12
        self.net_ = build_eegnet(X.shape[1], X.shape[2], len(self.classes_), self.sfreq)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        loss_fn = torch.nn.CrossEntropyLoss()
        Xt, yt = self._prep(X), torch.from_numpy(idx.astype(np.int64))
        self.net_.train()
        for _ in range(self.epochs):
            order = rng.permutation(len(yt))
            for a in range(0, len(order), self.batch_size):
                b = order[a:a + self.batch_size]
                if len(b) < 2:          # BatchNorm needs 2 samples
                    continue
                opt.zero_grad()
                loss = loss_fn(self.net_(Xt[b]), yt[b])
                loss.backward()
                opt.step()
        self.net_.eval()
        return self

    def predict_proba(self, X):
        torch = _torch()
        with torch.no_grad():
            return torch.softmax(self.net_(self._prep(X)), dim=1).numpy()

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def make_eegnet(n_channels=None, sfreq=config.SFREQ, **_):
    return EEGNetClassifier(sfreq=sfreq)
