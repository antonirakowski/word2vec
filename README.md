# Word2Vec from scratch

Skip-gram with negative sampling, pure NumPy.

Trained on [text8](http://mattmahoney.net/dc/textdata.html), evaluated on [WordSim-353](https://gabrilovich.com/resources/data/wordsim353/wordsim353.zip), compared against Gensim.

## Setup

```bash
pip install numpy tqdm gensim scipy scikit-learn matplotlib
```

Get the data:

```bash
wget http://mattmahoney.net/dc/text8.zip && unzip text8.zip
wget https://gabrilovich.com/resources/data/wordsim353/wordsim353.zip && unzip wordsim353.zip -d wordsim353
```

## Training

```bash
python train.py
```

Trains both our model and Gensim with the same hyperparameters. Saves weights to `word2vec_trained.npz` and losses to `our_losses.npy`.

## Results

Evaluation helpers are in [compare.py](compare.py). [compare.ipynb](compare.ipynb) runs them and shows the results.
