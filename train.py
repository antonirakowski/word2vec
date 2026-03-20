import warnings

import numpy as np
from gensim.models import Word2Vec as GensimWord2Vec

from word2vec import (
    Word2Vec,
    load_text8,
    build_vocabulary,
    subsample,
    build_negative_sampling_table,
)

warnings.filterwarnings("ignore")

EMBEDDING_DIM = 300
WINDOW_SIZE = 5
NEGATIVE_SAMPLES = 5
MIN_COUNT = 5
EPOCHS = 5
LEARNING_RATE = 0.01

DATA_PATH = "text8"
MODEL_SAVE_PATH = "word2vec_trained"
GENSIM_SAVE_PATH = "gensim_word2vec"
LOSSES_SAVE_PATH = "our_losses.npy"


def main() -> None:
    tokens = load_text8(DATA_PATH)
    vocab, freqs = build_vocabulary(tokens, min_count=MIN_COUNT)
    token_ids = subsample(tokens, vocab, freqs)
    neg_table = build_negative_sampling_table(freqs)

    print("Training our model")
    our_model = Word2Vec(
        vocab_size=len(vocab),
        embedding_dim=EMBEDDING_DIM,
        learning_rate=LEARNING_RATE,
        negative_samples=NEGATIVE_SAMPLES,
    )
    our_losses = our_model.train(
        token_ids, neg_table, window_size=WINDOW_SIZE, epochs=EPOCHS
    )
    our_model.save(MODEL_SAVE_PATH, vocab)
    np.save(LOSSES_SAVE_PATH, np.array(our_losses))

    print("Training Gensim Word2Vec")
    gensim_model = GensimWord2Vec(
        sentences=[tokens],
        vector_size=EMBEDDING_DIM,
        window=WINDOW_SIZE,
        min_count=MIN_COUNT,
        sg=1,
        negative=NEGATIVE_SAMPLES,
        alpha=LEARNING_RATE,
        epochs=EPOCHS,
        workers=4,
        seed=42,
    )
    gensim_model.save(GENSIM_SAVE_PATH)


if __name__ == "__main__":
    main()
