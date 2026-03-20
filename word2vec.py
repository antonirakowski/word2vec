import numpy as np
from collections import Counter
from tqdm import tqdm


def load_text8(path: str) -> list[str]:
    with open(path, "r") as f:
        return f.read().split()


def build_vocabulary(
    tokens: list[str], min_count: int = 5
) -> tuple[dict[str, int], np.ndarray]:
    counts = Counter(tokens)
    vocab = {
        word: idx
        for idx, (word, count) in enumerate(counts.most_common())
        if count >= min_count
    }
    freqs = np.array([counts[word] for word in vocab], dtype=np.float64)
    freqs /= freqs.sum()
    return vocab, freqs


def subsample(
    tokens: list[str], vocab: dict[str, int], freqs: np.ndarray, t: float = 1e-4
) -> list[int]:
    keep_probs = {
        word: (np.sqrt(freqs[idx] / t) + 1) * (t / freqs[idx])
        for word, idx in vocab.items()
    }
    return [
        vocab[token]
        for token in tokens
        if token in vocab and np.random.rand() < keep_probs[token]
    ]


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    return float(np.dot(v1, v2) / (n1 * n2))


def build_negative_sampling_table(
    freqs: np.ndarray, table_size: int = 10_000_000
) -> np.ndarray:
    powered = freqs ** 0.75
    powered /= powered.sum()
    return np.random.choice(len(freqs), size=table_size, p=powered)


class Word2Vec:
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 100,
        learning_rate: float = 0.025,
        negative_samples: int = 5,
    ):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.initial_lr = learning_rate
        self.lr = learning_rate
        self.negative_samples = negative_samples

        self.W_in = (
            np.random.uniform(-0.5, 0.5, (vocab_size, embedding_dim)) / embedding_dim
        )
        self.W_out = np.zeros((vocab_size, embedding_dim))

    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -10, 10)))

    def _forward_backward(
        self, center: int, context: int, negatives: np.ndarray
    ) -> float:
        v_c = self.W_in[center].copy()

        pos_score = self._sigmoid(self.W_out[context] @ v_c)
        neg_scores = self._sigmoid(-self.W_out[negatives] @ v_c)

        self.W_in[center] -= self.lr * ((pos_score - 1.0) * self.W_out[context] + (1.0 - neg_scores) @ self.W_out[negatives])
        self.W_out[context] -= self.lr * (pos_score - 1.0) * v_c
        self.W_out[negatives] -= self.lr * np.outer(1.0 - neg_scores, v_c)

        return float(-np.log(pos_score + 1e-10) - np.sum(np.log(neg_scores + 1e-10)))

    def _sample_negatives(self, neg_table: np.ndarray) -> np.ndarray:
        indices = np.random.randint(len(neg_table), size=self.negative_samples)
        return neg_table[indices]

    def train(
        self,
        token_ids: list[int],
        neg_table: np.ndarray,
        window_size: int = 5,
        epochs: int = 5,
    ) -> list[float]:
        total_pairs = epochs * len(token_ids) * (1 + window_size)
        step = 0
        epoch_losses = []

        for epoch in range(epochs):
            epoch_loss = 0.0
            pair_count = 0

            with tqdm(total=len(token_ids), desc=f"Epoch {epoch + 1}/{epochs}") as pbar:
                for i, center in enumerate(token_ids):
                    actual_window = np.random.randint(1, window_size + 1)
                    start = max(0, i - actual_window)
                    end = min(len(token_ids), i + actual_window + 1)

                    for j in range(start, end):
                        if j == i:
                            continue

                        context = token_ids[j]
                        negatives = self._sample_negatives(neg_table)

                        loss = self._forward_backward(center, context, negatives)
                        epoch_loss += loss
                        pair_count += 1
                        step += 1

                        self.lr = max(
                            self.initial_lr * 1e-4,
                            self.initial_lr * (1 - step / total_pairs),
                        )

                    pbar.update(1)

            mean_loss = epoch_loss / pair_count
            epoch_losses.append(mean_loss)
            print(f"loss={mean_loss:.4f} lr={self.lr:.6f}")

        return epoch_losses

    def _cosine_scores(self, vec: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(self.W_in, axis=1)
        norms[norms == 0] = 1e-10
        return (self.W_in @ vec) / (norms * np.linalg.norm(vec))

    def get_embedding(self, idx: int) -> np.ndarray:
        return self.W_in[idx]

    def most_similar(
        self,
        word: str,
        vocab: dict[str, int],
        idx_to_word: dict[int, str],
        topn: int = 10,
    ) -> list[tuple[str, float]]:
        vec = self.W_in[vocab[word]]
        sims = self._cosine_scores(vec)
        sims[vocab[word]] = -1.0

        top_indices = np.argpartition(sims, -topn)[-topn:]
        top_indices = top_indices[np.argsort(sims[top_indices])[::-1]]
        return [(idx_to_word[i], float(sims[i])) for i in top_indices]

    def analogy(
        self,
        word_a: str,
        word_b: str,
        word_c: str,
        vocab: dict[str, int],
        idx_to_word: dict[int, str],
        topn: int = 5,
    ) -> list[tuple[str, float]]:
        vec = (
            self.W_in[vocab[word_b]]
            - self.W_in[vocab[word_a]]
            + self.W_in[vocab[word_c]]
        )

        sims = self._cosine_scores(vec)

        exclude = {vocab[w] for w in (word_a, word_b, word_c)}
        for idx in exclude:
            sims[idx] = -1.0

        top_indices = np.argpartition(sims, -topn)[-topn:]
        top_indices = top_indices[np.argsort(sims[top_indices])[::-1]]
        return [(idx_to_word[i], float(sims[i])) for i in top_indices]

    def save(self, path: str, vocab: dict[str, int]) -> None:
        np.savez(
            path,
            W_in=self.W_in,
            W_out=self.W_out,
            vocab_items=list(vocab.keys()),
            vocab_indices=list(vocab.values()),
        )

    @classmethod
    def load(cls, path: str) -> tuple["Word2Vec", dict[str, int], dict[int, str]]:
        data = np.load(path + ".npz", allow_pickle=True)
        vocab = dict(zip(data["vocab_items"].tolist(), data["vocab_indices"].tolist()))
        idx_to_word = {v: k for k, v in vocab.items()}
        model = cls(
            vocab_size=data["W_in"].shape[0],
            embedding_dim=data["W_in"].shape[1],
        )
        model.W_in = data["W_in"]
        model.W_out = data["W_out"]
        return model, vocab, idx_to_word
