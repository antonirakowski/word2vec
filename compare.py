import csv
import numpy as np
import matplotlib.pyplot as plt
from typing import TypedDict, cast
from scipy.stats import spearmanr, pearsonr
from sklearn.manifold import TSNE
from word2vec import cosine_similarity


def load_wordsim353(path: str) -> list[tuple[str, str, float]]:
    pairs = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            pairs.append((row[0].lower(), row[1].lower(), float(row[2])))
    return pairs


def evaluate_wordsim(
    embeddings: dict[str, np.ndarray], pairs: list[tuple[str, str, float]]
) -> tuple[float, float, int]:
    pred, gold = [], []
    for w1, w2, score in pairs:
        if w1 in embeddings and w2 in embeddings:
            pred.append(cosine_similarity(embeddings[w1], embeddings[w2]))
            gold.append(score)

    return cast(float, pearsonr(pred, gold)[0]), cast(float, spearmanr(pred, gold)[0]), len(pred)


class AnalogyResult(TypedDict):
    query: str
    top5: list[tuple[str, float]]


def evaluate_analogies(
    embeddings: dict[str, np.ndarray],
    analogies: list[tuple[str, str, str]],
) -> list[AnalogyResult]:
    all_words = list(embeddings.keys())
    all_vecs = np.array(list(embeddings.values()))

    results = []
    norms = np.linalg.norm(all_vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    normed = all_vecs / norms

    word_to_idx = {w: i for i, w in enumerate(all_words)}

    for word_a, word_b, word_c in analogies:
        if any(w not in embeddings for w in (word_a, word_b, word_c)):
            results.append({"query": f"{word_b} - {word_a} + {word_c}", "top5": []})
            continue

        query = embeddings[word_b] - embeddings[word_a] + embeddings[word_c]
        query_norm = query / (np.linalg.norm(query) + 1e-10)
        sims = normed @ query_norm

        for w in (word_a, word_b, word_c):
            if w in word_to_idx:
                sims[word_to_idx[w]] = -1.0

        top5_idx = np.argpartition(sims, -5)[-5:]
        top5_idx = top5_idx[np.argsort(sims[top5_idx])[::-1]]
        results.append({
            "query": f"{word_b} - {word_a} + {word_c}",
            "top5": [(all_words[i], float(sims[i])) for i in top5_idx],
        })

    return results


def plot_tsne(
    our_embeddings: dict[str, np.ndarray],
    gensim_embeddings: dict[str, np.ndarray],
    words: list[str],
    save_path: str = "tsne_comparison.png",
) -> None:
    common_words = [w for w in words if w in our_embeddings and w in gensim_embeddings]

    our_vecs = np.array([our_embeddings[w] for w in common_words])
    gensim_vecs = np.array([gensim_embeddings[w] for w in common_words])

    combined_2d = TSNE(n_components=2, random_state=42).fit_transform(np.vstack([our_vecs, gensim_vecs]))
    our_2d = combined_2d[:len(common_words)]
    gensim_2d = combined_2d[len(common_words):]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    for ax, coords, title in [(ax1, our_2d, "Our model"), (ax2, gensim_2d, "Gensim")]:
        ax.scatter(coords[:, 0], coords[:, 1])
        for i, word in enumerate(common_words):
            ax.annotate(word, coords[i])
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


def plot_loss_curves(losses: list[float], save_path: str = "loss_curve.png") -> None:
    plt.figure()
    plt.plot(range(1, len(losses) + 1), losses, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training loss")
    plt.savefig(save_path)
    plt.show()
