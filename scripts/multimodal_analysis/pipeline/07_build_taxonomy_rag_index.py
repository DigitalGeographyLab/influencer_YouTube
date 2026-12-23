"""Build retrieval indexes for activity and experience taxonomies."""
import sys
from pathlib import Path

from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, io_utils, rag_utils


def make_embed_fn(model: SentenceTransformer):
    # Normalize sentence embeddings for cosine-similarity retrieval.
    def embed_fn(texts: list[str]):
        return model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return embed_fn


def main():
    # Embed taxonomy definitions and save one retrieval index per taxonomy.
    print(f"Loading embedding model {config.RAG_EMBED_MODEL_NAME}...")
    model = SentenceTransformer(config.RAG_EMBED_MODEL_NAME, cache_folder=config.CACHE_DIR)
    embed_fn = make_embed_fn(model)

    config.RAG_INDEX_DIR.mkdir(parents=True, exist_ok=True)

    for name, cfg_entry in config.TAXONOMIES.items():
        taxonomy = io_utils.load_taxonomy(name, cfg_entry)
        labels_texts = taxonomy.corpus()
        labels = [lt[0] for lt in labels_texts]
        texts = [lt[1] for lt in labels_texts]
        display_texts = [dt[1] for dt in taxonomy.display_corpus()]

        index = rag_utils.build_taxonomy_index(name, labels, texts, embed_fn, display_texts=display_texts)
        out_path = config.RAG_INDEX_DIR / f"{name}.pkl"
        index.save(out_path)
        print(f"{name}: indexed {len(labels)} labels -> {out_path}")


if __name__ == "__main__":
    main()
