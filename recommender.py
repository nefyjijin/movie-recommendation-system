import ast
import difflib
import os
import re
import string

import nltk
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download required NLTK resources if not already present
for resource in ["punkt", "stopwords", "punkt_tab"]:
    try:
        nltk.data.find(
            f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}"
        )
    except LookupError:
        nltk.download(resource, quiet=True)


class MovieRecommender:
    def __init__(self, csv_path: str = "tmdb_5000_movies.csv"):
        self.csv_path = csv_path
        self.stop_words = set(stopwords.words("english"))
        self.df = None
        self.tfidf_similarity = None
        self.w2v_similarity = None
        self.movie_vectors = None

    @staticmethod
    def _extract_names(json_str: str) -> str:
        try:
            items = ast.literal_eval(json_str)
            return " ".join([item["name"] for item in items])
        except (ValueError, SyntaxError):
            return ""

    def _preprocess_text(self, text: str) -> list[str]:
        text = text.lower()
        text = re.sub(r"http\S+|www\S+", "", text)
        text = "".join([char for char in text if char not in string.punctuation])
        text = re.sub(r"\d+", "", text)
        words = word_tokenize(text)
        return [w for w in words if w not in self.stop_words and len(w) > 1]

    @staticmethod
    def _get_document_vector(tokens: list[str], model: Word2Vec) -> np.ndarray:
        vectors = [model.wv[word] for word in tokens if word in model.wv]
        if not vectors:
            return np.zeros(model.vector_size)
        return np.mean(vectors, axis=0)

    def fit(self):
        """Loads dataset, preprocesses text, and computes TF-IDF and Word2Vec similarity matrices."""
        raw_df = pd.read_csv(self.csv_path)
        df = raw_df[["title", "overview", "genres", "keywords"]].copy()
        df.dropna(inplace=True)
        df.reset_index(drop=True, inplace=True)

        df["clean_genres"] = df["genres"].apply(self._extract_names)
        df["clean_keywords"] = df["keywords"].apply(self._extract_names)
        df["combined_text"] = (
            df["overview"].astype(str) + " " +
            df["clean_genres"].astype(str) + " " +
            df["clean_keywords"].astype(str)
        )

        df["tokens"] = df["combined_text"].apply(self._preprocess_text)
        df["clean_text"] = df["tokens"].apply(lambda tokens: " ".join(tokens))
        self.df = df

        # 1. TF-IDF Vectorizer & Cosine Similarity
        tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
        tfidf_matrix = tfidf.fit_transform(self.df["clean_text"])
        self.tfidf_similarity = cosine_similarity(tfidf_matrix)

        # 2. Word2Vec (Skip-Gram) Embeddings & Cosine Similarity
        workers_count = os.cpu_count() or 2
        w2v_model = Word2Vec(
            sentences=self.df["tokens"],
            vector_size=100,
            window=5,
            min_count=2,
            workers=workers_count,
            sg=1,
            epochs=20,
            seed=42,
        )
        self.movie_vectors = np.array(
            [self._get_document_vector(tokens, w2v_model) for tokens in self.df["tokens"]]
        )
        self.w2v_similarity = cosine_similarity(self.movie_vectors)
        return self

    def get_movie_titles(self) -> list[str]:
        return sorted(self.df["title"].tolist())

    def _get_top_n(self, movie_index: int, sim_matrix: np.ndarray, top_n: int):
        scores = list(enumerate(sim_matrix[movie_index]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)[1 : top_n + 1]
        results = [
            {"Movie": self.df.iloc[idx]["title"], "Score": round(float(score), 4)}
            for idx, score in scores
        ]
        indices = [idx for idx, _ in scores]
        return pd.DataFrame(results), indices, scores

    def get_pca_coordinates(
        self, movie_index: int, w2v_indices: list[int], w2v_scores: list[tuple]
    ) -> pd.DataFrame:
        """Projects the selected movie and its top Word2Vec neighbors into 2D PCA space."""
        indices = [movie_index] + w2v_indices
        vectors = self.movie_vectors[indices]

        pca = PCA(n_components=2)
        points = pca.fit_transform(vectors)

        rows = [
            {
                "Title": self.df.iloc[movie_index]["title"],
                "PC1": points[0, 0],
                "PC2": points[0, 1],
                "Type": "Selected Movie",
                "Score": 1.0,
            }
        ]
        for i, (idx, score) in enumerate(w2v_scores, start=1):
            rows.append(
                {
                    "Title": self.df.iloc[idx]["title"],
                    "PC1": points[i, 0],
                    "PC2": points[i, 1],
                    "Type": "Recommended",
                    "Score": round(float(score), 3),
                }
            )
        return pd.DataFrame(rows)

    def recommend(self, movie_name: str, top_n: int = 10) -> dict:
        matches = self.df[self.df["title"].str.lower() == movie_name.strip().lower()]

        if matches.empty:
            suggestions = difflib.get_close_matches(
                movie_name, self.df["title"].tolist(), n=3, cutoff=0.5
            )
            return {"found": False, "suggestions": suggestions}

        movie_index = matches.index.tolist()[0]
        matched_row = self.df.iloc[movie_index]

        tfidf_df, _, _ = self._get_top_n(movie_index, self.tfidf_similarity, top_n)
        w2v_df, w2v_indices, w2v_scores = self._get_top_n(
            movie_index, self.w2v_similarity, top_n
        )

        comparison_df = pd.DataFrame(
            {
                "Rank": range(1, top_n + 1),
                "TF-IDF Recommendation": tfidf_df["Movie"],
                "TF-IDF Score": tfidf_df["Score"],
                "Word2Vec Recommendation": w2v_df["Movie"],
                "Word2Vec Score": w2v_df["Score"],
            }
        )

        pca_df = self.get_pca_coordinates(movie_index, w2v_indices, w2v_scores)

        return {
            "found": True,
            "title": matched_row["title"],
            "genres": matched_row["clean_genres"],
            "overview": matched_row["overview"],
            "comparison_df": comparison_df,
            "pca_df": pca_df,
        }
