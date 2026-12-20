# 🎬 Content-Based Movie Recommendation System (TF-IDF vs. Word2Vec)

An end-to-end content-based movie recommendation engine and interactive **Streamlit** web application built on the **TMDB 5000 Movie Dataset**. This project compares two Natural Language Processing (NLP) text representation techniques side-by-side to evaluate lexical vs. semantic similarity.

---

## 🔍 Overview & NLP Approaches

Movies are recommended using a combined text corpus of **plot overviews**, **genres**, and **keywords**:

1. **TF-IDF Vectorizer (1–2 n-grams):**
   - Captures exact keyword overlap, franchise names, and specific plot terminology (`max_features=5000`, `ngram_range=(1, 2)`, `min_df=2`).
   - Best at finding direct sequels, shared character names, and identical plot phrasing.
2. **Word2Vec (Skip-Gram):**
   - Trains a custom 100-dimensional Skip-Gram neural word embedding model (`vector_size=100`, `window=5`, `sg=1`, `epochs=20`) on the movie corpus.
   - Averages word vectors into document embeddings to capture broader thematic and semantic context—even when exact words do not overlap.

---

## ✨ Key Features

- **Side-by-Side Comparison:** Ranks top-N recommendations from TF-IDF and Word2Vec next to each other with cosine similarity scores.
- **2D PCA Semantic Map:** Projects the selected movie and its top Word2Vec neighbors into 2D space using Principal Component Analysis (PCA).
- **Modular Architecture:** Separates core NLP/ML logic (`recommender.py`) from the web interface (`app.py`) and exploratory experiments (`recommendation_system.ipynb`).
- **Fast Caching:** Uses `@st.cache_resource` in Streamlit so models train once on startup for instant interactive queries.

---

## 📁 Project Structure

```text
movie_recommendation_system/
├── .gitignore                    # Files and folders excluded from Git
├── app.py                        # Streamlit web application UI
├── README.md                     # Project documentation
├── recommendation_system.ipynb   # Exploratory data analysis & model prototyping
├── recommender.py                # Modular NLP preprocessing, TF-IDF, Word2Vec & PCA logic
├── requirements.txt              # Python dependencies
└── tmdb_5000_movies.csv          # TMDB 5000 movie metadata dataset
```

---

## 🛠️ Tech Stack

- **Language:** Python 3
- **Web Framework:** Streamlit
- **NLP & Machine Learning:** Scikit-learn (TF-IDF, Cosine Similarity, PCA), Gensim (Word2Vec), NLTK
- **Data Manipulation & Visualization:** Pandas, NumPy, Matplotlib

---

## 🚀 Setup & Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com<nefyjijin>/movie_recommendation_system.git
   cd movie_recommendation_system
   ```

2. **Install the required packages:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

---

## 📊 Dataset

- **TMDB 5000 Movie Dataset** (`tmdb_5000_movies.csv`), containing metadata such as movie titles, plot overviews, genres, and keywords across ~4,800 films.

🔗 **Live App:** [Launch Movie Recommendation System on Streamlit](https://nefyjijin-movie-recommendation-system-app-tf2lon.streamlit.app)

