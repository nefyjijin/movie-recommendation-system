import matplotlib.pyplot as plt
import streamlit as st
from recommender import MovieRecommender

st.set_page_config(
    page_title="Movie Recommender: TF-IDF vs. Word2Vec",
    page_icon="🎬",
    layout="wide",
)


@st.cache_resource(show_spinner="Training TF-IDF and Word2Vec models on TMDB 5000...")
def load_recommender():
    model = MovieRecommender("tmdb_5000_movies.csv")
    return model.fit()


def render_pca_plot(pca_df, selected_title):
    fig, ax = plt.subplots(figsize=(10, 6))
    selected = pca_df[pca_df["Type"] == "Selected Movie"].iloc[0]
    recs = pca_df[pca_df["Type"] == "Recommended"]

    ax.scatter(
        recs["PC1"],
        recs["PC2"],
        s=160,
        color="royalblue",
        label="Recommended Movies",
        zorder=3,
    )
    ax.scatter(
        selected["PC1"],
        selected["PC2"],
        s=350,
        marker="*",
        color="crimson",
        label="Selected Movie",
        zorder=4,
    )

    for _, row in recs.iterrows():
        ax.plot(
            [selected["PC1"], row["PC1"]],
            [selected["PC2"], row["PC2"]],
            linestyle="--",
            color="gray",
            alpha=0.5,
            linewidth=1.1,
        )
        ax.text(
            row["PC1"],
            row["PC2"],
            f" {row['Title']}\n ({row['Score']})",
            fontsize=8.5,
        )

    ax.text(
        selected["PC1"],
        selected["PC2"],
        f" {selected_title}",
        fontsize=10,
        fontweight="bold",
    )
    ax.set_title(f"Word2Vec Embedding Space (2D PCA) for '{selected_title}'")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    return fig


def main():
    st.title("🎬 Content-Based Movie Recommendation System")
    st.markdown(
        "Compare **TF-IDF** (exact keyword & n-gram matching) against **Word2Vec Skip-Gram** "
        "(semantic & thematic context) on the TMDB 5000 dataset."
    )

    recommender = load_recommender()
    titles = recommender.get_movie_titles()

    with st.sidebar:
        st.header("Search Settings")
        default_idx = titles.index("Avatar") if "Avatar" in titles else 0
        selected_movie = st.selectbox("Choose a movie:", titles, index=default_idx)
        top_n = st.slider("Number of recommendations:", min_value=5, max_value=20, value=10)
        show_pca = st.checkbox("Show 2D PCA Embedding Plot", value=True)

    result = recommender.recommend(selected_movie, top_n=top_n)

    if result["found"]:
        with st.expander(f"About '{result['title']}'", expanded=True):
            st.markdown(f"**Genres:** {result['genres'] or 'N/A'}")
            st.write(result["overview"])

        st.subheader(f"Top {top_n} Recommendations: TF-IDF vs. Word2Vec")
        st.dataframe(result["comparison_df"], use_container_width=True, hide_index=True)

        if show_pca:
            st.subheader("Word2Vec Semantic Neighborhood (2D PCA)")
            fig = render_pca_plot(result["pca_df"], result["title"])
            st.pyplot(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
