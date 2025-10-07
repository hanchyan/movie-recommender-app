import pandas as pd
import streamlit as st

# --- Load data ---
movies = pd.read_csv(r"ml-latest-small\movies.csv")
ratings = pd.read_csv(r"ml-latest-small\ratings.csv")

# --- Prepare user-movie matrix ---
user_movie_matrix = ratings.pivot_table(index='userId', columns='movieId', values='rating')

# --- Recommender function ---
def get_recommendations(title, min_ratings=50, top_n=10):
    movie_row = movies[movies['title'] == title]
    if movie_row.empty:
        return pd.DataFrame(columns=['title', 'genres', 'Correlation', 'NumRatings'])
    movie_id = movie_row.iloc[0]['movieId']

    target_ratings = user_movie_matrix[movie_id]
    corr = user_movie_matrix.corrwith(target_ratings)

    ratings_count = user_movie_matrix.notna().sum()
    corr = corr[ratings_count >= min_ratings].dropna().sort_values(ascending=False)

    results = pd.DataFrame({
        'Correlation': corr,
        'NumRatings': ratings_count.loc[corr.index]
    }).join(movies.set_index('movieId'))

    results = results[results['title'] != title]
    return results.head(top_n)[['title', 'genres', 'Correlation', 'NumRatings']]

# --- Streamlit interface ---
st.title("🎬 Movie Recommender (MovieLens Small Dataset)")
selected_movie = st.selectbox("Choose a movie:", movies['title'].sort_values().unique())

if st.button("Get Recommendations"):
    recommendations = get_recommendations(selected_movie)
    if recommendations.empty:
        st.write("Not enough data to make recommendations.")
    else:
        st.dataframe(recommendations)
