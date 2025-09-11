import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np
import re

# --- Global Variables ---
rmse, mae, precision = 0, 0, 0

# --- Robust data cleaning function ---
# This function is used to clean individual string values.
def clean_movie_title(title):
    # Ensure the input is a string, convert to lowercase
    title = str(title).lower()
    # Remove all non-alphanumeric characters (except spaces)
    title = re.sub(r'[^a-z0-9\s]', '', title)
    # Remove leading/trailing spaces and multiple spaces
    title = ' '.join(title.split())
    return title

# --- Data Loading, Preprocessing, and Model Training ---
def load_and_prepare_data():
    global rmse, mae, precision

    try:
        # Load the raw data
        netflix_overall_raw = pd.read_csv('netflix_titles.csv').reset_index(drop=True)
        movies_data = pd.read_csv('movies.csv')
        ratings_data = pd.read_csv('ratings.csv')
    except FileNotFoundError:
        print("One or more CSV files not found. Please check your project directory.")
        return None

    # --- CRITICAL FIX: Create a CLEANED copy of netflix_overall for ALL lookups ---
    # The 'title' column in netflix_overall is now the cleaned title
    netflix_overall = netflix_overall_raw.copy()
    netflix_overall['title'] = netflix_overall['title'].apply(clean_movie_title)
    
    # Clean the titles in the movies_data as well for consistency
    movies_data['title'] = movies_data['title'].apply(clean_movie_title)

    # Now that the titles are clean, proceed with the rest of the logic.
    netflix_data = netflix_overall.fillna('')
    
    # --- Content-Based Filtering ---
    # The old 'clean_data' function is no longer needed.
    def create_soup(x):
        return x['title'] + ' ' + x['director'] + ' ' + x['cast'] + ' ' + x['listed_in'] + ' ' + x['description']

    new_features = ['title', 'director', 'cast', 'listed_in', 'description']
    netflix_data_content = netflix_data[new_features].copy()
    
    # Apply the cleaning function to other content features
    for feature in new_features:
        netflix_data_content[feature] = netflix_data_content[feature].apply(clean_movie_title)

    netflix_data_content['soup'] = netflix_data_content.apply(create_soup, axis=1)

    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(netflix_data_content['soup'])
    cosine_sim2 = cosine_similarity(tfidf_matrix, tfidf_matrix)

    netflix_data_content = netflix_data_content.reset_index()
    indices = pd.Series(netflix_data_content.index, index=netflix_data_content['title'])

    # --- Collaborative Filtering ---
    try:
        ratings_data_merged = pd.merge(ratings_data, movies_data, on='movieId')
        ratings_pivot = ratings_data_merged.pivot_table(
            index='userId', columns='title', values='rating'
        ).fillna(0)

        ratings_sparse = csr_matrix(ratings_pivot.values)
        model_knn = NearestNeighbors(metric='cosine', algorithm='brute')
        model_knn.fit(ratings_sparse)
    except Exception as e:
        print(f"Error during collaborative model training: {e}")
        return None

    # --- Model Evaluation ---
    try:
        # The titles in this merged data are also now consistently cleaned
        train_data, test_data = train_test_split(ratings_data_merged, test_size=0.2, random_state=42)
        train_pivot = train_data.pivot_table(index='userId', columns='title', values='rating').fillna(0)
        train_sparse = csr_matrix(train_pivot.values)
        model_knn_eval = NearestNeighbors(metric='cosine', algorithm='brute')
        model_knn_eval.fit(train_sparse)

        test_users = test_data['userId'].isin(train_pivot.index)
        test_movies = test_data['title'].isin(train_pivot.columns)
        test_data_filtered = test_data[test_users & test_movies].copy()

        def get_predictions(user_id, item_title, model, pivot_table):
            try:
                user_index = pivot_table.index.get_loc(user_id)
                item_index = pivot_table.columns.get_loc(item_title)
                distances, indices_preds = model.kneighbors(
                    pivot_table.iloc[user_index, :].values.reshape(1, -1), n_neighbors=10
                )
                predicted_rating = pivot_table.iloc[indices_preds.flatten(), item_index].mean()
                return predicted_rating
            except KeyError:
                return np.nan

        test_data_filtered['predicted_rating'] = test_data_filtered.apply(
            lambda row: get_predictions(row['userId'], row['title'], model_knn_eval, train_pivot), axis=1
        )
        test_data_clean = test_data_filtered.dropna()
        rmse = np.sqrt(mean_squared_error(test_data_clean['rating'], test_data_clean['predicted_rating']))
        mae = mean_absolute_error(test_data_clean['rating'], test_data_clean['predicted_rating'])

        def precision_at_k(predictions, k=10):
            user_ratings = predictions.groupby('userId')['rating'].apply(list)
            user_predictions = predictions.groupby('userId')['predicted_rating'].apply(list)
            total_precision = 0
            total_users = 0
            for user_id in user_ratings.index:
                actual = np.array(user_ratings[user_id])
                predicted = np.array(user_predictions[user_id])
                top_k_indices = predicted.argsort()[-k:][::-1]
                relevant_items = actual[top_k_indices]
                relevant_count = np.sum(relevant_items >= 4)
                if len(top_k_indices) > 0:
                    total_precision += relevant_count / len(top_k_indices)
                    total_users += 1
            return total_precision / total_users if total_users > 0 else 0

        precision = precision_at_k(test_data_clean)
    except Exception as e:
        print(f"Error during model evaluation: {e}")
        return None

    return {
        'netflix_overall': netflix_overall,
        'netflix_data_content': netflix_data_content,
        'cosine_sim': cosine_sim2,
        'ratings_data_merged': ratings_data_merged,
        'ratings_pivot': ratings_pivot,
        'model_knn': model_knn,
        'movies_data': movies_data,
        'metrics': {'rmse': rmse, 'mae': mae, 'precision': precision}
    }

# --- Flask App ---
app = Flask(__name__)
project_data = load_and_prepare_data()

@app.route('/')
def home():
    if project_data is None:
        return "Error loading data. Check your CSV files and terminal for errors.", 500
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend():
    movie_title = request.form['movie_title']
    user_id = int(request.form['user_id'])

    # Use the cleaning function on the user's input before lookup
    cleaned_movie_title = clean_movie_title(movie_title)

    content_recs = get_content_recommendations(
        cleaned_movie_title, project_data['cosine_sim'],
        project_data['netflix_data_content'], project_data['netflix_overall']
    )
    collab_recs = get_collaborative_recommendations(
        user_id, project_data['model_knn'],
        project_data['ratings_pivot'], project_data['ratings_data_merged']
    )

    hybrid_recs = pd.concat([content_recs, collab_recs]).drop_duplicates().head(10)
    metrics = project_data['metrics']

    return render_template('result.html',
                           movie=movie_title,
                           user_id=user_id,
                           recommendations=hybrid_recs,
                           rmse=metrics['rmse'],
                           mae=metrics['mae'],
                           precision=metrics['precision'])

# --- Finalized movie_details route ---
@app.route('/details')
def movie_details():
    movie_title = request.args.get('movie_title')
    netflix_overall = project_data['netflix_overall']
    
    # Use the robust cleaning function on the title from the URL
    cleaned_query_title = clean_movie_title(movie_title)
    
    # Search for the movie using the pre-cleaned titles.
    # The `netflix_overall` dataframe has a pre-cleaned 'title' column.
    movie_info = netflix_overall[netflix_overall['title'] == cleaned_query_title]

    if movie_info.empty:
        # Fallback to a broader search if an exact match is not found
        # This makes the search more resilient to minor variations.
        movie_info = netflix_overall[netflix_overall['title'].str.contains(cleaned_query_title, na=False)]
    
    if movie_info.empty:
        return "Movie not found!", 404
        
    details = movie_info.iloc[0].to_dict()
    
    return render_template('details.html', details=details)


@app.route('/rate', methods=['POST'])
def rate_movie():
    global project_data
    try:
        user_id = int(request.json.get('user_id'))
        movie_title = request.json.get('movie_title')
        rating = int(request.json.get('rating'))

        movies_data = project_data['movies_data']
        # Use the cleaning function to ensure a consistent lookup
        cleaned_movie_title = clean_movie_title(movie_title)
        
        movie_id_map = movies_data[movies_data['title'] == cleaned_movie_title]['movieId'].iloc[0]

        new_rating = pd.DataFrame([{
            'userId': user_id,
            'movieId': movie_id_map,
            'rating': rating,
            'timestamp': pd.Timestamp.now().timestamp()
        }])
        new_rating.to_csv('ratings.csv', mode='a', header=False, index=False)

        project_data = load_and_prepare_data()
        if project_data is None:
            return jsonify({'message': 'Error reloading models. Check terminal.'}), 500

        return jsonify({'message': 'Rating received and model updated!'})
    except Exception as e:
        return jsonify({'message': f'Error processing request: {e}'}), 500

# --- Finalized Recommendation Functions ---
def get_content_recommendations(title, cosine_sim, netflix_data_content, netflix_overall):
    # The title passed here is already cleaned from the recommend() route
    title_cleaned = title
    if title_cleaned not in netflix_data_content['title'].values:
        return pd.DataFrame(columns=['title'])
    idx = netflix_data_content[netflix_data_content['title'] == title_cleaned].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:11]
    movie_indices = [i[0] for i in sim_scores]
    # This now uses the pre-cleaned netflix_overall['title'] column for the final result
    content_result = netflix_overall.iloc[movie_indices]['title']
    return content_result.to_frame()

def get_collaborative_recommendations(user_id, model, ratings_pivot, ratings_data_merged):
    try:
        if user_id not in ratings_pivot.index:
            return pd.DataFrame(columns=['title'])
        user_index = ratings_pivot.index.get_loc(user_id)
        distances, indices_collab = model.kneighbors(
            ratings_pivot.iloc[user_index, :].values.reshape(1, -1), n_neighbors=10
        )
        similar_users = [ratings_pivot.index[i] for i in indices_collab.flatten()]
        recommendations = pd.DataFrame()
        for similar_user in similar_users:
            user_ratings = ratings_data_merged.loc[
                ratings_data_merged['userId'] == similar_user
            ].sort_values(by='rating', ascending=False)
            recommendations = pd.concat([recommendations, user_ratings]) \
                               .drop_duplicates(subset=['title']).head(10)
        return recommendations[['title']]
    except Exception as e:
        print(f"Error in collaborative filtering: {e}")
        return pd.DataFrame(columns=['title'])

if __name__ == '__main__':
    app.run(debug=True)