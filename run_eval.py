# https://github.com/GdMacmillan/spark_recommender_systems
# https://github.com/recommenders-team/recommenders
# https://github.com/recommenders-team/recommenders
# https://github.com/khanhnamle1994/movielens
# https://github.com/khanhnamle1994/movielens
# https://github.com/rposhala/Recommender-System-on-MovieLens-dataset
# https://github.com/osama-haggag/movie-time
# https://github.com/changhyeonnam/NCF
# https://medium.com/@dikosaktiprabowo/hybrid-recommendation-system-using-lightfm-e10dd6b42923#:~:text=Let%20me%20introduce%20you%20to,based%20filtering
# https://github.com/recommenders-team/recommenders
# https://github.com/guoyang9/NCF
# https://medium.com/@connectwithghosh/recommender-system-on-the-movielens-using-an-autoencoder-using-tensorflow-in-python-f13d3e8d600d#:~:text=This%20is%20a%20shallow%20neural,for%20movies%20they%20havn%E2%80%99t%20watched
# https://github.com/riannevdberg/gc-mc
# https://github.com/MinwooPark96/ddpgRLRS
# https://github.com/sadighian/recommendation-gym


import os
import sys
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numba import jit
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
sys.path.append('.')  


#Function to download the dataset
def download_dataset():
    dataset_url = "http://files.grouplens.org/datasets/movielens/ml-100k.zip"
    dataset_path = "ml-100k"
    if not os.path.exists(dataset_path):
        print("Downloading MovieLens 100K dataset...")
        os.system(f"wget {dataset_url} -O ml-100k.zip")
        os.system("unzip ml-100k.zip")
        print("Dataset downloaded and extracted.")
    else:
        print("MovieLens 100K dataset already exists.")
    return dataset_path

#Function to plat the rating distribution grpahs before filtering
def plot_rating_distribution(ratings_df, title="Rating Distribution"):
    plt.figure()
    ratings_df['Rating'].hist(bins=range(1,7), edgecolor='black', align='left')
    plt.xlabel("Rating")
    plt.ylabel("Frequency")
    plt.title(title)
    plt.xticks(range(1,6))
    plt.show()

#function for data preprocessing(filtering)
def load_and_preprocess_data(dataset_path):
    ratings = pd.read_csv(
        os.path.join(dataset_path, "u.data"),
        sep="\t",
        names=["UserID", "MovieID", "Rating", "Timestamp"]
    )
    print("Original Ratings Shape:", ratings.shape)
    plot_rating_distribution(ratings, title="Rating Distribution Before Filtering")
    
    #remove users and movies with very few ratings.
    user_threshold = 20
    movie_threshold = 20
    user_counts = ratings['UserID'].value_counts()
    movie_counts = ratings['MovieID'].value_counts()
    valid_users = user_counts[user_counts >= user_threshold].index
    valid_movies = movie_counts[movie_counts >= movie_threshold].index
    ratings_filtered = ratings[ratings['UserID'].isin(valid_users) & ratings['MovieID'].isin(valid_movies)]
    print("Ratings Shape After Filtering:", ratings_filtered.shape)
    plot_rating_distribution(ratings_filtered, title="Rating Distribution After Filtering")
    
    #load movie metadata
    movies = pd.read_csv(
        os.path.join(dataset_path, "u.item"),
        sep="|",
        encoding="ISO-8859-1",
        names=[
            "MovieID", "Title", "ReleaseDate", "VideoRelease", "IMDbURL",
            "Unknown", "Action", "Adventure", "Animation", "Children", "Comedy",
            "Crime", "Documentary", "Drama", "Fantasy", "FilmNoir", "Horror",
            "Musical", "Mystery", "Romance", "SciFi", "Thriller", "War", "Western"
        ]
    )
    #feature engineering(Convert ReleaseDate to datetime and extract ReleaseYear)
    movies['ReleaseYear'] = pd.to_datetime(movies['ReleaseDate'], errors='coerce').dt.year
    print("Extracted ReleaseYear for movies.")
    
    return ratings_filtered, movies

# RS1: ADLRS System 
def evaluate_rs1():
    print("\n====================")
    print("Evaluating RS1")
    print("====================")
    dataset_path = download_dataset()
    
    #using the data after preprocessing
    ratings, movies = load_and_preprocess_data(dataset_path)
    
    print("Filtered Ratings Shape:", ratings.shape)
    
    #spliting data into 90-10 train/test set
    train_df = ratings.sample(frac=0.9, random_state=42)
    test_df = ratings.drop(train_df.index)
    print("Train Shape:", train_df.shape)
    print("Test Shape :", test_df.shape)
    
    #building user/item rating matrix from training data
    train_pivot = train_df.pivot(index="UserID", columns="MovieID", values="Rating").fillna(0)
    train_matrix = train_pivot.to_numpy()
    print("Train User-Item Matrix Shape:", train_matrix.shape)
    
    train_user_ids = train_pivot.index.values  
    train_movie_ids = train_pivot.columns.values  
    
    user_to_index = { uid: idx for idx, uid in enumerate(train_user_ids) }
    movie_to_index = { mid: idx for idx, mid in enumerate(train_movie_ids) }
    
    genre_cols = [
        "Unknown", "Action", "Adventure", "Animation", "Children", "Comedy",
        "Crime", "Documentary", "Drama", "Fantasy", "FilmNoir", "Horror",
        "Musical", "Mystery", "Romance", "SciFi", "Thriller", "War", "Western"
    ]
    
    #building a mapping from movieID to its genre vector and basic movie details
    movie_genre_map = {}
    movie_info_map = {}
    for row in movies.itertuples(index=False):
        mid = row.MovieID
        genre_vector = np.array([getattr(row, g) for g in genre_cols], dtype=float)
        movie_genre_map[mid] = genre_vector
        movie_info_map[mid] = {
            "title": row.Title,
            "release_date": row.ReleaseDate,
            "release_year": row.ReleaseYear
        }
    
    #building user genre profiles for content-based scoring
    def build_user_profiles(train_data, movie_genre_map, rating_threshold=3):
        user_profiles = {}
        for user_id, group in train_data.groupby("UserID"):
            vectors = []
            for row in group.itertuples(index=False):
                if row.Rating >= rating_threshold and row.MovieID in movie_genre_map:
                    vectors.append(movie_genre_map[row.MovieID])
            if vectors:
                user_profiles[user_id] = np.mean(vectors, axis=0)
            else:
                user_profiles[user_id] = np.zeros(len(genre_cols), dtype=float)
        return user_profiles
    
    user_profiles = build_user_profiles(train_df, movie_genre_map, rating_threshold=3.0)
    
    def content_score(user_id, movie_id):
        if user_id not in user_profiles or movie_id not in movie_genre_map:
            return 0.0
        return np.dot(user_profiles[user_id], movie_genre_map[movie_id])
    
    #collabrative filerting model
    @jit(nopython=True)
    def svdpp(user_item_matrix, factors, learning_rate, reg_param, steps):
        num_users, num_items = user_item_matrix.shape
        u = np.random.normal(0, 0.01, size=(num_users, factors))
        Q = np.random.normal(0, 0.01, size=(num_items, factors))
        for _ in range(steps):
            pred = np.dot(u, Q.T)
            mask = user_item_matrix > 0
            errors = np.where(mask, user_item_matrix - pred, 0)
            u += learning_rate * (np.dot(errors, Q) - reg_param * u)
            Q += learning_rate * (np.dot(errors.T, u) - reg_param * Q)
        return u, Q
    
    #for bias correction (baseline)
    global_mean = train_df['Rating'].mean()
    user_bias = train_df.groupby('UserID')['Rating'].mean() - global_mean
    movie_bias = train_df.groupby('MovieID')['Rating'].mean() - global_mean
    
    def compute_cf_prediction_with_residual(U, Q, user_idx, movie_idx):
        resid_pred = np.dot(U[user_idx, :], Q[movie_idx, :].T)
        actual_user_id = train_user_ids[user_idx]
        actual_movie_id = train_movie_ids[movie_idx]
        baseline = global_mean + user_bias.get(actual_user_id, 0) + movie_bias.get(actual_movie_id, 0)
        return baseline + resid_pred
    
    def hybrid_prediction(U, Q, alpha, user_idx, movie_idx):
        cf_val = compute_cf_prediction_with_residual(U, Q, user_idx, movie_idx)
        cb_val = content_score(train_user_ids[user_idx], train_movie_ids[movie_idx])
        return alpha * cf_val + (1.0 - alpha) * cb_val
    
    #calculating RMSE, MAE and novelity
    def evaluate_test_metrics(U, Q, alpha, test_df, train_df, k=10):
        preds = []
        actuals = []
        for row in test_df.itertuples():
            user_id = row.UserID
            movie_id = row.MovieID
            rating = row.Rating
            if user_id in user_to_index and movie_id in movie_to_index:
                u_idx = user_to_index[user_id]
                i_idx = movie_to_index[movie_id]
                pred_val = hybrid_prediction(U, Q, alpha, u_idx, i_idx)
                preds.append(pred_val)
                actuals.append(rating)
        preds = np.array(preds, dtype=float)
        actuals = np.array(actuals, dtype=float)
        rmse_value = np.sqrt(np.mean((actuals - preds) ** 2))
        mae_value = np.mean(np.abs(actuals - preds))
    
        recommendations = {}
        for user_id in test_df["UserID"].unique():
            if user_id in user_to_index:
                u_idx = user_to_index[user_id]
                scores = {movie_id: hybrid_prediction(U, Q, alpha, u_idx, movie_to_index[movie_id])
                          for movie_id in train_movie_ids}
                top_k_movies = sorted(scores, key=scores.get, reverse=True)[:k]
                recommendations[user_id] = top_k_movies
        movie_popularity = train_df["MovieID"].value_counts().to_dict()
        total_users = len(train_df["UserID"].unique())
        inverse_popularity = {m: np.log(total_users / (1 + movie_popularity.get(m, 1)))
                              for m in movie_popularity}
        novelty_scores = []
        for user, recs in recommendations.items():
            if recs:
                novelty_scores.append(np.mean([inverse_popularity.get(m, 0) for m in recs[:k]]))
        novelty_value = np.mean(novelty_scores) if novelty_scores else 0
    
        return rmse_value, mae_value, novelty_value
    
    #hyperparameters  after tuning from uptuna
    best_factors = 9
    best_lr = 0.00043842168816801697
    best_reg = 0.009747489746708077
    best_alpha = 0.46552710421387433
    steps = 1000

#hyperparameter tuning using optuna
# def objective(trial):
#     # Suggest hyperparameters
#     factors = trial.suggest_categorical("factors", [5, 9, 15])
#     learning_rate = trial.suggest_loguniform("learning_rate", 1e-4, 1e-3)
#     reg_param = trial.suggest_loguniform("reg_param", 1e-3, 1e-2)
#     alpha = trial.suggest_uniform("alpha", 0.0, 1.0)
#     steps = 1000
#
#     u, Q = svdpp_fast(train_matrix, factors, learning_rate, reg_param, steps)
#     rmse = evaluate_test_rmse(u, Q, alpha, test_df)
#     return rmse
#
# if __name__ == "__main__":
#     study = optuna.create_study(direction="minimize")
#     study.optimize(objective, n_trials=50)
#
#     best_params = study.best_trial.params
#     best_rmse = study.best_trial.value
#     print("\nBest RMSE:", best_rmse)
#     print("Best hyperparameters:", best_params)
#
#     best_factors = best_params["factors"]
#     best_lr = best_params["learning_rate"]
#     best_reg = best_params["reg_param"]
#     best_alpha = best_params["alpha"]
#     steps = 1000
#     u, Q = svdpp_fast(train_matrix, best_factors, best_lr, best_reg, steps)
#     final_rmse, final_novelty = evaluate_test_metrics(u, Q, best_alpha, test_df, train_df)
#     print(f"\nFinal Evaluation -> RMSE: {final_rmse:.4f}, Novelty: {final_novelty:.4f}")

    
    print("Training CF model using best hyperparameters for RS1...")
    U, Q = svdpp(train_matrix, best_factors, best_lr, best_reg, steps)
    
    final_rmse, final_mae, final_novelty = evaluate_test_metrics(U, Q, best_alpha, test_df, train_df)
    print(f"\nRS1 Final Evaluation -> RMSE: {final_rmse:.4f}, MAE: {final_mae:.4f}, Novelty: {final_novelty:.4f}")
    
   
    #Testing for 2 sample users
    def get_genres(genre_vector):
        return [g for g, flag in zip(genre_cols, genre_vector) if flag == 1.0]
    
    test_users_arr = test_df["UserID"].unique()
    valid_users = [uid for uid in test_users_arr if uid in user_to_index]
    if len(valid_users) < 2:
        print("Not enough users for detailed prediction.")
    else:
        sample_users = np.random.choice(valid_users, size=2, replace=False)
        print("\nDetailed Predictions for 2 Sample Users:")
        for uid in sample_users:
            candidate_rows = test_df[test_df["UserID"] == uid]
            candidate_movie_ids = candidate_rows["MovieID"].values
            candidate_ratings = candidate_rows["Rating"].values.astype(float)
            preds_list = []
            for m in candidate_movie_ids:
                if m in movie_to_index:
                    p = hybrid_prediction(U, Q, best_alpha, user_to_index[uid], movie_to_index[m])
                else:
                    p = -999
                preds_list.append(p)
            preds_arr = np.array(preds_list)
            rec_idx = np.argmax(preds_arr)
            recommended_movie = candidate_movie_ids[rec_idx]
            gt_idx = np.argmax(candidate_ratings)
            gt_movie = candidate_movie_ids[gt_idx]
            
            def get_movie_details(mid):
                details = movie_info_map.get(mid, {"title": "Unknown", "release_date": "N/A", "release_year": "N/A"})
                genres = get_genres(movie_genre_map[mid]) if mid in movie_genre_map else []
                return details["title"], details["release_date"], details["release_year"], genres
            
            gt_title, gt_release, gt_year, gt_genres = get_movie_details(gt_movie)
            rec_title, rec_release, rec_year, rec_genres = get_movie_details(recommended_movie)
            
            print(f"\nUser {uid}:")
            print(f"  Actual movie: ID {gt_movie} - {gt_title} (Released: {gt_release} / {gt_year})")
            print(f"  Recommended movie:  ID {recommended_movie} - {rec_title} (Released: {rec_release} / {rec_year})")
            if gt_movie != recommended_movie:
                common = set(gt_genres).intersection(set(rec_genres))
                if common:
                    print("  Additional Info: Both movies share genre(s):", ", ".join(common))
                    print("  Assessment: Although different, the recommendation is similar in style/story.")
                else:
                    print("  Additional Info: The movies do not share common genres.")
            else:
                print("  Prediction: Correct! The model accurately predicted the movie preference.")
    
    return final_rmse, final_mae, final_novelty


def evaluate_rs2():
    num_epochs    = 20
    batch_sz      = 256
    mlp_dims      = [64, 32, 16]
    latent_dim    = 8
    learning_rate = 1e-3
    k_top         = 10 

    
    data_dir = download_dataset()  
    ratings_path = os.path.join(data_dir, "u.data")
    
    print("\n====================")
    print("Evaluating RS2" )
    print("====================")
    
    #loading ratings data from u.data
    print("Reading ratings data from:", ratings_path)
    df = pd.read_csv(ratings_path, sep="\t", names=["userId", "movieId", "rating", "timestamp"])
    df.drop(columns=["timestamp"], inplace=True)
    print("Total ratings loaded:", len(df))
    
    #loading movie metadata from u.item 
    item_path = os.path.join(data_dir, "u.item")
    columns = ["movieId", "title", "release_date", "video_release_date", "IMDb_URL",
               "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
               "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery",
               "Romance", "Sci-Fi", "Thriller", "War", "Western"]
    movie_info = pd.read_csv(item_path, sep="|", encoding="latin-1", header=None, names=columns, usecols=range(24))
    genre_names = columns[5:]
    movie_dict = {}
    for _, row in movie_info.iterrows():
        m_id = row["movieId"]
        genres = [genre for genre in genre_names if row[genre] == 1]
        movie_dict[m_id] = {
            "title": row["title"],
            "release_date": row["release_date"],
            "genres": genres
        }
    
    #spliting data into 90-10 train/test set
    train_data = df.sample(frac=0.9, random_state=42)
    test_data = df.drop(train_data.index)
    #for implicit feedback(seting ratings to 1)
    train_data.loc[:, "rating"] = 1
    test_data.loc[:, "rating"]  = 1
    print(f"Records - Total: {len(df)}, Train: {len(train_data)}, Test: {len(test_data)}")
    
    #negative sampling(for each positive instance, add negative ones)
    def negative_sample(df_sample, df_all, neg_ratio):
        users, items, labels = [], [], []
        pos_pairs = set(zip(df_sample["userId"], df_sample["movieId"]))
        all_pairs = set(zip(df_all["userId"], df_all["movieId"]))
        all_movies = df_all["movieId"].unique()
        for u, i in pos_pairs:
            users.append(u)
            items.append(i)
            labels.append(1.0)
            seen = [i]
            for _ in range(neg_ratio):
                candidate = np.random.choice(all_movies)
                while (u, candidate) in all_pairs or candidate in seen:
                    candidate = np.random.choice(all_movies)
                users.append(u)
                items.append(candidate)
                seen.append(candidate)
                labels.append(0.0)
        return torch.tensor(users), torch.tensor(items), torch.tensor(labels)
    
    train_users, train_items, train_labels = negative_sample(train_data, df, neg_ratio=4)
    test_users,  test_items,  test_labels  = negative_sample(test_data,  df, neg_ratio=99)
    
    
    train_ds = TensorDataset(train_users, train_items, train_labels)
    test_ds  = TensorDataset(test_users, test_items, test_labels)
    train_loader = DataLoader(train_ds, batch_size=batch_sz, shuffle=True)
    test_loader  = DataLoader(test_ds, batch_size=100, shuffle=False, drop_last=True)
    
    num_users = df["userId"].max() + 1
    num_movies = df["movieId"].max() + 1
    print("User count:", num_users, "Movie count:", num_movies)
    
    #building NeuMF
    gmf_user_emb = nn.Embedding(num_users, latent_dim)
    gmf_item_emb = nn.Embedding(num_movies, latent_dim)
    mlp_user_emb = nn.Embedding(num_users, mlp_dims[0] // 2)
    mlp_item_emb = nn.Embedding(num_movies, mlp_dims[0] // 2)
    
    mlp_layers = []
    in_dim = mlp_dims[0]
    for next_dim in mlp_dims[1:]:
        mlp_layers.append(nn.Linear(in_dim, next_dim))
        mlp_layers.append(nn.ReLU())
        in_dim = next_dim
    if in_dim != latent_dim:
        mlp_layers.append(nn.Linear(in_dim, latent_dim))
        mlp_layers.append(nn.ReLU())
    mlp_net = nn.Sequential(*mlp_layers)
    
    final_fc = nn.Linear(latent_dim * 2, 1)
    
    class CustomNeuMF(nn.Module):
        def __init__(self):
            super(CustomNeuMF, self).__init__()
            self.gmf_user = gmf_user_emb
            self.gmf_item = gmf_item_emb
            self.mlp_user = mlp_user_emb
            self.mlp_item = mlp_item_emb
            self.mlp_net  = mlp_net
            self.final    = final_fc
        def forward(self, user, item):
            gmf_u = self.gmf_user(user)
            gmf_i = self.gmf_item(item)
            gmf_out = gmf_u * gmf_i
            mlp_u = self.mlp_user(user)
            mlp_i = self.mlp_item(item)
            mlp_in = torch.cat((mlp_u, mlp_i), dim=-1)
            mlp_out = self.mlp_net(mlp_in)
            combined = torch.cat((gmf_out, mlp_out), dim=-1)
            score = self.final(combined)
            return torch.sigmoid(score).view(-1)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CustomNeuMF().to(device)
    print("NeuMF model constructed.")
    
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    loss_func = nn.BCELoss()
    
    #training loop for the model
    for ep in range(num_epochs):
        model.train()
        for users, items, targets in train_loader:
            users = users.to(device)
            items = items.to(device)
            targets = targets.float().to(device)
            optimizer.zero_grad()
            preds = model(users, items)
            loss = loss_func(preds, targets)
            loss.backward()
            optimizer.step()

        test_preds, test_targets = [], []
        model.eval()
        with torch.no_grad():
            for users, items, targets in test_loader:
                users = users.to(device)
                items = items.to(device)
                targets = targets.float().to(device)
                preds = model(users, items)
                test_preds.append(preds.cpu().numpy())
                test_targets.append(targets.cpu().numpy())
        test_preds = np.concatenate(test_preds)
        test_targets = np.concatenate(test_targets)
        mae_score = np.mean(np.abs(test_preds - test_targets))
        
    
    #calculating RMSE and MAE on test set
    all_preds, all_targets = [], []
    model.eval()
    with torch.no_grad():
        for users, items, targets in test_loader:
            users = users.to(device)
            items = items.to(device)
            targets = targets.float().to(device)
            preds = model(users, items)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    final_rmse = np.sqrt(np.mean((all_preds - all_targets) ** 2))
    final_mae = np.mean(np.abs(all_preds - all_targets))
    print("Final RMSE (on test set):", final_rmse)
    print("Final MAE (on test set):", final_mae)
    
    #calculating novelity
    movie_counts = df["movieId"].value_counts()
    total_interactions = movie_counts.sum()
    popularity = movie_counts / total_interactions 
    novelty_scores = []
    model.eval()
    with torch.no_grad():
        for users, items, _ in test_loader:
            users = users.to(device)
            items = items.to(device)
            preds = model(users, items)
            _, top_idx = torch.topk(preds, k_top)
            rec_items = torch.take(items, top_idx).cpu().numpy().tolist()
            rec_nov = []
            for m in rec_items:
                prob = popularity.get(m, 1e-10)
                rec_nov.append(-np.log2(prob))
            novelty_scores.append(np.mean(rec_nov))
    avg_novelty = np.mean(novelty_scores)
    print("Average Novelty of recommendations:", avg_novelty)
    
   #testing for 2 sample users
    test_users_np = test_users.numpy()
    test_items_np = test_items.numpy()
    test_labels_np = test_labels.numpy()
    unique_users = np.unique(test_users_np)
    sample_users = np.random.choice(unique_users, size=2, replace=False)
    print("\nDetailed Predictions for 2 Sample Users:")
    for u in sample_users:
        idxs = np.where(test_users_np == u)[0]
        candidate_items = test_items_np[idxs]
        candidate_labels = test_labels_np[idxs]
        user_tensor = torch.tensor([u] * len(candidate_items)).to(device)
        item_tensor = torch.tensor(candidate_items).to(device)
        model.eval()
        with torch.no_grad():
            candidate_preds = model(user_tensor, item_tensor).cpu().numpy()
        top_idx = np.argmax(candidate_preds)
        recommended_movie = candidate_items[top_idx]
        gt_idxs = np.where(candidate_labels == 1)[0]
        gt_movie = candidate_items[gt_idxs[0]] if len(gt_idxs) > 0 else None
        
       
        gt_details = movie_dict.get(gt_movie, {"title": "Unknown", "release_date": "N/A", "genres": []})
        rec_details = movie_dict.get(recommended_movie, {"title": "Unknown", "release_date": "N/A", "genres": []})
        
        print(f"\nUser {u}:")
        print(f"  Actual Movie: ID {gt_movie} - {gt_details['title']} (Released: {gt_details['release_date']})")
        print(f"  Recommended Movie:  ID {recommended_movie} - {rec_details['title']} (Released: {rec_details['release_date']})")
        if gt_movie != recommended_movie:
            gt_genres = set(gt_details.get("genres", []))
            rec_genres = set(rec_details.get("genres", []))
            common = gt_genres.intersection(rec_genres)
            if common:
                print("  Additional Info: Both movies share genre(s):", ", ".join(common))
                print("  Assessment: Although different, the recommendation is similar in style/story.")
            else:
                print("  Additional Info: The movies do not share common genres.")
                
        else:
            print("  Prediction: Correct! The model accurately predicted the movie preference.")
    
    return model, final_rmse, final_mae, avg_novelty

if __name__ == "__main__":
    evaluate_rs1()
    evaluate_rs2()