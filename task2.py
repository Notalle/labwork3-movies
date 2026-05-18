"""
Lab Work 3 - Task 2: Simple Movie Recommender using K-Means Algorithm
Algorithms for AI 3 - SoSe 2026

Group: Hakan Cevlik, Anxhelo Qazimllari, Taaha Ahmed
Note: Parts of this code (especially the K-Means loop and SSE plotting)
      were developed with the help of generative AI (ChatGPT / Claude).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


# TASK 2a:
# Each user file has 9 movies with genre attributes.
# We sum up all genre columns per user → one row per user.


genre_cols = ['Romance', 'Comedy', 'Science', 'Fiction', 'Drama',
              'Romantic', 'Fantacy', 'Animation', 'Adventure',
              'Action', 'Thriller', 'Erotic', 'Crime']

user_rows = []

for i in range(1, 11):  # u1 to u10
    path = f"movies-mod-genre-new-u{i}.csv"
    df = pd.read_csv(path, sep=";")
    df.columns = df.columns.str.strip()

    # sum up all genre columns for this user → accumulated attributes
    genre_sums = df[genre_cols].sum()
    genre_sums.name = f"U{i}" # Set the name for each user ex. U1, U2...
    user_rows.append(genre_sums)

# combine all users into one dataframe
combined_df = pd.DataFrame(user_rows)
combined_df.index.name = "User"

print(" Combined source file (all users vs accumulated attributes) ")
print(combined_df.to_string())
combined_df.to_csv("users_combined.csv")
print("\nSaved to users_combined.csv")

# ─────────────────────────────────────────────
# TASK 2b: Apply K-Means and plot SSE vs k
# SSE = Sum of Squared Errors (inertia in sklearn)
# We try k from 1 to 9 and plot the elbow curve (elbow curve: the point where the curve's decrease sharply flattens)
# (AI was used for the SSE loop and plot)
# ─────────────────────────────────────────────

X = combined_df.values  # shape: (10 users, 13 genres)

k_range = range(1, 10)
sse_values = []

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10) #random state:42 so that everytime we run the code we get same results)
    km.fit(X)
    sse_values.append(km.inertia_)  # inertia = SSE

print("\n=== SSE values per k ===")
for k, sse in zip(k_range, sse_values):
    print(f"  k={k}: SSE = {sse:.2f}")

# Plot SSE vs k (elbow method)
plt.figure(figsize=(8, 5))
plt.plot(list(k_range), sse_values, marker='o', color='steelblue')
plt.title("SSE vs k (Elbow Method)")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("SSE (Inertia)")
plt.grid(True)
plt.tight_layout()
plt.savefig("sse_vs_k.png", dpi=120)
plt.show()
print("\nPlot saved to sse_vs_k.png")

# ─
# TASK 2c: Select the proper k value
# We look at the elbow plot and pick where the SSE
# starts dropping much slower — the "elbow" point.
# ────

# Based on the elbow plot, we select k=3
# The SSE drops significantly from k=1 to k=3,
# but after k=3 the improvement becomes much smaller.
selected_k = 3
print(f"\nSelected k = {selected_k} based on elbow method")

# ─
# TASK 2d: Perform clustering with selected k
# Print which users belong to which cluster
# ─────

km_final = KMeans(n_clusters=selected_k, random_state=42, n_init=10)
km_final.fit(X)
labels = km_final.labels_  # cluster assignment for each user

print(f"\n=== Clustering result with k={selected_k} ===")
clusters = {}
for user_idx, cluster_id in enumerate(labels):
    user_name = combined_df.index[user_idx]
    if cluster_id not in clusters:
        clusters[cluster_id] = []
    clusters[cluster_id].append(user_name)

for cluster_id, users in sorted(clusters.items()):
    print(f"  Cluster {cluster_id + 1}: {', '.join(users)}")

# ─────────────────────────────────────────────
# TASK 2e: Simple recommendation by hand
# 1. Choose one cluster
# 2. Select one user from that cluster
# 3. Find movies other users in the cluster watched
#    that the selected user has NOT watched
# ─────────────────────────────────────────────

print("\n Recommendation Process (Task 2e)")

#  Step 1: Pick a cluster to work with
# clusters is a list of lists, where each inner list contains user IDs (e.g. "U3")
# belonging to that cluster. We pick cluster at index 2 (the 3rd cluster).
chosen_cluster_id = 2
chosen_cluster_users = clusters[chosen_cluster_id]  # all users in this cluster

# +1 just so the printed cluster number starts at 1 instead of 0 (more human-friendly)
print(f"\nStep 1 - Chosen cluster: Cluster {chosen_cluster_id + 1}")
print(f"  Users in this cluster: {', '.join(chosen_cluster_users)}")  # ai was used to achieve this format of print

#  Step 2: Pick one user from that cluster as our "target" 
# We just take the first one for simplicity.
selected_user = chosen_cluster_users[0]
print(f"\nStep 2 - Selected user: {selected_user}")

# Each user has their own CSV file named like "movies-mod-genre-new-u3.csv".
# We strip the "U" prefix to get just the number for the filename.
user_num = selected_user.replace("U", "")
selected_user_df = pd.read_csv(f"movies-mod-genre-new-u{user_num}.csv", sep=";")

# Clean up column names in case there are accidental spaces (e.g. " Movie " -> "Movie")
selected_user_df.columns = selected_user_df.columns.str.strip()

# Convert the watched movies into a set -> makes "is this movie watched?" lookups fast
# and lets us do set operations (difference) later.
selected_user_movies = set(selected_user_df["Movie"].values)

print(f"  Movies watched by {selected_user}:")
for m in selected_user_movies:
    print(f"    - {m}")

# Step 3: Build recommendations from the rest of the cluster
print(f"\nStep 3 - Movies in the cluster that {selected_user} has NOT watched:")

# Use a set so duplicates are automatically removed
# (e.g. if two other users both watched the same movie, it only shows up once)
recommendations = set()

for other_user in chosen_cluster_users:
    # Skip the target user themselves — we don't want to recommend their own movies back
    if other_user == selected_user:
        continue

    # Load this other user's watched movies the same way as before
    other_num = other_user.replace("U", "")
    other_df = pd.read_csv(f"movies-mod-genre-new-u{other_num}.csv", sep=";")
    other_df.columns = other_df.columns.str.strip()
    other_movies = set(other_df["Movie"].values)

    # Set difference: movies this other user watched MINUS movies the target already watched
    # = movies that are new to the target user
    new_movies = other_movies - selected_user_movies

    # Add them to our running set of recommendations
    recommendations.update(new_movies)

# Print the final list, sorted alphabetically so the output looks tidy
if recommendations:
    for movie in sorted(recommendations):
        print(f"    → {movie}")
else:
    # Edge case: every other user in the cluster watched the same (or fewer) movies
    print("    No new movies found in this cluster.")