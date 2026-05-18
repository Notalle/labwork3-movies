"""
Lab Work 3 - Task 1: Simple Movie Recommender using KNeighborsClassifier
Algorithms for AI 3 - SoSe 2026

Group: Hakan Cevlik, Anxhelo Qazimllari, Taaha Ahmed
Note: Parts of this code (especially the optimal k search loop and plotting)
      were developed with the help of generative AI (ChatGPT / Claude).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from collections import Counter


# 1. we load and prepare the dataset here

df = pd.read_csv("movies-mod-genre-new.csv", sep=";")
df.columns = df.columns.str.strip()  # remove whitespace from column names like if " Action" -> "Action"

print("Dataset Shape:", df.shape)
print(df.head())

# Features = the genre columns only. we drop (Movie, index, rating)
genre_cols = [c for c in df.columns if c not in ["Movie", "index", "rating", "rating_2"]] # AI was used for one line code purposes here.
print("\nGenre columns used as features:", genre_cols)


# 2. On the dataset, we added our ratings manually.
# 3. Pull off 10% as "unseen" data (new releases)
#    We do this randomly but with a fixed seed, so that we can have the same results each time.
#    The rest of 90% is used for modeling.

# We'll work with User 1 ratings as the main example
# (same logic applies for User 2)

X = df[genre_cols].values
y_user1 = df["rating"].values
movie_names = df["Movie"].values

# 10% unseen split
X_main, X_unseen, y_main, y_unseen, names_main, names_unseen = train_test_split(
    X, y_user1, movie_names,
    test_size=0.10,
    random_state=42
)

print(f"\nMain dataset size (90%): {len(X_main)}")
print(f"Unseen dataset size (10%): {len(X_unseen)}")
print("Unseen movies (so called 'new releases'):")
for name in names_unseen:
    print(f"  -- {name}")



# 4. Find optimal k parameter
#    (The plotting loop was assisted by generative AI)
# To Dos
# 1. Find the optimal k by doing 3 runs of 80/20 splits, plotting mean error vs k each time
# 2. Pick a final k from those 3 runs
# 3. Use that final k to test on the unseen 10% data
# 4. Repeat step 3 five times with different unseen splits and report average accuracy

k_range = range(1, 20)
random_states = [1, 7, 21]  # three different random split seeds
optimal_ks = []

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("Mean Error Rate vs k (3 Runs) - User 1", fontsize=13)

# We split the 90% main data into 80% train and 20% test
for i, rs in enumerate(random_states):
    X_train, X_test, y_train, y_test = train_test_split(
        X_main, y_main, test_size=0.2, random_state=rs
    ) # random_state=rs -> makes each run use a different shuffle so we get three genuinely different splits.


# For each k from 1 to 19, we train a fresh KNN model and predict on the test set.
    errors = []
    for k in k_range:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)
        y_pred = knn.predict(X_test)
        # mean error = fraction of wrong predictions
        error = np.mean(y_pred != y_test) # returns True where the prediction was wrong
        errors.append(error)

# Finding the best k for this run:

    best_k = k_range[np.argmin(errors)] # argmin finds the index of the lowest error. We use that index to get the corresponding k
    optimal_ks.append(best_k)

    # Plot Drawing with the help of AI
    axes[i].plot(list(k_range), errors, marker='o', color='steelblue')
    axes[i].axvline(x=best_k, color='red', linestyle='--', label=f"Optimal k={best_k}")
    axes[i].set_title(f"Run {i+1} (random_state={rs})")
    axes[i].set_xlabel("k")
    axes[i].set_ylabel("Mean Error Rate")
    axes[i].legend()
    axes[i].grid(True)

    print(f"Run {i+1}: optimal k = {best_k}, min error = {min(errors):.3f}")

plt.tight_layout()
plt.savefig("error_vs_k_user1.png", dpi=120)
print("\nOptimal k values from 3 runs:", optimal_ks)

# Choose final k: we take the most common one (mode), or the average
# Since the dataset is small, we just pick the one that appears most
k_counts = Counter(optimal_ks) # counts how often each appears.
final_k = k_counts.most_common(1)[0][0]
print(f"Final chosen k: {final_k} (most common across runs)")
# After 3 runs we have 3 optimal k values, for example : [10, 2, 4]



# 5. Final test using the 10% unseen data
#    Repeat 5 times and average accuracy STEP C this is

print("\nFinal Test: Unseen Data (10%)")
print(f"Using k = {final_k}")

# Train on ALL of X_main with the final k
knn_final = KNeighborsClassifier(n_neighbors=final_k)
knn_final.fit(X_main, y_main)

y_pred_unseen = knn_final.predict(X_unseen)
acc = accuracy_score(y_unseen, y_pred_unseen)

# Print in the format shown in Figure 4, AI was used
print("\nOutput of the recommender system:")
print(f"{'Movie title':<40} {'Recommendation':>16} {'Known value':>12}")
print(f"{'(10% data set)':<40} {'by classifier':>16}")
print("-" * 70)
for name, pred, real in zip(names_unseen, y_pred_unseen, y_unseen):
    print(f"{name:<40} {pred:>16} {real:>12}")

print(f"\nAccuracy on unseen data: {acc:.2f} ({int(acc*100)}%)")


# 6. Repeat the final test 5 times with different
#    10% splits and report overall accuracy
#    (The loop structure was assisted by generative AI)


print("\n Repeating final test 5 times (different 10% splits)")
accuracies = []

for run in range(5):
    X_m, X_u, y_m, y_u, n_m, n_u = train_test_split(
        X, y_user1, movie_names,
        test_size=0.10,
        random_state=run * 10
    )
    knn = KNeighborsClassifier(n_neighbors=final_k)
    knn.fit(X_m, y_m)
    preds = knn.predict(X_u)
    a = accuracy_score(y_u, preds)
    accuracies.append(a)
    print(f"  Run {run+1}: accuracy = {a:.2f}")

print(f"\nOverall average accuracy (5 runs): {np.mean(accuracies):.2f}")
print(f"Min: {min(accuracies):.2f}, Max: {max(accuracies):.2f}")