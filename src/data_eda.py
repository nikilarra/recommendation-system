import seaborn as sns, matplotlib.pyplot as plt, os

def run_eda(df, save_dir="artifacts/visuals"):
    os.makedirs(save_dir, exist_ok=True)

    sns.countplot(x="rating", data=df)
    plt.title("Ratings Distribution")
    plt.savefig(os.path.join(save_dir, "ratings_distribution.png"))
    plt.close()

    sns.countplot(x="category", data=df)
    plt.title("Category Popularity")
    plt.xticks(rotation=45)
    plt.savefig(os.path.join(save_dir, "category_popularity.png"))
    plt.close()
