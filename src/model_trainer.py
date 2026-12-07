from surprise import Dataset, Reader, KNNBasic
import joblib, os

def train_models(df):
    reader = Reader(rating_scale=(1,5))
    data = Dataset.load_from_df(df[['customer_id','product_id','rating']], reader)
    trainset = data.build_full_trainset()

    # User-based
    user_model = KNNBasic(sim_options={'name':'cosine','user_based':True})
    user_model.fit(trainset)

    # Item-based
    item_model = KNNBasic(sim_options={'name':'cosine','user_based':False})
    item_model.fit(trainset)

    return user_model, item_model, trainset

def save_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
