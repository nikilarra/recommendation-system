import pandas as pd

def recommend(user_model, item_model, trainset, df, user_id, category, n=5, w_user=0.5, w_item=0.5):
    inner_uid = trainset.to_inner_uid(user_id)
    rated_items = {trainset.to_raw_iid(i[0]) for i in trainset.ur[inner_uid]}
    category_items = df[df['category']==category]['product_id'].unique()

    preds = []
    for iid in category_items:
        if iid not in rated_items:
            pu = user_model.predict(user_id, iid).est if user_model else 0
            pi = item_model.predict(user_id, iid).est if item_model else 0
            score = w_user*pu + w_item*pi
            preds.append((iid, score))

    preds.sort(key=lambda x:x[1], reverse=True)
    result = pd.DataFrame(preds[:n], columns=['product_id','score'])
    return result.merge(df[['product_id','product_name','category']].drop_duplicates(),
                        on='product_id', how='left')
