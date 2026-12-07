from src.logger import get_logger
from src.data_ingestion import load_data
from src.data_eda import run_eda
from src.model_trainer import train_models, save_model

def run_pipeline():
    logger = get_logger()
    logger.info("Pipeline started")

    df = load_data()
    run_eda(df)
    logger.info("EDA done")

    user_model, item_model, trainset = train_models(df)
    save_model(user_model, "artifacts/models/user_model.pkl")
    save_model(item_model, "artifacts/models/item_model.pkl")
    logger.info("Models trained and saved")

if __name__ == "__main__":
    run_pipeline()
