import logging

logging.basicConfig(level=logging.INFO)

def log_prediction(features, prediction):
    logging.info(f"features={features}, prediction={prediction}")
