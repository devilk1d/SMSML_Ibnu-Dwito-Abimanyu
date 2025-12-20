"""
Inference Script for Spam Email Detection with Prometheus Metrics
Performs predictions and exports metrics for monitoring
"""

import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
import joblib
import time
import os
from prometheus_client import start_http_server, Counter, Histogram, Gauge
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Prometheus Metrics
prediction_counter = Counter(
    'inference_predictions_total',
    'Total predictions made during inference',
    ['prediction']
)

inference_latency = Histogram(
    'inference_latency_seconds',
    'Inference latency in seconds',
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5]
)

inference_confidence = Gauge(
    'inference_confidence_score',
    'Confidence score of last prediction'
)

model_loaded = Gauge(
    'model_loaded_status',
    'Model loading status (1=loaded, 0=not loaded)'
)


class SpamDetector:
    """Spam Email Detection Inference Class"""
    
    def __init__(self, model_path=None, vectorizer_path=None):
        """
        Initialize the spam detector
        
        Args:
            model_path: Path to saved model
            vectorizer_path: Path to saved vectorizer
        """
        self.model = None
        self.vectorizer = None
        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        
        logger.info("Initializing Spam Detector...")
        self.load_model()
    
    def load_model(self):
        """Load model and vectorizer"""
        try:
            # Option 1: Load from MLflow logged model
            if self.model_path and 'runs:/' in str(self.model_path):
                logger.info(f"Loading model from MLflow: {self.model_path}")
                loaded = mlflow.sklearn.load_model(self.model_path)
                
                # MLflow might return model with vectorizer bundled
                if hasattr(loaded, 'named_steps'):
                    # It's a pipeline
                    self.vectorizer = loaded.named_steps.get('tfidf', loaded.named_steps.get('vectorizer'))
                    self.model = loaded.named_steps.get('classifier', loaded.named_steps.get('model'))
                else:
                    self.model = loaded
                    
            # Option 2: Load from MLflow served model directory
            elif self.model_path and os.path.isdir(self.model_path):
                logger.info(f"Loading from MLflow model directory: {self.model_path}")
                
                # Try to load model.pkl
                model_file = os.path.join(self.model_path, 'model.pkl')
                if os.path.exists(model_file):
                    loaded = joblib.load(model_file)
                    
                    # Check if it's a pipeline or standalone model
                    if hasattr(loaded, 'named_steps'):
                        logger.info("Detected pipeline model")
                        self.vectorizer = loaded.named_steps.get('tfidf', loaded.named_steps.get('vectorizer'))
                        self.model = loaded.named_steps.get('classifier', loaded.named_steps.get('model'))
                    else:
                        # It's just the model, need separate vectorizer
                        logger.info("Detected standalone model")
                        self.model = loaded
                        
                        # Try to find vectorizer in artifacts
                        vec_paths = [
                            os.path.join(os.path.dirname(self.model_path), 'artifacts', 'tfidf_vectorizer.pkl'),
                            os.path.join(os.path.dirname(self.model_path), 'tfidf_vectorizer.pkl'),
                            'artifacts/tfidf_vectorizer.pkl'
                        ]
                        
                        for vec_path in vec_paths:
                            if os.path.exists(vec_path):
                                logger.info(f"Loading vectorizer from: {vec_path}")
                                self.vectorizer = joblib.load(vec_path)
                                break
                else:
                    logger.error(f"Model file not found: {model_file}")
            
            # Option 3: Load model and vectorizer separately from files
            elif self.model_path and os.path.isfile(self.model_path):
                logger.info(f"Loading model from file: {self.model_path}")
                loaded = joblib.load(self.model_path)
                
                # Check if it's a pipeline
                if hasattr(loaded, 'named_steps'):
                    logger.info("Detected pipeline model")
                    self.vectorizer = loaded.named_steps.get('tfidf', loaded.named_steps.get('vectorizer'))
                    self.model = loaded.named_steps.get('classifier', loaded.named_steps.get('model'))
                else:
                    self.model = loaded
            
            # Load vectorizer separately if provided and not yet loaded
            if self.vectorizer_path and not self.vectorizer:
                logger.info(f"Loading vectorizer from: {self.vectorizer_path}")
                self.vectorizer = joblib.load(self.vectorizer_path)
            
            # Validation
            if self.model and self.vectorizer:
                model_loaded.set(1)
                logger.info("✓ Model and vectorizer loaded successfully!")
                logger.info(f"  Model type: {type(self.model).__name__}")
                logger.info(f"  Vectorizer type: {type(self.vectorizer).__name__}")
            elif self.model and not self.vectorizer:
                model_loaded.set(0)
                logger.error("✗ Model loaded but vectorizer is missing!")
                logger.error("  Please provide vectorizer_path or ensure it's in artifacts folder")
                raise ValueError("Vectorizer not found")
            else:
                model_loaded.set(0)
                logger.error("✗ Failed to load model")
                raise ValueError("Model not found")
                
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            model_loaded.set(0)
            raise
    
    def preprocess_text(self, text):
        """Preprocess text for prediction"""
        if isinstance(text, list):
            return text
        return [str(text)]
    
    def predict(self, text):
        """
        Make prediction on input text
        
        Args:
            text: Input text or list of texts
            
        Returns:
            dict: Prediction results with label and confidence
        """
        start_time = time.time()
        
        try:
            # Preprocess
            texts = self.preprocess_text(text)
            
            # Vectorize
            X = self.vectorizer.transform(texts)
            
            # Predict
            predictions = self.model.predict(X)
            probabilities = self.model.predict_proba(X)
            
            # Get confidence (max probability)
            confidences = np.max(probabilities, axis=1)
            
            # Record metrics
            latency = time.time() - start_time
            inference_latency.observe(latency)
            
            results = []
            for pred, conf in zip(predictions, confidences):
                label = 'spam' if pred == 1 else 'ham'
                prediction_counter.labels(prediction=label).inc()
                inference_confidence.set(conf)
                
                results.append({
                    'label': label,
                    'confidence': float(conf),
                    'latency_seconds': latency
                })
            
            logger.info(f"Prediction completed: {results[0]['label']} "
                       f"(confidence: {results[0]['confidence']:.4f})")
            
            return results[0] if len(results) == 1 else results
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            raise
    
    def predict_batch(self, texts):
        """
        Make predictions on batch of texts
        
        Args:
            texts: List of texts
            
        Returns:
            list: List of prediction results
        """
        return self.predict(texts)


def test_model():
    """Test the model with sample data"""
    
    # Sample test cases
    test_cases = [
        "Congratulations! You've won a free iPhone. Click here to claim now!",
        "Hi John, can we schedule a meeting for tomorrow at 3pm?",
        "URGENT: Your account will be closed. Verify your information immediately!",
        "Thanks for the presentation yesterday. The team really appreciated it.",
        "Get rich quick! Invest now and earn $10,000 in just one week!",
        "Meeting agenda for Monday: 1. Project updates 2. Budget review",
        "FREE MONEY!!! Click this link now to get your prize!!!",
        "Please review the attached document and send your feedback.",
    ]
    
    logger.info("\n" + "="*70)
    logger.info("Testing Spam Detection Model")
    logger.info("="*70)
    
    for i, text in enumerate(test_cases, 1):
        logger.info(f"\nTest Case {i}:")
        logger.info(f"Text: {text[:60]}...")
        
        result = detector.predict(text)
        
        logger.info(f"Prediction: {result['label'].upper()}")
        logger.info(f"Confidence: {result['confidence']:.4f}")
        logger.info(f"Latency: {result['latency_seconds']:.4f}s")
        
        time.sleep(0.5)  # Small delay between predictions


def interactive_mode():
    """Interactive prediction mode"""
    logger.info("\n" + "="*70)
    logger.info("Interactive Spam Detection")
    logger.info("Type 'quit' to exit")
    logger.info("="*70 + "\n")
    
    while True:
        try:
            text = input("Enter email text: ")
            
            if text.lower() in ['quit', 'exit', 'q']:
                logger.info("Exiting...")
                break
            
            if not text.strip():
                logger.warning("Please enter some text")
                continue
            
            result = detector.predict(text)
            
            print(f"\n{'='*50}")
            print(f"Prediction: {result['label'].upper()}")
            print(f"Confidence: {result['confidence']:.2%}")
            print(f"Latency: {result['latency_seconds']:.4f}s")
            print(f"{'='*50}\n")
            
        except KeyboardInterrupt:
            logger.info("\nExiting...")
            break
        except Exception as e:
            logger.error(f"Error: {e}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Spam Email Detection Inference')
    parser.add_argument(
        '--model-path',
        type=str,
        default='served_model/spam_model_rf',
        help='Path to model directory or file (supports MLflow model URI)'
    )
    parser.add_argument(
        '--vectorizer-path',
        type=str,
        default=None,
        help='Path to TF-IDF vectorizer (optional if bundled with model)'
    )
    parser.add_argument(
        '--metrics-port',
        type=int,
        default=8001,
        help='Port for Prometheus metrics'
    )
    parser.add_argument(
        '--mode',
        type=str,
        choices=['test', 'interactive'],
        default='test',
        help='Inference mode: test or interactive'
    )
    
    args = parser.parse_args()
    
    # Start Prometheus metrics server
    logger.info(f"Starting Prometheus metrics server on port {args.metrics_port}...")
    start_http_server(args.metrics_port)
    logger.info(f"Metrics available at http://localhost:{args.metrics_port}/metrics")
    
    # Initialize detector
    try:
        detector = SpamDetector(
            model_path=args.model_path,
            vectorizer_path=args.vectorizer_path
        )
        
        # Run based on mode
        if args.mode == 'test':
            test_model()
        else:
            interactive_mode()
        
        logger.info("\nInference completed. Metrics still available for scraping.")
        logger.info("Press Ctrl+C to stop the metrics server.")
        
        # Keep server running
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("\nShutting down...")
            
    except Exception as e:
        logger.error(f"Failed to initialize detector: {e}")
        logger.error("\nTroubleshooting:")
        logger.error("1. Check if model path is correct")
        logger.error("2. Ensure vectorizer is in artifacts/ folder or provide --vectorizer-path")
        logger.error("3. Verify model was saved properly during training")
        exit(1)