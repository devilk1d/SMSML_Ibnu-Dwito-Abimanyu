import requests
import json
import time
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
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
)

inference_confidence = Gauge(
    'inference_confidence_score',
    'Confidence score of last prediction'
)

api_errors = Counter(
    'inference_api_errors_total',
    'Total API errors',
    ['error_type']
)


class SpamDetectorAPI:
    """Spam Email Detection using REST API"""
    
    def __init__(self, api_url='http://localhost:5000/invocations'):
        """
        Initialize the spam detector API client
        
        Args:
            api_url: MLflow model serving endpoint
        """
        self.api_url = api_url
        logger.info(f"Initializing Spam Detector API Client...")
        logger.info(f"API Endpoint: {self.api_url}")
        self.check_api_health()
    
    def check_api_health(self):
        """Check if API is reachable"""
        try:
            # Try to reach the endpoint
            response = requests.get(
                self.api_url.replace('/invocations', '/ping'),
                timeout=5
            )
            if response.status_code == 200:
                logger.info("✓ API is healthy and reachable")
            else:
                logger.warning(f"⚠ API returned status code: {response.status_code}")
        except requests.exceptions.RequestException as e:
            logger.warning(f"⚠ Could not reach API: {e}")
            logger.warning("  Make sure model serving is running:")
            logger.warning("  mlflow models serve -m runs:/<RUN_ID>/spam_model_rf -p 5000")
    
    def predict(self, text):
        """
        Make prediction via REST API
        
        Args:
            text: Input text or list of texts
            
        Returns:
            dict: Prediction results with label and confidence
        """
        start_time = time.time()
        
        try:
            # Prepare input data in MLflow format
            if isinstance(text, str):
                texts = [text]
            else:
                texts = text
            
            # MLflow serving expects this format
            payload = {
                "dataframe_split": {
                    "columns": ["clean_text"],
                    "data": [[t] for t in texts]
                }
            }
            
            # Make API request
            headers = {'Content-Type': 'application/json'}
            response = requests.post(
                self.api_url,
                json=payload,
                headers=headers,
                timeout=10
            )
            
            # Check response
            if response.status_code != 200:
                api_errors.labels(error_type=f'http_{response.status_code}').inc()
                raise Exception(f"API returned status {response.status_code}: {response.text}")
            
            # Parse predictions
            predictions = response.json()
            predictions = predictions['predictions'] if 'predictions' in predictions else predictions
            
            # Record metrics
            latency = time.time() - start_time
            inference_latency.observe(latency)
            
            results = []
            for pred in predictions:
                # Determine label (assuming binary: 0=ham, 1=spam)
                if isinstance(pred, (int, float)):
                    label = 'spam' if pred >= 0.5 else 'ham'
                    confidence = float(pred) if pred >= 0.5 else 1 - float(pred)
                elif isinstance(pred, list):
                    # If predictions are probabilities [ham_prob, spam_prob]
                    spam_prob = pred[1] if len(pred) > 1 else pred[0]
                    label = 'spam' if spam_prob >= 0.5 else 'ham'
                    confidence = spam_prob if spam_prob >= 0.5 else 1 - spam_prob
                else:
                    label = str(pred)
                    confidence = 1.0
                
                # Update metrics
                prediction_counter.labels(prediction=label).inc()
                inference_confidence.set(confidence)
                
                results.append({
                    'label': label,
                    'confidence': float(confidence),
                    'latency_seconds': latency
                })
            
            logger.info(f"Prediction completed: {results[0]['label'].upper()} "
                       f"(confidence: {results[0]['confidence']:.4f})")
            
            return results[0] if len(results) == 1 else results
            
        except requests.exceptions.Timeout:
            api_errors.labels(error_type='timeout').inc()
            logger.error("API request timeout")
            raise
        except requests.exceptions.ConnectionError:
            api_errors.labels(error_type='connection_error').inc()
            logger.error("Could not connect to API")
            raise
        except Exception as e:
            api_errors.labels(error_type='other').inc()
            logger.error(f"Prediction error: {e}")
            raise


def test_model_api(detector):
    """Test the model API with sample data"""
    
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
    logger.info("Testing Spam Detection Model via REST API")
    logger.info("="*70)
    
    success_count = 0
    for i, text in enumerate(test_cases, 1):
        logger.info(f"\nTest Case {i}:")
        logger.info(f"Text: {text[:60]}...")
        
        try:
            result = detector.predict(text)
            
            logger.info(f"Prediction: {result['label'].upper()}")
            logger.info(f"Confidence: {result['confidence']:.4f}")
            logger.info(f"Latency: {result['latency_seconds']:.4f}s")
            
            success_count += 1
            time.sleep(0.5)
            
        except Exception as e:
            logger.error(f"Failed: {e}")
    
    logger.info(f"\n{'='*70}")
    logger.info(f"Test Results: {success_count}/{len(test_cases)} successful")
    logger.info("="*70)


def interactive_mode(detector):
    """Interactive prediction mode"""
    logger.info("\n" + "="*70)
    logger.info("Interactive Spam Detection via REST API")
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
    
    parser = argparse.ArgumentParser(description='Spam Email Detection Inference via REST API')
    parser.add_argument(
        '--api-url',
        type=str,
        default='http://localhost:5000/invocations',
        help='MLflow model serving endpoint URL'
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
    logger.info("="*70)
    logger.info("Spam Email Detection Inference Client")
    logger.info("="*70)
    logger.info(f"\nStarting Prometheus metrics server on port {args.metrics_port}...")
    start_http_server(args.metrics_port)
    logger.info(f"✓ Metrics available at http://localhost:{args.metrics_port}/metrics\n")
    
    # Initialize API client
    try:
        detector = SpamDetectorAPI(api_url=args.api_url)
        
        # Run based on mode
        if args.mode == 'test':
            test_model_api(detector)
        else:
            interactive_mode(detector)
        
        logger.info("\nInference completed. Metrics still available for scraping.")
        logger.info("Press Ctrl+C to stop the metrics server.")
        
        # Keep server running
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("\nShutting down...")
            
    except Exception as e:
        logger.error(f"Failed to initialize API client: {e}")
        logger.error("\nTroubleshooting:")
        logger.error("1. Make sure model serving is running:")
        logger.error("   mlflow models serve -m runs:/<RUN_ID>/spam_model_rf -p 5000")
        logger.error("2. Or use Docker:")
        logger.error("   docker run -p 5000:5000 devilk1d/spam-email-detector:latest")
        logger.error("3. Check if API URL is correct")
        logger.error("4. Verify port 5000 is accessible")
        exit(1)