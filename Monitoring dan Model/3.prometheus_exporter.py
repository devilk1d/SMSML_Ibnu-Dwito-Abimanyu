from prometheus_client import start_http_server, Counter, Histogram, Gauge, Info
import time
import random
import psutil
import os
import requests

# Model Information
model_info = Info('spam_model_info', 'Information about the spam detection model')
model_info.info({
    'model_type': 'RandomForestClassifier',
    'version': '1.0',
    'framework': 'scikit-learn',
    'author': 'devilk1d'
})

# Counters - Track total counts
prediction_counter = Counter(
    'spam_predictions_total', 
    'Total number of predictions made',
    ['prediction_type']  # labels: spam, ham
)

request_counter = Counter(
    'http_requests_total',
    'Total HTTP requests',
    ['method', 'endpoint', 'status']
)

error_counter = Counter(
    'prediction_errors_total',
    'Total number of prediction errors',
    ['error_type']
)

# Histograms - Track distributions
prediction_latency = Histogram(
    'prediction_latency_seconds',
    'Time spent processing prediction requests',
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0]
)

confidence_score = Histogram(
    'prediction_confidence_score',
    'Confidence score distribution of predictions',
    ['prediction_type'],
    buckets=[0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99, 1.0]
)

# Gauges - Track current values
active_requests = Gauge(
    'active_requests',
    'Number of requests currently being processed'
)

model_accuracy = Gauge(
    'model_accuracy',
    'Current model accuracy on test set'
)

cpu_usage = Gauge(
    'system_cpu_usage_percent',
    'CPU usage percentage'
)

memory_usage = Gauge(
    'system_memory_usage_mb',
    'Memory usage in MB'
)

disk_usage = Gauge(
    'system_disk_usage_percent',
    'Disk usage percentage'
)

prediction_rate = Gauge(
    'prediction_rate_per_minute',
    'Number of predictions per minute'
)

spam_ratio = Gauge(
    'spam_detection_ratio',
    'Ratio of spam to total predictions'
)

model_health = Gauge(
    'model_health_status',
    'Model health status (1=healthy, 0=unhealthy)'
)

# Additional metrics for advanced monitoring
feature_count = Gauge(
    'model_feature_count',
    'Number of features used by the model'
)

training_samples = Gauge(
    'model_training_samples',
    'Number of samples used for training'
)

uptime_seconds = Gauge(
    'model_uptime_seconds',
    'Model service uptime in seconds'
)

api_response_time = Gauge(
    'api_response_time_seconds',
    'Last API response time'
)


class MetricsCollector:
    """Collect and update metrics using REST API"""
    
    def __init__(self, api_url='http://localhost:5000/invocations'):
        self.start_time = time.time()
        self.spam_count = 0
        self.ham_count = 0
        self.total_predictions = 0
        self.total_errors = 0
        self.api_url = api_url
        
        # Initialize model metrics
        model_accuracy.set(0.96)  # Set from training results
        feature_count.set(3000)
        training_samples.set(4000)
        model_health.set(1)
        
        # Check API health
        self.check_api()
    
    def check_api(self):
        """Check if model serving API is available"""
        try:
            ping_url = self.api_url.replace('/invocations', '/ping')
            response = requests.get(ping_url, timeout=5)
            if response.status_code == 200:
                print(f"✓ Model API is healthy: {self.api_url}")
                return True
        except Exception as e:
            print(f"⚠ Warning: Could not reach model API: {e}")
            print(f"  Make sure model serving is running on {self.api_url}")
            return False
    
    def update_system_metrics(self):
        """Update system resource metrics"""
        try:
            cpu_usage.set(psutil.cpu_percent(interval=0.1))
            memory_usage.set(psutil.virtual_memory().used / (1024 * 1024))
            
            # Windows compatible disk usage
            if os.name == 'nt':  # Windows
                disk_usage.set(psutil.disk_usage('C:\\').percent)
            else:  # Linux/Mac
                disk_usage.set(psutil.disk_usage('/').percent)
                
            uptime_seconds.set(time.time() - self.start_time)
        except Exception as e:
            print(f"Error updating system metrics: {e}")
    
    def predict_via_api(self, text):
        """Make prediction via REST API"""
        try:
            # Prepare payload
            payload = {
                "dataframe_split": {
                    "columns": ["clean_text"],
                    "data": [[text]]
                }
            }
            
            # Make request
            start_time = time.time()
            response = requests.post(
                self.api_url,
                json=payload,
                headers={'Content-Type': 'application/json'},
                timeout=10
            )
            latency = time.time() - start_time
            
            # Update API response time
            api_response_time.set(latency)
            
            if response.status_code == 200:
                predictions = response.json()
                pred = predictions['predictions'][0] if 'predictions' in predictions else predictions[0]
                
                # Determine label and confidence
                if isinstance(pred, (int, float)):
                    prediction_type = 'spam' if pred >= 0.5 else 'ham'
                    confidence = float(pred) if pred >= 0.5 else 1 - float(pred)
                elif isinstance(pred, list):
                    spam_prob = pred[1] if len(pred) > 1 else pred[0]
                    prediction_type = 'spam' if spam_prob >= 0.5 else 'ham'
                    confidence = spam_prob if spam_prob >= 0.5 else 1 - spam_prob
                else:
                    prediction_type = 'spam'
                    confidence = 0.8
                
                return prediction_type, confidence, latency
            else:
                return None, None, latency
                
        except Exception as e:
            print(f"API error: {e}")
            return None, None, 0
    
    def record_prediction(self, prediction_type, confidence, latency):
        """Record a prediction event"""
        # Update counters
        prediction_counter.labels(prediction_type=prediction_type).inc()
        
        # Update histograms
        prediction_latency.observe(latency)
        confidence_score.labels(prediction_type=prediction_type).observe(confidence)
        
        # Update tracking
        self.total_predictions += 1
        if prediction_type == 'spam':
            self.spam_count += 1
        else:
            self.ham_count += 1
        
        # Update gauges
        if self.total_predictions > 0:
            spam_ratio.set(self.spam_count / self.total_predictions)
    
    def record_request(self, method, endpoint, status):
        """Record HTTP request"""
        request_counter.labels(
            method=method,
            endpoint=endpoint,
            status=status
        ).inc()
    
    def record_error(self, error_type):
        """Record an error"""
        error_counter.labels(error_type=error_type).inc()
        self.total_errors += 1
        
    def update_prediction_rate(self):
        """Calculate and update prediction rate"""
        uptime = time.time() - self.start_time
        if uptime >= 60:
            rate = (self.total_predictions / uptime) * 60
        else:
            rate = self.total_predictions
        prediction_rate.set(rate)
    
    def check_model_health(self):
        """Check model health status"""
        total = self.total_predictions
        if total > 100:
            error_rate = self.total_errors / total if total > 0 else 0
            if error_rate > 0.1:  # More than 10% errors
                model_health.set(0)
            else:
                model_health.set(1)
        else:
            model_health.set(1)


def simulate_predictions_with_api(collector):
    """Simulate model predictions using REST API"""
    print("Starting prediction simulation via REST API...")
    print("Generating metrics... (Press Ctrl+C to stop)\n")
    
    # Sample texts for testing
    sample_texts = [
        "Congratulations! You've won a prize!",
        "Meeting at 3pm tomorrow",
        "URGENT: Click here now!!!",
        "Please review the document",
        "Free money! Act now!",
        "Project update for Monday",
        "Your account needs verification",
        "Thanks for your help yesterday"
    ]
    
    iteration = 0
    while True:
        try:
            iteration += 1
            
            # Select random text
            text = random.choice(sample_texts)
            
            # Simulate active requests
            active_requests.inc()
            
            # Make prediction via API
            prediction_type, confidence, latency = collector.predict_via_api(text)
            
            if prediction_type:
                # Record the prediction
                collector.record_prediction(prediction_type, confidence, latency)
                
                # Simulate HTTP request
                status = '200'
                collector.record_request('POST', '/predict', status)
            else:
                # Record error
                collector.record_error('api_error')
                collector.record_request('POST', '/predict', '500')
            
            active_requests.dec()
            
            # Randomly simulate other errors (2% rate)
            if random.random() < 0.02:
                error_type = random.choice(['validation_error', 'timeout_error'])
                collector.record_error(error_type)
            
            # Update metrics
            collector.update_system_metrics()
            collector.update_prediction_rate()
            collector.check_model_health()
            
            # Print status every 10 iterations
            if iteration % 10 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] Iteration {iteration}: "
                      f"Predictions={collector.total_predictions}, "
                      f"Spam={collector.spam_count}, Ham={collector.ham_count}, "
                      f"Errors={collector.total_errors}")
            
            # Wait before next prediction
            time.sleep(random.uniform(1.0, 3.0))
            
        except Exception as e:
            print(f"Error in simulation loop: {e}")
            time.sleep(1)


def simulate_predictions_offline(collector):
    """Simulate predictions without API (offline mode)"""
    print("Starting prediction simulation (offline mode)...")
    print("Generating metrics without API calls... (Press Ctrl+C to stop)\n")
    
    iteration = 0
    while True:
        try:
            iteration += 1
            
            # Simulate a prediction
            prediction_type = random.choice(['spam', 'spam', 'ham'])
            confidence = random.uniform(0.7, 0.99)
            latency = random.uniform(0.01, 0.5)
            
            # Simulate active requests
            active_requests.inc()
            time.sleep(random.uniform(0.01, 0.1))
            
            # Record the prediction
            collector.record_prediction(prediction_type, confidence, latency)
            
            # Simulate HTTP request
            status = random.choice(['200', '200', '200', '200', '400', '500'])
            collector.record_request('POST', '/predict', status)
            
            # Randomly simulate errors (5% rate)
            if random.random() < 0.05:
                error_type = random.choice(['validation_error', 'timeout_error', 'model_error'])
                collector.record_error(error_type)
            
            active_requests.dec()
            
            # Update metrics
            collector.update_system_metrics()
            collector.update_prediction_rate()
            collector.check_model_health()
            
            # Print status every 10 iterations
            if iteration % 10 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] Iteration {iteration}: "
                      f"Predictions={collector.total_predictions}, "
                      f"Spam={collector.spam_count}, Ham={collector.ham_count}, "
                      f"Errors={collector.total_errors}")
            
            # Wait before next prediction
            time.sleep(random.uniform(0.5, 2.0))
            
        except Exception as e:
            print(f"Error in simulation loop: {e}")
            time.sleep(1)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Prometheus Exporter for Spam Detection')
    parser.add_argument(
        '--api-url',
        type=str,
        default='http://localhost:5000/invocations',
        help='MLflow model serving endpoint URL'
    )
    parser.add_argument(
        '--mode',
        type=str,
        choices=['api', 'offline'],
        default='offline',
        help='Mode: api (use REST API) or offline (simulate without API)'
    )
    parser.add_argument(
        '--port',
        type=int,
        default=8000,
        help='Port for Prometheus metrics server'
    )
    
    args = parser.parse_args()
    
    # Start Prometheus metrics server
    print("="*70)
    print("Prometheus Exporter for Spam Email Detection")
    print("="*70)
    print(f"\nStarting Prometheus exporter on port {args.port}...")
    
    try:
        start_http_server(args.port)
        print("✓ Metrics server started successfully!")
        print(f"\nMetrics available at: http://localhost:{args.port}/metrics")
        print("\nAvailable metrics (16 total):")
        print("  1. spam_predictions_total")
        print("  2. http_requests_total")
        print("  3. prediction_errors_total")
        print("  4. prediction_latency_seconds")
        print("  5. prediction_confidence_score")
        print("  6. active_requests")
        print("  7. model_accuracy")
        print("  8. system_cpu_usage_percent")
        print("  9. system_memory_usage_mb")
        print(" 10. system_disk_usage_percent")
        print(" 11. prediction_rate_per_minute")
        print(" 12. spam_detection_ratio")
        print(" 13. model_health_status")
        print(" 14. model_feature_count")
        print(" 15. model_training_samples")
        print(" 16. model_uptime_seconds")
        print("\n" + "="*70 + "\n")
        
        # Initialize metrics collector
        collector = MetricsCollector(api_url=args.api_url)
        
        # Start simulation based on mode
        if args.mode == 'api':
            print(f"Mode: API-based simulation")
            print(f"API Endpoint: {args.api_url}\n")
            simulate_predictions_with_api(collector)
        else:
            print(f"Mode: Offline simulation (no API calls)\n")
            simulate_predictions_offline(collector)
        
    except KeyboardInterrupt:
        print("\n\n" + "="*70)
        print("Shutting down exporter...")
        print(f"Total predictions made: {collector.total_predictions}")
        print(f"Spam: {collector.spam_count}, Ham: {collector.ham_count}")
        print(f"Errors: {collector.total_errors}")
        print("="*70)
    except Exception as e:
        print(f"\n✗ Error starting server: {e}")
        print("\nTroubleshooting:")
        print(f"  1. Check if port {args.port} is already in use")
        print(f"  2. Try: netstat -ano | findstr :{args.port}")
        print("  3. Kill the process or use a different port with --port")