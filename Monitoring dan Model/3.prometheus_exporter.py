"""
Prometheus Exporter for Spam Email Detection Model
Exports custom metrics for monitoring model performance
"""

from prometheus_client import start_http_server, Counter, Histogram, Gauge, Info
import time
import random
import psutil
import os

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


class MetricsCollector:
    """Collect and update metrics"""
    
    def __init__(self):
        self.start_time = time.time()
        self.spam_count = 0
        self.ham_count = 0
        self.total_predictions = 0
        self.total_errors = 0
        
        # Initialize model metrics
        model_accuracy.set(0.96)  # Set from training results
        feature_count.set(3000)
        training_samples.set(4000)
        model_health.set(1)
    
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
        # Simple moving average over last minute
        uptime = time.time() - self.start_time
        if uptime >= 60:
            rate = (self.total_predictions / uptime) * 60
        else:
            rate = self.total_predictions
        prediction_rate.set(rate)
    
    def check_model_health(self):
        """Check model health status"""
        # Simple health check based on error rate
        total = self.total_predictions
        if total > 100:
            error_rate = self.total_errors / total if total > 0 else 0
            if error_rate > 0.1:  # More than 10% errors
                model_health.set(0)
            else:
                model_health.set(1)
        else:
            model_health.set(1)  # Healthy by default


def simulate_predictions(collector):
    """Simulate model predictions for demo purposes"""
    print("Starting prediction simulation...")
    print("Generating metrics... (Press Ctrl+C to stop)")
    
    iteration = 0
    while True:
        try:
            iteration += 1
            
            # Simulate a prediction
            prediction_type = random.choice(['spam', 'spam', 'ham'])  # 66% spam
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
            
            # Update metrics every iteration
            collector.update_system_metrics()
            collector.update_prediction_rate()
            collector.check_model_health()
            
            # Print status every 10 iterations
            if iteration % 10 == 0:
                print(f"Iteration {iteration}: Total predictions={collector.total_predictions}, "
                      f"Spam={collector.spam_count}, Ham={collector.ham_count}, "
                      f"Errors={collector.total_errors}")
            
            # Wait before next prediction
            time.sleep(random.uniform(0.5, 2.0))
            
        except Exception as e:
            print(f"Error in simulation loop: {e}")
            time.sleep(1)


if __name__ == '__main__':
    # Start Prometheus metrics server on port 8000
    print("="*70)
    print("Prometheus Exporter for Spam Email Detection")
    print("="*70)
    print("\nStarting Prometheus exporter on port 8000...")
    
    try:
        start_http_server(8000)
        print("✓ Metrics server started successfully!")
        print("\nMetrics available at: http://localhost:8000/metrics")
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
        print("\n" + "="*70)
        
        # Initialize metrics collector
        collector = MetricsCollector()
        
        # Start simulating predictions
        simulate_predictions(collector)
        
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
        print("  1. Check if port 8000 is already in use")
        print("  2. Try: netstat -ano | findstr :8000")
        print("  3. Kill the process or use a different port")