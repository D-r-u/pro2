
import numpy as np
import sys
import os
import torch

# Add local path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

from ..config import *

# Try importing Digital Twin anomaly detection modules
try:
    # Get the research directory
    research_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    dt_dir = os.path.join(research_dir, "dt-radio-environment-novel-approach")
    
    if dt_dir not in sys.path:
        sys.path.insert(0, dt_dir)
    
    from src.anomaly_detection import unsupervised_detection
    
    print(f"[SUCCESS] Imported anomaly detection modules from: {dt_dir}")
    AD_AVAILABLE = True
    
except ImportError as e:
    print(f"[WARNING] Could not import Anomaly Detection modules: {e}")
    print(f"  Attempted path: {dt_dir if 'dt_dir' in locals() else 'unknown'}")
    print("  Using mock implementations instead.")
    AD_AVAILABLE = False
    
    # Mock the unsupervised_detection module
    class unsupervised_detection:
        class UnsupervisedThresholdClassifier:
            def __init__(self, **kwargs): 
                self.percentile = kwargs.get('percentile', 0.9)
            def fit(self, X): 
                pass
            def predict(self, X): 
                return np.zeros(len(X))


class AnomalyBridge:
    """
    Bridges the Digital Twin's anomaly detection capabilities with the RL Agent.
    
    This class:
    1. Collects observations from the Digital Twin
    2. Runs anomaly detection algorithms
    3. Produces feature vectors for the GraphSAGE agent
    """
    
    def __init__(self, method=DETECTION_METHOD):
        self.method = method
        self.detector = self._init_detector(method)
        self.history = []
        self.is_trained = False
        self.is_trained = False
        self.baseline = {}  # Node -> Average RSSI
        self.alpha = 0.05   # smoothing factor
        
    def _init_detector(self, method):
        """Initialize the appropriate detection model."""
        if method == 'unsupervised_threshold':
            return unsupervised_detection.UnsupervisedThresholdClassifier(percentile=0.9, probability=True)
        elif method == 'one_class_svm':
            # Mocking other methods as classes might not be fully available in context without full setup
            try:
                from src.anomaly_detection.unsupervised_detection import OCSVMClassifier
                return OCSVMClassifier(probability=True)
            except:
                print(f"Fallback to Threshold Classifier (method {method} not found)")
                return unsupervised_detection.UnsupervisedThresholdClassifier(percentile=0.9, probability=True)
        else:
            return unsupervised_detection.UnsupervisedThresholdClassifier(percentile=0.9, probability=True)
            
    def train(self, normal_data):
        """
        Train the detector on normal (non-jammed) data.
        
        Args:
            normal_data (np.ndarray): Array of normal measurement differences/features
        """
        if len(normal_data) > 0:
            self.detector.fit(normal_data)
            self.is_trained = True
            print(f"Anomaly detector ({self.method}) trained on {len(normal_data)} samples.")
        
    def detect(self, current_obs, expected_obs):
        """
        Run detection on current observations.
        
        Args:
            current_obs (dict): Node ID -> measured RSSI
            expected_obs (dict): Node ID -> expected RSSI (from Twin)
            
        Returns:
            dict: Node ID -> Anomaly Score (0.0 to 1.0)
        """
        if not self.is_trained:
            # If not trained, simple threshold backup or return 0
            return {node: 0.0 for node in current_obs}
            
        # Calculate residuals (difference between monitored and twin)
        # Note: In the real implementation, this would be more complex spatial features
        diffs = []
        nodes = []
        for node in current_obs:
            if node in expected_obs:
                diff = abs(current_obs[node] - expected_obs[node])
                diffs.append([diff]) # 2D array for sklearn-like input
                nodes.append(node)
                
        if not diffs:
            return {}
            
        scores = self.detector.predict(np.array(diffs))
        
        # Map back to nodes
        result = {}
        for i, node in enumerate(nodes):
            result[node] = float(scores[i])
            
        return result
        
    def get_node_features(self, num_nodes, current_measurements, digital_twin):
        """
        Generate the extra feature vector for GraphSAGE.
        
        Features:
        1. Anomaly Score (from detector)
        2. Interference Level (raw diff)
        3. Reliability Metric (history based)
        """
        
        # Feedback #3: Running Baseline (Adaptive Expected Values)
        # Instead of hardcoded -50.0, use temporal average
        expected = {}
        for node in current_measurements:
            obs = current_measurements[node]
            if node not in self.baseline:
                self.baseline[node] = obs
            else:
                # Exponential moving average
                self.baseline[node] = (
                    (1 - self.alpha) * self.baseline[node] +
                    self.alpha * obs
                )
            
            expected[node] = self.baseline[node]
        
        # Detect anomalies
        anomaly_scores = self.detect(current_measurements, expected)
        
        features = torch.zeros((num_nodes, ANOMALY_FEAT_DIM), device=device)
        
        for node in range(num_nodes):
            if node in current_measurements:
                # Feature 1: Anomaly Score
                score = anomaly_scores.get(node, 0.0)
                features[node, 0] = score
                
                # Feature 2: Interference / Deviation magnitude
                # Normalize reasonably (e.g. max 50dB diff)
                dev = abs(current_measurements[node] - expected.get(node, -50))
                features[node, 1] = min(dev / 50.0, 1.0)
                
                # Feature 3: Reliability (1.0 - smoothed anomaly score)
                # Ideally track history here
                features[node, 2] = 1.0 - score
                
        # Conflict #3: Scale anomaly features to prevent them from dominating gradients
        features *= 0.2
                
        return features
