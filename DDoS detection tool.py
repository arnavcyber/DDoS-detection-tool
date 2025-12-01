import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from collections import defaultdict, deque
from datetime import datetime, timedelta
import time
import json
import pickle
import os
from pathlib import Path

class DDoSDetector:
    """
    AI-powered DDoS Detection System
    Uses machine learning to detect anomalous traffic patterns
    """
    
    def __init__(self, window_size=100, contamination=0.1, save_dir='ddos_data'):
        """
        Initialize the DDoS detector
        
        Args:
            window_size: Number of recent packets to analyze
            contamination: Expected proportion of anomalies (0.1 = 10%)
            save_dir: Directory for saving models and logs
        """
        self.window_size = window_size
        self.contamination = contamination
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        # Initialize ML model (Isolation Forest for anomaly detection)
        self.model = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100
        )
        
        # Traffic statistics
        self.packet_buffer = deque(maxlen=window_size)
        self.ip_counter = defaultdict(int)
        self.port_counter = defaultdict(int)
        self.protocol_counter = defaultdict(int)
        
        # Feature scaler
        self.scaler = StandardScaler()
        
        # Detection thresholds
        self.is_trained = False
        self.alert_threshold = -0.5  # Anomaly score threshold
        
        # Logging
        self.detection_log = []
        self.packet_log = []
        
    def extract_features(self, packets):
        """
        Extract features from network packets for ML analysis
        
        Returns feature vector: [packets_per_sec, unique_ips, 
                                 avg_packet_size, port_entropy, 
                                 protocol_diversity, ip_concentration]
        """
        if not packets:
            return np.zeros(6)
        
        # Calculate time-based features
        timestamps = [p['timestamp'] for p in packets]
        time_span = max(timestamps) - min(timestamps) if len(timestamps) > 1 else 1
        packets_per_sec = len(packets) / max(time_span, 1)
        
        # IP-based features
        ips = [p['src_ip'] for p in packets]
        unique_ips = len(set(ips))
        ip_counts = pd.Series(ips).value_counts()
        ip_concentration = ip_counts.max() / len(packets) if len(packets) > 0 else 0
        
        # Packet size features
        sizes = [p['size'] for p in packets]
        avg_packet_size = np.mean(sizes) if sizes else 0
        
        # Port diversity (entropy)
        ports = [p['dst_port'] for p in packets]
        port_probs = pd.Series(ports).value_counts(normalize=True)
        port_entropy = -sum(port_probs * np.log2(port_probs + 1e-10))
        
        # Protocol diversity
        protocols = [p['protocol'] for p in packets]
        protocol_diversity = len(set(protocols))
        
        return np.array([
            packets_per_sec,
            unique_ips,
            avg_packet_size,
            port_entropy,
            protocol_diversity,
            ip_concentration
        ])
    
    def train(self, normal_traffic_data):
        """
        Train the model on normal traffic patterns
        
        Args:
            normal_traffic_data: List of packet dictionaries representing normal traffic
        """
        print("Training DDoS detection model on normal traffic...")
        
        # Extract features from normal traffic
        features = []
        for i in range(0, len(normal_traffic_data), self.window_size):
            window = normal_traffic_data[i:i+self.window_size]
            if len(window) >= 10:  # Minimum window size
                feature_vector = self.extract_features(window)
                features.append(feature_vector)
        
        if not features:
            raise ValueError("Insufficient training data")
        
        features = np.array(features)
        
        # Fit scaler and model
        self.scaler.fit(features)
        scaled_features = self.scaler.transform(features)
        self.model.fit(scaled_features)
        
        self.is_trained = True
        print(f"Model trained on {len(features)} windows of traffic")
    
    def analyze_packet(self, packet):
        """
        Analyze a single packet and update statistics
        
        Args:
            packet: Dictionary with keys: timestamp, src_ip, dst_ip, 
                   dst_port, protocol, size
        """
        self.packet_buffer.append(packet)
        
        # Update statistics
        self.ip_counter[packet['src_ip']] += 1
        self.port_counter[packet['dst_port']] += 1
        self.protocol_counter[packet['protocol']] += 1
        
        # Log packet (optional, for detailed analysis)
        if len(self.packet_log) < 10000:  # Limit log size
            self.packet_log.append(packet)
    
    def detect(self):
        """
        Detect if current traffic pattern indicates a DDoS attack
        
        Returns:
            dict: Detection results with threat level and details
        """
        if not self.is_trained:
            return {
                'is_attack': False,
                'error': 'Model not trained yet'
            }
        
        if len(self.packet_buffer) < 10:
            return {
                'is_attack': False,
                'confidence': 0,
                'reason': 'Insufficient data'
            }
        
        # Extract features from current window
        current_features = self.extract_features(list(self.packet_buffer))
        current_features = current_features.reshape(1, -1)
        
        # Scale and predict
        scaled_features = self.scaler.transform(current_features)
        anomaly_score = self.model.score_samples(scaled_features)[0]
        is_anomaly = self.model.predict(scaled_features)[0] == -1
        
        # Analyze traffic patterns
        top_ip = max(self.ip_counter.items(), key=lambda x: x[1])
        top_port = max(self.port_counter.items(), key=lambda x: x[1])
        
        # Calculate metrics
        packets_per_sec = current_features[0][0]
        unique_ips = current_features[0][1]
        ip_concentration = current_features[0][5]
        
        # Determine threat level
        threat_level = 'NONE'
        if is_anomaly:
            if anomaly_score < -0.8 or ip_concentration > 0.7:
                threat_level = 'CRITICAL'
            elif anomaly_score < -0.5 or ip_concentration > 0.5:
                threat_level = 'HIGH'
            else:
                threat_level = 'MEDIUM'
        
        result = {
            'is_attack': is_anomaly,
            'threat_level': threat_level,
            'anomaly_score': float(anomaly_score),
            'confidence': float(abs(anomaly_score)),
            'timestamp': datetime.now().isoformat(),
            'metrics': {
                'packets_per_second': float(packets_per_sec),
                'unique_source_ips': int(unique_ips),
                'ip_concentration': float(ip_concentration),
                'top_source_ip': top_ip[0],
                'top_source_ip_count': top_ip[1],
                'top_target_port': top_port[0],
                'top_target_port_count': top_port[1]
            }
        }
        
        # Log detection result
        if is_anomaly:
            self.detection_log.append(result)
        
        return result
    
    def get_statistics(self):
        """Get current traffic statistics"""
        return {
            'total_packets': len(self.packet_buffer),
            'unique_ips': len(self.ip_counter),
            'unique_ports': len(self.port_counter),
            'protocols': dict(self.protocol_counter)
        }
    
    def save_model(self, filename=None):
        """
        Save the trained model and scaler to disk
        
        Args:
            filename: Optional custom filename (without extension)
        """
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"ddos_model_{timestamp}"
        
        model_path = self.save_dir / f"{filename}.pkl"
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'window_size': self.window_size,
            'contamination': self.contamination,
            'alert_threshold': self.alert_threshold,
            'trained_at': datetime.now().isoformat()
        }
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Model saved to: {model_path}")
        return str(model_path)
    
    def load_model(self, filename):
        """
        Load a trained model from disk
        
        Args:
            filename: Path to the model file
        """
        model_path = Path(filename)
        
        if not model_path.exists():
            # Try in save_dir
            model_path = self.save_dir / filename
            if not model_path.exists():
                raise FileNotFoundError(f"Model file not found: {filename}")
        
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.window_size = model_data['window_size']
        self.contamination = model_data['contamination']
        self.alert_threshold = model_data['alert_threshold']
        self.is_trained = True
        
        print(f"Model loaded from: {model_path}")
        print(f"Model trained at: {model_data['trained_at']}")
    
    def save_detection_log(self, filename=None):
        """
        Save detection log to JSON file
        
        Args:
            filename: Optional custom filename
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"detection_log_{timestamp}.json"
        
        log_path = self.save_dir / filename
        
        with open(log_path, 'w') as f:
            json.dump(self.detection_log, f, indent=2)
        
        print(f"Detection log saved to: {log_path}")
        print(f"Total detections logged: {len(self.detection_log)}")
        return str(log_path)
    
    def save_packet_log(self, filename=None):
        """
        Save packet log to JSON file
        
        Args:
            filename: Optional custom filename
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"packet_log_{timestamp}.json"
        
        log_path = self.save_dir / filename
        
        with open(log_path, 'w') as f:
            json.dump(self.packet_log, f, indent=2)
        
        print(f"Packet log saved to: {log_path}")
        print(f"Total packets logged: {len(self.packet_log)}")
        return str(log_path)
    
    def export_report(self, filename=None):
        """
        Export a comprehensive analysis report
        
        Args:
            filename: Optional custom filename
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"ddos_report_{timestamp}.json"
        
        report_path = self.save_dir / filename
        
        # Compile report
        report = {
            'generated_at': datetime.now().isoformat(),
            'model_info': {
                'is_trained': self.is_trained,
                'window_size': self.window_size,
                'contamination': self.contamination,
                'alert_threshold': self.alert_threshold
            },
            'statistics': self.get_statistics(),
            'total_detections': len(self.detection_log),
            'detections_by_threat_level': self._count_by_threat_level(),
            'top_attack_sources': self._get_top_sources(10),
            'top_targeted_ports': self._get_top_ports(10),
            'recent_detections': self.detection_log[-10:] if self.detection_log else []
        }
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"Report exported to: {report_path}")
        return str(report_path)
    
    def _count_by_threat_level(self):
        """Count detections by threat level"""
        counts = {'CRITICAL': 0, 'HIGH': 0, 'MEDIUM': 0, 'NONE': 0}
        for detection in self.detection_log:
            level = detection.get('threat_level', 'NONE')
            counts[level] = counts.get(level, 0) + 1
        return counts
    
    def _get_top_sources(self, n=10):
        """Get top N attack source IPs"""
        return sorted(self.ip_counter.items(), key=lambda x: x[1], reverse=True)[:n]
    
    def _get_top_ports(self, n=10):
        """Get top N targeted ports"""
        return sorted(self.port_counter.items(), key=lambda x: x[1], reverse=True)[:n]
    
    def clear_logs(self):
        """Clear detection and packet logs"""
        self.detection_log.clear()
        self.packet_log.clear()
        print("Logs cleared")


# Example usage and simulation
def simulate_traffic(attack_type='normal', duration=100):
    """
    Simulate network traffic for testing
    
    Args:
        attack_type: 'normal', 'syn_flood', 'udp_flood', or 'http_flood'
        duration: Number of packets to generate
    """
    packets = []
    start_time = time.time()
    
    for i in range(duration):
        if attack_type == 'normal':
            # Normal traffic: diverse IPs, ports, moderate rate
            packet = {
                'timestamp': start_time + i * 0.1,
                'src_ip': f'192.168.1.{np.random.randint(1, 255)}',
                'dst_ip': '10.0.0.1',
                'dst_port': np.random.choice([80, 443, 22, 8080]),
                'protocol': np.random.choice(['TCP', 'UDP', 'ICMP']),
                'size': np.random.randint(64, 1500)
            }
        elif attack_type == 'syn_flood':
            # SYN flood: many IPs, same port, high rate
            packet = {
                'timestamp': start_time + i * 0.01,  # High rate
                'src_ip': f'192.168.{np.random.randint(1, 255)}.{np.random.randint(1, 255)}',
                'dst_ip': '10.0.0.1',
                'dst_port': 80,  # Target port
                'protocol': 'TCP',
                'size': 64  # Small SYN packets
            }
        elif attack_type == 'udp_flood':
            # UDP flood: same source, random ports
            packet = {
                'timestamp': start_time + i * 0.005,
                'src_ip': '203.0.113.42',  # Single attacker
                'dst_ip': '10.0.0.1',
                'dst_port': np.random.randint(1, 65535),
                'protocol': 'UDP',
                'size': np.random.randint(1024, 1500)
            }
        
        packets.append(packet)
    
    return packets


# Demo
if __name__ == '__main__':
    print("=" * 60)
    print("AI-Powered DDoS Detection System with Save/Load")
    print("=" * 60)
    
    # Initialize detector
    detector = DDoSDetector(window_size=50, contamination=0.15)
    
    # Generate and train on normal traffic
    print("\n[1] Generating normal traffic for training...")
    normal_traffic = simulate_traffic('normal', duration=500)
    detector.train(normal_traffic)
    
    # Save the trained model
    print("\n[2] Saving trained model...")
    model_path = detector.save_model("my_ddos_model")
    
    # Test on normal traffic
    print("\n[3] Testing on normal traffic...")
    test_normal = simulate_traffic('normal', duration=100)
    for packet in test_normal:
        detector.analyze_packet(packet)
    
    result = detector.detect()
    print(f"   Attack Detected: {result['is_attack']}")
    print(f"   Threat Level: {result['threat_level']}")
    print(f"   Anomaly Score: {result['anomaly_score']:.3f}")
    
    # Test on SYN flood attack
    print("\n[4] Testing on SYN flood attack...")
    detector.packet_buffer.clear()
    detector.ip_counter.clear()
    detector.port_counter.clear()
    
    attack_traffic = simulate_traffic('syn_flood', duration=100)
    for packet in attack_traffic:
        detector.analyze_packet(packet)
    
    result = detector.detect()
    print(f"   Attack Detected: {result['is_attack']}")
    print(f"   Threat Level: {result['threat_level']}")
    print(f"   Anomaly Score: {result['anomaly_score']:.3f}")
    print(f"   Packets/sec: {result['metrics']['packets_per_second']:.1f}")
    print(f"   IP Concentration: {result['metrics']['ip_concentration']:.2%}")
    
    # Test on UDP flood
    print("\n[5] Testing on UDP flood attack...")
    detector.packet_buffer.clear()
    detector.ip_counter.clear()
    detector.port_counter.clear()
    
    udp_attack = simulate_traffic('udp_flood', duration=100)
    for packet in udp_attack:
        detector.analyze_packet(packet)
    
    result = detector.detect()
    print(f"   Attack Detected: {result['is_attack']}")
    print(f"   Threat Level: {result['threat_level']}")
    print(f"   Anomaly Score: {result['anomaly_score']:.3f}")
    print(f"   Top Source IP: {result['metrics']['top_source_ip']}")
    print(f"   Packets from Top IP: {result['metrics']['top_source_ip_count']}")
    
    # Save logs and reports
    print("\n[6] Saving logs and reports...")
    detector.save_detection_log()
    detector.save_packet_log()
    detector.export_report()
    
    # Demonstrate loading a saved model
    print("\n[7] Loading saved model into new detector...")
    new_detector = DDoSDetector()
    new_detector.load_model(model_path)
    
    # Test the loaded model
    print("\n[8] Testing loaded model on attack traffic...")
    test_attack = simulate_traffic('syn_flood', duration=50)
    for packet in test_attack:
        new_detector.analyze_packet(packet)
    
    result = new_detector.detect()
    print(f"   Attack Detected: {result['is_attack']}")
    print(f"   Threat Level: {result['threat_level']}")
    
    print("\n" + "=" * 60)
    print("Detection complete! All data saved to 'ddos_data/' directory")
    print("=" * 60)
    print("\nSaved files:")
    print("  - Trained model (for reuse)")
    print("  - Detection logs (attacks detected)")
    print("  - Packet logs (traffic analyzed)")
    print("  - Analysis report (comprehensive summary)")