import cv2
import numpy as np
from ultralytics import YOLO
import json
import time
from datetime import datetime
import threading
from collections import defaultdict
import argparse
import os

def save_anomaly_result(zone_id, zone_name, severity, confidence=0.0, anomaly_score=1.0, timestamp=None):
    from datetime import datetime
    import json
    import os

    if timestamp is None:
        timestamp = datetime.now().isoformat()

    result = {
        'timestamp': timestamp,
        'zone_id': zone_id,
        'zone_name': zone_name,
        'severity': severity,
        'is_anomaly': True,
        'confidence': confidence,
        'anomaly_score': anomaly_score
    }

    if os.path.exists('anomaly_results.json'):
        with open('anomaly_results.json', 'r') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = []
    else:
        data = []

    data.append(result)
    with open('anomaly_results.json', 'w') as f:
        json.dump(data, f, indent=4)




class AnomalyZoneDetector:
    def __init__(self, model_path='yolov8n.pt', config_path='config.json',video_path=None):
        # Initialize YOLO model
        self.model = YOLO(model_path)
        
        self.active_anomalies = {}  # zone_id: True/False

        
        # Load configuration and extract zones for this specific video
        self.config_path = config_path
        self.video_path = video_path
        self.video_name = os.path.basename(video_path) if video_path else "default"

        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
        except FileNotFoundError:
            print(f"No config file at {config_path}, starting fresh")
            config = {}
        except Exception as e:
            print(f"Error loading config: {e}")
            config = {}

        self.config = config
        all_zones = config.get('video_zones', {})
        self.zones = all_zones.get(self.video_name, [])

        if self.zones:
            self.zone_counter = max([int(z['id'].split('_')[1]) for z in self.zones]) + 1
        else:
            self.zone_counter = 1
        
        # Tracking variables
        self.person_tracks = {}
        self.zone_violations = defaultdict(list)
        self.anomaly_threshold = self.config.get('anomaly_threshold', 2)  # seconds
        
        # Performance metrics
        self.fps_counter = 0
        self.start_time = time.time()
        
    def detect_persons(self, frame):
        """Detect persons in the frame using YOLOv8"""
        results = self.model(frame, classes=[0])  # Class 0 is 'person' in COCO dataset
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    
                    if confidence > self.config.get('confidence_threshold', 0.5):
                        detections.append({
                            'bbox': [int(x1), int(y1), int(x2), int(y2)],
                            'confidence': float(confidence),
                            'center': (int((x1 + x2) / 2), int((y1 + y2) / 2))
                        })
        
        return detections
    
    def check_zone_violations(self, detections, frame_time):
        """Check if any person is currently in restricted zones"""
        

        violations = []

        for detection in detections:
            person_center = detection['center']

            for zone in self.zones:
                # ✅ Only proceed if point is inside a restricted zone
                if zone['type'] == 'restricted' and self.point_in_polygon(person_center, zone['points']):
                    zone_id = zone['id']

                    # Log the time the person is detected in the zone
                    self.zone_violations[zone_id].append({
                        'entry_time': frame_time,
                        'person_center': person_center,
                        'person_bbox': detection['bbox'],
                        'confidence': detection['confidence']
                    })

                    violations.append({
                        'zone_id': zone_id,
                        'zone_name': zone['name'],
                        'person_bbox': detection['bbox'],
                        'person_center': person_center,
                        'timestamp': frame_time,
                        'confidence': detection['confidence']
                    })

        return violations



    
    def point_in_polygon(self, point, polygon_points):
        """Check if a point is inside a polygon using ray casting algorithm"""
        x, y = point
        n = len(polygon_points)
        inside = False
        
        p1x, p1y = polygon_points[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon_points[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        
        return inside
    
    def detect_anomalies(self, violations, frame_time):
        """Detect anomalies based on current zone presence durations"""
        anomalies = []

        for zone_id, people in self.zone_violations.items():
            for person in people:
                person_id = str(person['person_bbox'])  # Simulate a unique ID from bbox

                duration = frame_time - person['entry_time']
                key = (zone_id, person_id)

                if duration >= self.anomaly_threshold:
                    # Calculate anomaly_score based on duration
                    # Score increases as duration in zone extends beyond threshold
                    calculated_anomaly_score = round(min(1.0, duration / (self.anomaly_threshold * 1.5)), 2)
                    
                    # Calculate confidence score: base on person detection confidence + duration bonus
                    person_confidence_in_violation = person['confidence']
                    calculated_confidence = round(min(1.0, person_confidence_in_violation + (duration * 0.05)), 2)
                    
                    # Optionally, skip logging if confidence is too low
                    if calculated_confidence < 0.5: # Adjust this threshold if needed
                        self.active_anomalies[key] = False # Allows logging if confidence increases later
                        continue 

                    if not self.active_anomalies.get(key, False):  # First time logging this anomaly
                        zone_info = next((z for z in self.zones if z['id'] == zone_id), None)
                        anomaly = {
                            'type': 'active_violation',
                            'zone_id': zone_id,
                            'zone_name': zone_info['name'] if zone_info else 'Unknown',
                            'timestamp': frame_time,
                            'duration': duration,
                            'severity': 'high' if duration > 2 * self.anomaly_threshold else 'medium',
                            'anomaly_score': calculated_anomaly_score, # Include calculated score
                            'confidence': calculated_confidence        # Include calculated confidence
                        }
                        anomalies.append(anomaly)
                        self.active_anomalies[key] = True  # Mark as logged
                    else:
                        # Update scores for an existing, ongoing anomaly
                        for existing_anomaly in anomalies: 
                            # Simple check; ideally use a unique person ID for more robust tracking
                            if existing_anomaly.get('zone_id') == zone_id and str(person['person_bbox']) in str(existing_anomaly.get('person_bbox', '')):
                                existing_anomaly['anomaly_score'] = calculated_anomaly_score
                                existing_anomaly['confidence'] = calculated_confidence
                                existing_anomaly['duration'] = duration 
                                existing_anomaly['severity'] = 'high' if duration > 2 * self.anomaly_threshold else 'medium'
                                break
                        # Anomaly is still active, so active_anomalies[key] remains True

        return anomalies


    
    def draw_annotations(self, frame, detections, violations, anomalies):
        """Draw bounding boxes, zones, and alerts on the frame"""
        annotated_frame = frame.copy()
        
        # Draw zones
        for zone in self.zones:
            points = np.array(zone['points'], np.int32)
            if zone['type'] == 'restricted':
                color = (0, 0, 255)  # Red for restricted zones
                cv2.polylines(annotated_frame, [points], True, color, 2)
                cv2.fillPoly(annotated_frame, [points], (*color, 50))  # Semi-transparent fill
            elif zone['type'] == 'safe':
                color = (0, 255, 0)  # Green for safe zones
                cv2.polylines(annotated_frame, [points], True, color, 2)
            
            # Draw zone label
            cv2.putText(annotated_frame, zone['name'], 
                       tuple(points[0]), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, color, 2)
        
        # Draw person detections
        for detection in detections:
            bbox = detection['bbox']
            confidence = detection['confidence']
            
            # Check if this person is violating any zone
            is_violating = any(
                v['person_bbox'] == bbox for v in violations
            )
            
            color = (0, 0, 255) if is_violating else (0, 255, 0)
            
            # Draw bounding box
            cv2.rectangle(annotated_frame, 
                         (bbox[0], bbox[1]), (bbox[2], bbox[3]), 
                         color, 2)
            
            # Draw confidence score
            label = f"Person {confidence:.2f}"
            if is_violating:
                label += " VIOLATION"
            
            cv2.putText(annotated_frame, label,
                       (bbox[0], bbox[1] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                       0.5, color, 2)
        
        # Draw anomaly alerts
        if anomalies:
            alert_y = 50
            for anomaly in anomalies:
                alert_text = f"ANOMALY: {anomaly['type']} in {anomaly['zone_name']}"
                cv2.putText(annotated_frame, alert_text,
                           (10, alert_y), cv2.FONT_HERSHEY_SIMPLEX,
                           0.8, (0, 0, 255), 2)
                alert_y += 30
        
        # Draw FPS
        fps = self.fps_counter / (time.time() - self.start_time + 1e-6)
        cv2.putText(annotated_frame, f"FPS: {fps:.1f}",
                   (frame.shape[1] - 150, 30), cv2.FONT_HERSHEY_SIMPLEX,
                   0.7, (255, 255, 255), 2)
        
        return annotated_frame
    
    def process_video(self, source=0, output_path=None):
        """Process video stream or file"""
        cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            print(f"Error: Could not open video source {source}")
            return

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Setup video writer if output path is provided
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Recommended for MP4 on Windows
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            # DEBUG: Check if video writer opened successfully
            if not writer.isOpened():
                print(f"DEBUG: ERROR: VideoWriter could not be opened for {output_path}")
                writer = None # Ensure writer is None if it failed to open
            else:
                print(f"DEBUG: VideoWriter successfully opened for {output_path}")

        # IMPORTANT FIX: Clear previous anomaly logs once before processing the new video
        # This block was moved here from inside the while loop.
        with open('anomaly_results.json', 'w') as f:
            f.write('[]') 


        print(f"Processing video: {width}x{height} @ {fps} FPS")
        print("Press 'q' to quit, 's' to save current frame")

        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_time = time.time()

            # Detect persons
            detections = self.detect_persons(frame)

            # Check zone violations
            violations = self.check_zone_violations(detections, frame_time)

            # Detect anomalies
            anomalies = self.detect_anomalies(violations, frame_time)

            # Draw annotations
            annotated_frame = self.draw_annotations(frame, detections, violations, anomalies)

            # Log violations and anomalies
            if violations:
                print(f"Frame {frame_count}: {len(violations)} violations detected")
            if anomalies:
                print(f"Frame {frame_count}: {len(anomalies)} anomalies detected")
                for anomaly in anomalies:
                    print(f"   - {anomaly['type']} in {anomaly['zone_name']} (severity: {anomaly['severity']})")

                    save_anomaly_result(
                    zone_id=anomaly['zone_id'],
                    zone_name=anomaly['zone_name'],
                    severity=anomaly['severity'],
                    confidence=anomaly['confidence'],
                    anomaly_score=anomaly['anomaly_score'],
                    timestamp=datetime.fromtimestamp(anomaly['timestamp']).isoformat()
                )


            # Display frame
            cv2.imshow('Anomaly Zone Detection', annotated_frame)

            # Write frame if output is specified
            if writer:
                writer.write(annotated_frame)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                cv2.imwrite(f'frame_{frame_count}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.jpg',
                            annotated_frame)
                print(f"Frame {frame_count} saved")

            frame_count += 1
            self.fps_counter += 1

        # Cleanup
        cap.release()
        if writer:
            writer.release() # This is crucial for saving the video file!
        cv2.destroyAllWindows()

        print(f"Processed {frame_count} frames")
            

def main():
    parser = argparse.ArgumentParser(description='Anomaly Zone Detection System')
    parser.add_argument('--source', type=str, default=0, 
                       help='Video source (camera index or video file path)')
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                       help='YOLOv8 model path')
    parser.add_argument('--config', type=str, default='config.json',
                       help='Configuration file path')
    parser.add_argument('--output', type=str, default='last_processed_video.mp4', 
                        help='Output video file path (default: last_processed_video.mp4)')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = AnomalyZoneDetector(args.model, args.config, video_path=args.source)

    
    # Process video
    detector.process_video(args.source, args.output)

if __name__ == "__main__":
    main()
