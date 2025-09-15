import cv2
import json
import numpy as np
import os

class ZoneEditor:
    def __init__(self, config_path='config.json', video_path=None):

        self.config_path = config_path
        self.zones = []
        self.current_zone = []
        self.drawing = False
        self.zone_type = 'restricted'
        self.zone_counter = 1
        
        # Load existing zones if config exists
        try:
            video_name = os.path.basename(video_path) if video_path else "default"
            self.video_name = video_name
            print(f"🎯 Loaded zones for video: '{self.video_name}'")


            with open(config_path, 'r') as f:
                config = json.load(f)
                all_zones = config.get("video_zones", {})

                # ✅ Load only zones for current video
                self.zones = all_zones.get(self.video_name, [])

                if self.zones:
                    self.zone_counter = max([int(z['id'].split('_')[1]) for z in self.zones]) + 1

        except FileNotFoundError:
            print(f"No existing config found at {config_path}, starting fresh")

        except Exception as e:
            print(f"Error loading config: {e}")

    
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.current_zone.append([x, y])
            self.drawing = True
            print(f"Added point: ({x}, {y})")
        elif event == cv2.EVENT_RBUTTONDOWN and self.current_zone:
            # Right click to finish current zone
            if len(self.current_zone) >= 3:
                zone_name = f"{self.zone_type.title()} Zone {self.zone_counter}"
                new_zone = {
                    "id": f"zone_{self.zone_counter}",
                    "name": zone_name,
                    "type": self.zone_type,
                    "points": self.current_zone.copy()
                }
                self.zones.append(new_zone)
                self.zone_counter += 1
                print(f"Zone '{zone_name}' created with {len(self.current_zone)} points")
            else:
                print("Zone needs at least 3 points")
            self.current_zone = []
            self.drawing = False
    
    def draw_zones(self, frame):
        # Draw existing zones
        for zone in self.zones:
            points = np.array(zone['points'], np.int32)
            color = (0, 0, 255) if zone['type'] == 'restricted' else (0, 255, 0)
            cv2.polylines(frame, [points], True, color, 2)
            
            # Create overlay for semi-transparent fill
            overlay = frame.copy()
            cv2.fillPoly(overlay, [points], color)
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
            
            # Draw zone label
            cv2.putText(frame, zone['name'], 
                       tuple(points[0]), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, color, 2)
        
        # Draw current zone being created
        if self.current_zone:
            for i, point in enumerate(self.current_zone):
                cv2.circle(frame, tuple(point), 5, (255, 255, 0), -1)
                if i > 0:
                    cv2.line(frame, tuple(self.current_zone[i-1]), tuple(point), (255, 255, 0), 2)
            
            # Close the polygon if we have enough points
            if len(self.current_zone) > 2:
                cv2.line(frame, tuple(self.current_zone[-1]), tuple(self.current_zone[0]), (255, 255, 0), 1)

    def test_video_source(self, source):
        """Test if video source is accessible"""
        print(f"🔍 Testing video source: {source}")
        
        if isinstance(source, str):
            print(f"📂 File path: {source}")
            print(f"📁 Exists: {os.path.exists(source)}")
            print(f"📄 Absolute path: {os.path.abspath(source)}")
            print(f"📊 File size: {os.path.getsize(source) if os.path.exists(source) else 'N/A'} bytes")
        
        # Try different backends
        backends = [cv2.CAP_ANY, cv2.CAP_FFMPEG, cv2.CAP_DSHOW, cv2.CAP_V4L2]
        backend_names = ['CAP_ANY', 'CAP_FFMPEG', 'CAP_DSHOW', 'CAP_V4L2']
        
        for backend, name in zip(backends, backend_names):
            try:
                print(f"🧪 Trying backend: {name}")
                cap = cv2.VideoCapture(source, backend)
                if cap.isOpened():
                    ret, frame = cap.read()
                    if ret:
                        height, width = frame.shape[:2]
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        print(f"✅ Success with {name}!")
                        print(f"📹 Resolution: {width}x{height}")
                        print(f"🎬 FPS: {fps}")
                        cap.release()
                        return backend
                    else:
                        print(f"❌ {name}: Could not read frame")
                else:
                    print(f"❌ {name}: Could not open")
                cap.release()
            except Exception as e:
                print(f"❌ {name}: Exception - {e}")
        
        return None
           
    def edit_zones(self, source=0):
        # Convert string numbers to int for camera
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        
        # Test video source first
        working_backend = self.test_video_source(source)
        if working_backend is None:
            print("❌ No working backend found for this video source")
            return
        
        print(f"🎯 Using backend: {working_backend}")
        cap = cv2.VideoCapture(source, working_backend)
        
        if not cap.isOpened():
            print(f"❌ Error: Could not open video source {source}")
            return
        
        # Set buffer size to reduce latency for webcam
        if isinstance(source, int):
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        cv2.namedWindow("Zone Editor", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback('Zone Editor', self.mouse_callback)
        
        print("\n🎮 Zone Editor Controls:")
        print("- Left click: Add point to current zone")
        print("- Right click: Finish current zone (min 3 points)")
        print("- 'r': Switch to restricted zone mode (red)")
        print("- 's': Switch to safe zone mode (green)")
        print("- 'u': Undo last zone")
        print("- 'c': Clear all zones")
        print("- 'q': Save and quit")
        print("- 'ESC': Quit without saving")
        print("- SPACE: Pause/Resume (for video files)")
        
        paused = False
        frame_count = 0
        
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("End of video or read error")
                    if isinstance(source, str):  # Video file
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Loop video
                        continue
                    else:
                        break
                frame_count += 1
            
            # Draw zones on current frame
            display_frame = frame.copy()
            self.draw_zones(display_frame)
            
            # Draw instructions
            instructions = [
                f"Mode: {self.zone_type.title()} Zone",
                f"Current points: {len(self.current_zone)}",
                f"Total zones: {len(self.zones)}",
                "Left click: add point | Right click: finish zone",
                "Press 'h' for help"
            ]
            
            for i, instruction in enumerate(instructions):
                cv2.putText(display_frame, instruction, (10, 30 + i * 25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Zone Editor', display_frame)
            
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                self.save_zones()
                break
            elif key == 27:  # ESC
                print("Exiting without saving")
                break
            elif key == ord('r'):
                self.zone_type = 'restricted'
                print("🔴 Switched to restricted zone mode")
            elif key == ord('s'):
                self.zone_type = 'safe'
                print("🟢 Switched to safe zone mode")
            elif key == ord('u') and self.zones:
                removed_zone = self.zones.pop()
                print(f"🗑️ Removed zone: {removed_zone['name']}")
            elif key == ord('c'):
                self.zones = []
                self.current_zone = []
                self.zone_counter = 1
                print("🧹 Cleared all zones")
            elif key == ord(' '):  # Space to pause/resume
                paused = not paused
                print(f"⏸️ {'Paused' if paused else 'Resumed'}")
            elif key == ord('h'):
                print("\n🎮 Help - Zone Editor Controls:")
                print("- Left click: Add point to current zone")
                print("- Right click: Finish current zone (min 3 points)")
                print("- 'r': Switch to restricted zone mode (red)")
                print("- 's': Switch to safe zone mode (green)")
                print("- 'u': Undo last zone")
                print("- 'c': Clear all zones")
                print("- 'q': Save and quit")
                print("- 'ESC': Quit without saving")
                print("- SPACE: Pause/Resume (for video files)")
        
        cap.release()
        cv2.destroyAllWindows()
    
    def save_zones(self):
        try:
            # Load existing config if it exists
            if os.path.exists(self.config_path):
                with open(self.config_path, 'r') as f:
                    config = json.load(f)
            else:
                config = {}

            # Update anomaly parameters only if not already present
            config.setdefault("confidence_threshold", 0.5)
            config.setdefault("anomaly_threshold", 5)
            config.setdefault("min_violations_for_anomaly", 3)
            config.setdefault("anomaly_frequency_threshold", 0.5)

            # Ensure 'video_zones' structure exists
            if "video_zones" not in config:
                config["video_zones"] = {}

            # ✅ Save only current video's zones
            config["video_zones"][self.video_name] = self.zones

            # Write updated config to file
            with open(self.config_path, 'w') as f:
                json.dump(config, f, indent=2)

            print(f"💾 Saved {len(self.zones)} zones for '{self.video_name}' to {self.config_path}")

        except Exception as e:
            print(f"❌ Error saving config: {e}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Zone Editor for Anomaly Detection')
    parser.add_argument('--source', type=str, default='0', 
                       help='Video source (camera index like 0,1,2 or video file path)')
    parser.add_argument('--config', type=str, default='config.json',
                       help='Configuration file path')
    
    args = parser.parse_args()
    
    print("🚀 Starting Zone Editor...")
    editor = ZoneEditor(args.config, video_path=args.source)
    editor.edit_zones(args.source)
