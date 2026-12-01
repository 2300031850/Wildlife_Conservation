import cv2
import time
import os
from wildlife_pipeline import WildlifeInferencePipeline

def run_physical_motion_detector(sensitivity=10000, cooldown_seconds=3):
    """
    Real-time physical motion detector using OpenCV background subtraction.
    Snaps a photo automatically when real movement occurs in front of the webcam
    and passes it directly to the wildlife species detection pipeline.
    """
    print("=" * 65)
    print("      REAL-TIME PHYSICAL MOTION DETECTOR CAMERA-TRAP      ")
    print("=" * 65)
    print("[Sensor] Initializing webcam...")

    # Open default system webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[Error] Could not access physical webcam / camera device.")
        return

    # Setup directories
    output_dir = "./sample_images"
    os.makedirs(output_dir, exist_ok=True)

    # Initialize MOG2 Background Subtractor for motion segmentation
    back_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=24, detectShadows=True)
    
    # Initialize our Deep Learning Wildlife Pipeline
    pipeline = WildlifeInferencePipeline("config.yaml")

    last_trigger_time = 0
    print("[Sensor] Monitoring active. Wave your hand / hold animal in front of camera...")
    print("[Sensor] Press 'q' key in the video window to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Apply background subtraction
        fg_mask = back_sub.apply(frame)

        # Remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

        # Sum changed pixels
        motion_pixels = cv2.countNonZero(fg_mask)
        
        # Draw a visual frame indicator
        display_frame = frame.copy()
        cv2.putText(display_frame, f"Motion Pixels: {motion_pixels}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Trigger conditions
        now = time.time()
        if motion_pixels > sensitivity and (now - last_trigger_time) > cooldown_seconds:
            last_trigger_time = now
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"motion_trigger_{timestamp}.jpg"
            filepath = os.path.join(output_dir, filename)

            # Automatically snap and save photo
            cv2.imwrite(filepath, frame)
            print(f"\n[Trigger] 📸 Motion detected! Auto-captured frame saved to: {filepath}")

            # Run through Stage 1 & Stage 2 Wildlife AI pipeline
            res = pipeline.process_image(filepath)
            status = "EMPTY (Filtered)" if res["is_empty"] else f"SPECIES: {res['top_prediction']['species']} ({res['top_prediction']['confidence']*100:.1f}%)"
            print(f"[AI Results] {filename} | {status}")
            pipeline.logger.save()

            # Draw alert on preview window
            cv2.rectangle(display_frame, (10, 10), (frame.shape[1]-10, frame.shape[0]-10), (0, 0, 255), 3)
            cv2.putText(display_frame, "TRIGGER ACTIVE", (200, 240), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

        # Show live viewfinder
        cv2.imshow("Wildlife Camera-Trap Viewer", display_frame)

        # Press 'q' to quit
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[Sensor] Camera trap deactivated.")

if __name__ == "__main__":
    # Lower sensitivity number makes it more sensitive to small objects / toys
    run_physical_motion_detector(sensitivity=8000, cooldown_seconds=3.0)
