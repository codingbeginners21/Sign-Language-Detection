import os
import cv2
import time

# Start video capture from the default camera (0 represents the first camera device)
cap = cv2.VideoCapture(0)

# Directory where images for each number are saved
directory = 'Image/'

# Numbers to collect data for
numbers = ['1', '2', '3']
TARGET_PER_CLASS = 30  # Number of images to collect for each number
MAX_DURATION_SEC = 300  # Safety timeout to stop after N seconds

# Ensure all number folders exist
for num in numbers:
    os.makedirs(os.path.join(directory, num), exist_ok=True)

start_time = time.time()

try:
    # Continuously capture frames from the webcam
    while True:
        ok, frame = cap.read()  # Read a frame from the video capture object
        if not ok or frame is None:
            break  # Exit if camera read fails (camera unplugged or closed)

        # Dictionary to count number of images per number
        count = {num: len(os.listdir(os.path.join(directory, num))) for num in numbers}

        # Display current counts on the frame
        y_offset = 30
        for num in numbers:
            cv2.putText(frame, f"{num}: {count[num]}/{TARGET_PER_CLASS}", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y_offset += 30

        # Auto-close when we have enough samples for every number
        if all(count[num] >= TARGET_PER_CLASS for num in numbers):
            print("Target reached for all numbers!")
            break

        # Auto-close on timeout
        if (time.time() - start_time) >= MAX_DURATION_SEC:
            print("Timeout reached!")
            break

        # Draw a white rectangle on the frame to mark the Region of Interest (ROI)
        cv2.rectangle(frame, (0, 40), (300, 400), (255, 255, 255), 2)

        # Display the main capture window and the ROI window
        cv2.imshow("Collect Data for Numbers 1, 2, 3", frame)
        cv2.imshow("ROI", frame[40:400, 0:300])

        # Allow closing by clicking the window X button
        data_visible = cv2.getWindowProperty("Collect Data for Numbers 1, 2, 3", cv2.WND_PROP_VISIBLE) > 0 if cv2.getWindowProperty("Collect Data for Numbers 1, 2, 3", cv2.WND_PROP_VISIBLE) != -1 else True
        roi_visible = cv2.getWindowProperty("ROI", cv2.WND_PROP_VISIBLE) > 0 if cv2.getWindowProperty("ROI", cv2.WND_PROP_VISIBLE) != -1 else True
        if not data_visible or not roi_visible:
            break

        # Crop the frame to show only the ROI area
        frame_crop = frame[40:400, 0:300]

        # Check for key press to save the frame to corresponding number folders
        interrupt = cv2.waitKey(10)
        # Press 'q' or Esc to quit cleanly
        if (interrupt & 0xFF) == ord('q') or interrupt == 27:
            break
        # If 1, 2, or 3 key is pressed, save under corresponding directory
        key = interrupt & 0xFF
        if key == ord('1'):
            idx = count['1']
            cv2.imwrite(os.path.join(directory, '1', f'{idx}.png'), frame_crop)
            print(f"Saved image {idx} for number 1")
        elif key == ord('2'):
            idx = count['2']
            cv2.imwrite(os.path.join(directory, '2', f'{idx}.png'), frame_crop)
            print(f"Saved image {idx} for number 2")
        elif key == ord('3'):
            idx = count['3']
            cv2.imwrite(os.path.join(directory, '3', f'{idx}.png'), frame_crop)
            print(f"Saved image {idx} for number 3")

finally:
    # Release the video capture object and close all OpenCV windows
    try:
        cap.release()
    except Exception:
        pass
    cv2.destroyAllWindows()
    print("Data collection completed!")
