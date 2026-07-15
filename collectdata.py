import os
import cv2
import time
import string

# Start video capture from the default camera (0 represents the first camera device)
cap = cv2.VideoCapture(0)

# Directory where images for each letter are saved
directory = 'Image/'

TARGET_PER_CLASS = 30  # Automatically stop when each class has this many images
MAX_DURATION_SEC = 180  # Safety timeout to stop after N seconds even if target not reached
start_time = time.time()

# Ensure all A-Z folders exist
for ch in string.ascii_uppercase:
    os.makedirs(os.path.join(directory, ch), exist_ok=True)

try:
    # Continuously capture frames from the webcam
    while True:
        ok, frame = cap.read()  # Read a frame from the video capture object
        if not ok or frame is None:
            break  # Exit if camera read fails (camera unplugged or closed)

        # Dictionary to count number of images per A-Z
        count = {ch.lower(): len(os.listdir(os.path.join(directory, ch))) for ch in string.ascii_uppercase}

        # Auto-close when we have enough samples for every letter A-Z
        if all(count[ch.lower()] >= TARGET_PER_CLASS for ch in string.ascii_uppercase):
            break

        # Auto-close on timeout
        if (time.time() - start_time) >= MAX_DURATION_SEC:
            break

        # Get dimensions of the captured frame
        row = frame.shape[1]
        col = frame.shape[0]

        # Draw a white rectangle on the frame to mark the Region of Interest (ROI)
        cv2.rectangle(frame, (0, 40), (300, 400), (255, 255, 255), 2)

        # Display the main capture window and the ROI window
        cv2.imshow("data", frame)
        cv2.imshow("ROI", frame[40:400, 0:300])

        # Allow closing by clicking the window X button
        data_visible = cv2.getWindowProperty("data", cv2.WND_PROP_VISIBLE) > 0 if cv2.getWindowProperty("data", cv2.WND_PROP_VISIBLE) != -1 else True
        roi_visible = cv2.getWindowProperty("ROI", cv2.WND_PROP_VISIBLE) > 0 if cv2.getWindowProperty("ROI", cv2.WND_PROP_VISIBLE) != -1 else True
        if not data_visible or not roi_visible:
            break

        # Crop the frame to show only the ROI area
        frame = frame[40:400, 0:300]

        # Check for key press to save the frame to corresponding letter folders
        interrupt = cv2.waitKey(10)
        # Press 'q' or Esc to quit cleanly
        if (interrupt & 0xFF) == ord('q') or interrupt == 27:
            break
        # If a-z key is pressed, save under corresponding uppercase directory
        key = interrupt & 0xFF
        if key in range(ord('a'), ord('z') + 1):
            letter_lower = chr(key)
            letter_upper = letter_lower.upper()
            idx = count[letter_lower]
            cv2.imwrite(os.path.join(directory, letter_upper, f'{idx}.png'), frame)

finally:
    # Release the video capture object and close all OpenCV windows
    try:
        cap.release()
    except Exception:
        pass
    cv2.destroyAllWindows()
