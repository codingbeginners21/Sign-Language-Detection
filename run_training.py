"""
Complete workflow script to process images and train model for numbers 1, 2, 3
"""
import os
import sys
from function import actions, DATA_PATH, no_sequences, sequence_length

def check_and_process_images():
    """Check if images exist and process them"""
    print("=" * 60)
    print("STEP 1: Checking for images...")
    print("=" * 60)
    
    all_images_exist = True
    for action in actions:
        image_dir = os.path.join('Image', action)
        if not os.path.exists(image_dir):
            print(f"[X] Image directory missing: {image_dir}")
            all_images_exist = False
            continue
        
        images = [f for f in os.listdir(image_dir) if f.endswith('.png')]
        image_numbers = [int(f.replace('.png', '')) for f in images if f.replace('.png', '').isdigit()]
        image_numbers.sort()
        
        print(f"[{action}] Found {len(images)} images")
        
        # Check if we have enough images (at least no_sequences)
        if len(image_numbers) < no_sequences:
            print(f"    Warning: Need at least {no_sequences} images, found {len(image_numbers)}")
            all_images_exist = False
        else:
            print(f"    OK: Have {len(image_numbers)} images (need {no_sequences})")
    
    if not all_images_exist:
        print("\n" + "=" * 60)
        print("IMAGES NEEDED!")
        print("=" * 60)
        print("Please collect images first:")
        print("  python collect_numbers.py")
        print("\nPress '1', '2', or '3' keys to capture images")
        print("Collect at least 30 images (0.png to 29.png) for each number")
        return False
    
    print("\n[OK] All images found!")
    return True

def process_images():
    """Process images to extract keypoints"""
    print("\n" + "=" * 60)
    print("STEP 2: Processing images to extract keypoints...")
    print("=" * 60)
    
    try:
        import subprocess
        result = subprocess.run([sys.executable, 'data.py'], 
                              capture_output=False, 
                              text=True)
        if result.returncode == 0:
            print("\n[OK] Image processing completed!")
            return True
        else:
            print(f"\n[ERROR] Failed to process images (exit code: {result.returncode})")
            return False
    except Exception as e:
        print(f"\n[ERROR] Failed to process images: {e}")
        import traceback
        traceback.print_exc()
        return False

def train_model():
    """Train the model"""
    print("\n" + "=" * 60)
    print("STEP 3: Training the model...")
    print("=" * 60)
    
    try:
        import subprocess
        result = subprocess.run([sys.executable, 'trainmodel.py'], 
                              capture_output=False, 
                              text=True)
        if result.returncode == 0:
            print("\n[OK] Model training completed!")
            print("Model saved to: model.json and model.h5")
            return True
        else:
            print(f"\n[ERROR] Failed to train model (exit code: {result.returncode})")
            return False
    except Exception as e:
        print(f"\n[ERROR] Failed to train model: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("TRAINING WORKFLOW FOR NUMBERS 1, 2, 3")
    print("=" * 60)
    print(f"Actions: {actions}")
    print(f"Sequences per action: {no_sequences}")
    print(f"Frames per sequence: {sequence_length}")
    print()
    
    # Step 1: Check images
    if not check_and_process_images():
        sys.exit(1)
    
    # Step 2: Process images
    if not process_images():
        print("\nCannot proceed to training without processed data.")
        sys.exit(1)
    
    # Step 3: Train model
    if not train_model():
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("SUCCESS! Training completed.")
    print("=" * 60)
    print("You can now run the app with: python app.py")

