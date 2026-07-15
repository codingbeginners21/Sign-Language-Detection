"""
Script to train the model for numbers 1, 2, 3
This script checks if data exists and guides through the process
"""
import os
from function import actions, DATA_PATH, no_sequences, sequence_length

def check_data_exists():
    """Check if processed data exists for all actions"""
    missing_data = []
    for action in actions:
        action_path = os.path.join(DATA_PATH, action)
        if not os.path.exists(action_path):
            missing_data.append(action)
            continue
        
        # Check if we have enough sequences
        sequences_found = 0
        for seq in range(no_sequences):
            seq_path = os.path.join(action_path, str(seq))
            if os.path.exists(seq_path):
                # Check if sequence has enough frames
                frames = [f for f in os.listdir(seq_path) if f.endswith('.npy')]
                if len(frames) >= sequence_length:
                    sequences_found += 1
        
        if sequences_found < no_sequences:
            missing_data.append(f"{action} (only {sequences_found}/{no_sequences} sequences)")
    
    return missing_data

def check_images_exist():
    """Check if images exist for all actions"""
    missing_images = []
    for action in actions:
        image_path = os.path.join('Image', action)
        if not os.path.exists(image_path):
            missing_images.append(action)
            continue
        
        images = [f for f in os.listdir(image_path) if f.endswith('.png')]
        if len(images) < no_sequences:
            missing_images.append(f"{action} (only {len(images)}/{no_sequences} images)")
    
    return missing_images

if __name__ == "__main__":
    print("=" * 60)
    print("Training Model for Numbers 1, 2, 3")
    print("=" * 60)
    print(f"Actions to train: {actions}")
    print(f"Sequences per action: {no_sequences}")
    print(f"Frames per sequence: {sequence_length}")
    print()
    
    # Check for processed data
    print("Checking for processed data...")
    missing_data = check_data_exists()
    
    if missing_data:
        print(f"[X] Missing processed data for: {missing_data}")
        print()
        
        # Check for images
        print("Checking for images...")
        missing_images = check_images_exist()
        
        if missing_images:
            print(f"[X] Missing images for: {missing_images}")
            print()
            print("=" * 60)
            print("SETUP REQUIRED:")
            print("=" * 60)
            print("1. Collect images using: python collect_numbers.py")
            print("   - Press '1', '2', or '3' keys to capture images")
            print("   - Collect at least 30 images for each number")
            print("   - Press 'q' to quit")
            print()
            print("2. Process images using: python data.py")
            print("   - This will extract keypoints from images")
            print()
            print("3. Train model using: python trainmodel.py")
            print("=" * 60)
        else:
            print("[OK] Images found for all numbers!")
            print()
            print("Processing images to extract keypoints...")
            print("Run: python data.py")
            print()
            print("Then train with: python trainmodel.py")
    else:
        print("[OK] Processed data found for all numbers!")
        print()
        print("Starting training...")
        print("=" * 60)
        # Import and run training
        from trainmodel import *
        print("Training completed!")

