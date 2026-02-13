"""
Main script for Phase 0: Image processing workflow with depth estimation.
Organizes images, loads them from directory structure, applies depth estimation,
and displays results for verification.
"""

import os
import re
import shutil
from pathlib import Path
from typing import Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np

from depth_estimator import DepthEstimator
from image_loader import load_images_from_directory, get_image_count


def extract_business_name(filename: str) -> Optional[str]:
    """
    Extract business name from filename pattern: {business}_{date}_{location}.png
    
    Args:
        filename: Image filename (e.g., 'edco_apr2018_federal.png')
        
    Returns:
        Business name (e.g., 'edco') or None if pattern doesn't match
    """
    # Remove extension
    name_without_ext = Path(filename).stem
    
    # Pattern: business_name_date_location
    # Extract the first part before the first underscore followed by date pattern
    match = re.match(r'^([a-zA-Z0-9]+)_', name_without_ext)
    if match:
        return match.group(1).lower()
    return None


def organize_images(source_dir: str = ".", data_dir: str = "data", image_type: str = "streetview"):
    """
    Organize existing images into the directory structure.
    Moves images from source_dir to data/{image_type}/{business_name}/
    
    Args:
        source_dir: Directory containing images to organize
        data_dir: Root directory for organized images
        image_type: Type of images (e.g., 'streetview', 'aerial')
    """
    source_path = Path(source_dir)
    data_path = Path(data_dir)
    
    # Create directory structure
    image_type_path = data_path / image_type
    image_type_path.mkdir(parents=True, exist_ok=True)
    
    # Supported image extensions
    image_extensions = {'.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG'}
    
    # Find and organize images
    organized_count = 0
    for image_file in source_path.iterdir():
        if not image_file.is_file():
            continue
            
        if image_file.suffix not in image_extensions:
            continue
        
        # Extract business name from filename
        business_name = extract_business_name(image_file.name)
        if business_name is None:
            print(f"Warning: Could not extract business name from {image_file.name}, skipping...")
            continue
        
        # Create business directory
        business_dir = image_type_path / business_name
        business_dir.mkdir(exist_ok=True)
        
        # Move image to business directory
        dest_path = business_dir / image_file.name
        if not dest_path.exists():
            shutil.move(str(image_file), str(dest_path))
            print(f"Moved {image_file.name} -> {dest_path}")
            organized_count += 1
        else:
            print(f"Warning: {dest_path} already exists, skipping {image_file.name}")
    
    print(f"\nOrganized {organized_count} images into {image_type_path}/")
    return organized_count


def display_results(original_image_path: str, depth_map: np.ndarray, title: str = ""):
    """
    Display original image and depth map side by side.
    
    Args:
        original_image_path: Path to the original image
        depth_map: Depth map as numpy array (BGR format from OpenCV)
        title: Optional title for the figure
    """
    # Load original image
    original = cv2.imread(original_image_path)
    if original is None:
        print(f"Error: Could not load {original_image_path}")
        return
    
    # Convert BGR to RGB for matplotlib
    original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    depth_rgb = cv2.cvtColor(depth_map, cv2.COLOR_BGR2RGB)
    
    # Create figure with side-by-side display
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # Display original image
    axes[0].imshow(original_rgb)
    axes[0].set_title("Original Image", fontsize=14)
    axes[0].axis('off')
    
    # Display depth map
    axes[1].imshow(depth_rgb)
    axes[1].set_title("Depth Map", fontsize=14)
    axes[1].axis('off')
    
    # Set overall title if provided
    if title:
        fig.suptitle(title, fontsize=16)
    
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.1)  # Small pause to ensure display updates


def main():
    """Main processing workflow."""
    print("=" * 60)
    print("Phase 0: Image Processing Workflow - Depth Estimation")
    print("=" * 60)
    
    # Step 1: Organize existing images
    print("\n[Step 1] Organizing images into directory structure...")
    organized = organize_images(source_dir=".", data_dir="data", image_type="streetview")
    
    if organized == 0:
        print("No new images to organize. Checking existing structure...")
    
    # Step 2: Load images from directory structure
    print("\n[Step 2] Loading images from directory structure...")
    image_dict = load_images_from_directory(data_dir="data")
    
    total_images = get_image_count(image_dict)
    if total_images == 0:
        print("No images found in data/ directory structure.")
        print("Please ensure images are organized in data/{image_type}/{business_name}/")
        return
    
    print(f"Found {total_images} images across {len(image_dict)} image type(s)")
    for image_type, businesses in image_dict.items():
        print(f"  {image_type}: {len(businesses)} business(es)")
        for business, images in businesses.items():
            print(f"    - {business}: {len(images)} image(s)")
    
    # Step 3: Initialize depth estimator
    print("\n[Step 3] Initializing depth estimation model...")
    depth_estimator = DepthEstimator(model_type="DPT_Large")
    
    # Step 4: Process images
    print("\n[Step 4] Processing images and generating depth maps...")
    print("-" * 60)
    
    processed_count = 0
    for image_type, businesses in image_dict.items():
        for business_name, image_paths in businesses.items():
            print(f"\nProcessing {image_type}/{business_name}...")
            
            for image_path in image_paths:
                try:
                    # Generate depth map
                    depth_map = depth_estimator.estimate_depth(image_path)
                    
                    # Display results
                    image_filename = Path(image_path).name
                    title = f"{image_type}/{business_name}/{image_filename}"
                    display_results(image_path, depth_map, title=title)
                    
                    processed_count += 1
                    print(f"  ✓ Processed: {image_filename}")
                    
                except Exception as e:
                    print(f"  ✗ Error processing {image_path}: {e}")
                    continue
    
    print("\n" + "=" * 60)
    print(f"Processing complete! Processed {processed_count}/{total_images} images.")
    print("=" * 60)
    print("\nPress Enter to close all display windows...")
    input()
    plt.close('all')


if __name__ == "__main__":
    main()
