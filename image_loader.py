"""
Image loading utilities for processing images from structured directory.
Supports loading images from data/{image_type}/{business_name}/ structure.
"""

import os
from pathlib import Path
from typing import Dict, List


def load_images_from_directory(data_dir: str = "data") -> Dict[str, Dict[str, List[str]]]:
    """
    Recursively load images from the directory structure.
    
    Expected structure:
    data/
        streetview/
            business_name/
                image1.png
                image2.png
        aerial/
            business_name/
                image1.png
    
    Args:
        data_dir: Root directory containing image type subfolders
        
    Returns:
        Dictionary structure: {image_type: {business_name: [image_paths]}}
    """
    result = {}
    data_path = Path(data_dir)
    
    if not data_path.exists():
        return result
    
    # Supported image extensions
    image_extensions = {'.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG'}
    
    # Iterate through image type folders (streetview, aerial, etc.)
    for image_type_dir in data_path.iterdir():
        if not image_type_dir.is_dir():
            continue
            
        image_type = image_type_dir.name
        result[image_type] = {}
        
        # Iterate through business folders
        for business_dir in image_type_dir.iterdir():
            if not business_dir.is_dir():
                continue
                
            business_name = business_dir.name
            image_paths = []
            
            # Collect all image files in this business directory
            for image_file in business_dir.iterdir():
                if image_file.is_file() and image_file.suffix in image_extensions:
                    image_paths.append(str(image_file))
            
            if image_paths:
                result[image_type][business_name] = sorted(image_paths)
    
    return result


def get_image_count(image_dict: Dict[str, Dict[str, List[str]]]) -> int:
    """
    Get total count of images across all types and businesses.
    
    Args:
        image_dict: Dictionary returned by load_images_from_directory
        
    Returns:
        Total number of images
    """
    total = 0
    for image_type_dict in image_dict.values():
        for image_list in image_type_dict.values():
            total += len(image_list)
    return total
