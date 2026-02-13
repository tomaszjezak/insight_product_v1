"""
Monocular depth estimation using MiDaS model.
"""

import cv2
import numpy as np
import torch
from typing import Optional


class DepthEstimator:
    """Wrapper for MiDaS depth estimation model."""
    
    def __init__(self, model_type: str = "DPT_Large"):
        """
        Initialize the depth estimation model.
        
        Args:
            model_type: MiDaS model type. Options: "DPT_Large", "DPT_Hybrid", "MiDaS_small"
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_type = model_type
        
        # Load MiDaS model from PyTorch Hub
        print(f"Loading MiDaS {model_type} model...")
        self.model = torch.hub.load("intel-isl/MiDaS", model_type)
        self.model.to(self.device)
        self.model.eval()
        
        # Load transforms
        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        if model_type == "DPT_Large" or model_type == "DPT_Hybrid":
            self.transform = midas_transforms.dpt_transform
        else:
            self.transform = midas_transforms.small_transform
        
        print(f"Model loaded on device: {self.device}")
    
    def estimate_depth(self, image_path: str) -> np.ndarray:
        """
        Estimate depth map for an image.
        
        Args:
            image_path: Path to the input image
            
        Returns:
            Depth map as numpy array (normalized to 0-255 range for visualization)
        """
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        input_batch = self.transform(img).to(self.device)
        
        # Run inference
        with torch.no_grad():
            prediction = self.model(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=img.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        
        # Convert to numpy and normalize
        depth_map = prediction.cpu().numpy()
        
        # Normalize depth map to 0-255 range for visualization
        depth_map_normalized = cv2.normalize(
            depth_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
        )
        
        # Apply colormap for better visualization
        depth_colormap = cv2.applyColorMap(depth_map_normalized, cv2.COLORMAP_MAGMA)
        
        return depth_colormap
    
    def estimate_depth_from_array(self, image_array: np.ndarray) -> np.ndarray:
        """
        Estimate depth map from an image array (RGB format).
        
        Args:
            image_array: Input image as numpy array (RGB format)
            
        Returns:
            Depth map as numpy array (normalized to 0-255 range for visualization)
        """
        # Apply transforms
        input_batch = self.transform(image_array).to(self.device)
        
        # Run inference
        with torch.no_grad():
            prediction = self.model(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=image_array.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        
        # Convert to numpy and normalize
        depth_map = prediction.cpu().numpy()
        
        # Normalize depth map to 0-255 range for visualization
        depth_map_normalized = cv2.normalize(
            depth_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
        )
        
        # Apply colormap for better visualization
        depth_colormap = cv2.applyColorMap(depth_map_normalized, cv2.COLORMAP_MAGMA)
        
        return depth_colormap
