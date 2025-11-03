# Image Generation with CLIP and Gradient Ascent

This repository contains a Jupyter notebook (image-generation-with-clip.ipynb) that demonstrates how discriminative models like CLIP can be used for image generation. It explores inverting the discriminative process by optimizing input images to maximize similarity scores with given text prompts using gradient ascent. The notebook includes setup, implementation, examples, improvements (e.g., loss functions and augmentations), and analysis of the technique's strengths and limitations.

The notebook is designed for educational purposes, highlighting the generative capabilities hidden in pre-trained discriminative models without requiring additional training.

## Table of Contents

*   Project Overview
*   Features
*   Requirements
*   Installation
*   Usage
*   Results and Analysis
*   Contributing
*   License

## Project Overview

*   Load a pre-trained CLIP model (using OpenCLIP) to compute similarity scores between images and text.
*   Implement gradient ascent to optimize random noise into images that match text prompts (e.g., "a red sports car").
*   Discuss the core idea: Reversing the mapping from images to representations (f: I → v) to generate images from text (f⁻¹: v → I).
*   Explore enhancements like spherical distance loss, image augmentations, and multiple crops for better quality.
*   Provide examples of generated images and analyze why the method works, its limitations (e.g., mode collapse, artifacts), and potential improvements.
*   End with thought-provoking questions on the technique's mechanics and extensions.

No external datasets are used; generation starts from random noise.

## Features

*   Text-to-image generation via optimization (no generative training required).
*   Use of CLIP for multimodal similarity scoring.
*   Customizable prompts and optimization parameters (e.g., iterations, learning rate).
*   Improvements: Advanced loss functions, augmentations to prevent overfitting.
*   Visualizations of optimization progress and final generated images.
*   Discussion on generative knowledge in discriminative models.

## Requirements

*   Python 3.11+
*   PyTorch (with CUDA for GPU acceleration)
*   OpenCLIP
*   Torchvision
*   Matplotlib (for visualizations)
*   NumPy

See the notebook's import and installation sections for details:
```python
!pip install open_clip_torch
import torch
import open_clip
import matplotlib.pyplot as plt
import numpy as np
from torch import nn, optim
from torchvision import transforms
```

## Installation

1.  Clone the repository:
    ```sh
    git clone https://github.com/yourusername/image-generation-with-clip.git
    cd image-generation-with-clip
    ```
    
2.  Install dependencies:
    ```sh
    pip install open_clip_torch torch torchvision matplotlib numpy
    ```
    
3.  (Optional) Use a virtual environment:
    ```sh
    python -m venv env
    source env/bin/activate  # On Linux/Mac
    .\env\Scripts\activate   # On Windows
    pip install -r requirements.txt  # Create this file with the above libraries
    ```
    

## Usage

1.  Open the Jupyter notebook:
    ```sh
    jupyter notebook image-generation-with-clip.ipynb
    ```
    
2.  Run the cells sequentially:
    *   Install and import libraries.
    *   Load the CLIP model.
    *   Define optimization functions.
    *   Generate images from custom text prompts.
    *   Experiment with improvements and visualize results.

Note: GPU is recommended for faster optimization (set device = 'cuda' if available). The notebook checks for CUDA and uses it automatically.

## Results and Analysis

*   **Generated Images**: Examples include visuals from prompts like "a red sports car" or "a futuristic city", showing how optimization evolves noise into coherent images.
*   **Performance**: Basic method produces recognizable but noisy results; enhancements improve realism and detail.
*   **Insights**:
    *   Discriminative models encode generative knowledge through their learned representations.
    *   Limitations: Artifacts, lack of diversity (mode collapse), sensitivity to hyperparameters.
    *   Improvements: Better losses (e.g., spherical distance), augmentations, and ensemble methods.
*   **Discussion**: Explores why gradient ascent works on pre-trained models, relates to adversarial examples, and questions extensions like combining with other models.

Refer to the notebook for plots, code snippets, and detailed explanations.

## Contributing

Contributions are welcome! Feel free to open issues or submit pull requests for improvements, bug fixes, or additional features like new prompts or optimization techniques.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
