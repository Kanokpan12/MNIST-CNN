# MNIST CNN Classifier (Optimized)

This project implements a lightweight Convolutional Neural Network (CNN) in PyTorch for handwritten digit classification on the MNIST dataset.

## Features
* Dataset split: 80% training, 20% validation
* Normalization of input images
* CNN with two convolutional layers, MaxPooling, and fully connected layers
* Training with Adam optimizer and CrossEntropyLoss
* Supports GPU/Apple MPS acceleration
* Tracks training and validation loss/accuracy per epoch
* Visualizes loss and accuracy trends
##Usage
1. Install dependencies:
* pip install torch torchvision matplotlib
2. Run the training script:
* Assignment1.py
3. Outputs:
* Plots for training & validation loss and accuracy
* Final test accuracy printed at the end
