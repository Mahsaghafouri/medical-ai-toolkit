# Lesson 1: Turning CT scans into AI training data

Goal:
Convert medical images into data that a neural network can understand.

Pipeline:

CT scan
↓
Load volume
↓
Convert to NumPy array
↓
Normalize intensities
↓
Convert to tensor
↓
Create training sample
↓
Feed into AI model