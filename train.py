"""Train the CNN. Example:
    TRAIN_ROOT=data/training CNN_OUTPUT_DIR=runs python train.py
Training resumes from the last saved state in CNN_OUTPUT_DIR if one exists."""
import cnn_model

cnn_model.run_training(resume=True)
