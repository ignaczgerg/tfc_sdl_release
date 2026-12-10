#!/usr/bin/env python3
"""Train the small CNN that decides whether a vial is in front of the camera.

The data folder needs two sub-folders with .tiff frames:
    <data_dir>/no_vial/
    <data_dir>/vial/

Example
-------
python train.py --data_dir data/train --epochs 2
"""
import argparse
import os
import random

import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models, optimizers


class VialDataset:
    def __init__(self, root_dir, img_size=(48, 30), max_vial_images=17941):
        self.root_dir = root_dir
        self.img_size = img_size      # (width, height)
        self.image_paths = []
        self.labels = []

        for label, folder in enumerate(['no_vial', 'vial']):
            folder_path = os.path.join(root_dir, folder)
            if not os.path.isdir(folder_path):
                print(f"Folder not found: {folder_path}")
                continue

            file_names = [f for f in os.listdir(folder_path) if f.endswith('.tiff')]
            if label == 1:  # cap the number of "vial" images to keep the classes balanced
                file_names = random.sample(file_names, min(len(file_names), max_vial_images))

            for file_name in file_names:
                self.image_paths.append(os.path.join(folder_path, file_name))
                self.labels.append(label)

        if not self.image_paths:
            print("No images found in the dataset directories.")
        else:
            print(f"Found {len(self.image_paths)} images in the dataset.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('L')
        image = image.resize(self.img_size)
        image = np.array(image) / 255.0  # normalize to [0, 1]
        return image, self.labels[idx]

    def get_data(self):
        images, labels = [], []
        for i in range(len(self)):
            img, label = self[i]
            images.append(img)
            labels.append(label)
        return np.array(images), np.array(labels)


def create_model(height, width):
    """Two conv blocks + dense head; same layout as the released weights."""
    return models.Sequential([
        layers.Input(shape=(height, width, 1)),  # grayscale input
        layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dense(1, activation='sigmoid'),
    ])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data_dir', required=True)
    p.add_argument('--img_size', type=int, nargs=2, default=[48, 30], metavar=('WIDTH', 'HEIGHT'))
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--out', default='vial_cnn.keras')
    args = p.parse_args()
    width, height = args.img_size

    dataset = VialDataset(root_dir=args.data_dir, img_size=(width, height))
    images, labels = dataset.get_data()
    labels = labels.reshape(-1, 1)
    images = np.expand_dims(images, axis=-1)  # add the channel dimension

    train_images, val_images, train_labels, val_labels = train_test_split(
        images, labels, test_size=0.2, random_state=42)

    train_dataset = tf.data.Dataset.from_tensor_slices((train_images, train_labels))
    train_dataset = train_dataset.batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
    val_dataset = tf.data.Dataset.from_tensor_slices((val_images, val_labels))
    val_dataset = val_dataset.batch(args.batch_size).prefetch(tf.data.AUTOTUNE)

    model = create_model(height, width)
    model.compile(optimizer=optimizers.Adam(learning_rate=0.001),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.1,
                                                     patience=3, verbose=1)
    model.fit(train_dataset, epochs=args.epochs, validation_data=val_dataset,
              callbacks=[reduce_lr])
    print('Training complete')

    model.save(args.out)
    print(f'Saved {args.out}')


if __name__ == '__main__':
    main()
