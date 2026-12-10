#!/usr/bin/env python3
"""Convert the trained Keras vial classifier to TensorFlow Lite for the edge device.

Example
-------
python convert_to_tflite.py --model vial_cnn.keras --out vial_cnn.tflite
"""
import argparse
import os

os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tensorflow as tf


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default='vial_cnn.keras')
    p.add_argument('--out', default='vial_cnn.tflite')
    p.add_argument('--optimize', action='store_true',
                   help='apply the default size/latency optimization')
    args = p.parse_args()

    model = tf.keras.models.load_model(args.model)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if args.optimize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    with open(args.out, 'wb') as f:
        f.write(tflite_model)
    print(f'Model converted and saved as {args.out}')


if __name__ == '__main__':
    main()
