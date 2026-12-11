"""Watch the camera stream and keep only the frames that show a vial.

Frames are grabbed from a Basler camera (pypylon), down-scaled to 48x30 pixels and
classified by the TFLite vial classifier. Frames with a vial are saved as .tiff into
--output_dir; all other frames are discarded. Saving stops once the folder holds
--max_images images, so each reaction vial gets its own folder with a fixed number of
images.

Example
-------
python detect.py --model ../weights/vial_cnn.tflite --output_dir vial_images/reaction_001
"""
import argparse
import os
import time

import numpy as np
from PIL import Image

try:  # TensorFlow Lite runtime on the edge device, full TensorFlow elsewhere
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter


def preprocess_image(image):
    """Grayscale, 48x30 (width x height), scaled to [0, 1], shape (1, 30, 48, 1)."""
    image = Image.fromarray(image).convert('L')
    image = image.resize((48, 30))
    image = np.array(image, dtype=np.float32) / 255.0
    image = np.expand_dims(image, axis=-1)  # channel dimension
    image = np.expand_dims(image, axis=0)   # batch dimension
    return image


class VialClassifier:
    def __init__(self, model_path):
        self.interpreter = Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.input_index = self.interpreter.get_input_details()[0]['index']
        self.output_index = self.interpreter.get_output_details()[0]['index']

    def predict(self, image):
        """Return the probability that the pre-processed frame shows a vial."""
        self.interpreter.set_tensor(self.input_index, image)
        self.interpreter.invoke()
        return float(self.interpreter.get_tensor(self.output_index)[0, 0])


def process_buffer(classifier, image_buffer, folder_path, threshold, max_images):
    existing_images = len([f for f in os.listdir(folder_path) if f.endswith('.tiff')])
    for idx, (processed_image, original_image) in enumerate(image_buffer):
        try:
            if existing_images >= max_images:
                print(f"Folder {folder_path} already contains {max_images} images, "
                      f"skipping new images.")
                return False
            if classifier.predict(processed_image) > threshold:
                timestamp = int(time.time() * 1000)
                image_path = os.path.join(folder_path, f'image_{timestamp}_{idx}.tiff')
                Image.fromarray(original_image).save(image_path)
                existing_images += 1
                print(f"Vial detected, image saved to {image_path}")
            else:
                print("No vial detected, image discarded")
        except Exception as e:
            print(f"Error processing image: {e}")
    return True


def capture_and_process_images(camera, classifier, folder_path, buffer_size, threshold,
                               max_images):
    from pypylon import pylon
    image_buffer = []
    converter = pylon.ImageFormatConverter()
    converter.OutputPixelFormat = pylon.PixelType_BGR8packed
    converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned

    while camera.IsGrabbing():
        grab_result = camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
        if grab_result.GrabSucceeded():
            img = converter.Convert(grab_result).GetArray()
            image_buffer.append((preprocess_image(img), grab_result.Array))

            if len(image_buffer) >= buffer_size:
                keep_going = process_buffer(classifier, image_buffer, folder_path,
                                            threshold, max_images)
                image_buffer = []
                if not keep_going:
                    grab_result.Release()
                    break
        grab_result.Release()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default='../weights/vial_cnn.tflite')
    p.add_argument('--output_dir', default='vial_images')
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--buffer_size', type=int, default=10)
    p.add_argument('--max_images', type=int, default=20, help='images to keep per folder')
    p.add_argument('--frame_rate', type=float, default=5)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    classifier = VialClassifier(args.model)

    from pypylon import pylon  # imported here so the classifier runs without a camera
    print("Initializing camera")
    camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
    camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
    camera.AcquisitionFrameRateEnable.SetValue(True)
    camera.AcquisitionFrameRate.SetValue(args.frame_rate)
    camera.AutoTargetBrightness.Value = 0.7
    camera.AutoFunctionROISelector.Value = 'ROI1'
    camera.AutoFunctionROIUseBrightness.Value = True
    camera.ExposureAuto.Value = 'Continuous'

    print("Capturing...")
    try:
        capture_and_process_images(camera, classifier, args.output_dir, args.buffer_size,
                                   args.threshold, args.max_images)
    finally:
        camera.StopGrabbing()


if __name__ == '__main__':
    main()
