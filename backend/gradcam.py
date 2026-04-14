import numpy as np
import tensorflow as tf
import cv2
import base64
from io import BytesIO
from PIL import Image


def get_gradcam_heatmap(model, img_array):
    try:
        inputs_tensor = tf.cast(img_array, tf.float32)

        with tf.GradientTape() as tape:
            tape.watch(inputs_tensor)
            predictions = model(inputs_tensor, training=False)
            pred_index = int(np.argmax(predictions[0].numpy()))
            class_score = predictions[:, pred_index]

        # Get gradients with respect to INPUT image
        grads = tape.gradient(class_score, inputs_tensor)

        # grads shape: (1, 224, 224, 3)
        # Average across color channels to get saliency map
        grads = grads[0].numpy()
        heatmap = np.mean(np.abs(grads), axis=-1)

        # Normalize
        heatmap = np.maximum(heatmap, 0)
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        print(f"Predicted class: {pred_index}")
        print(f"Heatmap shape: {heatmap.shape}, max: {heatmap.max():.3f}")

        heatmap_resized = cv2.resize(heatmap, (224, 224))
        heatmap_colored = cv2.applyColorMap(
            np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET
        )
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

        orig_img = img_array[0].copy()
        orig_img = (orig_img + 1.0) / 2.0
        orig_img = np.clip(orig_img * 255, 0, 255).astype(np.uint8)

        overlay = cv2.addWeighted(orig_img, 0.6, heatmap_colored, 0.4, 0)

        img_pil = Image.fromarray(overlay)
        buf = BytesIO()
        img_pil.save(buf, format="PNG")
        buf.seek(0)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    except Exception as e:
        print(f"Grad-CAM error: {e}")
        return None


def preprocess_for_gradcam(image_bytes):
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img = img.astype(np.float32)
    img = tf.keras.applications.efficientnet.preprocess_input(img)
    return img[np.newaxis, ...]