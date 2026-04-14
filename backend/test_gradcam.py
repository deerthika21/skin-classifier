import tensorflow as tf
from gradcam import get_gradcam_heatmap, preprocess_for_gradcam

model = tf.keras.models.load_model('skin_model.keras')
print('Model loaded!')

with open('data/images/ISIC_0024306.jpg', 'rb') as f:
    img_bytes = f.read()

img_array = preprocess_for_gradcam(img_bytes)
print('Image shape:', img_array.shape)

result = get_gradcam_heatmap(model, img_array)
if result:
    print('Grad-CAM works! Length:', len(result))
else:
    print('Still None - check error above')