import numpy as np
import matplotlib.pyplot as plt
from skimage import data, img_as_float
from skimage.restoration import wiener, richardson_lucy
from scipy.signal import convolve2d
from skimage.metrics import mean_squared_error
from scipy.ndimage import laplace

# 1) SETUP & SIMULATION
# Load image and define motion blur kernel (L=15)
original_image = img_as_float(data.shepp_logan_phantom())
motion_length = 15
kernel = np.zeros((motion_length, motion_length))
kernel[motion_length // 2, :] = np.ones(motion_length) / motion_length

# Apply motion blur and Gaussian noise
blurred_image = convolve2d(original_image, kernel, mode='same', boundary='symm')
rng = np.random.default_rng(seed=42)
distorted_image = blurred_image + 0.01 * rng.standard_normal(blurred_image.shape)

# 2) IMAGE RESTORATION MODULES
# Method A: Wiener Filter
corrected_wiener = wiener(distorted_image, kernel, balance=0.01)

# Method B: Richardson-Lucy (30 iterations)
corrected_rl = richardson_lucy(np.clip(distorted_image, 0, 1), kernel, num_iter=30, clip=False)

# 3) METRICS EVALUATION
def calc_sharpness(img): return np.var(laplace(img))

images = {
    'Baseline': distorted_image,
    'Wiener (A)': corrected_wiener,
    'Rich-Lucy (B)': corrected_rl
}

# Calculate MSE and Sharpness efficiently
mse_vals = {name: mean_squared_error(original_image, img) for name, img in images.items()}
sharpness_vals = {'Original': calc_sharpness(original_image)}
sharpness_vals.update({name: calc_sharpness(img) for name, img in images.items()})

# Print Results
print("--- Quantitative Metrics ---")
print(f"Baseline MSE: {mse_vals['Baseline']:.4f} | Sharpness: {sharpness_vals['Baseline']:.4f}")
for name in ['Wiener (A)', 'Rich-Lucy (B)']:
    reduction = ((mse_vals['Baseline'] - mse_vals[name]) / mse_vals['Baseline']) * 100
    print(f"{name} MSE: {mse_vals[name]:.4f} | Reduction: {reduction:.2f}% | Sharpness: {sharpness_vals[name]:.4f}")

# 4 VISUALIZATION
# Graph 1: Image Comparison (4 Panels)
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
plot_data = [
    ('Original Phantom', original_image),
    (f"Baseline\nMSE: {mse_vals['Baseline']:.4f}", distorted_image),
    (f"Wiener (A)\nMSE: {mse_vals['Wiener (A)']:.4f}", corrected_wiener),
    (f"Rich-Lucy (B)\nMSE: {mse_vals['Rich-Lucy (B)']:.4f}", corrected_rl)
]

for ax, (title, img) in zip(axes, plot_data):
    ax.imshow(img, cmap='gray')
    ax.set_title(title)
    ax.axis('off')

plt.tight_layout()
plt.savefig('image_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# Graph 2: Comparison Bar Charts
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
colors = ['#d9534f', '#5cb85c', '#115E6E']

# MSE Plot
ax[0].bar(mse_vals.keys(), mse_vals.values(), color=colors)
ax[0].set_title('Mean Squared Error (MSE) Comparison')
ax[0].set_ylabel('MSE')

# Sharpness Plot
ax[1].bar(sharpness_vals.keys(), sharpness_vals.values(), color=['#337ab7'] + colors)
ax[1].set_title('Image Sharpness Comparison')
ax[1].set_ylabel('Variance of Laplacian')

plt.tight_layout()
plt.savefig('metric_charts.png', dpi=300, bbox_inches='tight')
plt.show()
