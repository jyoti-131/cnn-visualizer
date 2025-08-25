import streamlit as st
from PIL import Image
import torch
import torchvision.transforms as transforms
from cnn_model import SimpleCNN, get_layer_outputs, tensor_to_image

# Page config
st.set_page_config(page_title="CNN Visualizer", layout="wide")

# Sidebar navigation
st.sidebar.title("Navigation")
sections = ["Upload & Visualize"]
choice = st.sidebar.radio("Go to", sections)

# Step descriptions (English only)
step_descriptions = {
    "Convolution Layer 1 + ReLU": "👉 Detects simple features like edges and colors.",
    "MaxPooling 1": "👉 Reduces image size while keeping important features.",
    "Convolution Layer 2 + ReLU": "👉 Detects more complex patterns like shapes.",
    "MaxPooling 2": "👉 Further reduces size to keep only key features."
}

st.title("CNN Visualizer - Step by Step")

# Initialize session state for image
if "uploaded_image" not in st.session_state:
    st.session_state.uploaded_image = None

# Upload & Visualization in one flow
st.subheader("Upload an Image and Visualize CNN Layers")
uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "png", "jpeg"])

# Store image in session_state
if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.session_state.uploaded_image = image

# If image is uploaded, show it and visualize
if st.session_state.uploaded_image:
    st.image(st.session_state.uploaded_image, caption="Uploaded Image", width=300)
    st.success("Image uploaded successfully! Scroll down to see layer visualizations.")

    # Preprocess
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor()
    ])
    img_tensor = transform(st.session_state.uploaded_image).unsqueeze(0)  # add batch dim

    # Load model
    model = SimpleCNN()
    outputs = get_layer_outputs(model, img_tensor)

    st.markdown("---")
    st.subheader("Layer-by-Layer Visualization")

    for i, (desc, tensor) in enumerate(outputs):
        st.markdown(f"### Step {i+1}: {desc}")
        st.write(step_descriptions.get(desc, "No description available."))

        # Channel slider
        channel_idx = st.slider(f"Select Channel for {desc}", 0, tensor.shape[1]-1, 0, key=f"slider_{i}")

        # Show original vs transformed
        col1, col2 = st.columns(2)
        with col1:
            st.image(st.session_state.uploaded_image, caption="Original Image", width=250)
        with col2:
            st.image(tensor_to_image(tensor, idx=channel_idx), caption=f"Channel {channel_idx}", width=250)
else:
    st.warning("Please upload an image to start visualization.")
