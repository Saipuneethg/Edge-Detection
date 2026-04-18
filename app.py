import streamlit as st
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Page Config
st.set_page_config(
    page_title="Interactive Edge Detection Studio",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- PROFESSIONAL SLEEK DARK THEME ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');

    .stApp { background-color: #0F172A; color: #F8FAFC; font-family: 'Inter', sans-serif; }
    h1, h2, h3, h4 { font-weight: 800; letter-spacing: -0.02em; color: #F1F5F9; }
    
    .header-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #3B82F6, #8B5CF6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-top: 1vh;
        margin-bottom: 0.5rem;
        display: inline-block;
    }

    .glass-card {
        background: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }

    /* Target sidebar explicitly if needed */
    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #334155;
    }
</style>
""", unsafe_allow_html=True)

# Generate fallback mathematical geometric pattern if file missing
def get_default_image():
    w, h = 800, 500
    canvas = np.ones((h, w, 3), dtype=np.uint8) * 40
    # Add a glowing rectangle
    cv2.rectangle(canvas, (150, 150), (350, 350), (200, 200, 200), -1)
    # Add circles
    cv2.circle(canvas, (550, 250), 120, (150, 150, 150), -1)
    cv2.circle(canvas, (550, 250), 60, (50, 50, 50), -1)
    # Add strong lines (good for Hough)
    cv2.line(canvas, (100, 450), (700, 50), (255, 255, 255), 8)
    cv2.line(canvas, (100, 50), (700, 450), (200, 200, 200), 3)
    # Add some noise
    noise = np.random.randint(0, 50, (h, w, 3), dtype=np.uint8)
    canvas = cv2.add(canvas, noise)
    return Image.fromarray(canvas)

# --- IMAGE PROCESSING CORE ---
def process_edge(image, method, params={}):
    img_array = np.array(image)
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    else:
        gray = img_array
    
    # We will return: (2d_display_image, 3d_intensity_map)
    
    if method == "Roberts":
        kernelx = np.array([[1, 0], [0, -1]], dtype=int)
        kernely = np.array([[0, 1], [-1, 0]], dtype=int)
        img_rx = cv2.filter2D(gray, cv2.CV_64F, kernelx)
        img_ry = cv2.filter2D(gray, cv2.CV_64F, kernely)
        mag = np.sqrt(img_rx**2 + img_ry**2)
        out = np.uint8(255 * mag / np.max(mag))
        return out, out
    
    elif method == "Prewitt":
        kernelx = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=int)
        kernely = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=int)
        img_px = cv2.filter2D(gray, cv2.CV_64F, kernelx)
        img_py = cv2.filter2D(gray, cv2.CV_64F, kernely)
        mag = np.sqrt(img_px**2 + img_py**2)
        out = np.uint8(255 * mag / np.max(mag))
        return out, out
    
    elif method == "Sobel":
        ksize = params.get('ksize', 3)
        sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
        sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
        mag = np.sqrt(sx**2 + sy**2)
        out = np.uint8(255 * mag / np.max(mag))
        return out, out
    
    elif method == "Laplacian":
        ksize = params.get('ksize', 3)
        lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=ksize)
        out = np.uint8(np.absolute(lap))
        return out, out
    
    elif method == "Canny":
        low = params.get('low', 50)
        high = params.get('high', 150)
        blur = params.get('blur', 5)
        blurred = cv2.GaussianBlur(gray, (blur, blur), 0)
        out = cv2.Canny(blurred, low, high)
        return out, out
    
    elif method == "Hough Transform":
        low = params.get('hough_canny_low', 50)
        high = params.get('hough_canny_high', 150)
        thresh = params.get('hough_thresh', 100)
        min_len = params.get('hough_min_len', 100)
        max_gap = params.get('hough_max_gap', 10)
        
        edges = cv2.Canny(gray, low, high, apertureSize=3)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=thresh, minLineLength=min_len, maxLineGap=max_gap)
        
        if len(img_array.shape) == 2:
            out_img = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
        else:
            out_img = img_array.copy()
            
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(out_img, (x1, y1), (x2, y2), (255, 50, 50), 3) # Blue-ish red line in BGR/RGB
                
        return out_img, edges # Return lines drawn on image for 2D, and raw Canny edges for 3D map
        
    return gray, gray

# --- SIDEBAR CONTROLS ---

st.sidebar.markdown('<div class="header-title" style="font-size: 2rem;">Studio Configuration</div>', unsafe_allow_html=True)
st.sidebar.markdown("Upload a custom image to overwrite the default vector scene.")

uploaded_file = st.sidebar.file_uploader("📥 Upload Image", type=["jpg", "jpeg", "png", "webp"])
if uploaded_file is not None:
    main_img = Image.open(uploaded_file)
else:
    main_img = get_default_image()

st.sidebar.markdown("---")

choice = st.sidebar.radio("Select Algorithm Filter", 
                  ["Roberts", "Prewitt", "Sobel", "Laplacian", "Canny", "Hough Transform"])

sand_params = {}
st.sidebar.markdown("### Matrix Parameters")

if choice in ["Sobel", "Laplacian"]:
    radius = st.sidebar.slider("Kernel Size (Aperture)", 1, 15, 3, step=2)
    sand_params['ksize'] = radius
    
elif choice == "Canny":
    radius = st.sidebar.slider("Gaussian Blur Kernel", 1, 15, 5, step=2)
    sand_params['blur'] = radius
    sand_params['low'] = st.sidebar.slider("Hysteresis Low Threshold", 0, 255, 50)
    sand_params['high'] = st.sidebar.slider("Hysteresis High Threshold", 0, 255, 150)
    
elif choice == "Hough Transform":
    st.sidebar.markdown("<small style='color:#94A3B8;'>Step 1: Canny Mapping</small>", unsafe_allow_html=True)
    sand_params['hough_canny_low'] = st.sidebar.slider("Canny Low Threshold", 0, 255, 50)
    sand_params['hough_canny_high'] = st.sidebar.slider("Canny High Threshold", 0, 255, 150)
    st.sidebar.markdown("<small style='color:#94A3B8;'>Step 2: Polar Vectors</small>", unsafe_allow_html=True)
    sand_params['hough_thresh'] = st.sidebar.slider("Accumulator Threshold", 10, 300, 100)
    sand_params['hough_min_len'] = st.sidebar.slider("Min Line Length (px)", 1, 300, 100)
    sand_params['hough_max_gap'] = st.sidebar.slider("Max Gap Between Lines", 1, 100, 10)

# --- MAIN DISPLAY ARRAY ---

st.markdown('<div class="header-title">Interactive Processor Studio</div>', unsafe_allow_html=True)
st.markdown("Real-time rendering of mathematical operators in 2D Euclidean and 3D Topographical visualization modes.")

out_2d, out_3d = process_edge(main_img, choice, sand_params)

tab1, tab2 = st.tabs(["🖼️ 2D View", "🗺️ 3D Map"])

with tab1:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown(f"### 2D View: {choice}")
    st.image(out_2d, caption="Raster Projection", width='stretch')
    st.markdown('</div>', unsafe_allow_html=True)

with tab2:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown(f"### 3D Map: Intensity Topography")
    
    # Downscale for Matplotlib Plot speed
    h, w = out_3d.shape
    scale = max(1, w // 80) # Downsample to around 80x80 or similar
    small_proc = cv2.resize(out_3d, (w // scale, h // scale))
    
    X = np.arange(0, small_proc.shape[1], 1)
    Y = np.arange(0, small_proc.shape[0], 1)
    X, Y = np.meshgrid(X, Y)
    
    fig3d = plt.figure(figsize=(8, 6))
    fig3d.patch.set_facecolor('#1E293B')
    ax3d = fig3d.add_subplot(111, projection='3d')
    ax3d.set_facecolor('#1E293B')
    
    # Plotting using the Plasma/Viridis colormap for high tech feel
    surf = ax3d.plot_surface(X, Y, small_proc, cmap='plasma', linewidth=0, antialiased=False)
    ax3d.set_zlim(0, 255)
    ax3d.axis('off')
    
    st.pyplot(fig3d)
    st.markdown('</div>', unsafe_allow_html=True)
