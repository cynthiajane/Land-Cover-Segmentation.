
import streamlit as st
import numpy as np
import pandas as pd
import cv2
import csv
import time
import zipfile

from io import BytesIO, StringIO
from PIL import Image
from src.segmentation import segment_image


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="TerraVision | Land Cover Analysis",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background-color: #0b1120;
        color: #e5e7eb;
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #263449;
    }

    .main-title {
        font-size: 38px;
        font-weight: 800;
        color: #f1f5f9;
        margin-bottom: 0px;
    }

    .subtitle {
        color: #94a3b8;
        font-size: 15px;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 22px;
        font-weight: 700;
        color: #e2e8f0;
        margin-top: 15px;
        margin-bottom: 12px;
    }

    .info-card {
        background: #151f30;
        border: 1px solid #263449;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 12px;
    }

    .small-label {
        color: #94a3b8;
        font-size: 13px;
    }

    .big-value {
        color: #f8fafc;
        font-size: 25px;
        font-weight: 700;
    }

    div.stButton > button {
        background-color: #10b981;
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 700;
        min-height: 45px;
        width: 100%;
    }

    div.stButton > button:hover {
        background-color: #059669;
        color: white;
        border: none;
    }

    div[data-testid="stMetric"] {
        background: #151f30;
        border: 1px solid #263449;
        padding: 15px;
        border-radius: 10px;
    }

    .footer {
        color: #64748b;
        font-size: 12px;
        text-align: center;
        margin-top: 35px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR - PROCESSING CONTROLS
# --------------------------------------------------

st.sidebar.markdown("## 🌍 TerraVision")
st.sidebar.caption("LAND COVER ANALYSIS SYSTEM")
st.sidebar.divider()

st.sidebar.markdown("### 1. Vegetation Detection")

vegetation_min = st.sidebar.slider(
    "Minimum vegetation hue",
    0, 90, 35
)

vegetation_max = st.sidebar.slider(
    "Maximum vegetation hue",
    40, 120, 85
)

st.sidebar.divider()

st.sidebar.markdown("### 2. Water Detection")

water_min = st.sidebar.slider(
    "Minimum water hue",
    0, 120, 80
)

water_max = st.sidebar.slider(
    "Maximum water hue",
    60, 180, 110
)

st.sidebar.divider()

st.sidebar.markdown("### 3. Built-up Detection")

builtup_s = st.sidebar.slider(
    "Maximum saturation",
    0, 255, 80
)

builtup_v = st.sidebar.slider(
    "Minimum brightness",
    0, 255, 100
)

st.sidebar.divider()

st.sidebar.markdown("### 4. Morphological Processing")

kernel_size = st.sidebar.select_slider(
    "Kernel size",
    options=[3, 5, 7, 9],
    value=5
)

use_opening = st.sidebar.checkbox(
    "Enable noise removal (Opening)",
    value=True
)

use_closing = st.sidebar.checkbox(
    "Enable region refinement (Closing)",
    value=True
)

st.sidebar.divider()

st.sidebar.caption(
    "Adjust the parameters and run segmentation "
    "again to see their effect."
)


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">TERRAVISION</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Multi-Class Land Cover Segmentation and Spatial Analysis'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="info-card">'
    '<span class="small-label">'
    'IMAGE PROCESSING • HSV THRESHOLDING • MORPHOLOGY • '
    'PIXEL-BASED ANALYSIS'
    '</span>'
    '</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload an aerial or satellite image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    image_rgb = np.array(image)

    height, width = image_rgb.shape[:2]

    st.markdown(
        '<div class="section-title">Input Image</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Image Width", f"{width:,} px")
    col2.metric("Image Height", f"{height:,} px")
    col3.metric("Total Pixels", f"{width * height:,}")

    st.image(
        image_rgb,
        caption="Uploaded image",
        use_container_width=True
    )

    st.divider()

    if st.button("🚀 RUN LAND COVER SEGMENTATION"):

        start_time = time.perf_counter()

        with st.spinner("Analysing image and generating segmentation..."):

            results = segment_image(
                image_rgb,
                vegetation_h=(vegetation_min, vegetation_max),
                water_h=(water_min, water_max),
                builtup_s=builtup_s,
                builtup_v=builtup_v,
                kernel_size=kernel_size,
                use_opening=use_opening,
                use_closing=use_closing
            )

        processing_time = time.perf_counter() - start_time

        st.session_state["results"] = results
        st.session_state["original"] = image_rgb
        st.session_state["processing_time"] = processing_time
        st.session_state["image_name"] = uploaded_file.name


    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    if "results" in st.session_state:

        results = st.session_state["results"]

        # Avoid displaying stale results for a different upload
        if st.session_state.get("image_name") != uploaded_file.name:
            st.info("Run segmentation for this uploaded image.")
            st.stop()

        original = st.session_state["original"]

        st.success("Segmentation completed successfully!")

        st.markdown(
            '<div class="section-title">Analysis Results</div>',
            unsafe_allow_html=True
        )

        st.caption(
            f"Processing time: "
            f"{st.session_state['processing_time']:.3f} seconds"
        )

        tab1, tab2, tab3, tab4 = st.tabs([
            "Image Comparison",
            "Class Masks",
            "Statistics",
            "Downloads"
        ])

        # ----------------------------------------------
        # TAB 1 - IMAGE COMPARISON
        # ----------------------------------------------

        with tab1:

            view = st.radio(
                "Choose comparison view",
                [
                    "Side by Side",
                    "Original Image",
                    "Segmented Image",
                    "Overlay"
                ],
                horizontal=True
            )

            if view == "Side by Side":

                c1, c2 = st.columns(2)

                with c1:
                    st.image(
                        original,
                        caption="Original Image",
                        use_container_width=True
                    )

                with c2:
                    st.image(
                        results["segmentation"],
                        caption="Final Segmentation",
                        use_container_width=True
                    )

            elif view == "Original Image":

                st.image(original, use_container_width=True)

            elif view == "Segmented Image":

                st.image(
                    results["segmentation"],
                    caption="Colour-coded land-cover map",
                    use_container_width=True
                )

            else:

                st.image(
                    results["overlay"],
                    caption="Segmentation Overlay",
                    use_container_width=True
                )

            st.markdown("""
            **Class legend**

            🔴 Built-up areas &nbsp;&nbsp;
            🟢 Vegetation &nbsp;&nbsp;
            🔵 Water bodies &nbsp;&nbsp;
            ⚪ Other
            """)

        # ----------------------------------------------
        # TAB 2 - INDIVIDUAL MASKS
        # ----------------------------------------------

        with tab2:

            st.write(
                "Each mask shows the pixels assigned to one "
                "land-cover category."
            )

            mask_cols = st.columns(2)

            for i, (name, mask) in enumerate(
                results["masks"].items()
            ):

                with mask_cols[i % 2]:

                    st.image(
                        mask,
                        caption=f"{name} Mask",
                        use_container_width=True
                    )

        # ----------------------------------------------
        # TAB 3 - STATISTICS
        # ----------------------------------------------

        with tab3:

            st.markdown("### Land Cover Distribution")

            stats = results["statistics"]

            metric_cols = st.columns(4)

            for col, (name, data) in zip(
                metric_cols, stats.items()
            ):

                with col:

                    col.metric(
                        name,
                        f'{data["percentage"]}%',
                        f'{data["pixels"]:,} pixels'
                    )

            chart_data = pd.DataFrame({
                "Land Cover Class": list(stats.keys()),
                "Coverage (%)": [
                    data["percentage"]
                    for data in stats.values()
                ]
            })

            st.markdown("### Class Coverage Chart")

            st.bar_chart(
                chart_data.set_index("Land Cover Class")
            )

            st.markdown("### Detailed Pixel Statistics")

            st.dataframe(
                pd.DataFrame([
                    {
                        "Class": name,
                        "Pixel Count": data["pixels"],
                        "Coverage (%)": data["percentage"]
                    }
                    for name, data in stats.items()
                ]),
                use_container_width=True,
                hide_index=True
            )

        # ----------------------------------------------
        # TAB 4 - DOWNLOADS
        # ----------------------------------------------

        with tab4:

            st.markdown("### Export Analysis Results")

            def image_to_bytes(array):
                buffer = BytesIO()
                Image.fromarray(array).save(
                    buffer, format="PNG"
                )
                return buffer.getvalue()

            st.download_button(
                "Download Segmentation Map",
                data=image_to_bytes(results["segmentation"]),
                file_name="segmentation_map.png",
                mime="image/png",
                use_container_width=True
            )

            st.download_button(
                "Download Overlay",
                data=image_to_bytes(results["overlay"]),
                file_name="segmentation_overlay.png",
                mime="image/png",
                use_container_width=True
            )

            csv_buffer = StringIO()
            writer = csv.writer(csv_buffer)

            writer.writerow([
                "Class",
                "Pixel Count",
                "Coverage Percentage"
            ])

            for name, data in results["statistics"].items():
                writer.writerow([
                    name,
                    data["pixels"],
                    data["percentage"]
                ])

            st.download_button(
                "Download Statistics (CSV)",
                data=csv_buffer.getvalue(),
                file_name="land_cover_statistics.csv",
                mime="text/csv",
                use_container_width=True
            )

            # Download all outputs together
            zip_buffer = BytesIO()

            with zipfile.ZipFile(
                zip_buffer, "w", zipfile.ZIP_DEFLATED
            ) as archive:

                archive.writestr(
                    "segmentation_map.png",
                    image_to_bytes(results["segmentation"])
                )

                archive.writestr(
                    "segmentation_overlay.png",
                    image_to_bytes(results["overlay"])
                )

                for name, mask in results["masks"].items():

                    archive.writestr(
                        f"masks/{name.lower().replace(' ', '_')}_mask.png",
                        image_to_bytes(mask)
                    )

                archive.writestr(
                    "land_cover_statistics.csv",
                    csv_buffer.getvalue()
                )

            st.download_button(
                "📦 Download All Results (ZIP)",
                data=zip_buffer.getvalue(),
                file_name="terravision_results.zip",
                mime="application/zip",
                use_container_width=True
            )


else:

    st.info(
        "Upload an image to begin land-cover analysis."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    TERRAVISION | Classical Digital Image Processing
    <br>
    Results are heuristic estimates and are not validated
    ground-truth land-cover classifications.
</div>
""", unsafe_allow_html=True)
