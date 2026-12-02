# Multi-Class Land Cover Segmentation Using Digital Image Processing

## Project Overview

This project implements a multi-class land cover segmentation system using classical Digital Image Processing (DIP) techniques. It identifies and separates different land-cover categories from an aerial image.

The project focuses on extracting:
- Built-up areas
- Vegetation
- Water bodies
- Other areas

## Objectives

- Analyse aerial images using different colour spaces.
- Study image intensity distributions using histograms.
- Apply thresholding for image segmentation.
- Perform colour-based segmentation using HSV.
- Apply morphological operations to refine binary masks.
- Implement K-means clustering for image segmentation.
- Generate a final multi-class segmentation map.
- Calculate pixel-wise land-cover percentages.

## Technologies Used

- Python
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn

## Project Structure

```text
Land_Cover_Segmentation/
├── dataset/
├── outputs/
│   ├── graphs/
│   ├── masks/
│   └── segmented/
├── src/
├── requirements.txt
├── .gitignore
└── README.md
```

## Methodology

1. Image loading and pixel analysis
2. RGB, grayscale and HSV colour-space conversion
3. Histogram analysis
4. Image thresholding
5. HSV-based colour segmentation
6. Morphological operations
7. Mask refinement
8. K-means clustering
9. Final segmentation, overlay generation and pixel statistics

## Results

The system generates:
- Individual binary masks for each land-cover class
- Colour-coded segmentation maps
- Segmentation overlays
- Histogram and clustering comparison graphs
- Class-wise pixel coverage statistics

## Execution

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Land_Cover_Segmentation
```

Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the final segmentation:

```bash
python src/09_final_segmentation.py
```

Run the overlay and statistics script:

```bash
python src/09_overlay_statistics.py
```

## Dataset Note

The input aerial image is AI-generated and is used for demonstrating image-processing and segmentation techniques. It is not genuine satellite imagery.

## Limitations

Colour-based segmentation may misclassify pixels with similar colour characteristics. Therefore, the generated classes are approximate and are not validated ground-truth land-cover classifications.

## Future Improvements

- Improve segmentation accuracy through adaptive thresholding.
- Refine class boundaries using advanced morphological techniques.
- Test the system on genuine satellite imagery.
- Compare segmentation results using quantitative evaluation metrics.
