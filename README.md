# Frontal midline theta – Reproducible Code

This repository contains the code used to reproduce all analyses and figures from the paper:  
“Frontal midline theta top-down modulates hippocampus during sequential working memory integration”


## Data
Download the dataset here:  
```link
[https://osf.io/wqsgr](https://doi.org/10.6084/m9.figshare.35276731)
```
Place all downloaded files into the `Data/` folder.





## Installation
Install all dependencies using the requirements file:
```bash
pip install -r requirements.txt
```
Depending on your system, Mayavi, PyQt, and VTK may require additional system packages.




## Repository Structure
```text
project/
├── Data/                           # place downloaded data here
├── Code/                           
│   ├── Preprocessing/
│   │   ├── preprocessing.py        # Preprocess cleaned time-domain data
│   │   └── basic_calculations.py   # Basic data calculations, run before figure scripts
│   ├── Fig2_calc.py                # Calculate fig. 2 results
│   ├── Fig2_plot.py                # Plot fig. 2 results
│   ├── Fig3_calc.py                # Calculate fig. 3 results
│   ├── Fig3_plot.py                # Plot fig. 3 results
│   ├── Fig4_calc.py                # Calculate fig. 4 results
│   ├── Fig4_plot.py                # Plot fig. 4 results
│   └── functions.py                # Helper function
└── requirements.txt                # dependency list
```




## Usage
Run the preprocessing first, followed by basic_calculations.py, and then each file producing a figure.
All figures will be saved automatically in the Plotting folder.




## Notes
• Patient data are not included in the repository; download them from the link above

• Brain visualization requires Mayavi (included in requirements)

• For questions, please contact paul.weger@maastrichtuniversity.nl

• Written and uploaded on the 9th of December 2026
