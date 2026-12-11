"""
Setup script for the raptor package.

Installation:
    pip install -e .               # Development (editable)
    pip install .                   # Standard install
"""
from setuptools import setup, find_packages
import os
import re

here = os.path.abspath(os.path.dirname(__file__))
long_description = ""
if os.path.exists(os.path.join(here, "README.md")):
    with open(os.path.join(here, "README.md"), "r", encoding="utf-8") as f:
        long_description = f.read()

# One version string, kept in raptor/__init__.py and read from there.
with open(os.path.join(here, "raptor", "__init__.py"), encoding="utf-8") as f:
    VERSION = re.search(r'^__version__\s*=\s*"([^"]+)"', f.read(), re.M).group(1)

setup(
    name="raptor",
    version=VERSION,
    author="Victor Alulema",
    author_email="victor.alulema@epn.edu.ec",
    description=(
        "Energy-optimal, regulation-aware eVTOL path planning "
        "for medical delivery in complex terrain (Quito, Ecuador)."
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/VAero-Lab/RAPTOR",
    packages=find_packages(),
    package_data={"raptor": ["../data/*.npz", "../data/*.json"]},
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.21",
        "scipy>=1.7",
        "matplotlib>=3.5",
    ],
    # Optional, each enabling one capability. Every one of them degrades
    # to a documented fallback rather than an ImportError, so the core
    # planner installs and runs with numpy and scipy alone — and nothing
    # region-specific is ever a dependency.
    extras_require={
        "aero": ["aerosandbox>=4.0"],      # computed drag polars
        # DEMs from local GeoTIFF tiles. imagecodecs supplies the LZW
        # decoder that NASADEM tiles are compressed with; tifffile alone
        # reads the tags but not the raster.
        "terrain": ["tifffile>=2021.1", "imagecodecs>=2021.1"],
        # The live operations service (Product 5): a separate package,
        # raptor_service, that the core never imports.
        "service": ["fastapi>=0.110", "uvicorn[standard]>=0.29",
                    "pydantic>=2.6", "websockets>=12"],
        "all": ["aerosandbox>=4.0", "tifffile>=2021.1", "imagecodecs>=2021.1"],
        "dev": ["pytest>=7.0", "black>=22.0", "flake8>=5.0", "httpx2"],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: GIS",
        "Topic :: Scientific/Engineering :: Physics",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    keywords=[
        "uav", "evtol", "path-planning", "optimization",
        "dem", "terrain", "airspace", "medical-delivery", "quito",
        "differential-evolution", "energy-model", "RDAC-101",
    ],
    entry_points={
        "console_scripts": [
            "raptor-studies=scripts.run_studies:main",
            "raptor-figures=scripts.make_figures:main",
            "raptor-service=scripts.run_service:main",
        ],
    },
)
