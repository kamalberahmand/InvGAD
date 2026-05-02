"""Editable-install entry point for InvGAD."""

from setuptools import find_packages, setup

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="invgad",
    version="0.1.0",
    description=(
        "InvGAD: Adaptive Invariance Modeling for Graph Anomaly Detection."
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Berahmand, Mohammadi, Saberi-Movahed",
    license="MIT",
    python_requires=">=3.9",
    packages=find_packages(
        include=["data*", "models*", "training*", "utils*", "scripts*"]
    ),
    install_requires=[
        "torch>=2.0",
        "torch-geometric>=2.4",
        "numpy>=1.23",
        "scipy>=1.10",
        "scikit-learn>=1.2",
        "pyyaml>=6.0",
    ],
    extras_require={
        "tb": ["tensorboard>=2.12"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
