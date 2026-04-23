"""LOB-Transformer: Multi-Task Mid-Price Prediction via Variable-Selection Attention."""

from setuptools import setup, find_packages

setup(
    name="lob-transformer",
    version="0.1.0",
    description="Market Microstructure Prediction via Order Book Imbalance + Transformer",
    author="LOB-Transformer Team",
    python_requires=">=3.10",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "torch>=2.1.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "websockets>=12.0",
        "pyarrow>=14.0.0",
        "pyyaml>=6.0.1",
        "omegaconf>=2.3.0",
        "tensorboard>=2.15.0",
        "matplotlib>=3.8.0",
        "tqdm>=4.66.0",
    ],
)
