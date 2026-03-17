from setuptools import setup, find_packages

setup(
    name="sras-research",
    version="1.0.0",
    description="Stable-Rank Adaptive Sampling for GNNs: An Empirical Investigation",
    author="Gilchris",
    url="https://github.com/gilchris/sras-research",
    packages=find_packages(),
    install_requires=[
        'torch>=2.0.0',
        'torch-geometric>=2.3.0',
        'numpy>=1.21.0',
        'pandas>=1.3.0',
        'pyyaml>=6.0',
        'matplotlib>=3.5.0',
        'seaborn>=0.12.0',
        'tqdm>=4.62.0',
    ],
    extras_require={
        'dev': [
            'pytest>=7.0.0',
            'black>=22.0.0',
            'flake8>=4.0.0',
            'mypy>=0.950',
        ]
    },
    python_requires='>=3.8',
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
    ],
)
