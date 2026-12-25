from setuptools import setup, find_packages

setup(
    name="mr_thermometry",
    version="1.1.1",
    description="MR热测量系统 - 用于磁共振成像热图分析的应用程序",
    author="MR Thermometry Team",
    packages=find_packages(),
    # The window reads this QSS from the views package. icon.png stays
    # outside the package; a pip install still prints "Icon not found".
    package_data={"mvc.views": ["thermometry.qss"]},
    install_requires=[
        "numpy>=1.20.0",
        "matplotlib>=3.4.0",
        "PyQt5>=5.15.2,<5.15.12",
        "pydicom>=2.3.0",
        "SimpleITK>=2.1.0",
        "scikit-image>=0.18.0",
        "scipy>=1.6.0",
        "opencv-python>=4.5.0",
        "pillow>=8.2.0",
        "pandas>=1.3.0",
    ],
    # tests.yml and windows-build.yml run CPython 3.11 only.
    # 3.12 and newer are accepted by this floor but are not verified.
    # The classifier lists the tested version, not every newer release.
    python_requires=">=3.11",
    # console_scripts does not ship icon.png. A pip install looks for
    # ../../icon.png next to mvc/views and prints "Icon not found".
    # Use `python run.py` from the repo, or the PyInstaller bundle.
    # This stays console_scripts; the Windows release is not this entry.
    entry_points={
        "console_scripts": [
            "mr_thermometry=mvc.main:main",
        ],
    },
    classifiers=[
        "Intended Audience :: Healthcare Industry",
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
    ],
) 