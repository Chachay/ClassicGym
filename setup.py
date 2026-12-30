import setuptools

setuptools.setup(
    name="ClassicGym", 
    version="0.1.0",
    author="Chachay",
    author_email="Chachay@users.noreply.github.com",
    description="Gymnasium environments for classic (nonlinear) problems",
    url="https://github.com/Chachay/ClassicGym",
    packages=setuptools.find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.10',
    install_requires=[
      'sympy>=1.14', 'scipy>=1.10', 'matplotlib>=3.7', 'numpy>=1.24', 'gymnasium>=1.2,<2'
    ],
)
