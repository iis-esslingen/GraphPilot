from setuptools import find_packages, setup

setup(
    name="graphpilot",
    version="0.1.0",
    description="Grounded Scene Graph Conditioning for Language-Based Autonomous Driving (WACV 2027)",
    python_requires=">=3.8",
    packages=find_packages(include=["graphpilot*"]),
    install_requires=[
        "networkx",
        "numpy",
        "pyyaml",
        "shapely",
        "tqdm",
    ],
    extras_require={
        "viz": ["matplotlib", "pydot"],
    },
    entry_points={
        "console_scripts": [
            "graphpilot-convert=graphpilot.scripts.batch_convert_carla:main",
        ],
    },
)
