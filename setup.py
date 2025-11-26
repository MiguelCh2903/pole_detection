from setuptools import find_packages, setup

package_name = "pole_detection"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=[
        "setuptools",
        "opencv-python",
        "pillow",
        "numpy",
        "requests",
        "rfdetr",
        "supervision",
    ],
    zip_safe=True,
    maintainer="miguel",
    maintainer_email="miguel.chumacero.b@uni.pe",
    description="TODO: Package description",
    license="Apache-2.0",
    extras_require={
        "test": [
            "pytest",
        ],
    },
    entry_points={
        "console_scripts": [
            "pole_detection_inference = pole_detection.inference_node:main",
        ],
    },
)
