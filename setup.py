from setuptools import setup, find_packages
from typing import List

def get_requirements(file_path: str) -> List[str]:
    """
    Reads requirements.txt and returns a list of dependencies.
    Removes '-e .' if present.
    """
    requirements = []
    with open(file_path) as file_obj:
        requirements = file_obj.readlines()
        requirements = [req.replace("\n", "") for req in requirements]

        if "-e ." in requirements:
            requirements.remove("-e .")
    return requirements

setup(
    name="Stroke Prediction",
    version="0.0.1",
    author="Akash Michael",
    author_email="akashmichael053@gmail.com",
    packages=find_packages(),
    install_requires=get_requirements("requirements.txt")
)
