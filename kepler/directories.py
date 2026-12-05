import os


def make_directory(directory, default=""):
    """Create default + directory (plain string concatenation) and return it."""
    directory = default + directory
    if not os.path.exists(directory):
        os.makedirs(directory)
    return directory
