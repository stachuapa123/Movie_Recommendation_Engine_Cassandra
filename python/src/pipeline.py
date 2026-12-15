"""Download the dataset, then embed it."""
from src.download_dataset import download
from src.embed import run

if __name__ == "__main__":
    download()
    run()
