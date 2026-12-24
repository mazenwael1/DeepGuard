import os
import kagglehub


def main():
    ds = "ucimachinelearning/deep-fake-detection-cropped-dataset"
    path = kagglehub.dataset_download(ds)
    print("Path to dataset files:", path)
    csv = os.path.join(path, 'dataset.csv')
    if os.path.exists(csv):
        print("CSV:", csv)
    else:
        print("dataset.csv not found in:", path)


if __name__ == '__main__':
    main()


