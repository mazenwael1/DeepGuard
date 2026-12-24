import os
import pandas as pd
import kagglehub


def build_csv_for_images(root: str, out_csv: str) -> int:
    """
    Create a CSV with 'path,label' for an image dataset arranged under
    real/ and fake/ (case-insensitive). Paths are stored relative to root.
    Labels: real -> 0, fake -> 1.
    """
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

    # discover candidate dirs (case-insensitive aliases)
    real_dirs = []
    fake_dirs = []
    for dirpath, dirnames, _ in os.walk(root):
        # match leaf folder names
        for d in dirnames:
            low = d.lower()
            full = os.path.join(dirpath, d)
            if low in ('real', 'reals', 'original', 'originals'):
                real_dirs.append(full)
            if low in ('fake', 'fakes', 'manipulated', 'manipulations'):
                fake_dirs.append(full)

    # fallback: direct children 'real' and 'fake'
    for name in ('real', 'fake'):
        p = os.path.join(root, name)
        if os.path.isdir(p):
            (real_dirs if name == 'real' else fake_dirs).append(p)

    entries = []
    # real -> 0
    for rdir in real_dirs:
        for fname in os.listdir(rdir):
            if os.path.splitext(fname)[1].lower() in exts:
                abs_p = os.path.join(rdir, fname)
                rel_p = os.path.relpath(abs_p, root)
                entries.append({'path': rel_p.replace('\\', '/'), 'label': 0})
    # fake -> 1
    for fdir in fake_dirs:
        for fname in os.listdir(fdir):
            if os.path.splitext(fname)[1].lower() in exts:
                abs_p = os.path.join(fdir, fname)
                rel_p = os.path.relpath(abs_p, root)
                entries.append({'path': rel_p.replace('\\', '/'), 'label': 1})

    if not entries:
        # As a last resort, index all images and guess by folder name
        for dirpath, _, files in os.walk(root):
            for fname in files:
                if os.path.splitext(fname)[1].lower() in exts:
                    abs_p = os.path.join(dirpath, fname)
                    rel_p = os.path.relpath(abs_p, root).replace('\\', '/')
                    low = rel_p.lower()
                    label = 1 if any(x in low for x in ('fake', 'manipulated')) else 0
                    entries.append({'path': rel_p, 'label': label})

    if not entries:
        pd.DataFrame(columns=['path', 'label']).to_csv(out_csv, index=False)
        return 0

    df = pd.DataFrame(entries)
    df.to_csv(out_csv, index=False)
    return len(df)


def main():
    ds = "manjilkarki/deepfake-and-real-images"
    print(f"Downloading image dataset from Kaggle: {ds}")
    path = kagglehub.dataset_download(ds)
    print("Path to dataset files:", path)

    csv_path = os.path.join(path, 'dataset.csv')
    n = build_csv_for_images(path, csv_path)
    print(f"Created CSV: {csv_path} (rows: {n})")
    if n == 0:
        print("WARNING: No images found. Please check the dataset structure (expecting real/ and fake/ folders).")


if __name__ == "__main__":
    main()


