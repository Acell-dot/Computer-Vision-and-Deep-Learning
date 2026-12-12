from pathlib import Path
import shutil

# Lokasi dataset Roboflow dan folder hasil persiapan
BASE_DIR = Path.home() / "Downloads/YOLO"
SOURCE_DIR = BASE_DIR / "dataset_roboflow"
DEST_DIR = BASE_DIR / "dataset_yolo"

# Pastikan dataset sumber tersedia
if not SOURCE_DIR.exists():
    raise FileNotFoundError(
        f"Dataset tidak ditemukan: {SOURCE_DIR}"
    )

# Pastikan classes.txt tersedia
classes_file = SOURCE_DIR / "classes.txt"

if not classes_file.exists():
    raise FileNotFoundError(
        f"classes.txt tidak ditemukan: {classes_file}"
    )

# Pastikan folder tujuan tidak menimpa file yang sudah ada
if DEST_DIR.exists() and any(DEST_DIR.iterdir()):
    raise FileExistsError(
        f"Folder tujuan sudah berisi file: {DEST_DIR}\n"
        "Periksa isinya terlebih dahulu agar tidak tertimpa."
    )

# Buat folder tujuan
(DEST_DIR / "images").mkdir(parents=True, exist_ok=True)
(DEST_DIR / "labels").mkdir(parents=True, exist_ok=True)

# Salin daftar kelas
shutil.copy2(classes_file, DEST_DIR / "classes.txt")

jumlah_gambar = 0
jumlah_label_hilang = 0

# Salin gambar dan label dari semua split
for split in ["train", "valid", "test"]:
    images_dir = SOURCE_DIR / split / "images"
    labels_dir = SOURCE_DIR / split / "labels"

    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(
            f"Folder images/labels tidak lengkap pada split {split}"
        )

    for image in sorted(images_dir.iterdir()):
        if not image.is_file():
            continue

        label = labels_dir / f"{image.stem}.txt"

        if not label.is_file():
            print(f"LABEL HILANG: {split}/{image.name}")
            jumlah_label_hilang += 1
            continue

        # Tambahkan nama split agar nama file tidak bertabrakan
        nama_baru = f"{split}_{image.name}"

        shutil.copy2(image, DEST_DIR / "images" / nama_baru)
        shutil.copy2(
            label,
            DEST_DIR / "labels" / f"{Path(nama_baru).stem}.txt"
        )

        jumlah_gambar += 1

    print(f"Split {split} selesai.")

print("\n===== HASIL PERSIAPAN DATASET =====")
print(f"Jumlah gambar dengan label: {jumlah_gambar}")
print(f"Jumlah label yang hilang: {jumlah_label_hilang}")
print(f"Lokasi dataset: {DEST_DIR}")
print("Dataset Roboflow asli tetap tidak berubah.")