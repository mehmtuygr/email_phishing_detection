"""
Kaggle 'Phishing Email Dataset' (naserabdullahalam) CSV dosyalarını
projenin beklediği formata (text, label) dönüştürür ve birleştirir.

Tek dosya:
    python src/prepare_dataset.py --input data/phishing_email.csv

Tüm dosyaları birleştir:
    python src/prepare_dataset.py --input data/
"""

import argparse
import sys
from pathlib import Path

import pandas as pd


TEXT_CANDIDATES = ["Email Text", "email_text", "text", "body", "message", "content"]
LABEL_CANDIDATES = ["Email Type", "email_type", "label", "type", "class", "Category"]

LABEL_MAP = {
    # Phishing → 1
    "phishing email": 1,
    "phishing": 1,
    "spam": 1,
    "1": 1,
    1: 1,
    # Legitimate / Safe → 0
    "safe email": 0,
    "safe": 0,
    "legitimate": 0,
    "ham": 0,
    "0": 0,
    0: 0,
}


def find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_cols = {c.lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
        if candidate.lower() in lower_cols:
            return lower_cols[candidate.lower()]
    return None


def map_label(value) -> int:
    key = str(value).strip().lower() if not isinstance(value, int) else value
    if key not in LABEL_MAP:
        raise ValueError(
            f"Bilinmeyen etiket değeri: {value!r}  |  "
            f"Beklenenler: {list(LABEL_MAP.keys())}"
        )
    return LABEL_MAP[key]


def load_single(path: Path) -> pd.DataFrame | None:
    """Tek bir CSV dosyasını yükler ve (text, label) formatına dönüştürür."""
    try:
        try:
            df = pd.read_csv(path, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="latin-1")
    except Exception as e:
        print(f"  [ATLA] {path.name}: okunamadı — {e}")
        return None

    text_col = find_column(df, TEXT_CANDIDATES)
    label_col = find_column(df, LABEL_CANDIDATES)

    if text_col is None or label_col is None:
        missing = []
        if text_col is None:
            missing.append("metin")
        if label_col is None:
            missing.append("etiket")
        print(f"  [ATLA] {path.name}: {', '.join(missing)} kolonu bulunamadı — {list(df.columns)}")
        return None

    out = pd.DataFrame()
    out["text"] = df[text_col].astype(str)

    try:
        out["label"] = df[label_col].apply(map_label)
    except ValueError as e:
        print(f"  [ATLA] {path.name}: {e}")
        return None

    # Boş metinleri at
    out = out[out["text"].str.strip().str.len() > 5].reset_index(drop=True)

    dist = out["label"].value_counts().to_dict()
    print(
        f"  [OK]   {path.name}: {len(out):,} satır  "
        f"(meşru={dist.get(0,0):,}, phishing={dist.get(1,0):,})"
    )
    return out


def prepare(input_path: Path, output_path: Path) -> None:
    # Dizin mi, yoksa tek dosya mı?
    if input_path.is_dir():
        csv_files = sorted(input_path.glob("*.csv"))
        if not csv_files:
            print(f"HATA: {input_path} dizininde CSV dosyası bulunamadı.")
            sys.exit(1)
        print(f"{len(csv_files)} CSV dosyası bulundu:\n")
        frames = [f for path in csv_files if (f := load_single(path)) is not None]
        if not frames:
            print("\nHATA: Hiçbir dosya yüklenemedi.")
            sys.exit(1)
        combined = pd.concat(frames, ignore_index=True)
    else:
        if not input_path.exists():
            print(f"HATA: Dosya bulunamadı: {input_path}")
            sys.exit(1)
        print(f"Okunuyor: {input_path.name}\n")
        result = load_single(input_path)
        if result is None:
            sys.exit(1)
        combined = result

    # Tam kopya satırları kaldır
    before = len(combined)
    combined = combined.drop_duplicates(subset=["text"]).reset_index(drop=True)
    dupes = before - len(combined)

    print(f"\n{'─'*50}")
    if dupes:
        print(f"Tekrar eden satırlar temizlendi: {dupes:,}")

    dist = combined["label"].value_counts().to_dict()
    total = len(combined)
    print(f"Toplam        : {total:,} satır")
    print(f"Meşru   (0)   : {dist.get(0,0):,}  ({dist.get(0,0)/total*100:.1f}%)")
    print(f"Phishing (1)  : {dist.get(1,0):,}  ({dist.get(1,0)/total*100:.1f}%)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False, encoding="utf-8")
    print(f"\nKaydedildi → {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaggle phishing dataset hazırlayıcı")
    parser.add_argument(
        "--input",
        required=True,
        help="CSV dosyası VEYA tüm CSV'lerin bulunduğu klasör (örn. data/)",
    )
    parser.add_argument(
        "--output",
        default="data/emails.csv",
        help="Çıktı dosyası (varsayılan: data/emails.csv)",
    )
    args = parser.parse_args()

    prepare(Path(args.input), Path(args.output))


if __name__ == "__main__":
    main()
