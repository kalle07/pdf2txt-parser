from pathlib import Path
import re

PARSER_FILES = (
    "converter.py",
    "page_processor.py",
    "drawings.py",
    "images.py",
    "overlap.py",
    "tables.py",
    "table_layout.py",
    "formula.py",
    "layout.py",
    "post_process.py",
)

source_dir = Path(__file__).resolve().parent

pattern = re.compile(
    r"(?m)^([ \t]*from[ \t]+)\.+(?=[A-Za-z_])"
)

for filename in PARSER_FILES:
    path = source_dir / filename

    if not path.exists():
        continue

    original = path.read_bytes()
    source = original.decode("utf-8")

    updated, count = pattern.subn(r"\1", source)

    if count:
        path.write_bytes(updated.encode("utf-8"))

    print(f"{filename}: {count} imports adapted")

print("\nImport adaptation completed.")