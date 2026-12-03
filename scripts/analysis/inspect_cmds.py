
from pathlib import Path

files = [
    Path("data/raw/easy_ham_2/cmds"),
    Path("data/raw/spam_2/cmds")
]

for file_path in files:
    print("\nFILE:", file_path)
    print("=" * 60)

    with file_path.open("rb") as file:
        content = file.read(1000)

    print(content.decode("utf-8", errors="replace"))
