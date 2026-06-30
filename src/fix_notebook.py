"""
fix_notebook.py
===============
Car Price Prediction using Machine Learning

Purpose:
    Clean any syntax errors or problematic quotes in the programmatically
    created notebooks.
"""

import json

NB_PATH = "notebooks/car_price_prediction.ipynb"

with open(NB_PATH, encoding="utf-8") as f:
    nb = json.load(f)

fixed = 0
for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])

    # Fix string literal formatting issues
    if "ax.set_title('Mean Unemployment\nby COVID Period')" in src:
        src = src.replace("ax.set_title('Mean Unemployment\nby COVID Period')", "ax.set_title('Mean Unemployment')")
        cell["source"] = [src]
        fixed += 1

print(f"Fixed {fixed} syntax errors in notebook.")

with open(NB_PATH, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
