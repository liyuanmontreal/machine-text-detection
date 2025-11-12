from datasets import load_dataset

ds = load_dataset("turingbench/turingbench", split="train")
print("Columns:", ds.column_names)
print("First example:", ds[0])
