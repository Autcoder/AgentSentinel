from datasets import load_dataset

ds = load_dataset("tomngdev/shell-safety-v1.1", split="train")
print(ds[0])
print("Total rows:", len(ds))
